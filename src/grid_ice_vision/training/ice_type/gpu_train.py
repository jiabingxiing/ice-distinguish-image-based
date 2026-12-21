"""覆冰类型 GPU 训练：冻结视觉特征 + （可选纹理）+ 融合头的端到端小头训练。

与既有 sklearn 路径（`train_svm.py`）的分工：
- sklearn 路径继续服务 svm/logistic/mlp 的**冻结特征线性可分性**基线，产物格式不变；
- 本模块服务研究链路的 torch 头训练（MLP / 融合），支持 AMP、梯度累积、早停、
  断点恢复与逐 epoch 指标记录。

模块纪律：本模块属于 `training/`，可以读写文件；但**不解析配置文件结构**，
所有超参由 `GpuTrainConfig.from_config` 显式取出，避免配置第二真源。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.features.ice_type.calibrate import (
    MultiClassTemperatureScaler,
    search_rejection_thresholds,
)
from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
from grid_ice_vision.training.ice_type.gpu_extractor import (
    DeviceConfig,
    build_amp_policy,
    environment_fingerprint,
)


def _first_hidden(raw: Any) -> int:
    """`classifier.hidden` 允许写成 int 或列表；只取第一个隐层宽度。"""
    if isinstance(raw, (list, tuple)):
        return int(raw[0]) if raw else 0
    return int(raw)


@dataclass(frozen=True)
class GpuTrainConfig:
    """研究链路 torch 头训练超参（全部来自 configs/）。"""

    epochs: int = 40
    head_lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.2
    label_smoothing: float = 0.0
    early_stopping_patience: int = 8
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    batch_size: int = 64
    eval_batch_size: int = 128
    seed: int = 42
    fusion: str = "none"
    hidden: int = 0
    proj_dim: int = 256
    use_quality: bool = True
    classifier_type: str = "mlp"
    min_coverage: float = 0.80
    tau_q: float = 0.25
    resume: bool = False

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> GpuTrainConfig:
        c = cfg or {}
        t = c.get("training", {}) or {}
        f = c.get("fusion", {}) or {}
        cl = c.get("classifier", {}) or {}
        r = c.get("reject", {}) or {}
        q = c.get("quality", {}) or {}
        return cls(
            epochs=int(t.get("epochs", 40)),
            head_lr=float(t.get("head_lr", 3e-4)),
            weight_decay=float(t.get("weight_decay", 1e-4)),
            dropout=float(t.get("dropout", 0.2)),
            label_smoothing=float(t.get("label_smoothing", 0.0)),
            early_stopping_patience=int(t.get("early_stopping_patience", 8)),
            grad_clip_norm=float(t.get("grad_clip_norm", 1.0)),
            grad_accum_steps=max(1, int(t.get("grad_accum_steps", 1))),
            batch_size=int(t.get("batch_size", 64)),
            eval_batch_size=int(t.get("eval_batch_size", 128)),
            seed=int(t.get("random_seed", 42)),
            fusion=str(f.get("type", "none")),
            hidden=_first_hidden(cl.get("hidden", 0)),
            proj_dim=int(f.get("proj_dim", 256)),
            use_quality=bool(f.get("use_quality", True)),
            classifier_type=str(cl.get("type", "mlp")),
            min_coverage=float(r.get("min_coverage", 0.80)),
            tau_q=float(q.get("tau_q", r.get("tau_q", 0.25))),
            resume=bool(t.get("resume", False)),
        )

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs 必须 >= 1，得到 {self.epochs}")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps 必须 >= 1")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing 必须在 [0,1) 内，得到 {self.label_smoothing}")


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_macro_f1: float
    train_bal_acc: float
    val_loss: float
    val_macro_f1: float
    val_bal_acc: float
    lr: float
    peak_vram_mb: float
    epoch_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": round(self.train_loss, 6),
            "train_macro_f1": round(self.train_macro_f1, 6),
            "train_bal_acc": round(self.train_bal_acc, 6),
            "val_loss": round(self.val_loss, 6),
            "val_macro_f1": round(self.val_macro_f1, 6),
            "val_bal_acc": round(self.val_bal_acc, 6),
            "lr": self.lr,
            "peak_vram_MB": round(self.peak_vram_mb, 1),
            "epoch_s": round(self.epoch_s, 2),
        }


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    quality: np.ndarray | None,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: str,
) -> DataLoader[Any]:
    """张量级 DataLoader：特征已缓存在内存，设备传输在 `_to_device` 里做。"""
    xs = [torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))]
    if quality is not None:
        xs.append(torch.from_numpy(np.ascontiguousarray(quality, dtype=np.float32)).unsqueeze(1))
    ds = TensorDataset(*xs, torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        num_workers=0,  # 特征已在内存，多进程只会增加开销
        pin_memory=device.startswith("cuda"),
        drop_last=False,
    )


def _to_device(batch: tuple[Tensor, ...], device: str) -> tuple[Tensor, Tensor | None, Tensor]:
    if len(batch) == 2:
        x, y = batch
        return x.to(device, non_blocking=True), None, y.to(device, non_blocking=True)
    x, q, y = batch
    return (
        x.to(device, non_blocking=True),
        q.to(device, non_blocking=True),
        y.to(device, non_blocking=True),
    )


def _split_features(
    X: np.ndarray, *, has_texture: bool, visual_dim: int
) -> tuple[Tensor, Tensor | None]:
    """把「视觉 + 纹理」拼接矩阵按列切开（纹理永远在后面，与抽取顺序一致）。"""
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    if not has_texture:
        return xt, None
    if xt.shape[1] <= visual_dim:
        raise ValueError(f"特征维数 {xt.shape[1]} 不大于视觉维数 {visual_dim}，无法切出纹理分支")
    return xt[:, :visual_dim], xt[:, visual_dim:]


@torch.inference_mode()
def evaluate_head_tensors(
    head: TextureGuidedHead,
    visual: Tensor,
    texture: Tensor | None,
    y: Tensor,
    *,
    quality: Tensor | None,
    device: str,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """在**已切分**的张量上推理，返回 `(logits, metrics)`。

    与 `evaluate_head` 的区别：这里直接吃视觉/纹理两路张量，避免训练循环里
    「先切分再拼回去又切开」的重复劳动，也杜绝了把视觉张量误当完整矩阵传入、
    导致纹理分支吃到视觉特征的隐式 bug。
    """
    head.eval()
    n_all = int(y.shape[0])
    logits_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    total_loss = 0.0
    for start in range(0, n_all, batch_size):
        sl = slice(start, start + batch_size)
        vb = visual[sl].to(device, non_blocking=True)
        tb = texture[sl].to(device, non_blocking=True) if texture is not None else None
        qb = quality[sl].to(device) if quality is not None else None
        yb = y[sl].to(device, non_blocking=True)
        use_amp = amp_dtype is not None and device.startswith("cuda")
        with torch.autocast(
            device_type="cuda" if device.startswith("cuda") else "cpu",
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits = head(vb, tb, qb)
            loss = F.cross_entropy(logits.float(), yb)
        total_loss += float(loss) * len(yb)
        logits_parts.append(logits.float().cpu().numpy())
        y_parts.append(yb.cpu().numpy())
    if not logits_parts:
        raise ValueError("evaluate_head_tensors 收到空数据集")
    logits_np = np.concatenate(logits_parts, axis=0)
    y_np = np.concatenate(y_parts, axis=0)
    preds = logits_np.argmax(axis=1)
    nc = len(ICE_TYPE_FOUR_CLASSES)
    return logits_np, {
        "loss": total_loss / max(n_all, 1),
        "macro_f1": macro_f1(preds, y_np, nc),
        "balanced_accuracy": balanced_accuracy(preds, y_np, nc),
        "n_samples": n_all,
    }


def evaluate_head(
    head: TextureGuidedHead,
    X: np.ndarray,
    y: np.ndarray,
    *,
    quality: np.ndarray | None,
    visual_dim: int,
    has_texture: bool,
    device: str,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """在**完整特征矩阵**（视觉‖纹理 拼接）上推理，返回 `(logits, metrics)`。

    这是给外部调用方（评估脚本、单元测试）用的入口：`X` 必须是拼接矩阵，
    内部按 `visual_dim` 切出两路。训练循环请用 `evaluate_head_tensors`。
    """
    xt, ft = _split_features(X, has_texture=has_texture, visual_dim=visual_dim)
    q = (
        torch.from_numpy(np.ascontiguousarray(quality, dtype=np.float32)).unsqueeze(1)
        if quality is not None
        else None
    )
    return evaluate_head_tensors(
        head,
        xt,
        ft,
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
        quality=q,
        device=device,
        batch_size=batch_size,
        amp_dtype=amp_dtype,
    )


def train_head(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    visual_dim: int,
    has_texture: bool,
    q_train: np.ndarray | None = None,
    q_val: np.ndarray | None = None,
    cfg: GpuTrainConfig,
    dcfg: DeviceConfig,
    out_dir: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
    texture_dim: int = 0,
) -> dict[str, Any]:
    """训练融合头（含温度标定与拒识阈值搜索），返回指标与产物路径。"""
    cfg.validate()
    tcfg = cfg
    device = dcfg.device
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    if device.startswith("cuda"):
        # `reset_peak_memory_stats` 要求 CUDA 上下文已初始化；这里先做一次
        # 显式 init，否则在「只有特征张量、从未建过模型」的路径上会报
        # "Invalid device argument: did you call init?"。
        torch.cuda.init()
        torch.cuda.manual_seed_all(tcfg.seed)
        torch.cuda.reset_peak_memory_stats(device)

    amp = build_amp_policy(dcfg.precision, device)
    amp_dtype = amp.dtype if (amp.enabled and amp.dtype is not None) else None
    use_scaler = bool(amp.use_scaler and amp_dtype == torch.float16)

    # 「是否真的用纹理分支」由 fusion 类型与 has_texture 共同决定：
    # fusion="none" 时即便缓存里带了纹理列，也必须按纯视觉处理（否则 head 会拒绝
    # 非零 texture_dim，F0 基线直接训练失败）。
    effective_fusion = tcfg.fusion if has_texture else "none"
    if effective_fusion == "none":
        use_texture_branch = False
        eff_texture_dim = 0
    else:
        use_texture_branch = True
        eff_texture_dim = int(texture_dim)
    if use_texture_branch and eff_texture_dim <= 0:
        raise ValueError(
            f"fusion={effective_fusion!r} 需要纹理分支，但 texture_dim={texture_dim}；"
            "先带 --texture 抽取缓存"
        )

    # 纯视觉模式下只吃视觉列（不是整块拼接矩阵）：否则 F0 会意外用上纹理列，
    # 使「视觉单分支」与「Concat」在数学上等价，消融就失去意义。
    eff_visual_dim = int(visual_dim)
    if not use_texture_branch:
        X_train = X_train[:, :eff_visual_dim]
        X_val = X_val[:, :eff_visual_dim]

    head = TextureGuidedHead(
        visual_dim=eff_visual_dim,
        texture_dim=eff_texture_dim,
        num_classes=len(ICE_TYPE_FOUR_CLASSES),
        fusion=effective_fusion,  # type: ignore[arg-type]
        hidden=tcfg.hidden,
        proj_dim=tcfg.proj_dim,
        use_quality=tcfg.use_quality,
        dropout=tcfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=tcfg.head_lr, weight_decay=tcfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tcfg.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler and device.startswith("cuda"))

    # 把整个特征矩阵一次性搬到显存（研究规模：~5k × 768 float32 ≈ 15MB，完全放得下）
    Xtr_t, Ftr_t = _split_features(X_train, has_texture=use_texture_branch, visual_dim=visual_dim)
    Xva_t, _Fva_t = _split_features(X_val, has_texture=use_texture_branch, visual_dim=visual_dim)
    Qtr = (
        torch.from_numpy(np.ascontiguousarray(q_train, dtype=np.float32)).unsqueeze(1)
        if q_train is not None and tcfg.use_quality and use_texture_branch
        else None
    )
    Qva = (
        torch.from_numpy(np.ascontiguousarray(q_val, dtype=np.float32)).unsqueeze(1)
        if q_val is not None and tcfg.use_quality and use_texture_branch
        else None
    )
    ytr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    yva_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64))

    n_train = len(y_train)
    history: list[EpochRecord] = []
    best_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    best_epoch = -1
    bad_epochs = 0
    start_epoch = 0

    ckpt_last = Path(out_dir) / "checkpoint_last.pt" if out_dir else None
    if tcfg.resume and ckpt_last is not None and ckpt_last.exists():
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        if state.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        best_f1 = float(state.get("best_f1", -1.0))
        best_state = state.get("best_state")
        best_epoch = int(state.get("best_epoch", -1))
        torch.set_rng_state(state["torch_rng"]) if not device.startswith("cuda") else None
        history = [EpochRecord(**r) for r in state.get("history", [])]

    bs = tcfg.batch_size
    for epoch in range(start_epoch, tcfg.epochs):
        t0 = time.perf_counter()
        head.train()
        perm = torch.randperm(n_train) if n_train > 0 else torch.arange(0)
        total = 0.0
        seen = 0
        step = 0
        opt.zero_grad(set_to_none=True)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            xb = Xtr_t[idx].to(device, non_blocking=True)
            fb = Ftr_t[idx].to(device, non_blocking=True) if Ftr_t is not None else None
            qb = Qtr[idx].to(device) if Qtr is not None else None
            yb = ytr_t[idx].to(device, non_blocking=True)
            with torch.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu",
                dtype=amp_dtype,
                enabled=amp_dtype is not None and device.startswith("cuda"),
            ):
                logits = head(xb, fb, qb.squeeze(1) if qb is not None else None)
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=tcfg.label_smoothing)
                scaled = loss / tcfg.grad_accum_steps
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step += 1
            if step % tcfg.grad_accum_steps == 0:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(head.parameters(), tcfg.grad_clip_norm)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            total += float(loss) * len(yb)
            seen += len(yb)
        # 尾部不足一个累积步数的梯度也要走一步，否则最后一个 batch 白算
        if step % tcfg.grad_accum_steps != 0:
            if use_scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), tcfg.grad_clip_norm)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        train_logits, train_metrics = evaluate_head_tensors(
            head,
            Xtr_t,
            Ftr_t,
            ytr_t,
            quality=Qtr,
            device=device,
            batch_size=tcfg.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        val_logits, val_metrics = evaluate_head_tensors(
            head,
            Xva_t,
            _Fva_t,
            yva_t,
            quality=Qva,
            device=device,
            batch_size=tcfg.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        del train_logits, val_logits
        peak = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.startswith("cuda")
            else 0.0
        )
        rec = EpochRecord(
            epoch=epoch,
            train_loss=total / max(seen, 1),
            train_macro_f1=train_metrics["macro_f1"],
            train_bal_acc=train_metrics["balanced_accuracy"],
            val_loss=val_metrics["loss"],
            val_macro_f1=val_metrics["macro_f1"],
            val_bal_acc=val_metrics["balanced_accuracy"],
            lr=float(opt.param_groups[0]["lr"]),
            peak_vram_mb=peak,
            epoch_s=time.perf_counter() - t0,
        )
        history.append(rec)

        improved = rec.val_macro_f1 > best_f1 + 1e-6
        if improved:
            best_f1 = rec.val_macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if out_dir is not None and ckpt_last is not None:
            ckpt_last.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "head": head.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "history": [r.to_dict() for r in history],
                    "torch_rng": torch.get_rng_state(),
                },
                ckpt_last,
            )
        if bad_epochs >= tcfg.early_stopping_patience:
            break

    if best_state is not None:
        head.load_state_dict(best_state)

    val_logits, val_metrics = evaluate_head_tensors(
        head,
        Xva_t,
        _Fva_t,
        yva_t,
        quality=Qva,
        device=device,
        batch_size=tcfg.eval_batch_size,
        amp_dtype=None,
    )
    temp = MultiClassTemperatureScaler()
    temp.fit(val_logits, y_val)
    val_probs = temp.predict_proba(val_logits)
    rej = search_rejection_thresholds(
        val_probs,
        q_val,
        y_val,
        min_coverage=tcfg.min_coverage,
        base_tau_q=tcfg.tau_q,
    )

    alpha_stats: dict[str, Any] | None = None
    gate = head.gate_values()
    if gate is not None:
        a = gate.detach().cpu().numpy().ravel()
        alpha_stats = {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "p05": round(float(np.quantile(a, 0.05)), 4),
            "p95": round(float(np.quantile(a, 0.95)), 4),
            "n": int(a.size),
        }

    result: dict[str, Any] = {
        "fusion": effective_fusion,
        "has_texture": use_texture_branch,
        "visual_dim": eff_visual_dim,
        "texture_dim": eff_texture_dim,
        "feat_dim": int(head.feat_dim),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_run": len(history),
        "stopped_early": len(history) < tcfg.epochs,
        "history": [r.to_dict() for r in history],
        "final_val": {
            "macro_f1": round(val_metrics["macro_f1"], 4),
            "balanced_accuracy": round(val_metrics["balanced_accuracy"], 4),
            "loss": round(val_metrics["loss"], 6),
        },
        "temperature": temp.to_dict(),
        "reject_search": {k: v for k, v in rej.items() if k != "thresholds"}
        | {"thresholds": rej["thresholds"].to_dict()},
        "gate_alpha": alpha_stats,
        "amp": {
            "enabled": amp.enabled,
            "dtype": str(amp_dtype).replace("torch.", "") if amp_dtype else None,
            "use_scaler": use_scaler,
            "reason": amp.reason,
        },
        "device": device,
        "peak_vram_MB": round(
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.startswith("cuda")
            else 0.0,
            1,
        ),
        "n_train": len(y_train),
        "n_val": len(y_val),
        "head": head,
        "temp_scaler": temp,
        "reject_thresholds": rej["thresholds"],
        "val_logits": val_logits,
        "val_probs": val_probs,
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "head": head.state_dict(),
                "fusion": result["fusion"],
                # 必须保存**生效**维度（纯视觉模式下可能含纹理列），否则加载时形状对不上
                "visual_dim": eff_visual_dim,
                "texture_dim": result["texture_dim"],
                "hidden": tcfg.hidden,
                "proj_dim": tcfg.proj_dim,
                "use_quality": tcfg.use_quality,
                "classes": list(ICE_TYPE_FOUR_CLASSES),
            },
            od / "checkpoint_best.pt",
        )
        model_cfg = {
            "model_kind": "torch_fusion_head",
            "fusion": result["fusion"],
            "visual_dim": eff_visual_dim,
            "texture_dim": result["texture_dim"],
            "feature_dim": int(X_train.shape[1]),
            "head_feat_dim": int(head.feat_dim),
            "hidden": tcfg.hidden,
            "proj_dim": tcfg.proj_dim,
            "use_quality": tcfg.use_quality,
            "dropout": tcfg.dropout,
            "classes": list(ICE_TYPE_FOUR_CLASSES),
            "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_f1, 4),
            "amp": result["amp"],
            "device": device,
            **(extra_meta or {}),
        }
        (od / "model_config.yaml").write_text(
            yaml.safe_dump(model_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        (od / "temperature.json").write_text(
            json.dumps(temp.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (od / "reject_thresholds.json").write_text(
            json.dumps(rej["thresholds"].to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (od / "metrics.json").write_text(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k
                    not in ("head", "temp_scaler", "reject_thresholds", "val_logits", "val_probs")
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (od / "environment.json").write_text(
            json.dumps(environment_fingerprint(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return result
