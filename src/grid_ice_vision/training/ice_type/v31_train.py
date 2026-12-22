"""V3.1 冻结特征读取、Token 读出组装与融合头训练/评估工具。

本模块属于 training/，负责文件读取与训练编排；纯数学部分在 features/ice_type/tokens.py。
所有实验共享同一协议：manifest 固定、split 固定、test 只在最后报告。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    macro_f1_group_ci,
    per_class_metrics,
    worst_group_report,
)
from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
from grid_ice_vision.features.ice_type.tokens import TokenReadout
from grid_ice_vision.training.ice_type.v31_cache import cache_path, load_cache

PROTOCOL_MANIFEST = {
    "monitor_holdout": "data/manifests/scut_ice_type_v1.jsonl",
    "temporal_holdout": "data/manifests/scut_ice_type_temporal_v1.jsonl",
}

# 固定读出（不需要可训练参数，直接由缓存矩阵拼接）
FIXED_READOUTS = (
    "cls_final",
    "patch_mean_final",
    "cls_patch_mean_final",
    "register_mean_final",
    "cls_patch_register_final",
    "ml_cls_concat",
    "ml_patch_mean_concat",
    "mid_patch_final_cls",
)

TOKEN_READOUTS = (
    "patch_attn",
    "cls_patch_attn",
    "layer_weighted_cls",
    "layer_weighted_patch",
    "ml_patch_attn",
)


def readout_feature_dim(readout: str, n_layers: int, embed_dim: int) -> int:
    if readout in ("cls_final", "patch_mean_final", "register_mean_final"):
        return embed_dim
    if readout == "ml_patch_attn":
        return embed_dim
    if readout in ("cls_patch_mean_final", "cls_patch_attn", "mid_patch_final_cls"):
        return 2 * embed_dim
    if readout == "cls_patch_register_final":
        return 3 * embed_dim
    if readout in ("ml_cls_concat", "ml_patch_mean_concat"):
        return n_layers * embed_dim
    if readout in (
        "patch_attn",
        "layer_weighted_cls",
        "layer_weighted_patch",
        "ml_patch_attn",
    ):
        return embed_dim
    raise ValueError(f"未知 readout={readout!r}")


def fixed_readout_matrix(cache: dict[str, Any], readout: str) -> np.ndarray:
    """从缓存字典按固定读出拼接特征矩阵。"""
    cls = np.asarray(cache["cls"], dtype=np.float32)  # (N,L,C)
    pm = np.asarray(cache["patch_mean"], dtype=np.float32)
    n_layers = cls.shape[1]
    if readout == "cls_final":
        return cls[:, -1]
    if readout == "patch_mean_final":
        return pm[:, -1]
    if readout == "cls_patch_mean_final":
        return np.concatenate([cls[:, -1], pm[:, -1]], axis=1)
    if readout == "register_mean_final":
        if "register_mean" not in cache:
            raise ValueError("缓存没有 register_mean")
        return np.asarray(cache["register_mean"], dtype=np.float32)[:, -1]
    if readout == "cls_patch_register_final":
        reg = np.asarray(cache["register_mean"], dtype=np.float32)[:, -1]
        return np.concatenate([cls[:, -1], pm[:, -1], reg], axis=1)
    if readout == "ml_cls_concat":
        return cls.reshape(cls.shape[0], -1)
    if readout == "ml_patch_mean_concat":
        return pm.reshape(pm.shape[0], -1)
    if readout == "mid_patch_final_cls":
        if n_layers < 2:
            raise ValueError("mid_patch_final_cls 需要多层")
        return np.concatenate([pm[:, 0], cls[:, -1]], axis=1)
    raise ValueError(f"{readout} 不是固定读出")


def load_split_tokens(
    cache_path_: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    c = load_cache(cache_path_)
    meta = c.get("meta", {})
    out: dict[str, np.ndarray] = {}
    for k in ("cls", "patch_mean", "register_mean", "patch", "y", "quality_scores"):
        if k in c:
            out[k] = np.asarray(c[k])
    for k in ("image_ids", "monitor_ids", "years", "resolutions", "roi_available"):
        if k in c:
            out[k] = np.asarray(c[k])
    return out, meta


def path_for(
    *,
    protocol: str,
    view: str,
    image_size: int,
    backbone_tag: str,
    variant: str,
    split: str,
) -> Path:
    return cache_path(
        protocol=protocol,
        view=view,
        image_size=image_size,
        backbone_tag=backbone_tag,
        variant=variant,
        split=split,
    )


def load_visual_splits(
    *,
    protocol: str,
    view: str,
    image_size: int,
    backbone_tag: str,
    variant: str,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]]:
    out: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    for split in splits:
        p = path_for(
            protocol=protocol,
            view=view,
            image_size=image_size,
            backbone_tag=backbone_tag,
            variant=variant,
            split=split,
        )
        out[split] = load_split_tokens(p)
    return out


# ------------------------------------------------------------------ torch head


class FeatureHead(nn.Module):
    """冻结特征的轻量分类头：LayerNorm → Dropout → Linear/MLP。"""

    def __init__(
        self, in_dim: int, num_classes: int = 4, hidden: int = 0, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        if hidden and hidden > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.net = nn.Linear(in_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(self.drop(self.norm(x)))


class TokenHead(nn.Module):
    """Token 读出 + 轻量分类头（用于注意力池化/层加权等可训练读出）。"""

    def __init__(
        self,
        readout: str,
        *,
        embed_dim: int,
        num_layers: int,
        hidden: int = 0,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.readout = TokenReadout(
            readout,  # type: ignore[arg-type]
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.head = FeatureHead(self.readout.feature_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        return self.head(self.readout(tokens))


class FusedHead(nn.Module):
    """视觉（池化向量）+ 纹理的融合头；支持 concat/hadamard/gated/bilinear/cross_attention。

    - concat/hadamard/gated/bilinear 复用 TextureGuidedHead 的融合语义，
      但输入先做 LayerNorm（避免尺度差异），且视觉/纹理投影维度统一由 proj_dim 控制；
    - cross_attention：视觉 token 序列 (B,N,C) 作为 K/V，纹理向量作为 Q；
      此时 `visual_tokens=True`，输入为 (B,N,C)。
    """

    def __init__(
        self,
        *,
        visual_dim: int,
        texture_dim: int,
        fusion: str,
        hidden: int = 0,
        proj_dim: int = 256,
        dropout: float = 0.2,
        use_quality: bool = False,
        visual_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.fusion_type = fusion
        self.visual_tokens = visual_tokens
        self.v_norm = nn.LayerNorm(visual_dim)
        self.t_norm = nn.LayerNorm(texture_dim)
        if fusion in ("concat", "hadamard", "gated", "bilinear", "cross_attention"):
            if fusion == "concat":
                self.core: nn.Module = TextureGuidedHead(
                    visual_dim=visual_dim,
                    texture_dim=texture_dim,
                    num_classes=4,
                    fusion="concat",
                    hidden=hidden,
                    proj_dim=proj_dim,
                    use_quality=False,
                    dropout=dropout,
                )
            elif fusion == "hadamard":
                self.core = TextureGuidedHead(
                    visual_dim=visual_dim,
                    texture_dim=texture_dim,
                    num_classes=4,
                    fusion="hadamard",
                    hidden=hidden,
                    proj_dim=proj_dim,
                    use_quality=False,
                    dropout=dropout,
                )
            elif fusion == "gated":
                self.core = TextureGuidedHead(
                    visual_dim=visual_dim,
                    texture_dim=texture_dim,
                    num_classes=4,
                    fusion="gated",
                    hidden=hidden,
                    proj_dim=proj_dim,
                    use_quality=use_quality,
                    dropout=dropout,
                )
            elif fusion == "bilinear":
                self.pv = nn.Sequential(nn.Linear(visual_dim, proj_dim), nn.GELU())
                self.pt = nn.Sequential(nn.Linear(texture_dim, proj_dim), nn.GELU())
                self.bilinear = nn.Bilinear(proj_dim, proj_dim, proj_dim)
                self.out_dim = 3 * proj_dim
                self.norm = nn.LayerNorm(self.out_dim)
                self.drop = nn.Dropout(dropout)
                self.net: nn.Module = (
                    nn.Sequential(
                        nn.Linear(self.out_dim, hidden),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden, 4),
                    )
                    if hidden
                    else nn.Linear(self.out_dim, 4)
                )
            else:  # cross_attention
                embed_dim = max(proj_dim, 64)
                self.q_proj = nn.Linear(texture_dim, embed_dim)
                self.kv_proj = nn.Linear(visual_dim, embed_dim)
                self.attn = nn.MultiheadAttention(embed_dim, 4, dropout=dropout, batch_first=True)
                self.out_dim = 2 * embed_dim
                self.norm = nn.LayerNorm(self.out_dim)
                self.drop = nn.Dropout(dropout)
                self.net = (
                    nn.Sequential(
                        nn.Linear(self.out_dim, hidden),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden, 4),
                    )
                    if hidden
                    else nn.Linear(self.out_dim, 4)
                )

    def forward(self, visual: Tensor, texture: Tensor, quality: Tensor | None = None) -> Tensor:
        v = self.v_norm(visual)
        t = self.t_norm(texture)
        if self.fusion_type in ("concat", "hadamard", "gated"):
            return self.core(v, t, quality)
        if self.fusion_type == "bilinear":
            pv, pt = self.pv(v), self.pt(t)
            feat = torch.cat([pv, pt, self.bilinear(pv, pt)], dim=1)
            return self.net(self.drop(self.norm(feat)))
        # cross_attention
        kv = self.kv_proj(v)  # (B,N,E)
        q = self.q_proj(t).unsqueeze(1)  # (B,1,E)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        pooled = kv.mean(dim=1, keepdim=True)
        feat = torch.cat([attn_out.squeeze(1), pooled.squeeze(1)], dim=1)
        return self.net(self.drop(self.norm(feat)))


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    eval_batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    hidden: int = 0
    patience: int = 8
    seed: int = 42
    device: str = "cuda:2"
    precision: str = "bf16"
    label_smoothing: float = 0.0


def _to_device(batch: Any, device: str) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    return batch


def train_torch_head(
    head: nn.Module,
    train_input: dict[str, Any],
    y_train: np.ndarray,
    val_input: dict[str, Any],
    y_val: np.ndarray,
    *,
    cfg: TrainConfig,
    is_fused: bool = False,
    log_prefix: str = "",
) -> tuple[nn.Module, dict[str, Any]]:
    """训练 torch 头。

    `train_input` / `val_input` 三种形式：
    - `{"x": Tensor}`：固定读出向量；
    - `{"tokens": {cls, patch, register_mean}}`：TokenReadout 读出；
    - `{"visual": Tensor, "texture": Tensor, "quality": Tensor?}`：视觉-纹理融合。
    返回 (best_head, info)。
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg.seed)
    head = head.to(cfg.device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.device.startswith("cuda") and cfg.precision == "bf16"
    ytr = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    yva = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64))
    n_train = len(ytr)
    gen = torch.Generator().manual_seed(cfg.seed)
    best_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    best_epoch = -1
    bad = 0
    history: list[dict[str, Any]] = []

    def _batch_logits(inputs: dict[str, Any], idx: Tensor) -> Tensor:
        if is_fused:
            v = _to_device(inputs["visual"][idx], cfg.device)
            t = _to_device(inputs["texture"][idx], cfg.device)
            qb = _to_device(inputs["quality"][idx], cfg.device) if "quality" in inputs else None
            return head(v, t, qb)
        if "tokens" in inputs:
            toks = {
                k: _to_device(v[idx], cfg.device).float()
                for k, v in inputs["tokens"].items()
                if k != "layers"
            }
            return head(toks)
        return head(_to_device(inputs["x"][idx], cfg.device))

    @torch.no_grad()
    def _eval(inputs: dict[str, Any], y: Tensor) -> tuple[np.ndarray, float]:
        head.eval()
        logits_parts: list[np.ndarray] = []
        losses: list[float] = []
        n = len(y)
        for start in range(0, n, cfg.eval_batch_size):
            idx = torch.arange(start, min(start + cfg.eval_batch_size, n))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = _batch_logits(inputs, idx)
            logits = logits.float()
            losses.append(float(F.cross_entropy(logits, y[idx].to(cfg.device))) * len(idx))
            logits_parts.append(logits.cpu().numpy())
        return np.concatenate(logits_parts, axis=0), sum(losses) / max(n, 1)

    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        head.train()
        perm = torch.randperm(n_train, generator=gen)
        total = 0.0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = _batch_logits(train_input, idx)
                loss = F.cross_entropy(
                    logits.float(), ytr[idx].to(cfg.device), label_smoothing=cfg.label_smoothing
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        val_logits, val_loss = _eval(val_input, yva)
        val_f1 = macro_f1(val_logits.argmax(1), y_val, 4)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total / max(n_train, 1), 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if log_prefix and (epoch % 5 == 0 or epoch == cfg.epochs - 1):
            print(f"{log_prefix} epoch {epoch} val_f1={val_f1:.4f} best={best_f1:.4f}", flush=True)
        if bad >= cfg.patience:
            break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_run": len(history),
        "history": history,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "n_train": int(n_train),
        "n_val": len(yva),
    }


@torch.no_grad()
def predict_torch_head(
    head: nn.Module,
    inputs: dict[str, Any],
    *,
    device: str = "cpu",
    batch_size: int = 256,
    is_fused: bool = False,
    visual_tokens: bool = False,
) -> np.ndarray:
    head.eval().to(device)
    n = (
        len(next(iter(inputs.values())))
        if "tokens" not in inputs
        else len(next(iter(inputs["tokens"].values())))
    )
    parts: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        if is_fused:
            v = _to_device(inputs["visual"][idx], device)
            t = _to_device(inputs["texture"][idx], device)
            qb = _to_device(inputs["quality"][idx], device) if "quality" in inputs else None
            logits = head(v, t, qb)
        elif "tokens" in inputs:
            toks = {
                k: _to_device(v[idx], device).float()
                for k, v in inputs["tokens"].items()
                if k != "layers"
            }
            logits = head(toks)
        else:
            logits = head(_to_device(inputs["x"][idx], device))
        parts.append(logits.float().cpu().numpy())
    return np.concatenate(parts, axis=0)


def evaluate_predictions(
    logits: np.ndarray,
    y: np.ndarray,
    cams: list[str] | np.ndarray,
    *,
    boot: int = 2000,
    seed: int = 42,
    extra_slices: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    pred = logits.argmax(1)
    y = np.asarray(y, dtype=np.int64)
    cams_arr = [str(c) for c in cams]
    out: dict[str, Any] = {
        "n_test": len(y),
        "macro_f1": round(macro_f1(pred, y, 4), 4),
        "balanced_accuracy": round(balanced_accuracy(pred, y, 4), 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1_ci": macro_f1_group_ci(
            pred, y, cams_arr, n_classes=4, n_resamples=boot, seed=seed
        ),
        "per_class": per_class_metrics(pred, y, 4),
        "worst_group": worst_group_report(
            pred, y, cams_arr, n_classes=4, min_samples=5, worst_k=10
        ),
        "support": {ICE_TYPE_FOUR_CLASSES[c]: int((y == c).sum()) for c in range(4)},
    }
    from grid_ice_vision.evaluation.ice_type.confusion_matrix import analyze_confusion_matrix

    out["confusion"] = analyze_confusion_matrix(y, pred)
    if extra_slices:
        from grid_ice_vision.evaluation.group_bootstrap import per_group_macro_f1

        out["slices"] = {}
        for name, groups in extra_slices.items():
            per = per_group_macro_f1(pred, y, [str(g) for g in groups], n_classes=4, min_samples=5)
            vals = np.asarray(list(per.values()), dtype=np.float64) if per else np.asarray([])
            out["slices"][name] = {
                "n_groups": len(per),
                "group_mean": round(float(vals.mean()), 4) if vals.size else None,
                "group_min": round(float(np.min(vals)), 4) if vals.size else None,
                "group_max": round(float(np.max(vals)), 4) if vals.size else None,
                "per_group": per,
            }
    return out


def assemble_tokens_for_readout(cache: dict[str, Any], readout: str) -> dict[str, torch.Tensor]:
    """为 TokenHead 准备完整 token 字典（含 cls/patch/register，缺一不可时明确报错）。"""
    tokens: dict[str, torch.Tensor] = {
        "cls": torch.from_numpy(np.asarray(cache["cls"], dtype=np.float16)),
        "patch": torch.from_numpy(np.asarray(cache["patch"], dtype=np.float16)),
    }
    if "register_mean" in cache:
        tokens["register_mean"] = torch.from_numpy(
            np.asarray(cache["register_mean"], dtype=np.float16)
        )
    return tokens
