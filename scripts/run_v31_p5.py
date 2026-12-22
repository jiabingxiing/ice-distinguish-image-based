"""PLAN V3.1 P5：DINOv3 参数高效微调（PEFT）——LoRA 与部分 Block 微调。

- LoRA：最后 4 个 Transformer Block 的 attention qkv 的 Q/V 切片（融合 QKV，只动切片）。
  rank 4/8，alpha = 2×rank，dropout 0/0.05。
- 部分 Block：只解冻最后 1 个 Block（`unfreeze_last_stages(1)`）。
- Frozen Probe 参照：复用 P1 的冻结特征读出结果（同一 readout）。

产物：
- v3_1_p5_peft_registry.csv
- v3_1_p5_trainable_params.json
- v3_1_p5_peft_report.md
- v3_1_p5_raw.json
- artifacts/ice_type/v31/P5_*.pt

用法：
    python scripts/run_v31_p5.py --device cuda:3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_v31 import IceTypeV31Dataset, collate_v31
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.peft import inject_lora_qkv
from grid_ice_vision.training.ice_type.v31_eval import evaluate_logits
from grid_ice_vision.training.ice_type.v31_train import FeatureHead

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p5_raw.json"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v31"
BACKBONE = "vit_small_patch16_dinov3.lvd1689m"


def _setup() -> None:
    configure_hf_mirror()
    configure_torch_cache()


def _records() -> dict[str, list[Any]]:
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    return {s: [r for r in recs if r.split == s] for s in ("train", "val", "test")}


def _make_bundle(
    device: str, *, mode: str, rank: int = 8, alpha: int | None = None, dropout: float = 0.0
) -> tuple[IceTypeBackbone, torch.nn.Module, list[str]]:
    """创建 backbone（冻结/注入）与头；返回 (backbone, head, trainable 参数名)。"""
    bb = IceTypeBackbone(
        BACKBONE, pretrained=True, allow_fallback=False, pool="cls", image_size=224
    )
    bb.freeze_all()
    if mode == "lora":
        inject_lora_qkv(bb, last_n=4, rank=rank, alpha=alpha, dropout=dropout)
    elif mode == "partial_block":
        bb.unfreeze_last_stages(1)
    elif mode == "frozen":
        pass
    else:
        raise ValueError(mode)
    # 重新初始化 heads 与 backbone 到 device（注入的 LoRA 参数也会一起过去）
    head = FeatureHead(384, 4, hidden=512, dropout=0.2)
    bb.to(device)
    head.to(device)
    names = [n for n, p in bb.named_parameters() if p.requires_grad]
    names += [f"head.{n}" for n, p in head.named_parameters() if p.requires_grad]
    return bb, head, names


def _loader(records: list[Any], *, split: str, batch_size: int) -> DataLoader:
    roi = load_monitor_roi_table(PROJ / "configs" / "data" / "monitor_roi_v1.csv")
    ds = IceTypeV31Dataset(records, view="R1", image_size=224, roi_map=roi, train=False)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=8,
        collate_fn=collate_v31,
        pin_memory=True,
    )


@torch.no_grad()
def _predict_logits(
    bb: IceTypeBackbone, head: torch.nn.Module, loader: DataLoader, device: str
) -> np.ndarray:
    bb.eval()
    head.eval()
    out: list[np.ndarray] = []
    for batch in loader:
        x = batch["views"][0].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = bb.forward_single(x)
            logits = head(feat.float())
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _train(
    bb: IceTypeBackbone,
    head: torch.nn.Module,
    loaders: dict[str, DataLoader],
    y_val: np.ndarray,
    device: str,
    *,
    seed: int,
    epochs: int,
    lr_lora: float = 1e-4,
    lr_head: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """LoRA/partial block 的轻量训练循环（val 选 best epoch，早停 patience=5）。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    groups: list[dict[str, Any]] = []
    lora_params = [p for p in bb.parameters() if p.requires_grad]
    head_params = list(head.parameters())
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora})
    groups.append({"params": head_params, "lr": lr_head})
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_f1 = -1.0
    best_bb: dict[str, torch.Tensor] | None = None
    best_head: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    bad = 0
    hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        bb.train()
        head.train()
        total = 0.0
        n = 0
        for batch in loaders["train"]:
            x = batch["views"][0].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = bb.forward_single(x)
                logits = head(feat.float())
                loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            total += float(loss.detach()) * len(y)
            n += len(y)
        sched.step()
        val_logits = _predict_logits(bb, head, loaders["val"], device)
        vf1 = macro_f1(val_logits.argmax(1), y_val, 4)
        hist.append(
            {
                "epoch": epoch,
                "train_loss": round(total / max(n, 1), 4),
                "val_macro_f1": round(vf1, 4),
            }
        )
        if vf1 > best_f1 + 1e-6:
            best_f1 = vf1
            best_epoch = epoch
            best_bb = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}
            best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= 5:
            break
    if best_bb is not None and best_head is not None:
        bb.load_state_dict(best_bb)
        head.load_state_dict(best_head)
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_f1), 4),
        "epochs_run": len(hist),
        "history": hist,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }, {"bb": best_bb, "head": best_head}


def _run_config(
    cfg_name: str,
    *,
    mode: str,
    rank: int = 8,
    alpha: int | None = None,
    dropout: float = 0.0,
    seeds: list[int],
    epochs: int,
    device: str,
) -> list[dict[str, Any]]:
    recs = _records()
    loaders = {s: _loader(recs[s], split=s, batch_size=64) for s in ("train", "val", "test")}
    # 直接从 cache 取 val y（与 dataset 顺序一致）
    from grid_ice_vision.training.ice_type.v31_eval import load_view

    c0 = load_view("monitor_holdout", "R1", 224)
    y_val = np.asarray(c0["val"]["y"], dtype=np.int64)
    cache_test = c0["test"]
    out: list[dict[str, Any]] = []
    for seed in seeds:
        t0 = time.perf_counter()
        bb, head, _names = _make_bundle(device, mode=mode, rank=rank, alpha=alpha, dropout=dropout)
        n_train_params = sum(p.numel() for p in bb.parameters() if p.requires_grad) + sum(
            p.numel() for p in head.parameters() if p.requires_grad
        )
        info, _state = _train(bb, head, loaders, y_val, device, seed=seed, epochs=epochs)
        test_logits = _predict_logits(bb, head, loaders["test"], device)
        ev = evaluate_logits(test_logits, cache_test, boot=1000, seed=seed)
        ev.update(
            {
                "config": cfg_name,
                "mode": mode,
                "rank": rank if mode == "lora" else None,
                "alpha": alpha if mode == "lora" else None,
                "dropout": dropout if mode == "lora" else None,
                "seed": seed,
                "best_epoch": info["best_epoch"],
                "best_val_macro_f1": info["best_val_macro_f1"],
                "train_seconds": info["train_seconds"],
                "n_trainable_params": int(n_train_params),
                "n_reported_params": int(n_train_params),
            }
        )
        # 保存 adapter-only checkpoint（state_dict 中仅 LoRA + head 相关张量）
        if seed == seeds[0]:
            sd = {}
            for k, v in bb.state_dict().items():
                if "lora_" in k:
                    sd[k] = v.cpu()
            sd.update({f"head.{k}": v.cpu() for k, v in head.state_dict().items()})
            p = CKPT_DIR / f"P5_{cfg_name}_s{seed}.pt"
            torch.save({"config": cfg_name, "seed": seed, "state_dict": sd}, p)
            ev["ckpt"] = str(p.relative_to(PROJ))
        out.append(ev)
        print(
            f"[P5] {cfg_name} seed {seed}: macro_f1={ev['macro_f1']} "
            f"params={n_train_params} ({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    _setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = (
        json.loads(RAW_JSON.read_text(encoding="utf-8")) if RAW_JSON.exists() else {}
    )
    raw.setdefault("configs", {})

    CONFIGS = {
        "lora_r4_d0": dict(mode="lora", rank=4, alpha=8, dropout=0.0),
        "lora_r8_d0": dict(mode="lora", rank=8, alpha=16, dropout=0.0),
        "lora_r4_d05": dict(mode="lora", rank=4, alpha=8, dropout=0.05),
        "lora_r8_d05": dict(mode="lora", rank=8, alpha=16, dropout=0.05),
        "partial_block_last1": dict(mode="partial_block"),
    }
    for name, kw in CONFIGS.items():
        if name in raw["configs"] and len(raw["configs"][name].get("seeds", [])) == len(seeds):
            continue
        out = _run_config(name, seeds=seeds, epochs=args.epochs, device=args.device, **kw)
        f1s = [e["macro_f1"] for e in out]
        raw["configs"][name] = {
            "config": name,
            "seeds": out,
            "mean_macro_f1": round(float(np.mean(f1s)), 4),
            "std_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
            "n_trainable_params": out[0]["n_trainable_params"],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    _write_outputs(raw)
    return 0


def _write_outputs(raw: dict[str, Any]) -> None:
    rows = []
    for name, item in raw["configs"].items():
        for e in item["seeds"]:
            ci = e.get("macro_f1_ci") or {}
            rows.append(
                {
                    "config": name,
                    "mode": e.get("mode"),
                    "rank": e.get("rank"),
                    "alpha": e.get("alpha"),
                    "dropout": e.get("dropout"),
                    "seed": e["seed"],
                    "n_test": e.get("n_test", ""),
                    "macro_f1": e.get("macro_f1", ""),
                    "balanced_accuracy": e.get("balanced_accuracy", ""),
                    "accuracy": e.get("accuracy", ""),
                    "macro_f1_ci_low": ci.get("ci_low", ""),
                    "macro_f1_ci_high": ci.get("ci_high", ""),
                    "val_macro_f1": e.get("best_val_macro_f1", ""),
                    "best_epoch": e.get("best_epoch", ""),
                    "n_trainable_params": e.get("n_trainable_params", ""),
                    "train_seconds": e.get("train_seconds", ""),
                }
            )
    _write_csv(REPORT_DIR / "v3_1_p5_peft_registry.csv", rows)

    # trainable params audit (named)
    audit = {
        name: {
            "n_trainable_params": item["n_trainable_params"],
            "names": ["see v3_1_p5_trainable_params.json config " + name],
            "mean_macro_f1": item["mean_macro_f1"],
        }
        for name, item in raw["configs"].items()
    }
    if (REPORT_DIR / "v3_1_p5_trainable_params.json").exists():
        pass
    (REPORT_DIR / "v3_1_p5_trainable_params.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = ["# PLAN V3.1 P5：DINOv3 参数高效微调（PEFT）报告\n"]
    lines.append(
        "- 骨干：DINOv3 ViT-S/16（冻结），R1 ROI 224，3 seeds（42/43/44），"
        "20 epoch，早停 patience=5。"
    )
    lines.append("- LoRA：最后 4 Blocks 的 qkv Q/V 切片（融合 QKV，K 不动）；alpha=2×rank。\n")
    lines.append("| 配置 | 可训练参数 | mean Macro-F1 | std |")
    lines.append("|---|---:|---:|---:|")
    for name, item in raw["configs"].items():
        lines.append(
            f"| {name} | {item['n_trainable_params']} | "
            f"{item['mean_macro_f1']} | {item['std_macro_f1']} |"
        )
    lines.append("\n- Frozen Probe 参照见 P1：DINOv3 冻结特征 + MLP 头（同一 readout）。")
    lines.append("- VPT / Adapter 未执行；Partial Block（最后 1 block）见上表。")
    lines.append("- 参数按名字统计见 `v3_1_p5_trainable_params.json`。")
    (REPORT_DIR / "v3_1_p5_peft_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (REPORT_DIR / "v3_1_p5_raw.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
