"""PLAN V3.2 P6：BiTex 四种增强在最佳 Patch 模型（M0 ml_patch_attn）下的 3-seed 消融。

实现方式：**multi-view cached augmentation**（P6 §10.3 的选项 2）：
每个增强组预生成 K=2 个 deterministic view（`extract_v32_aug_views.py`），
训练时第 e 轮选 view `(e + seed) % K`。明确说明：这不是在线随机增强，
是缓存多视图增强；报告里记录这一限制。

输出：
- artifacts/reports/ice_type_v32_augmentation_ablation.csv / .json
- artifacts/reports/ice_type_v32_augmentation_clipping.json
- artifacts/reports/ice_type_v32_augmentation_samples.png
- artifacts/reports/ice_type_v32_augmentation_report.md

用法：
    python scripts/run_v32_augmentation.py --device cuda:3 --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from grid_ice_vision.common import paths
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
from grid_ice_vision.data.transforms.common import load_image
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.features.ice_type.augmentation_v32 import apply_bitex_aug, clipping_stats
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v32_eval import evaluate_v32, load_masks, seed_everything
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32, make_token_inputs

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_augmentation_ablation.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_augmentation_ablation.json"
FEAT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "feature_cache"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"
GROUPS = ("A1", "A2", "A3", "A4", "A5")


def _load_aug_view(group: str, k: int) -> dict[str, Any]:
    z = np.load(FEAT_DIR / f"v32_aug_{group}_v{k}_train.npz", allow_pickle=False)
    return {k2: z[k2] for k2 in z.files if k2 != "meta"}


def _batch_logits(
    head: torch.nn.Module, tokens: dict[str, torch.Tensor], idx: torch.Tensor, device: str
) -> torch.Tensor:
    toks = {k: v[idx].to(device).float() for k, v in tokens.items() if k != "layers"}
    return head(toks)


def _eval_logits(
    head: torch.nn.Module,
    tokens: dict[str, torch.Tensor],
    y: np.ndarray,
    device: str,
    bsz: int = 256,
) -> np.ndarray:
    head.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(y), bsz):
            idx = torch.arange(s, min(s + bsz, len(y)))
            lg = _batch_logits(head, tokens, idx, device).float().cpu().numpy()
            out.append(lg)
    return np.concatenate(out, axis=0)


def _multiview_train_eval(
    views: list[dict[str, Any]],
    caches: dict[str, Any],
    masks: dict[str, np.ndarray],
    *,
    seed: int,
    device: str,
    epochs: int = 40,
    hidden: int = 512,
    dropout: float = 0.2,
):
    meta = caches["train"]["meta"]
    seed_everything(seed)
    head = TokenHeadV32(
        "ml_patch_attn",
        embed_dim=int(meta["embed_dim"]),
        num_layers=len(meta["layers_1based"]),
        hidden=hidden,
        dropout=dropout,
    )
    head.to(device)
    tr_toks = [make_token_inputs(v, masks["train"]) for v in views]
    va_toks = make_token_inputs(caches["val"], masks["val"])
    te_toks = make_token_inputs(caches["test"], masks["test"])
    ytr = np.asarray(caches["train"]["y"], dtype=np.int64)
    yva = np.asarray(caches["val"]["y"], dtype=np.int64)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    best = (-1.0, -1, None)
    bad = 0
    hist = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        v = tr_toks[(epoch + seed) % len(tr_toks)]
        perm = torch.randperm(len(ytr), generator=gen)
        for s in range(0, len(ytr), 64):
            idx = perm[s : s + 64]
            opt.zero_grad(set_to_none=True)
            lg = _batch_logits(head, v, idx, device)
            loss = F.cross_entropy(lg.float(), torch.from_numpy(ytr[idx]).to(device))
            loss.backward()
            opt.step()
        sched.step()
        lg = _eval_logits(head, va_toks, yva, device)
        f1 = macro_f1(lg.argmax(1), yva, 4)
        hist.append(f1)
        if f1 > best[0] + 1e-6:
            best = (
                f1,
                epoch,
                {k: vv.detach().cpu().clone() for k, vv in head.state_dict().items()},
            )
            bad = 0
        else:
            bad += 1
        if bad >= 8:
            break
    if best[2] is not None:
        head.load_state_dict(best[2])
    head.eval()
    lg = _eval_logits(head, te_toks, np.asarray(caches["test"]["y"]), device)
    ev = evaluate_v32(lg, caches["test"], boot=1000, seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": best[1],
            "best_val_macro_f1": round(float(best[0]), 4),
            "train_seconds": round(time.perf_counter() - t0, 1),
            "n_params": int(sum(p.numel() for p in head.parameters())),
        }
    )
    return {"ev": ev, "logits": lg, "state": head.state_dict()}


def _clipping_stats() -> dict[str, Any]:
    """在 40 张训练图上统计各增强组的 clipping ratio / signal change 与示例网格。"""
    recs = [
        json.loads(line)
        for line in (PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    recs = [
        r
        for r in recs
        if r["split"] == "train"
        and not r["labels"].get("noise_candidate", False)
        and str(r["labels"]["ice_type"]) in ("glaze", "rime", "wet_snow", "mixed")
    ][:40]
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    out: dict[str, Any] = {}
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 4, figsize=(12, 18))
    for ri, r in enumerate(recs[:4]):
        img = load_image(paths.native_path(paths.scut_root()) / r["path"])
        crop = resolve_view_crops(img, roi_map.get(r["camera_id"]), "R1")["roi"]
        axes[0, ri].imshow(crop[:, :, ::-1])
        axes[0, ri].set_title("original")
        axes[0, ri].axis("off")
        for gi, g in enumerate(GROUPS):
            aug = apply_bitex_aug(crop, g, seed=0, epoch=0, image_id=r["image_id"])
            axes[gi + 1, ri].imshow(aug[:, :, ::-1])
            axes[gi + 1, ri].set_title(g)
            axes[gi + 1, ri].axis("off")
    for g in ("A0", *GROUPS):
        stats = []
        for r in recs:
            img = load_image(paths.native_path(paths.scut_root()) / r["path"])
            crop = resolve_view_crops(img, roi_map.get(r["camera_id"]), "R1")["roi"]
            if g == "A0":
                aug = crop
            else:
                aug = apply_bitex_aug(crop, g, seed=0, epoch=0, image_id=r["image_id"])
            st = clipping_stats(crop, aug)
            stats.append(st)
        out[g] = {
            "n": len(stats),
            "mean_clipped_ratio": round(float(np.mean([s["clipped_ratio"] for s in stats])), 5),
            "mean_abs_change": round(float(np.mean([s["mean_abs_change"] for s in stats])), 3),
            "mean_before": round(float(np.mean([s["mean_before"] for s in stats])), 2),
            "mean_after": round(float(np.mean([s["mean_after"] for s in stats])), 2),
        }
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "ice_type_v32_augmentation_samples.png", dpi=100)
    plt.close(fig)
    (REPORT_DIR / "ice_type_v32_augmentation_clipping.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--views", type=int, default=2)
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)

    raw: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    )
    raw.setdefault("groups", {})
    raw["meta"] = {
        "readout": "ml_patch_attn",
        "view": "R1",
        "image_size": 224,
        "seeds": seeds,
        "views_per_group": args.views,
        "mode": "multi-view cached augmentation (not online random)",
    }

    # A0 来自 P3.2 的 M0 基线（同一 readout / 同协议）
    p2 = json.loads((REPORT_DIR / "ice_type_v32_patch_readout.json").read_text(encoding="utf-8"))
    m0 = p2["readouts"]["ml_patch_attn"]
    a0 = [
        {
            "seed": s["seed"],
            "macro_f1": s["macro_f1"],
            "accuracy": s.get("accuracy"),
            "balanced_accuracy": s.get("balanced_accuracy"),
            "best_epoch": s.get("best_epoch"),
            "best_val_macro_f1": s.get("best_val_macro_f1"),
        }
        for s in m0["seeds"]
    ]
    raw["groups"]["A0"] = {
        "seeds": a0,
        "summary": seed_summary([s["macro_f1"] for s in a0]),
        "note": "A0 = M0 ml_patch_attn (no augmentation), same as P2 M0",
    }

    for g in GROUPS:
        if g in raw["groups"] and len(raw["groups"][g].get("seeds", [])) == len(seeds):
            continue
        views = [_load_aug_view(g, k) for k in range(args.views)]
        per = []
        for seed in seeds:
            r = _multiview_train_eval(
                views, caches, masks, seed=seed, device=args.device, epochs=40
            )
            ev = r["ev"]
            per.append(
                {
                    "seed": seed,
                    "macro_f1": ev["macro_f1"],
                    "accuracy": ev["accuracy"],
                    "balanced_accuracy": ev["balanced_accuracy"],
                    "best_epoch": ev["best_epoch"],
                    "best_val_macro_f1": ev["best_val_macro_f1"],
                    "train_seconds": ev["train_seconds"],
                }
            )
            np.savez(
                PRED_DIR / f"augmentation_{g}_seed{seed}.npz",
                logits=r["logits"].astype(np.float32),
                y=np.asarray(caches["test"]["y"], dtype=np.int64),
                image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
                meta=np.asarray(json.dumps({"group": g, "seed": seed})),
            )
            torch.save(r["state"], CKPT_DIR / f"augmentation_{g}_seed{seed}.pt")
            print(f"[P6] {g} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
        raw["groups"][g] = {"seeds": per, "summary": seed_summary([s["macro_f1"] for s in per])}
        OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # CSV
    rows = []
    for g, item in raw["groups"].items():
        for s in item["seeds"]:
            rows.append(
                {
                    "group": g,
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s.get("accuracy", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "best_epoch": s.get("best_epoch", ""),
                    "best_val_macro_f1": s.get("best_val_macro_f1", ""),
                }
            )
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    clip = _clipping_stats()
    raw["clipping"] = clip
    OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[P6] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
