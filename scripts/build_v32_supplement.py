# ruff: noqa: E501
"""PLAN V3.2 P8 补充：最终候选 C1 的 per-class / confusion / 效率指标。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from grid_ice_vision.training.ice_type.v31_cache import cache_path, load_cache
from grid_ice_vision.training.ice_type.v32_cache import CHECKPOINT_DIR, REPORT_DIR
from grid_ice_vision.training.ice_type.v32_eval import load_masks
from grid_ice_vision.training.ice_type.v32_train import (
    TokenHeadV32,
    make_token_inputs,
    predict_with_attention,
)

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def main() -> int:
    # ---- per-class / confusion from saved final C1 5-seed logits
    per_seed = []
    cm_sum = np.zeros((4, 4), dtype=np.int64)
    for seed in (42, 43, 44, 45, 46):
        z = np.load(
            REPORT_DIR.parent
            / "ice_type"
            / "v32"
            / "predictions"
            / f"final_C1_ml_patch_attn_seed{seed}.npz"
        )
        y = z["y"].astype(np.int64)
        pred = z["logits"].argmax(1)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
        cm_sum += cm
        row = {}
        for i, c in enumerate(CLASSES):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f = 2 * p * r / (p + r) if p + r else 0.0
            row[c] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
            }
        per_seed.append({"seed": seed, "per_class": row})
    mean_pc = {}
    for c in CLASSES:
        mean_pc[c] = {
            k: round(float(np.mean([s["per_class"][c][k] for s in per_seed])), 4)
            for k in ("precision", "recall", "f1")
        }

    # ---- efficiency: params from P2 json, inference timing on cached test tokens
    p2 = json.loads((REPORT_DIR / "ice_type_v32_patch_readout.json").read_text())
    n_params = p2["readouts"]["ml_patch_attn"].get("n_params")
    cache = load_cache(
        cache_path(
            protocol="monitor_holdout",
            view="R1",
            image_size=224,
            backbone_tag="dinov3s16",
            variant="base",
            split="test",
        )
    )
    masks = load_masks("monitor_holdout", "R1", 224)["test"]
    toks = {"tokens": make_token_inputs(cache, masks)}
    head = TokenHeadV32("ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2)
    head.load_state_dict(
        torch.load(
            CHECKPOINT_DIR / "final_C1_ml_patch_attn_seed42.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    _dev = torch.device("cuda:2") if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(_dev)
    t0 = time.perf_counter()
    _logits, _, _ = predict_with_attention(
        head, toks, device="cuda:2" if torch.cuda.is_available() else "cpu", batch_size=64
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = len(cache["y"])
    peak = torch.cuda.max_memory_allocated(_dev) / 1024**2 if torch.cuda.is_available() else 0.0
    eff = {
        "n_params_trainable": int(n_params) if n_params else None,
        "backbone": "DINOv3 vit_small_patch16_dinov3 frozen (not trainable)",
        "cached_token_inference_ms_per_image": round(dt * 1000.0 / n, 4),
        "cached_token_inference_n": n,
        "peak_gpu_mem_mb_token_inference": round(float(peak), 1),
        "feature_extraction_throughput_ref": "R0/224 v32p3 train: 4970 imgs / 100.67s ≈ 49.4 img/s (cuda:3, num_workers=8, extraction includes other concurrent jobs)",
        "train_seconds_3seed": [26.1, 10.8, 21.9],
    }
    out = {
        "candidate": "C1 ml_patch_attn",
        "per_class_mean_5seed": mean_pc,
        "per_seed_per_class": per_seed,
        "confusion_sum_5seed": cm_sum.tolist(),
        "efficiency": eff,
    }
    (REPORT_DIR / "ice_type_v32_supplement.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(mean_pc, ensure_ascii=False))
    print(json.dumps(eff, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
