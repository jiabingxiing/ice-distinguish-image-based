# ruff: noqa: E501
"""PLAN V3.2 P8：Temporal-Holdout 次级评价（探索性）+ 污染局限注明。

用最终候选 C1 (ml_patch_attn) 的 5 个 seed checkpoint，在 Temporal-Holdout test (468) 上
零样本（不重新训练）评估，作为「次级」参考。**Temporal test 与 Monitor train 有 252/468 的
image_id 重叠（P0 审计），该结果只可作 exploratory，不是泛化证据。**
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.training.ice_type.v31_cache import load_cache
from grid_ice_vision.training.ice_type.v32_cache import (
    CHECKPOINT_DIR,
    REPORT_DIR,
    compute_valid_masks_for_records,
    save_valid_mask,
    valid_mask_path,
)
from grid_ice_vision.training.ice_type.v32_eval import evaluate_v32
from grid_ice_vision.training.ice_type.v32_train import (
    TokenHeadV32,
    make_token_inputs,
    predict_with_attention,
)

PROTOCOL = "temporal_holdout"
OUT_JSON = REPORT_DIR / "ice_type_v32_temporal_secondary.json"


def main() -> int:
    manifest = Path("data/manifests/scut_ice_type_temporal_v1.jsonl")
    recs = load_manifest(manifest)
    recs = [
        r
        for r in recs
        if r.split == "test"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
    ]
    cache_file = Path("artifacts/features_v31/v31_temporal_holdout_R1_224_dinov3s16_v32p3_test.npz")
    cache = load_cache(cache_file)
    ids = np.asarray(cache["image_ids"]).astype(str)
    assert len(ids) == len(recs) and (ids == np.asarray([r.image_id for r in recs])).all()
    grid = tuple(int(v) for v in cache["patch_grid"])
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    rec_dicts = [
        {
            "image_id": r.image_id,
            "camera_id": r.camera_id,
            "width": int(r.width or 0),
            "height": int(r.height or 0),
        }
        for r in recs
    ]
    m_ids, mask = compute_valid_masks_for_records(
        rec_dicts, view="R1", image_size=224, roi_map=roi_map, grid=grid
    )
    assert (m_ids == ids).all()
    save_valid_mask(
        valid_mask_path(PROTOCOL, "R1", 224, "dinov3s16", "test"),
        m_ids,
        mask,
        {
            "protocol": PROTOCOL,
            "view": "R1",
            "image_size": 224,
            "grid": list(grid),
            "note": "v32 valid mask",
        },
    )
    toks = {"tokens": make_token_inputs(cache, mask)}
    per_seed = []
    for seed in (42, 43, 44, 45, 46):
        head = TokenHeadV32("ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2)
        head.load_state_dict(
            torch.load(
                CHECKPOINT_DIR / f"final_C1_ml_patch_attn_seed{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        logits, _, _ = predict_with_attention(head, toks, device="cuda:2", batch_size=64)
        ev = evaluate_v32(logits, cache, boot=200, seed=seed)
        per_seed.append(
            {
                "seed": seed,
                "macro_f1": ev["macro_f1"],
                "accuracy": ev["accuracy"],
                "balanced_accuracy": ev["balanced_accuracy"],
            }
        )
        print(f"[temporal] seed={seed} macro_f1={ev['macro_f1']:.4f}", flush=True)
    vals = [s["macro_f1"] for s in per_seed]
    out = {
        "protocol": PROTOCOL,
        "n_test": len(ids),
        "candidate": "C1 ml_patch_attn",
        "per_seed": per_seed,
        "summary": {
            "n": 5,
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        },
        "contamination_warning": "Temporal test 468: 252 image_id also in Monitor train (67 val) → exploratory only, not generalization evidence (见 P0 audit).",
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
