"""PLAN V3.2 P5 §9.6：Train 内分组交叉验证的 OOF 互补性分析（visual-only / texture-only / fusion）。

- 分组 = near_dup_group（同一近重复簇不得跨折）
- OOF：4-fold GroupKFold（单一 seed=42，exploratory）
- 输出：artifacts/reports/ice_type_v32_fusion_complementarity.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v31_train import TrainConfig, train_torch_head
from grid_ice_vision.training.ice_type.v32_cache import TEXTURE_CACHE_DIR
from grid_ice_vision.training.ice_type.v32_eval import load_masks, seed_everything
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32, make_token_inputs

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT = REPORT_DIR / "ice_type_v32_fusion_complementarity.json"
TEX_NAME = "lglcm_l32_w16"


def _subset(d: dict[str, Any], idx: np.ndarray, keys: list[str]) -> dict[str, Any]:
    return {k: np.asarray(d[k])[idx] for k in keys}


def _train_visual(
    tr_sub: dict[str, Any], va_sub: dict[str, Any], mtr: np.ndarray, mva: np.ndarray, seed: int = 42
) -> np.ndarray:
    seed_everything(seed)
    head = TokenHeadV32("ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2)
    tr = {"tokens": make_token_inputs(tr_sub, mtr)}
    va = {"tokens": make_token_inputs(va_sub, mva)}
    cfg = TrainConfig(
        epochs=40,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        hidden=512,
        patience=8,
        seed=seed,
        device="cuda:2",
    )
    head, _ = train_torch_head(
        head, tr, np.asarray(tr_sub["y"]), va, np.asarray(va_sub["y"]), cfg=cfg
    )
    head = head.to("cpu").eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(va_sub["y"]), 256):
            b = torch.arange(s, min(s + 256, len(va_sub["y"])))
            tt = {k: v[b].float() for k, v in va["tokens"].items()}
            out.append(head(tt).float().numpy())
    return np.concatenate(out)


def _train_fusion(
    tr_sub: dict[str, Any],
    va_sub: dict[str, Any],
    mtr: np.ndarray,
    mva: np.ndarray,
    tex_tr: np.ndarray,
    tex_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    from grid_ice_vision.features.ice_type.fusion_v32 import GatedResidualFusion

    seed_everything(seed)
    head = GatedResidualFusion(
        embed_dim=384, num_layers=4, texture_dim=int(tex_tr.shape[-1]), hidden=512, dropout=0.2
    )
    tr = {
        "tokens": {
            "patch": torch.from_numpy(np.asarray(tr_sub["patch"], dtype=np.float16)),
            "cls": torch.from_numpy(np.asarray(tr_sub["cls"], dtype=np.float16)),
            "patch_mask": torch.from_numpy(mtr),
            "texture": torch.from_numpy(tex_tr).float(),
        }
    }
    va = {
        "tokens": {
            "patch": torch.from_numpy(np.asarray(va_sub["patch"], dtype=np.float16)),
            "cls": torch.from_numpy(np.asarray(va_sub["cls"], dtype=np.float16)),
            "patch_mask": torch.from_numpy(mva),
            "texture": torch.from_numpy(tex_va).float(),
        }
    }
    cfg = TrainConfig(
        epochs=40,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        hidden=512,
        patience=8,
        seed=seed,
        device="cuda:2",
    )
    head, _ = train_torch_head(
        head, tr, np.asarray(tr_sub["y"]), va, np.asarray(va_sub["y"]), cfg=cfg
    )
    head = head.to("cpu").eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(va_sub["y"]), 256):
            b = torch.arange(s, min(s + 256, len(va_sub["y"])))
            tt = {k: v[b].float() for k, v in va["tokens"].items()}
            out.append(head(tt).float().numpy())
    return np.concatenate(out)


def main() -> int:
    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)
    ctr = caches["train"]
    y = np.asarray(ctr["y"])
    n = len(y)
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    recs = [
        r
        for r in recs
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
    ]
    groups = np.asarray([str(r.labels.get("near_dup_group", r.image_id)) for r in recs])
    assert len(groups) == n

    z = np.load(TEXTURE_CACHE_DIR / f"v32_tex_{TEX_NAME}_train.npz", allow_pickle=False)
    tok = z["tokens"].astype(np.float32)
    valid = z["valid"].astype(bool) & masks["train"]
    mu = tok[valid].mean(0)
    sd = tok[valid].std(0) + 1e-6
    tex = np.where(valid[..., None], (tok - mu) / sd, 0).astype(np.float32)
    tex_agg = tex.mean(1)  # for texture-only logistic

    oof = {
        "visual": np.zeros(n, dtype=np.int64),
        "texture": np.zeros(n, dtype=np.int64),
        "fusion": np.zeros(n, dtype=np.int64),
    }
    gkf = GroupKFold(n_splits=4)
    for fold, (itr, iva) in enumerate(gkf.split(np.arange(n), y, groups)):
        print(f"[OOF] fold {fold} tr={len(itr)} va={len(iva)}", flush=True)
        tr_sub = _subset(
            ctr,
            itr,
            [
                "y",
                "image_ids",
                "monitor_ids",
                "years",
                "resolutions",
                "cls",
                "patch_mean",
                "register_mean",
                "patch",
            ],
        )
        va_sub = _subset(
            ctr,
            iva,
            [
                "y",
                "image_ids",
                "monitor_ids",
                "years",
                "resolutions",
                "cls",
                "patch_mean",
                "register_mean",
                "patch",
            ],
        )
        lg = _train_visual(tr_sub, va_sub, masks["train"][itr], masks["train"][iva])
        oof["visual"][iva] = lg.argmax(1)
        # texture-only logistic
        sc = StandardScaler().fit(tex_agg[itr])
        clf = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=42
        ).fit(sc.transform(tex_agg[itr]), y[itr])
        oof["texture"][iva] = clf.predict(sc.transform(tex_agg[iva]))
        # fusion gated
        lgf = _train_fusion(
            tr_sub, va_sub, masks["train"][itr], masks["train"][iva], tex[itr], tex[iva]
        )
        oof["fusion"][iva] = lgf.argmax(1)

    out: dict[str, Any] = {
        k: {"macro_f1": round(float(macro_f1(v, y, 4)), 4), "acc": round(float((v == y).mean()), 4)}
        for k, v in oof.items()
    }
    ev = oof["visual"] != y
    et = oof["texture"] != y
    ef = oof["fusion"] != y
    out["errors"] = {
        "visual_wrong": int(ev.sum()),
        "texture_wrong": int(et.sum()),
        "fusion_wrong": int(ef.sum()),
        "fusion_correct_visual_wrong": int((~ef & ev).sum()),
        "fusion_wrong_visual_correct": int((ef & ~ev).sum()),
        "visual_texture_both_wrong": int((ev & et).sum()),
        "error_corr_visual_texture": round(
            float(np.corrcoef(ev.astype(float), et.astype(float))[0, 1]), 4
        ),
        "fusion_correct_texture_wrong": int((~ef & et).sum()),
    }
    # per class
    rows = {}
    for c in range(4):
        m = y == c
        rows[str(c)] = {
            "n": int(m.sum()),
            "visual_wrong": int((ev & m).sum()),
            "texture_wrong": int((et & m).sum()),
            "fusion_wrong": int((ef & m).sum()),
            "fusion_fix_visual": int((~ef & ev & m).sum()),
        }
    out["per_class"] = rows
    # per camera top-10 corrections
    cams = np.asarray(ctr["monitor_ids"]).astype(str)

    top = []
    for cam in sorted(set(cams.tolist())):
        m = cams == cam
        if m.sum() >= 5:
            top.append(
                {
                    "camera": cam,
                    "n": int(m.sum()),
                    "fix": int((~ef & ev & m).sum()),
                    "break": int((ef & ~ev & m).sum()),
                }
            )
    top.sort(key=lambda x: -x["fix"])
    out["per_camera_top_fix"] = top[:10]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["errors"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
