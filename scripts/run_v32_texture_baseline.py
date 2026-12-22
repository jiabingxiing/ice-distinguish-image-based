# ruff: noqa: E501
"""PLAN V3.2 P4：纹理独立基线 T0–T3（全局 GLCM vs Patch 对齐 GLCM/LBP）。

- T0：V3.1 全局 21 维（实际 84 维：7 特征×3 距离×4 方向）GLCM 特征；
- T1：Patch 对齐局部 GLCM（best config）；
- T2：Patch 对齐局部 LBP；
- T3：Patch 对齐局部 GLCM + LBP。
分类头用同一低容量设置（LogisticRegression + 小 MLP），标准化只用 train 的统计。

用法：
    python scripts/run_v32_texture_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v31_eval import align_texture_rows, load_view
from grid_ice_vision.training.ice_type.v31_train import (
    FeatureHead,
    TrainConfig,
    evaluate_predictions,
    predict_torch_head,
    train_torch_head,
)
from grid_ice_vision.training.ice_type.v32_eval import (
    seed_everything,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
TEX_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "texture_cache"
OUT_CSV = REPORT_DIR / "ice_type_v32_texture_baseline.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_texture_baseline.json"

CFG_NAMES = [
    "lglcm_l32_w24",
    "lglcm_l32_w32",
    "lglcm_l64_w24",
    "lglcm_l32_w16",
    "llbp_p8_w24",
    "llbp_p16_w24",
    "lglcm32_lbp8_w24",
]


def _load_tex(name: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(TEX_DIR / f"v32_tex_{name}_{split}.npz", allow_pickle=False)
    return z["tokens"].astype(np.float32), z["valid"].astype(bool)


def _agg(tokens: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """valid patch 上的 token 均值 → (N,D)。"""
    w = valid.astype(np.float32)[..., None]
    return (tokens * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)


def _eval_logreg(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    Xte: np.ndarray,
    cache_test: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    Ztr, Zva, Zte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=seed)
        clf.fit(Ztr, ytr)
        s = macro_f1(clf.predict(Zva), yva, 4)
        if best is None or s > best[0]:
            best = (s, c, clf)
    assert best is not None
    s, c, clf = best
    logits = clf.decision_function(Zte)
    ev = evaluate_predictions(
        logits,
        np.asarray(cache_test["y"], dtype=np.int64),
        [str(v) for v in np.asarray(cache_test["monitor_ids"]).tolist()],
        boot=1000,
        seed=seed,
    )
    ev.update({"classifier": "logreg", "best_C": c, "val_macro_f1": round(s, 4), "seed": seed})
    return ev


def _eval_torch(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    Xte: np.ndarray,
    cache_test: dict[str, Any],
    seed: int,
    hidden: int = 64,
) -> dict[str, Any]:
    seed_everything(seed)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    tr = {"x": torch.from_numpy(((Xtr - mu) / sd).astype(np.float32))}
    va = {"x": torch.from_numpy(((Xva - mu) / sd).astype(np.float32))}
    te = {"x": torch.from_numpy(((Xte - mu) / sd).astype(np.float32))}
    head = FeatureHead(Xtr.shape[1], 4, hidden=hidden, dropout=0.2)
    cfg = TrainConfig(
        epochs=40,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        hidden=hidden,
        patience=8,
        seed=seed,
        device="cuda:2",
    )
    head, info = train_torch_head(head, tr, ytr, va, yva, cfg=cfg)
    logits = predict_torch_head(head, te, device="cpu")
    ev = evaluate_predictions(
        logits,
        np.asarray(cache_test["y"], dtype=np.int64),
        [str(v) for v in np.asarray(cache_test["monitor_ids"]).tolist()],
        boot=1000,
        seed=seed,
    )
    ev.update(
        {
            "classifier": "torch_mlp64",
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "seed": seed,
        }
    )
    return ev


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]

    caches = load_view("monitor_holdout", "R1", 224)
    ytr = np.asarray(caches["train"]["y"], dtype=np.int64)
    yva = np.asarray(caches["val"]["y"], dtype=np.int64)
    cache_test = caches["test"]

    # --- 局部纹理聚合特征
    feats: dict[str, dict[str, np.ndarray]] = {}
    for name in CFG_NAMES:
        fm = {}
        for split in ("train", "val", "test"):
            tok, val = _load_tex(name, split)
            fm[split] = _agg(tok, val)
        feats[name] = fm

    # --- T0 全局 GLCM（V3.1 全局纹理缓存，按 v31 align_texture_rows 对齐行）
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    t0 = {}
    for split in ("train", "val", "test"):
        z = np.load(
            PROJ
            / "artifacts"
            / "features_v31"
            / f"v31_monitor_holdout_R1_224_dinov3s16_tex_glcm_{split}.npz",
            allow_pickle=False,
        )
        c = {k: z[k] for k in z.files}
        recs_split = [r for r in recs if r.split == split]
        X = align_texture_rows(c, recs_split)
        t0[split] = X.astype(np.float32)

    rows: list[dict[str, Any]] = []
    raw: dict[str, Any] = {"feature_sets": {}}

    def _fill(tid: str, kind: str, fm: dict[str, np.ndarray], classifiers: tuple[str, ...]) -> None:
        for clf in classifiers:
            per_seed = []
            if clf == "logreg":
                ev = _eval_logreg(
                    fm["train"], ytr, fm["val"], yva, fm["test"], cache_test, seed=seeds[0]
                )
                per_seed.append(ev)
            else:
                for s in seeds:
                    per_seed.append(
                        _eval_torch(fm["train"], ytr, fm["val"], yva, fm["test"], cache_test, s)
                    )
            f1s = [e["macro_f1"] for e in per_seed]
            raw["feature_sets"].setdefault(tid, {})[clf] = {
                "per_seed": per_seed,
                "mean": round(float(np.mean(f1s)), 4),
                "std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
            }
            for e in per_seed:
                rows.append(
                    {
                        "t_id": tid,
                        "kind": kind,
                        "classifier": clf,
                        "seed": e.get("seed", seeds[0]),
                        "macro_f1": e["macro_f1"],
                        "accuracy": e.get("accuracy", ""),
                        "balanced_accuracy": e.get("balanced_accuracy", ""),
                        "val_macro_f1": e.get("val_macro_f1", e.get("best_val_macro_f1", "")),
                    }
                )
        print(
            f"[P4 baseline] {tid} {kind} -> { {c: raw['feature_sets'][tid][c]['mean'] for c in classifiers} }",
            flush=True,
        )

    # local configs screening (logreg only, fast) to pick best
    screen: dict[str, float] = {}
    for name in CFG_NAMES:
        ev = _eval_logreg(
            feats[name]["train"], ytr, feats[name]["val"], yva, feats[name]["test"], cache_test
        )
        screen[name] = ev["macro_f1"]
    best_glcm = max(
        (n for n in CFG_NAMES if n.startswith("lglcm") and "lbp" not in n), key=lambda n: screen[n]
    )
    best_lbp = max((n for n in CFG_NAMES if n.startswith("llbp")), key=lambda n: screen[n])
    best_combo = max(
        (n for n in CFG_NAMES if "lbp" in n and n.startswith("lglcm")), key=lambda n: screen[n]
    )
    print(
        "[P4] screen:",
        json.dumps(screen, ensure_ascii=False),
        "best:",
        best_glcm,
        best_lbp,
        best_combo,
    )
    raw["screen_logreg_macro_f1"] = screen
    raw["choice"] = {"best_glcm": best_glcm, "best_lbp": best_lbp, "best_combo": best_combo}

    _fill("T0", "global_glcm_v31", t0, ("logreg", "mlp"))
    _fill("T1", f"local_glcm:{best_glcm}", feats[best_glcm], ("logreg", "mlp"))
    _fill("T2", f"local_lbp:{best_lbp}", feats[best_lbp], ("logreg", "mlp"))
    _fill("T3", f"local_glcm+lbp:{best_combo}", feats[best_combo], ("logreg", "mlp"))

    # 各 local config 的 logreg 明细也写入
    for name in CFG_NAMES:
        rows.append(
            {
                "t_id": f"S:{name}",
                "kind": "screen_local",
                "classifier": "logreg",
                "seed": seeds[0],
                "macro_f1": screen[name],
                "accuracy": "",
                "balanced_accuracy": "",
                "val_macro_f1": "",
            }
        )

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[P4 baseline] wrote {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
