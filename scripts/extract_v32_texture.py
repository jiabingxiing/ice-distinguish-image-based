# ruff: noqa: E501
"""PLAN V3.2 P4：Patch 空间对齐 GLCM / LBP 纹理缓存抽取（R1/224）。

对每张图：与 DINOv3 视觉相同的 letterbox(224) 预处理 → 灰度 → 逐 patch 窗口纹理 token。
生成：
- artifacts/ice_type/v32/texture_cache/v32_tex_<config>_<split>.npz（tokens / valid / feature_names）
- artifacts/reports/ice_type_v32_texture_registry.json（参数注册表）
- artifacts/reports/ice_type_v32_texture_statistics.csv

用法：
    python scripts/extract_v32_texture.py --device cuda:2 --workers 32
（纹理只用 CPU；--device 仅保留接口一致性）
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
from grid_ice_vision.data.transforms.common import letterbox, load_image
from grid_ice_vision.features.ice_type.texture import to_gray
from grid_ice_vision.features.ice_type.texture_tokens import (
    build_texture_tokens,
    default_texture_configs,
)
from grid_ice_vision.features.ice_type.views_v32 import letterbox_geometry

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
TEX_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "texture_cache"
MANIFEST = PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl"
IMAGE_SIZE = 224
VIEW = "R1"
GRID = (14, 14)

_STATE: dict[str, Any] = {}


def _valid_records() -> list[dict[str, Any]]:
    recs = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]
    return [
        r
        for r in recs
        if not bool(r["labels"].get("noise_candidate", False))
        and str(r["labels"].get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
    ]


def _worker(i: int) -> tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """处理一张图：返回该图所有 config 的 token 与 valid。"""
    rec = _STATE["records"][i]
    roi = _STATE["roi_map"].get(rec["camera_id"])
    img = load_image(paths.native_path(paths.scut_root()) / rec["path"])
    crop = resolve_view_crops(img, roi, VIEW)["roi"]
    lb = letterbox(crop, IMAGE_SIZE, 114)
    gray = to_gray(lb)
    h, w = crop.shape[:2]
    geom = letterbox_geometry(int(h), int(w), IMAGE_SIZE)
    tokens: dict[str, np.ndarray] = {}
    valid: dict[str, np.ndarray] = {}
    for name, cfg in _STATE["configs"].items():
        out = build_texture_tokens(gray, GRID, cfg, geom=geom)
        tokens[name] = out["tokens"]
        valid[name] = out["valid"]
    return i, tokens, valid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--configs", default="all")
    args = ap.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    cfgs = default_texture_configs()
    if args.configs != "all":
        pick = [s.strip() for s in args.configs.split(",") if s.strip()]
        cfgs = {k: v for k, v in cfgs.items() if k in pick}

    recs = _valid_records()
    # split 按 cache 顺序：train -> val -> test 各自按 manifest 顺序
    _STATE["records"] = recs
    _STATE["roi_map"] = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    _STATE["configs"] = cfgs

    t0 = time.perf_counter()
    # 一次性对全部 valid 记录（按 recs 顺序）算
    n_total = len(recs)
    out_tokens: dict[str, list[np.ndarray]] = {k: [None] * n_total for k in cfgs}  # type: ignore[list-item]
    out_valid: dict[str, list[np.ndarray]] = {k: [None] * n_total for k in cfgs}  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for j, (i, tok, val) in enumerate(ex.map(_worker, range(n_total), chunksize=16)):
            for k in cfgs:
                out_tokens[k][i] = tok[k]
                out_valid[k][i] = val[k]
            if j % 500 == 0:
                print(
                    f"[extract_v32_texture] {j}/{n_total} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )

    # 按 split 保存
    idx_by_split = {
        s: [i for i, r in enumerate(recs) if r["split"] == s] for s in ("train", "val", "test")
    }
    for name, cfg in cfgs.items():
        for split, idxs in idx_by_split.items():
            tokens = np.stack([out_tokens[name][i] for i in idxs]).astype(np.float32)
            valid = np.stack([out_valid[name][i] for i in idxs]).astype(bool)
            ids = np.asarray([recs[i]["image_id"] for i in idxs])
            p = TEX_DIR / f"v32_tex_{name}_{split}.npz"
            np.savez_compressed(
                p,
                tokens=tokens,
                valid=valid,
                image_ids=ids,
                feature_names=np.asarray(cfg.feature_names()),
                meta=np.asarray(
                    json.dumps(
                        {
                            "config": cfg.name,
                            "split": split,
                            "view": VIEW,
                            "image_size": IMAGE_SIZE,
                            "schema": "v3.2-local-texture-v1",
                        },
                        ensure_ascii=False,
                    )
                ),
            )
            print(
                f"[extract] {p.name} tokens={tokens.shape} valid_frac={valid.mean():.4f}",
                flush=True,
            )

    # 注册表
    reg = {
        "schema": "v3.2-texture-registry-v1",
        "view": VIEW,
        "image_size": IMAGE_SIZE,
        "patch_grid": list(GRID),
        "patch_size": 16,
        "align": "window centre == patch centre; letterbox identical to DINO input; reflect pad; window_valid_mask covers letterbox content",
        "configs": {k: v.describe() for k, v in cfgs.items()},
    }
    (REPORT_DIR / "ice_type_v32_texture_registry.json").write_text(
        json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # 统计 CSV
    rows = []
    for name in cfgs:
        tr = np.stack([out_valid[name][i] for i in idx_by_split["train"]])
        va = np.stack([out_valid[name][i] for i in idx_by_split["val"]])
        te = np.stack([out_valid[name][i] for i in idx_by_split["test"]])
        rows.append(
            {
                "config": name,
                "feature_dim": cfgs[name].feature_dim,
                "window_size": cfgs[name].window_size,
                "train_valid_frac": round(float(tr.mean()), 4),
                "val_valid_frac": round(float(va.mean()), 4),
                "test_valid_frac": round(float(te.mean()), 4),
                "all_valid_rows_train": int(tr.all(axis=1).sum()),
            }
        )
    with (REPORT_DIR / "ice_type_v32_texture_statistics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"[extract_v32_texture] done in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
