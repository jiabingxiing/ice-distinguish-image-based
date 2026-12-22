"""PLAN V3.2 特征缓存与 valid mask：V3.2 统一 cache metadata（P1/P2/P3）。

V3.1 的缓存继续只读复用（不覆盖）：V3.2 新增内容放在 `artifacts/ice_type/v32/`。
本模块提供：
- V3.2 目录常量与创建；
- 由 letterbox 几何重算的 patch valid mask（V3.1 缓存没有存）；
- V3.2 统一 visual feature cache metadata 的读写。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.features.ice_type.views_v32 import (
    letterbox_geometry,
    patch_valid_mask,
)
from grid_ice_vision.training.ice_type.v31_cache import weight_hash

V32_DIR = paths.PROJ / "artifacts" / "ice_type" / "v32"
FEATURE_CACHE_DIR = V32_DIR / "feature_cache"
TEXTURE_CACHE_DIR = V32_DIR / "texture_cache"
CHECKPOINT_DIR = V32_DIR / "checkpoints"
PREDICTION_DIR = V32_DIR / "predictions"
ATTENTION_DIR = V32_DIR / "attention_maps"
REPORT_DIR = paths.PROJ / "artifacts" / "reports"

V32_SUBDIRS = (
    CHECKPOINT_DIR,
    FEATURE_CACHE_DIR,
    TEXTURE_CACHE_DIR,
    PREDICTION_DIR,
    ATTENTION_DIR,
)


def ensure_v32_dirs() -> None:
    for d in V32_SUBDIRS:
        d.mkdir(parents=True, exist_ok=True)


def valid_mask_path(
    protocol: str, view: str, image_size: int, backbone_tag: str, split: str
) -> Path:
    return (
        FEATURE_CACHE_DIR
        / f"v32_valid_mask_{protocol}_{view}_{image_size}_{backbone_tag}_{split}.npz"
    )


def save_valid_mask(
    path: Path, image_ids: np.ndarray, mask: np.ndarray, meta: dict[str, Any]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        image_ids=np.asarray(image_ids),
        mask=np.asarray(mask, dtype=bool),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    return path


def load_valid_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["image_ids"]).astype(str), np.asarray(z["mask"]).astype(bool)


def view_crop_shape(width: int, height: int, roi: Any, view: str) -> tuple[int, int]:
    """与 `IceTypeV31Dataset` 完全同式的 crop 尺寸（不读图片，只按 w/h+ROI）。"""
    from grid_ice_vision.features.ice_type.roi import expand_normalized_roi

    if view == "R0":
        return int(height), int(width)
    if view not in ("R1", "R3", "R4"):
        raise ValueError(f"view_crop_shape 只支持 R0/R1/R3/R4，得到 {view!r}")
    expand = {"R1": 1.0, "R3": 1.2, "R4": 1.5}[view]
    if roi is None:
        ch = max(1, round(height * 0.70))
        cw = max(1, round(width * 0.70))
        return int(ch), int(cw)
    r = expand_normalized_roi(roi, expand) if expand != 1.0 else roi
    px1 = max(0, min(width - 1, round(r.x1 * width)))
    py1 = max(0, min(height - 1, round(r.y1 * height)))
    px2 = max(px1 + 1, min(width, round(r.x2 * width)))
    py2 = max(py1 + 1, min(height, round(r.y2 * height)))
    if px2 - px1 < 16 and width >= 16:
        cx = (px1 + px2) // 2
        px1 = max(0, min(width - 16, cx - 8))
        px2 = px1 + 16
    if py2 - py1 < 16 and height >= 16:
        cy = (py1 + py2) // 2
        py1 = max(0, min(height - 16, cy - 8))
        py2 = py1 + 16
    return int(py2 - py1), int(px2 - px1)


def compute_valid_masks_for_records(
    records: list[dict[str, Any]],
    *,
    view: str,
    image_size: int,
    roi_map: dict[str, Any],
    grid: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (image_ids, mask[N, gh*gw] bool)：覆盖比例 >= 0.5 判 valid。"""
    ids: list[str] = []
    masks: list[np.ndarray] = []
    for r in records:
        w, h = int(r["width"]), int(r["height"])
        ch, cw = view_crop_shape(w, h, roi_map.get(r.get("camera_id", "")), view)
        geom = letterbox_geometry(ch, cw, image_size)
        m = patch_valid_mask(geom, grid).reshape(-1)
        ids.append(str(r["image_id"]))
        masks.append(m)
    return np.asarray(ids), np.stack(masks).astype(bool)


def write_cache_metadata(entries: list[dict[str, Any]], path: Path | None = None) -> Path:
    """V3.2 统一 visual feature cache metadata。"""
    p = path or (FEATURE_CACHE_DIR / "v32_visual_cache_metadata.json")
    payload = {
        "schema": "v3.2-visual-cache-meta-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "entries": entries,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def describe_v31_cache(path: Path) -> dict[str, Any]:
    """读取一个 V3.1 npz 缓存的 extract_meta 与关键张量形状（不读入数据本体）。"""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["extract_meta"].item()))
        shapes = {k: list(z[k].shape) for k in z.files if k != "extract_meta"}
    out: dict[str, Any] = {
        "file": str(path.relative_to(paths.PROJ)),
        "view": meta.get("view"),
        "image_size": meta.get("image_size"),
        "split": meta.get("split"),
        "n_samples": meta.get("n_samples"),
        "include_patch": meta.get("include_patch"),
        "train_augment": meta.get("train_augment"),
        "layers_1based": meta.get("layers_1based"),
        "patch_grid": meta.get("patch_grid"),
        "embed_dim": meta.get("embed_dim"),
        "manifest_sha256": meta.get("manifest_sha256"),
        "weight_sha256": (meta.get("weight") or {}).get("sha256"),
        "shapes": shapes,
    }
    return out


def weight_sha256(backbone: str) -> str:
    return str(weight_hash(backbone).get("sha256", ""))
