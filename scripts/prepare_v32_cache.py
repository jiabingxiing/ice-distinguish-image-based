"""PLAN V3.2 P1：V3.2 统一 visual cache metadata + patch valid mask 构建。

读取 V3.1 R1/224 基层缓存（只读），生成：
- artifacts/ice_type/v32/feature_cache/v32_valid_mask_<protocol>_<view>_<size>_<tag>_<split>.npz
- artifacts/ice_type/v32/feature_cache/v32_visual_cache_metadata.json

用法：
    python scripts/prepare_v32_cache.py --view R1 --image-size 224
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.training.ice_type.v31_cache import cache_path
from grid_ice_vision.training.ice_type.v32_cache import (
    FEATURE_CACHE_DIR,
    compute_valid_masks_for_records,
    describe_v31_cache,
    ensure_v32_dirs,
    save_valid_mask,
    valid_mask_path,
    weight_sha256,
    write_cache_metadata,
)
from grid_ice_vision.training.ice_type.v32_protocol import visual_cache_key

PROTOCOLS = {"monitor_holdout": "data/manifests/scut_ice_type_v1.jsonl"}


def build_valid_masks(
    protocol: str, view: str, image_size: int, backbone_tag: str
) -> dict[str, Any]:
    manifest = paths.PROJ / PROTOCOLS[protocol]
    records = load_manifest(manifest)
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    out: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        cache = cache_path(
            protocol=protocol,
            view=view,
            image_size=image_size,
            backbone_tag=backbone_tag,
            variant="base",
            split=split,
        )
        with np.load(cache, allow_pickle=False) as z:
            image_ids = np.asarray(z["image_ids"]).astype(str)
            grid = tuple(int(v) for v in z["patch_grid"])
        recs = [
            r
            for r in records
            if r.split == split
            and not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
        ]
        rec_ids = np.asarray([r.image_id for r in recs])
        if rec_ids.shape != image_ids.shape or not (rec_ids == image_ids).all():
            raise ValueError(f"{split}: manifest 顺序与缓存 image_ids 不一致")
        # 把 ManifestRecord 转成 compute_valid_masks_for_records 需要的字典形态
        rec_dicts = [
            {
                "image_id": r.image_id,
                "camera_id": r.camera_id,
                "width": int(r.width or 0),
                "height": int(r.height or 0),
            }
            for r in recs
        ]
        ids, mask = compute_valid_masks_for_records(
            rec_dicts, view=view, image_size=image_size, roi_map=roi_map, grid=grid
        )
        p = valid_mask_path(protocol, view, image_size, backbone_tag, split)
        save_valid_mask(
            p,
            ids,
            mask,
            {
                "protocol": protocol,
                "view": view,
                "image_size": image_size,
                "split": split,
                "grid": list(grid),
                "definition": "letterbox content overlap >= 0.5",
            },
        )
        out[split] = {
            "n": int(mask.shape[0]),
            "valid_fraction_mean": round(float(mask.mean()), 4),
            "all_valid": int((mask.all(axis=1)).sum()),
            "any_valid": int((mask.any(axis=1)).sum()),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="R1")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--backbone-tag", default="dinov3s16")
    ap.add_argument("--protocol", default="monitor_holdout")
    args = ap.parse_args(argv)

    ensure_v32_dirs()
    stats = build_valid_masks(args.protocol, args.view, args.image_size, args.backbone_tag)
    print("[prepare_v32_cache] valid mask stats:", json.dumps(stats, ensure_ascii=False))

    # 统一 metadata（只记录 R1/224 基层 3 split 的 v3.1 缓存，不改文件）
    entries: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        p = cache_path(
            protocol=args.protocol,
            view=args.view,
            image_size=args.image_size,
            backbone_tag=args.backbone_tag,
            variant="base",
            split=split,
        )
        d = describe_v31_cache(p)
        d["cache_key"] = visual_cache_key(
            protocol=args.protocol,
            view=args.view,
            image_size=args.image_size,
            backbone="vit_small_patch16_dinov3.lvd1689m",
            weight_sha256=weight_sha256("vit_small_patch16_dinov3.lvd1689m"),
            layers=(3, 6, 9, 12),
        )
        d["valid_mask_file"] = str(
            valid_mask_path(
                args.protocol, args.view, args.image_size, args.backbone_tag, split
            ).relative_to(paths.PROJ)
        )
        entries.append(d)
    out = FEATURE_CACHE_DIR / "v32_visual_cache_metadata.json"
    write_cache_metadata(entries, out)
    print(f"[prepare_v32_cache] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
