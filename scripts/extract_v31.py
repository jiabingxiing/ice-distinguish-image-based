"""V3.1 特征抽取 CLI：多层 token（CLS/Patch/Register）+ 显式纹理，按 view 隔离缓存。

用法示例：
    python scripts/extract_v31.py --protocol monitor_holdout --view R1 --image-size 224 \
        --layers 3,6,9,12 --texture none --variant base
    python scripts/extract_v31.py --protocol monitor_holdout --view R1 --image-size 224 \
        --texture glcm_bitex --include-patch 0 --variant tex_glcm_bitex
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.training.ice_type.v31_cache import (
    ExtractConfig,
    extract_protocol,
)

MANIFESTS = {
    "monitor_holdout": "data/manifests/scut_ice_type_v1.jsonl",
    "temporal_holdout": "data/manifests/scut_ice_type_temporal_v1.jsonl",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V3.1 多层 token / 纹理特征抽取")
    ap.add_argument("--protocol", default="monitor_holdout", choices=list(MANIFESTS))
    ap.add_argument("--view", default="R1")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--layers", default="3,6,9,12")
    ap.add_argument("--backbone", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--backbone-tag", default="dinov3s16")
    ap.add_argument("--texture", default="none")
    ap.add_argument("--include-patch", type=int, default=1)
    ap.add_argument("--augment", default="A0")
    ap.add_argument("--augment-seed", type=int, default=42)
    ap.add_argument("--variant", default="")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-records", type=int, default=None, help="仅冒烟调试，正式缓存禁止使用")
    args = ap.parse_args(argv)

    configure_hf_mirror()
    configure_torch_cache()
    manifest_path = paths.PROJ / MANIFESTS[args.protocol]
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")

    layers = tuple(int(v) for v in args.layers.split(",") if v.strip())
    cfg = ExtractConfig(
        protocol=args.protocol,
        view=args.view,
        image_size=args.image_size,
        layers=layers,
        backbone=args.backbone,
        backbone_tag=args.backbone_tag,
        include_patch=bool(args.include_patch),
        train_augment=args.augment,
        augment_seed=args.augment_seed,
        texture=args.texture,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        precision=args.precision,
    )
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    if args.max_records is not None:
        # 每个 split 取前 N 条，避免切片后某个 split 为空
        kept: list[Any] = []
        seen: dict[str, int] = {}
        for r in records:
            n = seen.get(r.split, 0)
            if n < args.max_records:
                kept.append(r)
                seen[r.split] = n + 1
        records = kept
        if args.variant and not args.variant.startswith("smoke"):
            print("--max-records 只允许与 smoke* variant 一起使用", file=sys.stderr)
            return 2
    paths_out = extract_protocol(
        cfg,
        records=records,
        manifest_sha256=sha256_file(manifest_path),
        roi_map=roi_map,
        splits=splits,
        variant=args.variant,
    )
    print(json.dumps({k: str(v) for k, v in paths_out.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
