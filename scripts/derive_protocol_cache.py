"""由一个协议的特征缓存派生另一个协议的缓存（v2.2 T22）。

两个协议用的是同一批 SCUT 图，只是划分不同。强骨干的特征只按 Monitor 协议抽一次，
再用本脚本按 Temporal 清单重新分组，省掉一半抽取时间。

    uv run python scripts/derive_protocol_cache.py --feature-tag vits14_cls
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.training.ice_type.feature_extractor import derive_protocol_cache


def _under_proj(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else paths.PROJ / p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按另一协议的清单重新分组特征缓存")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument("--from-protocol", default="monitor_holdout")
    ap.add_argument("--to-protocol", default="temporal_holdout")
    ap.add_argument("--feature-tag", required=True, help="要派生的特征缓存标签")
    ap.add_argument("--image-size", type=int, default=None, help="缺省取配置 data.image_size")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    size = int(args.image_size or data_cfg.get("image_size", 224))
    counts = derive_protocol_cache(
        args.from_protocol,
        args.to_protocol,
        src_manifest=_under_proj(
            str(data_cfg.get("manifest", "data/manifests/scut_ice_type_v1.jsonl"))
        ),
        dst_manifest=_under_proj(
            str(data_cfg.get("temporal_manifest", "data/manifests/scut_ice_type_temporal_v1.jsonl"))
        ),
        feature_dir=_under_proj(str(tr_cfg.get("feature_dir", "artifacts/features"))),
        image_size=size,
        tag=args.feature_tag,
    )
    print(
        f"[derive] {args.from_protocol} → {args.to_protocol}，标签 {args.feature_tag}，"
        f"尺寸 {size}：{json.dumps(counts)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
