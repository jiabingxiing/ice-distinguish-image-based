"""CPU 批量提取覆冰类型特征并缓存 NPZ（Plan §9.2 第四步命令；v2.2 T22 起支持换骨干）。

缓存文件名由协议、尺寸与 `--feature-tag` 决定：不同骨干或不同池化方式各用各的标签，互不覆盖。
ViT 可以用 `--pool cls+token_mean` 一次前向同时得到 CLS 与 patch 均值，再用 `--split-into`
拆成两套缓存，省掉一次全量前向。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache, load_config
from grid_ice_vision.training.ice_type.feature_extractor import (
    extract_and_cache_features,
    split_concatenated_cache,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU 提取冻结骨干特征并缓存 NPZ")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument("--protocol", default=None, choices=["monitor_holdout", "temporal_holdout"])
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--use-roi", action="store_true")
    ap.add_argument("--classical", action="store_true", help="同时抽取传统手工特征")
    ap.add_argument("--no-cnn", action="store_true", help="只抽取传统特征（不加载 CNN）")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="保留兼容；正式 CNN 缓存禁止部分写入，调试请用独立 feature_dir",
    )
    ap.add_argument("--backbone", default=None, help="覆盖配置中的 model.backbone")
    ap.add_argument(
        "--pool",
        default=None,
        choices=["gap", "cls", "token_mean", "cls+token_mean"],
        help="覆盖 model.pool",
    )
    ap.add_argument(
        "--feature-tag", default=None, help="特征缓存标签 data.feature_tag，区分不同骨干的缓存"
    )
    ap.add_argument(
        "--split-into",
        default=None,
        metavar="TAG_CLS,TAG_MEAN",
        help="配合 --pool cls+token_mean：把拼接缓存拆成 CLS 与 patch 均值两套缓存",
    )
    ap.add_argument(
        "--mask-mode",
        default=None,
        choices=["none", "roi_zero"],
        help="背景抑制：roi_zero 把 ROI 外的区域置为均值色（v2.2 T23）",
    )
    args = ap.parse_args(argv)
    if args.limit is not None:
        print("[extract] 正式 CNN 特征缓存禁止部分写入（--limit）；调试请用独立 feature_dir")
        return 1

    split_tags = tuple(t.strip() for t in args.split_into.split(",")) if args.split_into else ()
    if split_tags and (
        len(split_tags) != 2
        or not all(split_tags)
        or args.pool != "cls+token_mean"
        or not args.feature_tag
    ):
        print(
            "[extract] --split-into 需要 --pool cls+token_mean、--feature-tag 与两个逗号分隔的标签"
        )
        return 1

    if args.no_cnn and args.classical:
        print("[extract] --no-cnn 已包含传统特征，不能再同时给 --classical")
        return 1
    if args.no_cnn and (args.backbone or args.pool or args.mask_mode):
        print("[extract] --no-cnn 不能同时指定骨干、池化或背景抑制")
        return 1
    overrides_preprocess = bool(args.backbone or args.pool or args.mask_mode)
    if overrides_preprocess and not args.feature_tag:
        print("[extract] 换骨干、换池化或开背景抑制时必须给 --feature-tag，否则会覆盖既有缓存")
        return 1

    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()

    if args.protocol:
        cfg.setdefault("data", {})["protocol"] = args.protocol
    if args.image_size:
        cfg.setdefault("data", {})["image_size"] = args.image_size
    if args.backbone:
        cfg.setdefault("model", {})["backbone"] = args.backbone
    if args.pool:
        cfg.setdefault("model", {})["pool"] = args.pool
    if args.mask_mode:
        cfg.setdefault("data", {})["mask_mode"] = args.mask_mode
    if args.feature_tag is not None:
        cfg.setdefault("data", {})["feature_tag"] = args.feature_tag

    summary = extract_and_cache_features(
        cfg,
        use_roi=True if args.use_roi else None,
        extract_classical=args.classical or args.no_cnn,
        extract_cnn=not args.no_cnn,
    )
    if split_tags:
        data_cfg = cfg.get("data", {}) or {}
        feat_dir = Path(
            str((cfg.get("training", {}) or {}).get("feature_dir", "artifacts/features"))
        )
        if not feat_dir.is_absolute():
            feat_dir = paths.PROJ / feat_dir
        summary["split_into"] = split_concatenated_cache(
            feat_dir,
            protocol=str(data_cfg.get("protocol", "monitor_holdout")),
            image_size=int(data_cfg.get("image_size", 224)),
            src_tag=args.feature_tag,
            out_tags=split_tags,  # type: ignore[arg-type]
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
