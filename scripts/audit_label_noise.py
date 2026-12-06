"""标签噪声审计（v2.2 T14）：按终端分组做折外预测，给每张图算「自置信度」并排序。

做法（借 Confident Learning 的思路，核心计算在 `training/ice_type/label_noise.py`）：
1. 把某协议的全部有效记录（train + val + test）按终端分 5 折，终端不跨折；
2. 每折用其余折的冻结特征训练「标准化 + 逻辑回归」，预测本折的类别概率；
3. 自置信度 = 模型给「清单标签」的折外概率，越低越可疑。

排序表给两处用：专家重标时优先看最可疑的一端（T32）；T24 只剔除训练集里最低的若干比例。

产物（不入库）：
  artifacts/reports/label_noise_candidates_<协议>.csv   逐图排序表，自置信度升序，rank=1 最可疑
  artifacts/reports/label_noise_summary_<协议>.json     汇总：各 split 低于门限的张数、逐类均值
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest
from grid_ice_vision.data.shape_targets import shape_target_label
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.training.ice_type.feature_extractor import (
    SPLITS,
    cache_stem,
    configure_cpu_threads,
    load_cached_protocol,
)
from grid_ice_vision.training.ice_type.label_noise import out_of_fold_self_confidence

THRESHOLDS: tuple[float, ...] = (0.10, 0.20, 0.30)


def _block(conf: np.ndarray, pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if not mask.any():
        return {"n": 0, "mean_conf": None, "given_ne_pred_rate": None, "below": {}}
    return {
        "n": int(mask.sum()),
        "mean_conf": round(float(conf[mask].mean()), 4),
        "given_ne_pred_rate": round(float((pred[mask] != y[mask]).mean()), 4),
        "below": {f"{t:.2f}": int((conf[mask] < t).sum()) for t in THRESHOLDS},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按终端分组交叉验证，输出标签噪声候选的排序表")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument(
        "--protocol", default="monitor_holdout", choices=["monitor_holdout", "temporal_holdout"]
    )
    ap.add_argument("--feature-tag", default="", help="特征缓存标签；缺省用 v1 的全图特征")
    ap.add_argument("--image-size", type=int, default=None, help="缺省取配置 data.image_size")
    ap.add_argument("--n-splits", type=int, default=5)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    configure_cpu_threads(int((cfg.get("training", {}) or {}).get("cpu_threads", 8)))
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    protocol = args.protocol
    manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    manifest_path = Path(str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl")))
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = paths.PROJ / feat_dir
    size = int(args.image_size or data_cfg.get("image_size", 224))
    suffix = f"{protocol}_{args.feature_tag}" if args.feature_tag else protocol

    assert_no_leakage(load_manifest(manifest_path))
    feats = load_cached_protocol(
        protocol,
        manifest_path=manifest_path,
        feature_dir=feat_dir,
        image_size=size,
        tag=args.feature_tag,
    )
    X = np.concatenate([feats[sp]["X"] for sp in SPLITS])
    records = [r for sp in SPLITS for r in feats[sp]["records"]]
    split_of = np.concatenate([np.full(len(feats[sp]["records"]), sp) for sp in SPLITS])
    y = np.asarray([shape_target_label(r, "ice_type") for r in records], dtype=np.int64)
    if (y < 0).any():
        print(f"[noise] 有 {int((y < 0).sum())} 张图没有四类标签，先修清单")
        return 1
    groups = np.asarray([r.camera_id for r in records])

    conf, pred, fold = out_of_fold_self_confidence(X, y, groups, n_splits=args.n_splits)
    if np.isnan(conf).any():
        print("[noise] 存在没有折外预测的图（折数超过终端数），换更小的 --n-splits")
        return 1

    order = np.argsort(conf, kind="stable")
    rows: list[dict[str, Any]] = [
        {
            "rank": rank,
            "image_id": records[i].image_id,
            "split": str(split_of[i]),
            "monitor_id": records[i].camera_id,
            "given_label": ICE_TYPE_FOUR_CLASSES[y[i]],
            "pred_label": ICE_TYPE_FOUR_CLASSES[pred[i]],
            "self_confidence": round(float(conf[i]), 4),
            "fold": int(fold[i]),
        }
        for rank, i in enumerate(order, start=1)
    ]
    assert len(rows) == len(records), "审计表行数必须等于有效图数"
    csv_path = paths.PROJ / "artifacts" / "reports" / f"label_noise_candidates_{suffix}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, Any] = {
        "protocol": protocol,
        "manifest": paths.rel_posix(manifest_path),
        "feature_cache": cache_stem(protocol, size, args.feature_tag),
        "n_rows": len(rows),
        "n_monitors": len(np.unique(groups)),
        "n_folds": int(fold.max()) + 1,
        "oof_accuracy": round(float((pred == y).mean()), 4),
        "oof_macro_f1": round(macro_f1(pred, y, len(ICE_TYPE_FOUR_CLASSES)), 4),
        "oof_balanced_accuracy": round(balanced_accuracy(pred, y, len(ICE_TYPE_FOUR_CLASSES)), 4),
        "quantiles": {
            f"q{q:02d}": round(float(np.quantile(conf, q / 100)), 4) for q in (5, 10, 25, 50)
        },
        "by_split": {sp: _block(conf, pred, y, split_of == sp) for sp in SPLITS},
        "by_label": {
            name: _block(conf, pred, y, y == idx) for idx, name in enumerate(ICE_TYPE_FOUR_CLASSES)
        },
        "csv": paths.rel_posix(csv_path),
    }
    json_path = paths.PROJ / "artifacts" / "reports" / f"label_noise_summary_{suffix}.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[noise] {protocol}: {summary['n_rows']} 张图 / {summary['n_monitors']} 个终端 / "
        f"{summary['n_folds']} 折 | 折外准确率 {summary['oof_accuracy']:.4f} "
        f"Macro-F1 {summary['oof_macro_f1']:.4f} | 自置信度分位 "
        + " ".join(f"{k}={v}" for k, v in summary["quantiles"].items())
    )
    for sp in SPLITS:
        b = summary["by_split"][sp]
        print(
            f"[noise]   {sp:5s} n={b['n']} 均值 {b['mean_conf']:.4f} "
            f"与折外预测不一致 {b['given_ne_pred_rate']:.2%} 低于门限 {b['below']}"
        )
    for name, b in summary["by_label"].items():
        print(f"[noise]   {name:9s} n={b['n']} 均值 {b['mean_conf']:.4f} 低于门限 {b['below']}")
    print(f"[noise] 写出 {paths.rel_posix(csv_path)} 与 {paths.rel_posix(json_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
