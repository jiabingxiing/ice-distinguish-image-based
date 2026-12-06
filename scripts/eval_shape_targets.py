"""用 SCUT 清单里已有的形状标签，在冻结特征上训练浅层分类头，给出真实基线（v2.2 T12）。

标签按 `image_id` 从清单关联到特征 NPZ：不改 NPZ 格式，也不用重新抽特征。
每个目标输出 test 上的 Macro-F1、Balanced Acc、准确率与逐类召回，并与多数类基线对照。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest
from grid_ice_vision.data.shape_targets import NOT_APPLICABLE, SHAPE_TARGETS, shape_target_label
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.features.ice_type.classifier import SklearnClassifierAdapter
from grid_ice_vision.training.ice_type.feature_extractor import (
    SPLITS,
    configure_cpu_threads,
    load_cached_protocol,
)
from grid_ice_vision.training.ice_type.train_svm import (
    ClassifierTrainConfig,
    train_cached_classifier,
)

LOGISTIC_TARGETS: frozenset[str] = frozenset({"line_icing", "insulator_icing"})
CLASSIFIER_CHOICES: tuple[str, ...] = ("svm_rbf", "svm_linear", "logistic")


def _under_proj(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else paths.PROJ / path


def per_class_recall(pred: np.ndarray, y: np.ndarray, n_classes: int) -> list[float | None]:
    """逐类召回；test 里没有该类时为 None。"""
    out: list[float | None] = []
    for c in range(n_classes):
        mask = y == c
        out.append(round(float((pred[mask] == c).mean()), 4) if mask.any() else None)
    return out


def validate_class_coverage(y: dict[str, np.ndarray], classes: tuple[str, ...]) -> None:
    """类别编号必须落在词表内；类别有缺口时不能用压缩后的分类器列。"""
    expected = set(range(len(classes)))
    for split, labels in y.items():
        invalid = sorted(set(np.unique(labels).tolist()) - expected)
        if invalid:
            raise ValueError(f"{split} 的形状类别编号越界: {invalid}")
    seen = {int(c) for labels in y.values() for c in np.unique(labels).tolist()}
    missing = sorted(expected - seen)
    if missing:
        names = [classes[c] for c in missing]
        raise ValueError(f"形状目标类别编号有缺口，缺少类别: {names}")


def evaluate_target(
    X: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    classes: tuple[str, ...],
    tcfg: ClassifierTrainConfig,
) -> dict[str, Any]:
    """在 train 上拟合、val 上选 C、test 上评估，并给出多数类基线。"""
    validate_class_coverage(y, classes)
    k = len(classes)
    res = train_cached_classifier(X["train"], y["train"], X["val"], y["val"], cfg=tcfg, n_classes=k)
    adapter = SklearnClassifierAdapter(res["scaler"], res["classifier"])
    pred = adapter.predict_logits(X["test"]).argmax(axis=1)
    y_te = y["test"]

    majority = int(np.bincount(y["train"], minlength=k).argmax())
    pred_majority = np.full_like(y_te, majority)
    return {
        "n": {sp: len(y[sp]) for sp in SPLITS},
        "support": {sp: np.bincount(y[sp], minlength=k).tolist() for sp in SPLITS},
        "best_C": res["best_C"],
        "c_trials": res["c_trials"],
        "val_macro_f1": res["val_macro_f1"],
        "test_macro_f1": round(macro_f1(pred, y_te, k), 4),
        "test_balanced_accuracy": round(balanced_accuracy(pred, y_te, k), 4),
        "test_accuracy": round(float((pred == y_te).mean()), 4),
        "test_recall_per_class": per_class_recall(pred, y_te, k),
        "majority_class": classes[majority],
        "majority_macro_f1": round(macro_f1(pred_majority, y_te, k), 4),
        "majority_balanced_accuracy": round(balanced_accuracy(pred_majority, y_te, k), 4),
        "majority_accuracy": round(float((pred_majority == y_te).mean()), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="在冻结特征上评估 SCUT 形状标签的 7 个分类目标")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument(
        "--protocol", default="monitor_holdout", choices=["monitor_holdout", "temporal_holdout"]
    )
    ap.add_argument(
        "--classifier",
        default="per_target",
        choices=[*CLASSIFIER_CHOICES, "per_target"],
        help="缺省按目标选择：有无覆冰用 logistic，其余用 svm_rbf；显式值仅作诊断覆盖",
    )
    ap.add_argument(
        "--c-grid",
        default=None,
        help="逗号分隔的正则化 C 候选，在 val 上选；缺省用配置 classifier.c_grid（与 v1 一致）",
    )
    ap.add_argument(
        "--feature-tag",
        default="",
        help="特征缓存标签；缺省用 v1 的全图特征。换骨干评估时给对应的标签",
    )
    ap.add_argument("--image-size", type=int, default=None, help="缺省取配置 data.image_size")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    threads = int((cfg.get("training", {}) or {}).get("cpu_threads", 8))
    if threads <= 0:
        raise ValueError("training.cpu_threads 必须为正整数")
    configure_cpu_threads(threads)
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    protocol = args.protocol
    manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    manifest_path = _under_proj(
        str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl"))
    )
    size = int(args.image_size or data_cfg.get("image_size", 224))
    feat_dir = _under_proj(str(tr_cfg.get("feature_dir", "artifacts/features")))

    base_cfg = ClassifierTrainConfig.from_config(cfg)
    c_grid = (
        tuple(float(v) for v in args.c_grid.split(",")) if args.c_grid else base_cfg.c_grid
    )

    assert_no_leakage(load_manifest(manifest_path))
    feats = load_cached_protocol(
        protocol,
        manifest_path=manifest_path,
        feature_dir=feat_dir,
        image_size=size,
        tag=args.feature_tag,
    )
    X = {sp: feats[sp]["X"] for sp in SPLITS}
    recs = {sp: feats[sp]["records"] for sp in SPLITS}

    results: dict[str, Any] = {}
    with threadpool_limits(limits=threads):
        for target, classes in SHAPE_TARGETS.items():
            t0 = time.perf_counter()
            classifier = (
                args.classifier
                if args.classifier != "per_target"
                else "logistic"
                if target in LOGISTIC_TARGETS
                else "svm_rbf"
            )
            tcfg = dataclasses.replace(
                base_cfg,
                classifier_type=classifier,  # type: ignore[arg-type]
                c_grid=c_grid,
            )
            y_all = {
                sp: np.asarray([shape_target_label(r, target) for r in recs[sp]], dtype=np.int64)
                for sp in SPLITS
            }
            keep = {sp: y_all[sp] != NOT_APPLICABLE for sp in SPLITS}
            Xk = {sp: X[sp][keep[sp]] for sp in SPLITS}
            yk = {sp: y_all[sp][keep[sp]] for sp in SPLITS}
            validate_class_coverage(yk, classes)
            entry: dict[str, Any] = {
                "classes": list(classes),
                "classifier": classifier,
                "not_applicable": {sp: int((~keep[sp]).sum()) for sp in SPLITS},
            }
            seen = {int(c) for sp in SPLITS for c in np.unique(yk[sp]).tolist()}
            in_train = {int(c) for c in np.unique(yk["train"]).tolist()}
            entry["classes_without_samples"] = [
                classes[c] for c in range(len(classes)) if c not in seen
            ]
            if len(seen) < 2:
                entry["skipped"] = "只有一个类别有样本"
            elif seen - in_train:
                entry["skipped"] = (
                    f"类别只在 val 或 test 出现: {[classes[c] for c in sorted(seen - in_train)]}"
                )
            else:
                entry.update(evaluate_target(Xk, yk, classes, tcfg))
            entry["elapsed_s"] = round(time.perf_counter() - t0, 1)
            results[target] = entry

    stem = f"shape_targets_{protocol}_{args.classifier}"
    out_path = (
        Path(args.out)
        if args.out
        else paths.PROJ / "artifacts" / "reports" / f"{stem}_{args.feature_tag}.json"
        if args.feature_tag
        else paths.PROJ / "artifacts" / "reports" / f"{stem}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "protocol": protocol,
                "manifest": paths.rel_posix(manifest_path),
                "feature_tag": args.feature_tag,
                "image_size": size,
                "classifier": args.classifier,
                "c_grid": list(c_grid),
                "n_features": {sp: [int(v) for v in X[sp].shape] for sp in SPLITS},
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[shape] 协议 {protocol} | 分类头 {args.classifier} | C 网格 {list(c_grid)}")
    print(
        f"{'目标':<20}{'n_test':>7}{'Macro-F1':>11}{'BAcc':>8}{'Acc':>8}"
        "   | 分类头   多数类 MF1   BAcc    Acc"
    )
    for target, e in results.items():
        if "skipped" in e:
            print(f"{target:<20}{e['not_applicable']['test']:>7}  跳过：{e['skipped']}")
            continue
        print(
            f"{target:<20}{e['n']['test']:>7}{e['test_macro_f1']:>11.4f}"
            f"{e['test_balanced_accuracy']:>8.4f}{e['test_accuracy']:>8.4f}"
            f" | {e['classifier']:<10}"
            f"{e['majority_macro_f1']:.4f}  "
            f"{e['majority_balanced_accuracy']:.4f}  {e['majority_accuracy']:.4f}"
        )
    print(f"[shape] 写出 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
