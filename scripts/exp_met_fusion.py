"""SCUT 视觉概率 + 微气象晚期融合实验（v2.2 T25 / E10）。

视觉概率由 `evaluate_ice_type._eval_from_cache_or_model` 复用，不重新抽特征。
融合头只在 val 上拟合；test 只评估。Monitor 训练的模型可直接评估 Temporal
test（迁移口径），报告后缀沿用 `run_ice_type_exp.py` 的 temporal_transfer。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate_ice_type import _eval_from_cache_or_model, _resolve_model_dir
from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.evaluation.ice_type import compute_ice_type_metrics
from grid_ice_vision.evaluation.ice_type.aggregate import group_keys, image_vs_grouped

WEATHER_PREFIXES: tuple[str, ...] = ("Beforday_", "Yesterday_", "Today_")
WEATHER_EXCLUDED: frozenset[str] = frozenset({"Longitude", "Latitude"})
DELTA_METRICS: tuple[str, ...] = (
    "macro_f1",
    "balanced_accuracy",
    "accuracy",
    "pr_auc_macro",
    "ece",
)


def _model_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else paths.PROJ / p


def _report_suffix(protocol: str, model_protocol: str) -> str:
    if protocol == "temporal_holdout" and model_protocol != "temporal_holdout":
        return "temporal_transfer"
    return protocol


def weather_feature_names(columns: pd.Index[str]) -> list[str]:
    """只保留三代微气象列；Longitude/Latitude 等标识列永不进入特征。"""
    return [
        str(c)
        for c in columns
        if str(c).startswith(WEATHER_PREFIXES) and str(c) not in WEATHER_EXCLUDED
    ]


def _mapping_key(row: pd.Series[Any]) -> str:
    """严格复用 build_scut_manifest.py 的 rel_path/image_id 映射。

    build 脚本使用 `Year/Image_Name` 与 `str(Image_Name)`，这里只补 `/` 与 `.jpg`
    后对照 ManifestRecord.path/image_id，不读取 CSV 的任何标识值。
    """
    return f"{int(row['Year'])}/{row['Image_Name']}.jpg"


def align_weather_rows(df: pd.DataFrame, records: list[ManifestRecord]) -> tuple[pd.DataFrame, int]:
    """按 `Year/Image_Name` 与清单逐行对齐，返回 (气象特征 DataFrame, 冻杯行数)。"""
    names = weather_feature_names(df.columns)
    if not names:
        raise ValueError("CSV 中没有 Beforday_/Yesterday_/Today_ 气象列")
    keyed = {_mapping_key(row): idx for idx, row in df.iterrows()}
    if len(keyed) != len(df):
        raise ValueError("CSV 中 Year/Image_Name 映射不唯一")

    out_rows: list[dict[str, float]] = []
    frozen_rows = 0
    for rec in records:
        try:
            idx = keyed[rec.path]
        except KeyError as exc:
            raise ValueError("有清单记录未匹配到 CSV 的 Year/Image_Name") from exc
        row = df.loc[idx]
        # 构建清单的 image_id 是 str(Image_Name)，这里同时核对路径与 image_id。
        if str(row["Image_Name"]) != rec.image_id:
            raise ValueError("有清单 image_id 与 CSV Year/Image_Name 映射不一致")
        values: dict[str, float] = {}
        for name in names:
            value = pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0]
            values[name] = float(value) if pd.notna(value) else float("nan")
        wind_names = [name for name in names if "Windspeed" in name]
        if wind_names and all(values[name] == 0.0 for name in wind_names):
            for name in wind_names:
                values[name] = float("nan")
            frozen_rows += 1
        out_rows.append(values)
    return pd.DataFrame(out_rows, columns=names, dtype=np.float64), frozen_rows


def _fit_stratify(y_val: np.ndarray) -> np.ndarray | None:
    """返回供融合配置记录的 stratify 标记；本版本 HGB.fit 不支持该参数。

    融合头已关闭 early_stopping，不再从 val 内部抽样，因此实际不会分层。
    """
    counts = np.unique(y_val, return_counts=True)[1].tolist()
    return y_val if counts and min(counts) >= 2 else None


def _binning_subsample(X: np.ndarray, max_rows: int = 200_000) -> np.ndarray:
    """固定上限；HGB 自己的内部随机子抽样默认已关闭，避免每个特征常数时分箱报错。"""
    if len(X) <= max_rows:
        return X
    return X[np.random.default_rng(42).choice(len(X), size=max_rows, replace=False)]


def _drop_constant_features(X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """删除全 NaN/常数列；含 NaN 的常数列也视为常数，只看 val。"""
    if X_val.ndim != 2 or len(X_val) == 0:
        raise ValueError("val 特征必须是非空二维矩阵")
    observed = X_val[~np.isnan(X_val)]
    varying = ~np.all(X_val == X_val[0], axis=0) & ~np.isnan(X_val).all(axis=0)
    if len(observed):
        fill = observed[0]
        constant_or_missing = np.all((X_val == fill) | np.isnan(X_val), axis=0)
        varying &= ~constant_or_missing
    return X_val[:, varying], varying


def fit_fusion_head(
    X_val: np.ndarray, y_val: np.ndarray
) -> tuple[HistGradientBoostingClassifier, np.ndarray | None]:
    """固定超参，只用 val 拟合；test 特征与标签不进入本函数。"""
    if len(y_val) == 0 or len(np.unique(y_val)) < 2:
        raise ValueError("val 至少需要两个类别才能拟合融合头")
    head = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
        max_bins=255,
    )
    X_fit, varying = _drop_constant_features(X_val)
    if X_fit.shape[1] == 0:
        raise ValueError("val 中没有可用变化特征")
    head.fit(_binning_subsample(X_fit), y_val)
    head._met_keep_mask = varying
    return head, _fit_stratify(y_val)


def _fusion_inputs(head: HistGradientBoostingClassifier, X: np.ndarray) -> np.ndarray:
    return X[:, head._met_keep_mask]


def _metrics(probs: np.ndarray, y: np.ndarray, records: list[ManifestRecord]) -> dict[str, Any]:
    report = compute_ice_type_metrics(probs, y)
    report["recall_per_class"] = [
        report["per_class"][name]["recall"] for name in ICE_TYPE_FOUR_CLASSES
    ]
    report["aggregation"] = image_vs_grouped(
        probs, y, group_keys(records), len(ICE_TYPE_FOUR_CLASSES)
    )
    return report


def _validate_overrides(
    mcfg: dict[str, Any],
    *,
    cfg: dict[str, Any],
    feature_tag: str | None,
    image_size: int | None,
) -> tuple[str, int]:
    """要求命令行覆盖与模型配置一致；不一致时拒绝执行。"""
    model_tag = str(mcfg.get("feature_tag", "") or "")
    model_size = int(
        mcfg.get("image_size", (cfg.get("data", {}) or {}).get("image_size", 224))
    )
    if feature_tag is not None and feature_tag != model_tag:
        raise ValueError("--feature-tag 与 model_config.yaml 不一致，拒绝使用不同缓存")
    if image_size is not None and image_size != model_size:
        raise ValueError("--image-size 与 model_config.yaml 不一致，拒绝使用不同输入尺寸")
    return model_tag, model_size


def run_fusion(
    *,
    cfg: dict[str, Any],
    model_dir: Path,
    protocol: str,
    feature_tag: str | None,
    image_size: int | None,
) -> dict[str, Any]:
    """固定执行顺序：读取视觉 val/test -> 对齐 CSV -> val fit -> test eval。"""
    mcfg = yaml.safe_load((model_dir / "model_config.yaml").read_text(encoding="utf-8")) or {}
    tag, size = _validate_overrides(
        mcfg, cfg=cfg, feature_tag=feature_tag, image_size=image_size
    )
    stage = str(mcfg.get("stage", "p2_frozen"))
    threads = int((cfg.get("training", {}) or {}).get("cpu_threads", 8))
    if threads <= 0:
        raise ValueError("training.cpu_threads 必须为正整数")

    VisualResult = tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, list[str]],
        list[Path],
        list[ManifestRecord],
    ]
    visual: dict[str, VisualResult] = {}
    for split in ("val", "test"):
        visual[split] = _eval_from_cache_or_model(cfg, model_dir, protocol, split, stage)
    probs_val, y_val, _q_val, _g_val, _p_val, recs_val = visual["val"]
    probs_test, y_test, _q_test, _g_test, _p_test, recs_test = visual["test"]

    df = pd.read_csv(paths.scut_csv(), encoding="utf-8-sig")
    feature_names = weather_feature_names(df.columns)
    weather_val, frozen_val = align_weather_rows(df, recs_val)
    weather_test, frozen_test = align_weather_rows(df, recs_test)
    X_val = np.hstack([probs_val, weather_val.to_numpy(dtype=np.float64)])
    X_test = np.hstack([probs_test, weather_test.to_numpy(dtype=np.float64)])

    threads = int((cfg.get("training", {}) or {}).get("cpu_threads", 8))
    with threadpool_limits(limits=threads):
        head, stratify = fit_fusion_head(X_val, y_val)
        fusion_probs = head.predict_proba(_fusion_inputs(head, X_test))
    head_classes = [int(c) for c in head.classes_]
    if head_classes != list(range(len(ICE_TYPE_FOUR_CLASSES))):
        raise ValueError(f"val 缺少类别，无法与视觉四类对齐：{head_classes}")

    visual_metrics = _metrics(probs_test, y_test, recs_test)
    fusion_metrics = _metrics(fusion_probs, y_test, recs_test)
    delta = {
        name: round(float(fusion_metrics[name] - visual_metrics[name]), 4) for name in DELTA_METRICS
    }
    model_protocol = str(mcfg.get("protocol", "monitor_holdout"))
    return {
        "id": "E10_met",
        "protocol": protocol,
        "report_protocol": _report_suffix(protocol, model_protocol),
        "model_protocol": model_protocol,
        "model_dir": (
            paths.rel_posix(model_dir) if model_dir.is_relative_to(paths.PROJ) else str(model_dir)
        ),
        "fit_split": "val",
        "n_samples": fusion_metrics["n_samples"],
        "macro_f1": fusion_metrics["macro_f1"],
        "balanced_accuracy": fusion_metrics["balanced_accuracy"],
        "accuracy": fusion_metrics["accuracy"],
        "pr_auc_macro": fusion_metrics["pr_auc_macro"],
        "ece": fusion_metrics["ece"],
        "per_class": fusion_metrics["per_class"],
        "confusion": fusion_metrics["confusion"],
        "recall_per_class": fusion_metrics["recall_per_class"],
        "aggregation": fusion_metrics["aggregation"],
        "fusion": {
            "head": "HistGradientBoostingClassifier",
            "params": {
                "learning_rate": 0.05,
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 10,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "random_state": 42,
                "max_bins": 255,
            },
            "dropped_constant_val_features": int((~head._met_keep_mask).sum()),
            "input": ["visual_probs_4", "weather"],
            "n_features": int(X_val.shape[1]),
            "stratify_eligible": stratify is not None,
            "stratify_used": False,
            "n_val": len(y_val),
            "classes": list(ICE_TYPE_FOUR_CLASSES),
            "cpu_threads": threads,
        },
        "weather_features": feature_names,
        "frozen_wind_rows": {"val": frozen_val, "test": frozen_test},
        "feature_tag": tag,
        "image_size": size,
        "visual_only": visual_metrics,
        "delta_vs_visual_only": delta,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="视觉概率 + SCUT 微气象晚期融合实验")
    ap.add_argument("--id", default="E10_met")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument(
        "--protocol", default="monitor_holdout", choices=["monitor_holdout", "temporal_holdout"]
    )
    ap.add_argument(
        "--stage", default="p2_frozen", choices=["p1_classical", "p2_frozen", "p3_finetune"]
    )
    ap.add_argument("--feature-tag", default=None, help="必须与 model_config.yaml 一致")
    ap.add_argument("--image-size", type=int, default=None, help="必须与 model_config.yaml 一致")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    model_dir = _resolve_model_dir(cfg, args.stage, args.model_dir)
    mcfg = yaml.safe_load((model_dir / "model_config.yaml").read_text(encoding="utf-8")) or {}
    _validate_overrides(
        mcfg, cfg=cfg, feature_tag=args.feature_tag, image_size=args.image_size
    )
    report = run_fusion(
        cfg=cfg,
        model_dir=model_dir,
        protocol=args.protocol,
        feature_tag=args.feature_tag,
        image_size=args.image_size,
    )
    report["id"] = args.id
    suffix = str(report.pop("report_protocol"))
    out_path = (
        _model_path(args.out)
        if args.out
        else paths.PROJ / "artifacts" / "reports" / f"ice_type_exp_{args.id}_{suffix}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    visual = report["visual_only"]
    delta = report["delta_vs_visual_only"]
    print(
        f"[fusion] {args.id} ({args.protocol}, fit=val) n={report['n_samples']} | "
        f"Macro-F1={report['macro_f1']:.4f} BAcc={report['balanced_accuracy']:.4f} "
        f"Acc={report['accuracy']:.4f} PR-AUC={report['pr_auc_macro']:.4f} "
        f"ECE={report['ece']:.4f}"
    )
    print(f"[fusion] visual-only Macro-F1={visual['macro_f1']:.4f} delta={delta['macro_f1']:+.4f}")
    print(f"[fusion] 写出 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
