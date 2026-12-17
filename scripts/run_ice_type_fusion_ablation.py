"""Run pure-weather and optional late-fusion baselines for SCUT ice type.

The weather XGBoost baseline always fits its normalizer on ``train`` only.  The
validation split selects hyperparameters, and the test split is touched once,
after selection.  The optional visual late fusion follows ``exp_met_fusion.py``:
a histogram gradient boosting head is fitted on validation probabilities and
raw weather values, then evaluated on test.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import (
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
)
from grid_ice_vision.evaluation.ice_type import compute_ice_type_metrics

try:
    from grid_ice_vision.data.weather_features import WeatherNormalizer
except ImportError:
    WeatherNormalizer = None


WEATHER_FEATURE_COUNT = 27
MASK_FEATURE_COUNT = 27
INPUT_FEATURE_COUNT = WEATHER_FEATURE_COUNT + MASK_FEATURE_COUNT
MANIFESTS: dict[str, str] = {
    "met": "data/manifests/scut_ice_type_met_v1.jsonl",
    "future6h": "data/manifests/scut_ice_type_future6h_v1.jsonl",
}
PARAMETER_SPACE: dict[str, tuple[float, float]] = {
    "max_depth": (3, 10),
    "min_child_weight": (1, 6),
    "gamma": (0.0, 0.5),
    "subsample": (0.75, 0.9),
    "colsample_bytree": (0.75, 0.9),
    "n_estimators": (20, 500),
}
FIXED_XGB_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": len(ICE_TYPE_FOUR_CLASSES),
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "reg_lambda": 1.0,
}
FUSION_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 10,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "max_bins": 255,
}


class TrainOnlyWeatherNormalizer:
    """Train-only median/IQR/std normalizer used when the data module is absent.

    Statistics use finite values with ``mask=True`` only.  Values are clipped to
    the training interval ``[Q1 - 3*IQR, Q3 + 3*IQR]`` before the standard
    deviation is computed.  This matches the data-pipeline normalizer contract.
    """

    def __init__(self) -> None:
        self.fitted = False
        self.median_: np.ndarray | None = None
        self.lower_: np.ndarray | None = None
        self.upper_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, values: np.ndarray, mask: np.ndarray) -> TrainOnlyWeatherNormalizer:
        """Fit robust statistics from one training split."""
        values = np.asarray(values, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        self._validate_shapes(values, mask)
        n_features = values.shape[1]
        median = np.zeros(n_features, dtype=np.float64)
        lower = np.zeros(n_features, dtype=np.float64)
        upper = np.zeros(n_features, dtype=np.float64)
        scale = np.ones(n_features, dtype=np.float64)
        for column in range(n_features):
            observed = values[mask[:, column] & np.isfinite(values[:, column]), column]
            if observed.size == 0:
                continue
            q1, center, q3 = np.percentile(observed, [25.0, 50.0, 75.0])
            iqr = float(q3 - q1)
            low = float(q1 - 3.0 * iqr)
            high = float(q3 + 3.0 * iqr)
            clipped = np.clip(observed, low, high)
            std = float(clipped.std())
            median[column] = center
            lower[column] = low
            upper[column] = high
            scale[column] = std if std > 1e-6 else 1.0
        self.median_ = median
        self.lower_ = lower
        self.upper_ = upper
        self.scale_ = scale
        self.fitted = True
        return self

    def transform(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Transform values without changing the fitted statistics."""
        if not self.fitted or self.median_ is None:
            raise RuntimeError("WeatherNormalizer 尚未 fit")
        values = np.asarray(values, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        self._validate_shapes(values, mask)
        if self.lower_ is None or self.upper_ is None or self.scale_ is None:
            raise RuntimeError("WeatherNormalizer 状态不完整")
        filled = np.where(mask & np.isfinite(values), values, self.median_)
        clipped = np.clip(filled, self.lower_, self.upper_)
        return ((clipped - self.median_) / self.scale_).astype(np.float32)

    @staticmethod
    def _validate_shapes(values: np.ndarray, mask: np.ndarray) -> None:
        if values.ndim != 2 or mask.shape != values.shape:
            raise ValueError("weather values/mask 必须同形状二维数组")
        if values.shape[1] != WEATHER_FEATURE_COUNT:
            raise ValueError(f"weather 特征数必须为 {WEATHER_FEATURE_COUNT}")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else paths.PROJ / path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(paths.PROJ.resolve()).as_posix()
    except ValueError:
        return str(path)


def _weather_arrays(records: Sequence[ManifestRecord]) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        raise ValueError("manifest 划分不能为空")
    try:
        values = np.asarray(
            [record.labels["weather_values"] for record in records], dtype=np.float64
        )
        mask = np.asarray([record.labels["weather_mask"] for record in records], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(f"manifest labels 缺少天气字段: {exc}") from exc
    expected = (len(records), WEATHER_FEATURE_COUNT)
    if values.shape != expected or mask.shape != expected:
        raise ValueError(f"weather values/mask 形状必须为 {expected}")
    if not np.isin(mask, [0.0, 1.0]).all():
        raise ValueError("weather_mask 只能包含 0/1 或布尔值")
    return values, mask.astype(bool)


def _ice_type_index(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"非法 ice_type: {value!r}")
    if isinstance(value, (int, np.integer)):
        index = int(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in ICE_TYPE_FOUR_CLASSES:
            return ICE_TYPE_FOUR_CLASSES.index(text)
        try:
            index = int(text)
        except ValueError as exc:
            raise ValueError(f"未知 ice_type: {value!r}") from exc
    else:
        raise TypeError(f"非法 ice_type: {value!r}")
    if not 0 <= index < len(ICE_TYPE_FOUR_CLASSES):
        raise ValueError(f"ice_type 索引越界: {value!r}")
    return index


def _targets(records: Sequence[ManifestRecord], task: str) -> np.ndarray:
    field = "target_ice_type" if task == "future6h" else "ice_type"
    try:
        return np.asarray(
            [_ice_type_index(record.labels[field]) for record in records],
            dtype=np.int64,
        )
    except KeyError as exc:
        raise ValueError(f"manifest labels 缺少 {field}") from exc


def _persistence_sources(records: Sequence[ManifestRecord]) -> np.ndarray:
    values: list[int] = []
    for record in records:
        labels = record.labels
        value = labels.get("source_ice_type", labels.get("ice_type"))
        if value is None:
            raise ValueError(f"{record.image_id}: future 清单缺少源图 ice_type")
        values.append(_ice_type_index(value))
    return np.asarray(values, dtype=np.int64)


def _new_normalizer() -> tuple[Any, str]:
    if WeatherNormalizer is not None:
        return (
            WeatherNormalizer(),
            "grid_ice_vision.data.weather_features.WeatherNormalizer",
        )
    return TrainOnlyWeatherNormalizer(), "builtin_train_only_median_iqr_std"


def _sample_parameters(seed: int, n_trials: int) -> list[dict[str, int | float]]:
    rng = np.random.default_rng(seed)
    trials: list[dict[str, int | float]] = []
    for _ in range(n_trials):
        trials.append(
            {
                "max_depth": int(rng.integers(3, 11)),
                "min_child_weight": int(rng.integers(1, 7)),
                "gamma": float(rng.uniform(0.0, 0.5)),
                "subsample": float(rng.uniform(0.75, 0.9)),
                "colsample_bytree": float(rng.uniform(0.75, 0.9)),
                "n_estimators": int(rng.integers(20, 501)),
            }
        )
    return trials


def _aligned_proba(model: Any, features: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1])), dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != len(classes):
        raise ValueError("模型 predict_proba 输出与 classes_ 不一致")
    aligned = np.zeros((len(features), len(ICE_TYPE_FOUR_CLASSES)), dtype=np.float64)
    for column, label in enumerate(classes):
        if not 0 <= int(label) < aligned.shape[1]:
            raise ValueError(f"模型类别越界: {label}")
        aligned[:, int(label)] = raw[:, column]
    return aligned


def _metrics(probs: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    report = compute_ice_type_metrics(probs, targets)
    report["recall_per_class"] = [
        float(report["per_class"][name]["recall"]) for name in ICE_TYPE_FOUR_CLASSES
    ]
    return report


def _fit_best_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    n_trials: int,
) -> tuple[Any, dict[str, Any], int, dict[str, Any], list[dict[str, Any]]]:
    best_model: Any = None
    best_params: dict[str, Any] = {}
    best_trial = -1
    best_val: dict[str, Any] = {}
    best_score = (-1.0, -1.0)
    trial_results: list[dict[str, Any]] = []
    for trial_index, sampled in enumerate(_sample_parameters(seed, n_trials)):
        params = {**FIXED_XGB_PARAMS, **sampled, "random_state": seed}
        model = XGBClassifier(**params)
        model.fit(x_train, y_train)
        val_metrics = _metrics(_aligned_proba(model, x_val), y_val)
        score = (
            float(val_metrics["macro_f1"]),
            float(val_metrics["balanced_accuracy"]),
        )
        trial_results.append({"trial": trial_index, "params": params, "val_metrics": val_metrics})
        if score > best_score:
            best_model = model
            best_params = params
            best_trial = trial_index
            best_val = val_metrics
            best_score = score
    if best_model is None:
        raise RuntimeError("随机搜索未产生模型")
    return best_model, best_params, best_trial, best_val, trial_results


def _validate_visual_probs(values: Any, expected_rows: int) -> np.ndarray:
    probs = np.asarray(values, dtype=np.float64)
    if probs.shape != (expected_rows, len(ICE_TYPE_FOUR_CLASSES)):
        raise ValueError(f"visual_probs 形状必须为 {(expected_rows, len(ICE_TYPE_FOUR_CLASSES))}")
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("visual_probs 必须为有限非负概率")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("visual_probs 每行之和必须为 1")
    return probs


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _load_visual_jsonl(
    path: Path, records_by_split: dict[str, list[ManifestRecord]]
) -> tuple[dict[str, np.ndarray], str]:
    expected = {
        record.image_id: split for split in ("val", "test") for record in records_by_split[split]
    }
    rows: dict[str, tuple[str, np.ndarray]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        image_id = str(row["image_id"])
        split = str(row["split"]).lower()
        if image_id in rows:
            raise ValueError(f"visual JSONL image_id 重复: {image_id}")
        probs = row.get("visual_probs", row.get("probs"))
        if probs is None:
            raise ValueError(f"visual JSONL 第 {line_number} 行缺少 visual_probs")
        rows[image_id] = (split, probs)
    if set(rows) != set(expected):
        missing = sorted(set(expected) - set(rows))
        extra = sorted(set(rows) - set(expected))
        raise ValueError(f"visual JSONL 与 val/test 清单不一致; missing={missing}, extra={extra}")
    output: dict[str, list[np.ndarray]] = {"val": [], "test": []}
    for split in ("val", "test"):
        split_records = records_by_split[split]
        for record in split_records:
            row_split, probs = rows[record.image_id]
            if row_split != split:
                raise ValueError(f"{record.image_id}: visual split 与清单不一致")
            output[split].append(probs)
    return {
        split: _validate_visual_probs(output[split], len(records_by_split[split]))
        for split in ("val", "test")
    }, "image_id"


def _load_visual_npz(
    path: Path, records_by_split: dict[str, list[ManifestRecord]]
) -> tuple[dict[str, np.ndarray], str]:
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        output: dict[str, np.ndarray] = {}
        alignment = "image_id"
        if {"probs", "splits", "image_ids"} <= keys or {
            "visual_probs",
            "splits",
            "image_ids",
        } <= keys:
            probs_key = "probs" if "probs" in keys else "visual_probs"
            by_id: dict[str, tuple[str, Any]] = {}
            for image_id, split, probs in zip(
                data["image_ids"], data["splits"], data[probs_key], strict=True
            ):
                key = _text(image_id)
                if key in by_id:
                    raise ValueError(f"visual NPZ image_id 重复: {key}")
                by_id[key] = (_text(split).lower(), probs)
            expected = {
                record.image_id: split
                for split in ("val", "test")
                for record in records_by_split[split]
            }
            if set(by_id) != set(expected):
                raise ValueError("visual NPZ image_ids 与 val/test 清单不一致")
            for split in ("val", "test"):
                selected: list[Any] = []
                for record in records_by_split[split]:
                    row_split, probs = by_id[record.image_id]
                    if row_split != split:
                        raise ValueError(f"{record.image_id}: visual split 与清单不一致")
                    selected.append(probs)
                output[split] = _validate_visual_probs(selected, len(records_by_split[split]))
        elif {"val_probs", "test_probs"} <= keys or {
            "val_visual_probs",
            "test_visual_probs",
        } <= keys:
            alignment = "row_order"
            for split in ("val", "test"):
                key = f"{split}_probs" if f"{split}_probs" in keys else f"{split}_visual_probs"
                ids_key = f"{split}_ids"
                if ids_key in keys:
                    ids = [_text(value) for value in data[ids_key]]
                    expected_ids = [record.image_id for record in records_by_split[split]]
                    if ids != expected_ids:
                        raise ValueError(f"visual NPZ {ids_key} 与清单顺序不一致")
                    alignment = "image_id"
                output[split] = _validate_visual_probs(data[key], len(records_by_split[split]))
        else:
            raise ValueError("visual NPZ 需要 probs/splits/image_ids 或 val_probs/test_probs 数组")
    return output, alignment


def _load_visual_probs(
    path: Path, records_by_split: dict[str, list[ManifestRecord]]
) -> tuple[dict[str, np.ndarray], str, str]:
    if path.suffix.lower() == ".jsonl":
        probs, alignment = _load_visual_jsonl(path, records_by_split)
        return probs, "jsonl", alignment
    if path.suffix.lower() == ".npz":
        probs, alignment = _load_visual_npz(path, records_by_split)
        return probs, "npz", alignment
    raise ValueError("--visual-probs 仅支持 .jsonl 或 .npz")


def _late_fusion(
    visual_probs: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    *,
    seed: int,
) -> dict[str, Any]:
    x_val = np.hstack([visual_probs["val"], weather["val"]])
    x_test = np.hstack([visual_probs["test"], weather["test"]])
    head = HistGradientBoostingClassifier(**FUSION_PARAMS, random_state=seed)
    head.fit(x_val, targets["val"])
    fusion_metrics = _metrics(_aligned_proba(head, x_test), targets["test"])
    visual_metrics = _metrics(visual_probs["test"], targets["test"])
    delta = {
        name: round(float(fusion_metrics[name] - visual_metrics[name]), 4)
        for name in ("macro_f1", "balanced_accuracy", "accuracy")
    }
    return {
        "head": "HistGradientBoostingClassifier",
        "fit_split": "val",
        "input": ["visual_probs_4", "weather_values_27"],
        "n_features": int(x_val.shape[1]),
        "params": {**FUSION_PARAMS, "random_state": seed},
        "metrics": fusion_metrics,
        "visual_only_metrics": visual_metrics,
        "delta_vs_visual_only": delta,
    }


def run_baseline(
    *,
    task: str,
    manifest_path: Path,
    seed: int = 42,
    n_trials: int = 40,
    visual_probs_path: Path | None = None,
) -> dict[str, Any]:
    """Run one baseline task and return a JSON-serializable report."""
    if task not in MANIFESTS:
        raise ValueError(f"未知 task: {task}")
    if not 30 <= n_trials <= 50:
        raise ValueError("n_trials 必须在 30..50 之间")
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    by_split: dict[str, list[ManifestRecord]] = {
        split: [record for record in records if record.split == split]
        for split in ("train", "val", "test")
    }
    if any(not split_records for split_records in by_split.values()):
        raise ValueError("manifest 必须包含非空 train/val/test 划分")
    weather: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for split, split_records in by_split.items():
        weather[split], masks[split] = _weather_arrays(split_records)
    targets = {split: _targets(split_records, task) for split, split_records in by_split.items()}

    normalizer, normalizer_name = _new_normalizer()
    normalizer.fit(weather["train"], masks["train"])
    normalized = {split: normalizer.transform(weather[split], masks[split]) for split in by_split}
    features = {
        split: np.hstack([normalized[split], masks[split].astype(np.float32)]) for split in by_split
    }
    model, params, best_trial, val_metrics, trial_results = _fit_best_xgboost(
        features["train"],
        targets["train"],
        features["val"],
        targets["val"],
        seed=seed,
        n_trials=n_trials,
    )
    test_metrics = _metrics(_aligned_proba(model, features["test"]), targets["test"])

    persistence: dict[str, Any] | None = None
    if task == "future6h":
        source = _persistence_sources(by_split["test"])
        persistence_probs = np.zeros((len(source), len(ICE_TYPE_FOUR_CLASSES)), dtype=np.float64)
        persistence_probs[np.arange(len(source)), source] = 1.0
        persistence = {
            "description": "source ice_type copied directly to target ice_type",
            "metrics": _metrics(persistence_probs, targets["test"]),
        }

    if visual_probs_path is None:
        visual_fusion: dict[str, Any] = {
            "enabled": False,
            "status": "skipped",
            "reason": "--visual-probs not provided",
        }
    else:
        visual_probs, visual_format, alignment = _load_visual_probs(visual_probs_path, by_split)
        fusion_weather = {
            split: np.where(np.isfinite(weather[split]), weather[split], np.nan)
            for split in ("val", "test")
        }
        visual_fusion = {
            "enabled": True,
            "status": "completed",
            "path": _display_path(visual_probs_path),
            "sha256": sha256_file(visual_probs_path),
            "format": visual_format,
            "alignment": alignment,
            **_late_fusion(visual_probs, fusion_weather, targets, seed=seed),
        }

    return {
        "schema_version": "1.0",
        "task": task,
        "data_sha256": sha256_file(manifest_path),
        "manifest": _display_path(manifest_path),
        "class_names": list(ICE_TYPE_FOUR_CLASSES),
        "n_samples": {
            "total": len(records),
            **{split: len(split_records) for split, split_records in by_split.items()},
        },
        "feature_count": INPUT_FEATURE_COUNT,
        "weather_feature_count": WEATHER_FEATURE_COUNT,
        "mask_feature_count": MASK_FEATURE_COUNT,
        "normalizer": {"name": normalizer_name, "fit_split": "train"},
        "search": {
            "method": "random",
            "seed": seed,
            "n_trials": n_trials,
            "selection_metric": "macro_f1",
            "parameter_space": {name: list(bounds) for name, bounds in PARAMETER_SPACE.items()},
            "best_trial": best_trial,
            "val_metrics": val_metrics,
            "trial_results": trial_results,
        },
        "params": params,
        "fit_split": "train",
        "selection_split": "val",
        "metrics": test_metrics,
        "persistence": persistence,
        "visual_fusion": visual_fusion,
    }


def _trial_count(value: str) -> int:
    count = int(value)
    if not 30 <= count <= 50:
        raise argparse.ArgumentTypeError("必须在 30..50 之间")
    return count


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="SCUT 冰类型气象与晚期融合基线")
    parser.add_argument("--task", choices=sorted(MANIFESTS), default="met")
    parser.add_argument("--manifest", default=None, help="覆盖默认 manifest 路径")
    parser.add_argument("--visual-probs", default=None, help="可选 visual probs JSONL/NPZ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=_trial_count, default=40)
    args = parser.parse_args(argv)

    manifest_path = _resolve_path(args.manifest or MANIFESTS[args.task])
    visual_path = _resolve_path(args.visual_probs) if args.visual_probs else None
    report = run_baseline(
        task=args.task,
        manifest_path=manifest_path,
        seed=args.seed,
        n_trials=args.n_trials,
        visual_probs_path=visual_path,
    )
    output_path = (
        paths.PROJ / "artifacts" / "reports" / (f"ice_type_fusion_baselines_{args.task}.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[baseline] task={args.task} n={report['n_samples']['total']} "
        f"Macro-F1={report['metrics']['macro_f1']:.4f} "
        f"BAcc={report['metrics']['balanced_accuracy']:.4f} "
        f"Acc={report['metrics']['accuracy']:.4f}"
    )
    print(f"[baseline] 写出 {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
