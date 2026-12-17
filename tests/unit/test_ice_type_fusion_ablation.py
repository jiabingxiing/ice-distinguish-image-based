"""Unit tests for the SCUT weather/fusion baselines without real data downloads."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_ice_type_fusion_ablation.py"
CLASS_NAMES = ("glaze", "rime", "wet_snow", "mixed")


class FakeRecord:
    """Small manifest record used by the isolated unit tests."""

    def __init__(
        self,
        *,
        image_id: str,
        split: str,
        labels: dict[str, Any],
        group: str,
        is_synthetic: bool = False,
    ) -> None:
        self.image_id = image_id
        self.split = split
        self.labels = labels
        self.group = group
        self.is_synthetic = is_synthetic

    @property
    def group_key(self) -> str:
        return self.group


class FakeXGBClassifier:
    """Record fit inputs and return deterministic validation predictions."""

    instances: ClassVar[list[FakeXGBClassifier]] = []

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.classes_ = np.arange(len(CLASS_NAMES), dtype=np.int64)
        self.fit_x: np.ndarray | None = None
        self.fit_y: np.ndarray | None = None
        type(self).instances.append(self)

    def fit(self, features: np.ndarray, targets: np.ndarray) -> FakeXGBClassifier:
        self.fit_x = np.asarray(features).copy()
        self.fit_y = np.asarray(targets).copy()
        self.classes_ = np.unique(targets)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        predicted = np.full(len(features), int(self.params["max_depth"]) % len(CLASS_NAMES))
        probs = np.zeros((len(features), len(CLASS_NAMES)), dtype=np.float64)
        probs[np.arange(len(features)), predicted] = 1.0
        return probs


class FakeHGBClassifier:
    """Record the late-fusion fit split size."""

    instances: ClassVar[list[FakeHGBClassifier]] = []

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.classes_ = np.arange(len(CLASS_NAMES), dtype=np.int64)
        self.fit_rows = 0
        type(self).instances.append(self)

    def fit(self, features: np.ndarray, targets: np.ndarray) -> FakeHGBClassifier:
        self.fit_rows = len(features)
        self.classes_ = np.unique(targets)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(features), len(CLASS_NAMES)), dtype=np.float64)
        probs[:, 0] = 1.0
        return probs


def _fake_load_manifest(path: Path) -> list[FakeRecord]:
    return [FakeRecord(**json.loads(line)) for line in path.read_text().splitlines() if line]


def _fake_assert_no_leakage(records: list[FakeRecord]) -> None:
    seen: dict[str, str] = {}
    for record in records:
        previous = seen.setdefault(record.group_key, record.split)
        if previous != record.split:
            raise AssertionError(f"数据泄漏: {record.group_key}")
        if record.split == "test" and record.is_synthetic:
            raise AssertionError("测试集含合成数据")


def _fake_sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_metrics(probs: np.ndarray, targets: np.ndarray, **_: Any) -> dict[str, Any]:
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    predicted = probs.argmax(axis=1)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(confusion, (targets, predicted), 1)
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    recalls: list[float] = []
    for index, name in enumerate(CLASS_NAMES):
        tp = float(confusion[index, index])
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        recall = tp / support if support else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        recalls.append(recall)
        f1_values.append(f1)
    return {
        "n_samples": len(targets),
        "accuracy": round(float((predicted == targets).mean()), 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1_values)), 4),
        "per_class": per_class,
        "confusion": {"matrix": confusion.tolist(), "class_names": list(CLASS_NAMES)},
    }


def _module(name: str, *, package: bool = False) -> ModuleType:
    module = ModuleType(name)
    if package:
        module.__path__ = []
    return module


def _load_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[ModuleType, Path]:
    project = tmp_path / "project"
    grid = _module("grid_ice_vision", package=True)
    common = _module("grid_ice_vision.common", package=True)
    data = _module("grid_ice_vision.data", package=True)
    evaluation = _module("grid_ice_vision.evaluation", package=True)
    paths = _module("grid_ice_vision.common.paths")
    constants = _module("grid_ice_vision.common.constants")
    manifest = _module("grid_ice_vision.data.manifest")
    ice_type = _module("grid_ice_vision.evaluation.ice_type")
    sklearn = _module("sklearn", package=True)
    ensemble = _module("sklearn.ensemble")
    xgboost = _module("xgboost")

    paths.PROJ = project
    constants.ICE_TYPE_FOUR_CLASSES = CLASS_NAMES
    manifest.ManifestRecord = FakeRecord
    manifest.load_manifest = _fake_load_manifest
    manifest.assert_no_leakage = _fake_assert_no_leakage
    manifest.sha256_file = _fake_sha256_file
    ice_type.compute_ice_type_metrics = _fake_metrics
    ensemble.HistGradientBoostingClassifier = FakeHGBClassifier
    xgboost.XGBClassifier = FakeXGBClassifier
    common.paths = paths
    data.manifest = manifest
    evaluation.ice_type = ice_type

    replacements = {
        "grid_ice_vision": grid,
        "grid_ice_vision.common": common,
        "grid_ice_vision.common.paths": paths,
        "grid_ice_vision.common.constants": constants,
        "grid_ice_vision.data": data,
        "grid_ice_vision.data.manifest": manifest,
        "grid_ice_vision.evaluation": evaluation,
        "grid_ice_vision.evaluation.ice_type": ice_type,
        "sklearn": sklearn,
        "sklearn.ensemble": ensemble,
        "xgboost": xgboost,
    }
    old_path = sys.path[:]
    with monkeypatch.context() as context:
        for name, module in replacements.items():
            context.setitem(sys.modules, name, module)
        context.delitem(sys.modules, "grid_ice_vision.data.weather_features", raising=False)
        spec = importlib.util.spec_from_file_location("fusion_ablation_under_test", SCRIPT_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载基线脚本")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
    sys.path[:] = old_path
    return script, project


def _write_manifest(
    project: Path,
    task: str,
    *,
    extreme_weather: bool = False,
    leak: bool = False,
) -> Path:
    filename = "scut_ice_type_met_v1.jsonl" if task == "met" else "scut_ice_type_future6h_v1.jsonl"
    path = project / "data" / "manifests" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        for index in range(8):
            label = index % len(CLASS_NAMES)
            values = [float(label * 10 + column) for column in range(27)]
            if extreme_weather and split != "train":
                values = [value + 1_000_000.0 for value in values]
            labels: dict[str, Any] = {
                "weather_values": values,
                "weather_mask": [True] * 27,
                "ice_type": CLASS_NAMES[label],
            }
            if task == "future6h":
                source = label if index % 2 == 0 else (label + 1) % len(CLASS_NAMES)
                labels["ice_type"] = CLASS_NAMES[source]
                labels["target_ice_type"] = CLASS_NAMES[label]
            group = f"{split}-{index // 2}"
            if leak and split == "val" and index == 0:
                group = "train-0"
            rows.append(
                {
                    "image_id": f"{split}-{index}",
                    "split": split,
                    "labels": labels,
                    "group": group,
                }
            )
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_xgboost_normalizer_is_fit_on_train_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script, project = _load_script(monkeypatch, tmp_path)
    manifest_path = _write_manifest(project, "met", extreme_weather=True)
    FakeXGBClassifier.instances.clear()

    report = script.run_baseline(task="met", manifest_path=manifest_path, n_trials=30)

    assert len(FakeXGBClassifier.instances) == 30
    train_records = [
        record for record in _fake_load_manifest(manifest_path) if record.split == "train"
    ]
    train_values, train_mask = script._weather_arrays(train_records)
    expected_normalized = (
        script.TrainOnlyWeatherNormalizer()
        .fit(train_values, train_mask)
        .transform(train_values, train_mask)
    )
    expected = np.hstack([expected_normalized, train_mask.astype(np.float32)])
    fitted = FakeXGBClassifier.instances[0].fit_x
    assert fitted is not None
    assert fitted.shape == (8, 54)
    assert np.allclose(fitted, expected)
    assert report["normalizer"]["fit_split"] == "train"


def test_future_persistence_and_report_structure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script, project = _load_script(monkeypatch, tmp_path)
    manifest_path = _write_manifest(project, "future6h")
    FakeXGBClassifier.instances.clear()

    assert script.main(["--task", "future6h", "--n-trials", "30", "--seed", "7"]) == 0

    output_path = project / "artifacts" / "reports" / "ice_type_fusion_baselines_future6h.json"
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["task"] == "future6h"
    assert report["data_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert report["n_samples"] == {"total": 24, "train": 8, "val": 8, "test": 8}
    assert report["feature_count"] == 54
    assert report["weather_feature_count"] == 27
    assert report["mask_feature_count"] == 27
    assert report["fit_split"] == "train"
    assert report["selection_split"] == "val"
    assert len(report["search"]["trial_results"]) == 30
    assert 3 <= report["params"]["max_depth"] <= 10
    assert 1 <= report["params"]["min_child_weight"] <= 6
    assert 20 <= report["params"]["n_estimators"] <= 500
    assert {
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "per_class",
        "confusion",
    } <= set(report["metrics"])
    assert len(report["metrics"]["recall_per_class"]) == 4
    assert report["persistence"]["metrics"]["accuracy"] == 0.5
    assert report["visual_fusion"]["enabled"] is False
    assert report["visual_fusion"]["status"] == "skipped"


def test_visual_late_fusion_fits_on_val_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script, project = _load_script(monkeypatch, tmp_path)
    manifest_path = _write_manifest(project, "met")
    records = _fake_load_manifest(manifest_path)
    visual_path = project / "artifacts" / "visual_probs.jsonl"
    visual_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.split not in {"val", "test"}:
            continue
        label = CLASS_NAMES.index(record.labels["ice_type"])
        probs = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        probs[label] = 1.0
        rows.append(
            {
                "image_id": record.image_id,
                "split": record.split,
                "visual_probs": probs.tolist(),
            }
        )
    visual_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    FakeHGBClassifier.instances.clear()

    report = script.run_baseline(
        task="met",
        manifest_path=manifest_path,
        n_trials=30,
        visual_probs_path=visual_path,
    )

    fusion = report["visual_fusion"]
    assert fusion["enabled"] is True
    assert fusion["status"] == "completed"
    assert fusion["fit_split"] == "val"
    assert fusion["n_features"] == 31
    assert fusion["alignment"] == "image_id"
    assert len(FakeHGBClassifier.instances) == 1
    assert FakeHGBClassifier.instances[0].fit_rows == 8
    assert {"metrics", "visual_only_metrics", "delta_vs_visual_only"} <= set(fusion)


def test_cross_split_group_is_rejected_before_training(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script, project = _load_script(monkeypatch, tmp_path)
    manifest_path = _write_manifest(project, "met", leak=True)
    FakeXGBClassifier.instances.clear()

    with pytest.raises(AssertionError, match="数据泄漏"):
        script.run_baseline(task="met", manifest_path=manifest_path, n_trials=30)

    assert FakeXGBClassifier.instances == []
