"""形状目标与训练 CLI 的定向测试；全部使用合成数据。"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import eval_shape_targets as shape
import train_ice_type as train
from grid_ice_vision.training.ice_type.train_svm import ClassifierTrainConfig

SPLITS = ("train", "val", "test")


def _fake_feature_data() -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(7)
    return {
        split: {
            "X": rng.normal(size=(12, 4)).astype(np.float32),
            "records": [SimpleNamespace(split=split, label=i % 2) for i in range(12)],
        }
        for split in SPLITS
    }


def _patch_shape_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, classifier: str | None = None
) -> tuple[Path, list[str]]:
    out_path = tmp_path / "shape_report.json"
    monkeypatch.setattr(shape, "load_config", lambda _: {"training": {"cpu_threads": 3}})
    monkeypatch.setattr(shape, "assert_no_leakage", lambda _: None)
    monkeypatch.setattr(shape, "load_manifest", lambda _: [])
    monkeypatch.setattr(shape, "load_cached_protocol", lambda *a, **k: _fake_feature_data())
    monkeypatch.setattr(shape, "configure_cpu_threads", lambda _: 3)
    seen_threads: list[int] = []

    @contextmanager
    def fake_threadpool_limits(*, limits: int) -> Iterator[None]:
        seen_threads.append(limits)
        yield

    monkeypatch.setattr(shape, "threadpool_limits", fake_threadpool_limits)
    monkeypatch.setattr(
        shape, "SHAPE_TARGETS", {k: v for k, v in shape.SHAPE_TARGETS.items() if len(v) == 2}
    )
    monkeypatch.setattr(shape, "shape_target_label", lambda rec, target: rec.label)
    used_classifiers: list[str] = []

    def fake_evaluate_target(
        X: dict[str, np.ndarray],
        y: dict[str, np.ndarray],
        classes: tuple[str, ...],
        tcfg: ClassifierTrainConfig,
    ) -> dict[str, Any]:
        used_classifiers.append(tcfg.classifier_type)
        return {
            "n": {sp: len(y[sp]) for sp in SPLITS},
            "test_macro_f1": 0.5,
            "test_balanced_accuracy": 0.5,
            "test_accuracy": 0.5,
            "majority_macro_f1": 0.4,
            "majority_balanced_accuracy": 0.4,
            "majority_accuracy": 0.4,
        }

    monkeypatch.setattr(shape, "evaluate_target", fake_evaluate_target)
    argv = ["--out", str(out_path)]
    if classifier is not None:
        argv += ["--classifier", classifier]
    assert shape.main(argv) == 0
    assert seen_threads == [3]
    return out_path, used_classifiers


def _patch_train(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    cfg: dict[str, Any] = {"data": {"use_roi": False}}
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(train, "load_config", lambda _: cfg)
    monkeypatch.setattr(train, "configure_hf_mirror", lambda *a, **k: None)
    monkeypatch.setattr(train, "configure_torch_cache", lambda: None)
    monkeypatch.setattr(train, "run_training", lambda c, **kwargs: seen.append(c) or {})
    return seen


def test_shape_targets_default_per_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_path, used_classifiers = _patch_shape_inputs(tmp_path, monkeypatch)
    report = json.loads(out_path.read_text(encoding="utf-8"))
    expected = {
        target: "logistic" if target in shape.LOGISTIC_TARGETS else "svm_rbf"
        for target in shape.SHAPE_TARGETS
        if len(shape.SHAPE_TARGETS[target]) == 2
    }
    assert report["classifier"] == "per_target"
    assert {target: entry["classifier"] for target, entry in report["results"].items()} == expected
    assert used_classifiers == list(expected.values())


def test_shape_targets_explicit_classifier_is_diagnostic_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_path, used_classifiers = _patch_shape_inputs(tmp_path, monkeypatch, classifier="svm_linear")
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert all(entry["classifier"] == "svm_linear" for entry in report["results"].values())
    assert used_classifiers == ["svm_linear"] * len(shape.SHAPE_TARGETS)


def test_shape_targets_reject_missing_middle_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shape, "load_config", lambda _: {"training": {"cpu_threads": 1}})
    monkeypatch.setattr(shape, "assert_no_leakage", lambda _: None)
    monkeypatch.setattr(shape, "load_manifest", lambda _: [])
    monkeypatch.setattr(shape, "configure_cpu_threads", lambda _: 1)
    records = [SimpleNamespace(split=sp, label=i % 2 * 2) for sp in SPLITS for i in range(12)]
    feats = {
        sp: {
            "X": np.ones((12, 4), dtype=np.float32),
            "records": [r for r in records if r.split == sp],
        }
        for sp in SPLITS
    }
    monkeypatch.setattr(shape, "load_cached_protocol", lambda *a, **k: feats)
    monkeypatch.setattr(shape, "shape_target_label", lambda rec, target: rec.label)
    with pytest.raises(ValueError, match="类别编号有缺口"):
        shape.main(["--out", str(tmp_path / "unused.json")])


def test_evaluate_target_rejects_label_out_of_range() -> None:
    y = {sp: np.array([0, 1, 3]) for sp in SPLITS}
    X = {sp: np.ones((3, 2), dtype=np.float32) for sp in SPLITS}
    with pytest.raises(ValueError, match="编号越界"):
        shape.evaluate_target(X, y, ("a", "b"), ClassifierTrainConfig())


def test_shape_targets_reject_nonpositive_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shape, "load_config", lambda _: {"training": {"cpu_threads": 0}})
    with pytest.raises(ValueError, match="cpu_threads"):
        shape.main(["--out", str(tmp_path / "unused.json")])


@pytest.mark.parametrize("view_mode", ["roi", "dual"])
def test_train_view_mode_enables_roi(view_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch_train(monkeypatch)
    assert train.main(["--view-mode", view_mode]) == 0
    assert seen[0]["data"]["use_roi"] is True
    assert seen[0]["data"]["view_mode"] == view_mode


def test_train_full_view_does_not_enable_roi(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch_train(monkeypatch)
    assert train.main(["--view-mode", "full"]) == 0
    assert seen[0]["data"]["use_roi"] is False
    assert seen[0]["data"]["view_mode"] == "full"


def test_train_use_roi_defaults_to_dual(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _patch_train(monkeypatch)
    assert train.main(["--use-roi"]) == 0
    assert seen[0]["data"]["use_roi"] is True
    assert seen[0]["data"]["view_mode"] == "dual"
