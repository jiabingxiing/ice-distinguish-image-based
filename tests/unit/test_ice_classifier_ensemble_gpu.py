from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from scripts import evaluate_ice_classifier_ensemble_gpu as ensemble

CLASSES = ["glaze", "rime", "mixed"]
MANIFEST_SHA256 = "a" * 64


def _metadata(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "target": "ice_type",
        "classes": list(CLASSES),
        "protocol": "monitor_holdout",
        "manifest_sha256": MANIFEST_SHA256,
        "image_size": 224,
        "pool": "gap",
        "sam_mode": "original",
        "backbone": "vit_small_patch14_dinov2.lvd142m",
        "feature_dim": 384,
    }
    values.update(overrides)
    return values


def _write_member(
    root: Path,
    name: str,
    *,
    split: str = "val",
    image_ids: list[str] | None = None,
    labels: list[int] | None = None,
    logits: list[list[float]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    model_dir = root / name
    model_dir.mkdir(parents=True)
    config = _metadata() if metadata is None else metadata
    (model_dir / "model_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    ids = ["a", "b", "c"] if image_ids is None else image_ids
    targets = [0, 1, 2] if labels is None else labels
    scores = (
        logits
        if logits is not None
        else [
            [2.0 if class_idx == label else 0.0 for class_idx in range(len(CLASSES))]
            for label in targets
        ]
    )
    np.savez(
        model_dir / f"logits_{config['protocol']}_{split}.npz",
        image_ids=np.asarray(ids, dtype=str),
        labels=np.asarray(targets, dtype=np.int64),
        logits=np.asarray(scores, dtype=np.float32),
    )
    return model_dir


def _argv(model_dirs: list[Path], out: Path, split: str, *flags: str) -> list[str]:
    return [
        "--config",
        "configs/train/ice_classifier_gpu.yaml",
        "--model-dirs",
        *(str(model_dir) for model_dir in model_dirs),
        "--split",
        split,
        "--out",
        str(out),
        *flags,
    ]


def test_probability_average_and_log_conversion_are_stable() -> None:
    member_a = np.asarray([[2.0, 0.0, -2.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    member_b = np.asarray([[0.0, 2.0, -2.0], [1.0, -1.0, 0.0]], dtype=np.float32)

    probabilities = ensemble.average_probabilities([member_a, member_b])
    logits = ensemble.ensemble_logits([member_a, member_b])

    expected = np.stack(
        [
            np.exp(member_a.astype(np.float64) - member_a.max(axis=1, keepdims=True)),
            np.exp(member_b.astype(np.float64) - member_b.max(axis=1, keepdims=True)),
        ]
    )
    expected /= expected.sum(axis=2, keepdims=True)
    np.testing.assert_allclose(probabilities, expected.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.exp(logits), probabilities, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.exp(logits).sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    extreme = np.asarray([[1000.0, 0.0, -1000.0]], dtype=np.float32)
    extreme_logits = ensemble.ensemble_logits([extreme, extreme])
    assert np.isfinite(extreme_logits).all()
    np.testing.assert_allclose(extreme_logits, [[0.0, -1000.0, -2000.0]])


def test_image_ids_are_aligned_before_probability_average(tmp_path: Path) -> None:
    first = _write_member(
        tmp_path,
        "first",
        image_ids=["a", "b", "c"],
        labels=[0, 1, 2],
        logits=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
    )
    second = _write_member(
        tmp_path,
        "second",
        image_ids=["c", "a", "b"],
        labels=[2, 0, 1],
        logits=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    _, members = ensemble.load_ensemble_members([first, second], split="val")
    image_ids, labels, aligned = ensemble.align_members(members)

    assert image_ids.tolist() == ["a", "b", "c"]
    assert labels.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(aligned[1], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    logits = ensemble.ensemble_logits(aligned)
    assert logits.argmax(axis=1).tolist() == [0, 1, 2]


def test_duplicate_image_ids_are_rejected(tmp_path: Path) -> None:
    first = _write_member(tmp_path, "first")
    second = _write_member(tmp_path, "second", image_ids=["a", "a", "c"], labels=[0, 0, 2])

    with pytest.raises(ValueError, match="重复"):
        ensemble.load_ensemble_members([first, second], split="val")


@pytest.mark.parametrize(
    ("image_ids", "labels", "message"),
    [
        (["a", "b"], [0, 1], "缺失"),
        (["a", "b", "c", "d"], [0, 1, 2, 0], "多余"),
    ],
)
def test_missing_or_extra_image_ids_are_rejected(
    tmp_path: Path, image_ids: list[str], labels: list[int], message: str
) -> None:
    first = _write_member(tmp_path, "first")
    second = _write_member(tmp_path, "second", image_ids=image_ids, labels=labels)

    _, members = ensemble.load_ensemble_members([first, second], split="val")
    with pytest.raises(ValueError, match=message):
        ensemble.align_members(members)


def test_label_mismatch_is_rejected_after_alignment(tmp_path: Path) -> None:
    first = _write_member(tmp_path, "first")
    second = _write_member(tmp_path, "second", image_ids=["c", "b", "a"], labels=[2, 1, 1])

    _, members = ensemble.load_ensemble_members([first, second], split="val")
    with pytest.raises(ValueError, match="标签不一致"):
        ensemble.align_members(members)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target", "line_icing"),
        ("classes", ["glaze", "rime"]),
        ("protocol", "temporal_holdout"),
        ("manifest_sha256", "b" * 64),
    ],
)
def test_member_metadata_mismatch_is_rejected(tmp_path: Path, field: str, value: Any) -> None:
    first = _write_member(tmp_path, "first")
    second = _write_member(tmp_path, "second", metadata=_metadata(**{field: value}))

    with pytest.raises(ValueError, match=field):
        ensemble.load_ensemble_members([first, second], split="val")


def test_val_writes_biases_and_test_reuses_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_ids = ["a", "b", "c", "d", "e", "f"]
    val_labels = [0, 0, 1, 1, 2, 2]
    val_logits = [
        [0.0, 0.6, 0.0],
        [0.0, 0.6, 0.0],
        [0.0, 0.8, 0.2],
        [0.0, 0.8, 0.2],
        [0.0, 0.0, 0.8],
        [0.0, 0.0, 0.8],
    ]
    val_dirs = [
        _write_member(
            tmp_path,
            f"val_{idx}",
            image_ids=val_ids,
            labels=val_labels,
            logits=val_logits,
        )
        for idx in range(2)
    ]
    reports = tmp_path / "reports"
    val_out = reports / "val.json"
    assert ensemble.main(_argv(val_dirs, val_out, "val", "--tune-class-biases")) == 0

    bias_path = reports / ensemble.BIAS_FILENAME
    bias_payload = json.loads(bias_path.read_text(encoding="utf-8"))
    val_report = json.loads(val_out.read_text(encoding="utf-8"))
    assert bias_payload["split"] == "val"
    assert bias_payload["protocol"] == "monitor_holdout"
    assert bias_payload["manifest_sha256"] == MANIFEST_SHA256
    assert bias_payload["classes"] == CLASSES
    assert bias_payload["biases"] == val_report["class_biases"]
    assert bias_payload["biases"][0] > 0.0
    assert val_report["class_biases_source"] == "val_tuned"
    assert val_report["n_samples"] == 6
    assert val_report["n_members"] == 2
    assert val_report["manifest_sha256"] == MANIFEST_SHA256
    assert len(val_report["model_dirs"]) == 2
    assert sum(item["support"] for item in val_report["per_class"].values()) == 6
    assert not list(reports.glob("*.tmp"))

    test_ids = ["t0", "t1", "t2"]
    test_labels = [0, 1, 2]
    test_logits = [[0.0, 0.4, 0.0], [0.0, 0.8, 0.1], [0.0, 0.1, 0.8]]
    test_dirs = [
        _write_member(
            tmp_path,
            f"test_{idx}",
            split="test",
            image_ids=test_ids,
            labels=test_labels,
            logits=test_logits,
        )
        for idx in range(2)
    ]

    def _unexpected_tuning(*args: Any, **kwargs: Any) -> np.ndarray:
        raise AssertionError("test 不得调参")

    monkeypatch.setattr(ensemble, "tune_class_biases", _unexpected_tuning)
    test_out = reports / "test.json"
    assert ensemble.main(_argv(test_dirs, test_out, "test", "--use-class-biases")) == 0

    test_report = json.loads(test_out.read_text(encoding="utf-8"))
    assert test_report["class_biases"] == bias_payload["biases"]
    assert test_report["class_biases_source"] == "val_file"
    assert test_report["accuracy"] == 1.0
    assert test_report["balanced_accuracy"] == 1.0
    assert test_report["macro_f1"] == 1.0
    assert test_report["confusion_matrix"] == np.eye(3, dtype=int).tolist()
    assert json.loads(bias_path.read_text(encoding="utf-8")) == bias_payload


def test_test_split_requires_saved_biases(tmp_path: Path) -> None:
    model_dirs = [
        _write_member(tmp_path, "first", split="test"),
        _write_member(tmp_path, "second", split="test"),
    ]
    out = tmp_path / "reports" / "test.json"

    with pytest.raises(ValueError, match="必须提供 --use-class-biases"):
        ensemble.main(_argv(model_dirs, out, "test"))
    with pytest.raises(ValueError, match="只能在 val"):
        ensemble.main(_argv(model_dirs, out, "test", "--tune-class-biases"))
    assert not out.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target", "line_icing"),
        ("classes", ["glaze", "rime"]),
        ("protocol", "temporal_holdout"),
        ("manifest_sha256", "b" * 64),
    ],
)
def test_saved_bias_metadata_must_match(tmp_path: Path, field: str, value: Any) -> None:
    metadata = ensemble.load_model_metadata(_write_member(tmp_path, "member"))
    payload = {
        "biases": [0.1, 0.2, 0.3],
        "target": metadata.target,
        "classes": list(metadata.classes),
        "protocol": metadata.protocol,
        "manifest_sha256": metadata.manifest_sha256,
        "split": "val",
    }
    payload[field] = value
    path = tmp_path / ensemble.BIAS_FILENAME
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        ensemble.load_class_biases(path, metadata)


def test_default_report_path_and_val_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ensemble.paths, "PROJ", tmp_path)
    model_dirs = [
        _write_member(tmp_path, "first"),
        _write_member(tmp_path, "second"),
    ]

    assert ensemble.main(["--model-dirs", *(str(path) for path in model_dirs)]) == 0

    report_path = tmp_path / "artifacts/reports/ice_type_ensemble_monitor_holdout_val.json"
    bias_path = report_path.parent / ensemble.BIAS_FILENAME
    assert report_path.exists()
    assert bias_path.exists()


def test_at_least_two_model_directories_are_required(tmp_path: Path) -> None:
    model_dir = _write_member(tmp_path, "only")

    with pytest.raises(SystemExit) as exc_info:
        ensemble.main(["--model-dirs", str(model_dir)])
    assert exc_info.value.code == 2
