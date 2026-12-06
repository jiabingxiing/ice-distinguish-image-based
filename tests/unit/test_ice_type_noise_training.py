"""T24（v2.2）：噪声鲁棒训练只剔除 train 行，val 与 test 必须保持不动。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from grid_ice_vision.training.ice_type import trainer
from grid_ice_vision.training.ice_type.trainer import keep_rows_excluding_lowest, run_training


def _audit_csv(path: Path) -> None:
    rows = [
        {"image_id": "tr_low", "split": "train", "self_confidence": "0.01"},
        {"image_id": "tr_mid", "split": "train", "self_confidence": "0.20"},
        {"image_id": "tr_high", "split": "train", "self_confidence": "0.90"},
        {"image_id": "tr_top", "split": "train", "self_confidence": "0.99"},
        {"image_id": "va_zero", "split": "val", "self_confidence": "0.00"},
        {"image_id": "te_zero", "split": "test", "self_confidence": "0.00"},
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_drop_lowest_only_touches_train_rows(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    train_ids = ["tr_low", "tr_mid", "tr_high", "tr_top"]

    keep, dropped = keep_rows_excluding_lowest(audit, 0.25, train_ids)

    assert dropped == 1
    assert keep.tolist() == [False, True, True, True]


def test_drop_lowest_ratio_floors_and_zero_is_noop(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    train_ids = ["tr_low", "tr_mid", "tr_high", "tr_top"]

    assert keep_rows_excluding_lowest(audit, 0.0, train_ids)[0].all()
    keep, dropped = keep_rows_excluding_lowest(audit, 0.24, train_ids)
    assert dropped == 0 and keep.all()


def test_drop_lowest_requires_full_train_coverage(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)

    with pytest.raises(ValueError, match="不属于当前训练集"):
        keep_rows_excluding_lowest(audit, 0.25, ["tr_low", "tr_mid", "tr_high", "missing"])


@pytest.mark.parametrize("ratio", [-0.1, 1.0, 1.5])
def test_drop_lowest_rejects_invalid_ratio(tmp_path: Path, ratio: float) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    with pytest.raises(ValueError, match="剔除比例"):
        keep_rows_excluding_lowest(audit, ratio, ["tr_low"])


def test_drop_lowest_does_not_rank_val_or_test_rows(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    train_ids = ["tr_low", "tr_mid", "tr_high", "tr_top"]
    # 表里 val/test 的置信度是 0，但删的是 train 的最低 2 条，而不是全表最低 2 条
    keep, dropped = keep_rows_excluding_lowest(audit, 0.5, train_ids)
    assert keep.tolist() == [False, False, True, True]
    assert dropped == 2
    np.testing.assert_array_equal(keep_rows_excluding_lowest(audit, 0.5, train_ids)[0], keep)


def test_keep_mask_is_aligned_with_train_ids(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    ids = ["tr_top", "tr_low", "tr_high", "tr_mid"]
    keep, dropped = keep_rows_excluding_lowest(audit, 0.5, ids)
    assert keep.tolist() == [True, False, True, False]
    assert dropped == 2
    assert np.asarray(ids)[keep].tolist() == ["tr_top", "tr_high"]


def test_drop_lowest_rejects_extra_train_rows(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    with audit.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "split", "self_confidence"])
        writer.writerow({"image_id": "stale", "split": "train", "self_confidence": "0.0"})
    with pytest.raises(ValueError, match="不属于当前训练集"):
        keep_rows_excluding_lowest(audit, 0.25, ["tr_low", "tr_mid", "tr_high", "tr_top"])


def test_drop_lowest_rejects_duplicate_or_nonfinite_confidence(tmp_path: Path) -> None:
    audit = tmp_path / "audit.csv"
    _audit_csv(audit)
    text = audit.read_text(encoding="utf-8")
    audit.write_text(text + "tr_low,train,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复训练图"):
        keep_rows_excluding_lowest(audit, 0.25, ["tr_low", "tr_mid", "tr_high", "tr_top"])
    audit.write_text(
        "image_id,split,self_confidence\na,train,nan\nb,train,0.5\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="self_confidence"):
        keep_rows_excluding_lowest(audit, 0.5, ["a", "b"])


def _training_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, labels: list[int]
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    from grid_ice_vision.data.manifest import ManifestRecord, write_manifest
    from grid_ice_vision.training.ice_type import feature_extractor

    recs: list[ManifestRecord] = []
    for i, label in enumerate(labels):
        recs.append(
            ManifestRecord(
                image_id=f"tr{i}",
                path=f"2017/tr{i}.jpg",
                site_id="S",
                camera_id=f"C{i}",
                weather_event_id="2017",
                timestamp="2017-01-01 00:00:00",
                split="train",
                labels={"ice_type": ["glaze", "rime", "wet_snow", "mixed"][label]},
            )
        )
    for i in range(4):
        recs.append(
            ManifestRecord(
                image_id=f"va{i}",
                path=f"2018/va{i}.jpg",
                site_id="V",
                camera_id=f"VC{i}",
                weather_event_id="2018",
                timestamp="2018-01-01 00:00:00",
                split="val",
                labels={"ice_type": ["glaze", "rime", "wet_snow", "mixed"][i]},
            )
        )
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    for split in ("train", "val"):
        rows = [r for r in recs if r.split == split]
        y = np.asarray(
            [["glaze", "rime", "wet_snow", "mixed"].index(r.labels["ice_type"]) for r in rows]
        )
        feature_extractor.save_feature_cache(
            feature_dir / f"scut_monitor_holdout_224_{split}_features.npz",
            {
                "X_full": np.eye(4, dtype=np.float32)[y],
                "y": y,
                "image_ids": np.asarray([r.image_id for r in rows]),
                "quality_scores": np.ones(len(rows), dtype=np.float32),
            },
            {
                "backbone": "toy",
                "pool": "gap",
                "feature_tag": "",
                "mask_mode": "none",
                "roi_enabled": False,
                "manifest_sha256": feature_extractor.sha256_file(manifest),
            },
        )
    audit = tmp_path / "audit.csv"
    with audit.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "split", "self_confidence"])
        for i in range(len(labels)):
            writer.writerow([f"tr{i}", "train", f"{i / max(len(labels), 1):.6f}"])
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {
            "feature_dir": str(feature_dir),
            "cpu_threads": 1,
            "drop_lowest": {"csv": str(audit), "ratio": 0.25},
        },
        "model": {"backbone": "toy", "pool": "gap"},
    }
    captured: list[dict[str, Any]] = []

    def fake_train(
        X_train: np.ndarray, y_train: np.ndarray, *args: object, **kwargs: object
    ) -> dict[str, object]:
        captured.append({"X": X_train.copy(), "y": y_train.copy(), "kwargs": kwargs})
        return {
            "classifier_type": "logistic",
            "best_C": 1.0,
            "c_trials": [],
            "val_macro_f1": 1.0,
            "temperature": {},
            "reject_search": {},
        }

    monkeypatch.setattr(trainer, "train_cached_classifier", fake_train)
    monkeypatch.setattr(trainer, "configure_hf_mirror", lambda *_a, **_k: None)
    monkeypatch.setattr(trainer, "configure_torch_cache", lambda: None)
    return audit, cfg, captured


def test_drop_lowest_refuses_to_remove_an_entire_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _audit, cfg, captured = _training_fixture(
        tmp_path, monkeypatch, labels=[0, 1, 1, 2, 2, 3, 3]
    )
    with pytest.raises(ValueError, match="缺少类别"):
        run_training(cfg, out_dir=tmp_path / "model")
    assert captured == []


def test_drop_metadata_binds_csv_hash_protocol_ratio_and_row_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from grid_ice_vision.data.manifest import sha256_file

    audit, cfg, captured = _training_fixture(
        tmp_path, monkeypatch, labels=[0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
    )
    cfg["training"]["drop_lowest"]["ratio"] = 0.2
    run_training(cfg, out_dir=tmp_path / "model")
    assert len(captured) == 1
    assert captured[0]["y"].tolist() == [0, 1, 1, 2, 2, 3, 3, 3]
    meta = captured[0]["kwargs"]["extra_meta"]
    assert meta["drop_lowest"] is True
    assert meta["drop_lowest_csv_sha256"] == sha256_file(audit)
    assert meta["drop_lowest_protocol"] == "monitor_holdout"
    assert meta["drop_ratio"] == 0.2
    assert meta["n_train_rows_before_drop"] == 10
    assert meta["dropped_train_rows"] == 2
