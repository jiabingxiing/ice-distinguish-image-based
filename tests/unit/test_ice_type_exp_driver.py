"""M2：统一实验入口的日志汇总与结果摘取。全部使用合成数据。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from scripts import run_ice_type_exp as exp
from scripts.run_ice_type_exp import (
    _model_ready,
    _summary,
    _training_metrics,
    _validate_id,
    _validate_reuse,
)


def test_training_metrics_reads_top_level_fields(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "$ python scripts/train_ice_type.py\n"
        + json.dumps(
            {
                "val_macro_f1": 0.5673,
                "best_C": 0.1,
                "dropped_train_rows": 123,
                "c_trials": [{"C": 0.003, "val_macro_f1": 0.1496}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert _training_metrics(log) == {
        "val_macro_f1": 0.5673,
        "best_C": 0.1,
        "dropped_train_rows": 123,
    }


def test_training_metrics_returns_empty_for_incomplete_or_old_log(tmp_path: Path) -> None:
    assert _training_metrics(tmp_path / "missing.log") == {}
    log = tmp_path / "train.log"
    log.write_text("$ python scripts/train_ice_type.py\n", encoding="utf-8")
    assert _training_metrics(log) == {}
    log.write_text('not json\n{"best_C": 1.0}\ntrailing', encoding="utf-8")
    assert _training_metrics(log) == {"best_C": 1.0}
    log.write_text("\n[]", encoding="utf-8")
    assert _training_metrics(log) == {}


def test_summary_contains_only_aggregate_numbers() -> None:
    report = {
        "macro_f1": 0.6,
        "balanced_accuracy": 0.61,
        "accuracy": 0.62,
        "pr_auc_macro": 0.63,
        "ece": 0.04,
        "n_samples": 10,
        "slices": {"bureau": {"customer_name": 0.9}},
        "aggregation": {
            "image": {"recall_per_class": [0.7, 0.8, 0.9, 0.6]},
            "terminal_day": {"macro_f1": 0.59},
            "terminal_season": {"macro_f1": 0.58},
            "cluster": {"macro_f1": 0.57},
        },
        "rejection": {"reject_rate": 0.1, "accepted_macro_f1": 0.65},
    }
    out = _summary(report)
    assert out["macro_f1"] == 0.6
    assert out["recall_per_class"] == [0.7, 0.8, 0.9, 0.6]
    assert out["macro_f1_by_group"] == {
        "terminal_day": 0.59,
        "terminal_season": 0.58,
        "cluster": 0.57,
    }
    assert "customer_name" not in json.dumps(out)
    assert "slices" not in out


def test_summary_handles_report_without_rejection() -> None:
    report = {
        "macro_f1": 0.6,
        "balanced_accuracy": 0.61,
        "accuracy": 0.62,
        "pr_auc_macro": 0.63,
        "ece": 0.04,
        "n_samples": 10,
        "aggregation": {
            "image": {"recall_per_class": [0.7, 0.8, 0.9, 0.6]},
            "terminal_day": {"macro_f1": 0.59},
            "terminal_season": {"macro_f1": 0.58},
            "cluster": {"macro_f1": 0.57},
        },
    }
    assert "reject_rate" not in _summary(report)


def test_experiment_id_and_complete_model_guards(tmp_path: Path) -> None:
    _validate_id("E7_drop")
    for bad in ("../escape", "a/b", "", " id"):
        with pytest.raises(ValueError, match="实验 ID"):
            _validate_id(bad)
    assert not _model_ready(tmp_path)
    for name in ("model_config.yaml", "temperature.json", "reject_thresholds.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert not _model_ready(tmp_path)
    (tmp_path / "classifier.joblib").write_bytes(b"toy")
    assert _model_ready(tmp_path)


def test_reuse_validation_uses_model_training_protocol(tmp_path: Path) -> None:
    args = SimpleNamespace(
        backbone="vit_small_patch14_dinov2.lvd142m",
        pool="cls",
        feature_tag="vits14_cls",
        mask_mode=None,
        image_size=None,
        classifier=None,
        drop_lowest=None,
    )
    config = {
        "backbone": args.backbone,
        "pool": args.pool,
        "feature_tag": args.feature_tag,
        "mask_mode": "none",
        "image_size": 224,
        "protocol": "monitor_holdout",
        "classifier_type": "svm_rbf",
        "dropped_train_rows": 99,
    }
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _validate_reuse(tmp_path, args, "monitor_holdout")
    with pytest.raises(ValueError, match="protocol"):
        _validate_reuse(tmp_path, args, "temporal_holdout")


def _reuse_args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "backbone": None,
        "pool": None,
        "feature_tag": None,
        "mask_mode": None,
        "image_size": None,
        "classifier": None,
        "drop_lowest": None,
        "drop_ratio": 0.05,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_reuse_model(tmp_path: Path, **overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "backbone": "mobilenetv3_small_100",
        "pool": "gap",
        "feature_tag": "",
        "mask_mode": "none",
        "image_size": 224,
        "protocol": "monitor_holdout",
        "classifier_type": "svm_rbf",
        "drop_lowest": False,
    }
    config.update(overrides)
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return config


def test_reuse_checks_config_defaults(tmp_path: Path) -> None:
    _write_reuse_model(tmp_path, image_size=288)
    with pytest.raises(ValueError, match="image_size"):
        exp._validate_reuse(tmp_path, _reuse_args(), "monitor_holdout")
    _write_reuse_model(tmp_path, classifier_type="logistic")
    with pytest.raises(ValueError, match="classifier_type"):
        exp._validate_reuse(tmp_path, _reuse_args(), "monitor_holdout")


def test_reuse_checks_drop_hash_protocol_ratio_and_audit_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = tmp_path / "audit.csv"
    audit.write_text(
        "image_id,split,self_confidence\na,train,0.1\nb,train,0.9\n", encoding="utf-8"
    )
    digest = hashlib.sha256(audit.read_bytes()).hexdigest()
    model = _write_reuse_model(
        tmp_path,
        drop_lowest=True,
        drop_lowest_csv_sha256=digest,
        drop_lowest_protocol="monitor_holdout",
        drop_ratio=0.5,
        n_train_rows_before_drop=2,
        dropped_train_rows=1,
    )
    monkeypatch.setattr(exp, "PROJ", tmp_path)
    args = _reuse_args(drop_lowest="audit.csv", drop_ratio=0.5)
    exp._validate_reuse(tmp_path, args, "monitor_holdout")
    for changed, message in (
        ({**model, "drop_ratio": 0.1}, "drop_ratio"),
        ({**model, "drop_lowest_protocol": "temporal_holdout"}, "协议"),
        ({**model, "drop_lowest_csv_sha256": "0" * 64}, "哈希"),
        ({**model, "n_train_rows_before_drop": 3}, "行数"),
        ({**model, "drop_lowest": False}, "开关"),
    ):
        (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(changed), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            exp._validate_reuse(tmp_path, args, "monitor_holdout")
    _write_reuse_model(tmp_path)
    with pytest.raises(ValueError, match="开关"):
        exp._validate_reuse(tmp_path, args, "monitor_holdout")


@pytest.mark.parametrize("body", ["", "no json here", "[]"])
def test_training_metrics_does_not_crash_on_bad_log(tmp_path: Path, body: str) -> None:
    log = tmp_path / "train.log"
    log.write_text(body, encoding="utf-8")
    assert _training_metrics(log) == {}
