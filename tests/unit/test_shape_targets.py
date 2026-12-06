"""T12（v2.2）：SCUT 形状标签 → 分类目标。

回归背景：清单里早有覆冰有无与偏冰分布标签，但从未评估过（2026-12-06 审阅发现）。
本文件锁定三件事：词表被目标完整覆盖、「有无」取两个方向的并集、没有导线的图不算「无覆冰」。
"""

from __future__ import annotations

import numpy as np
import pytest
from scripts.build_scut_manifest import INSULATOR_H_EN, LINE_H_EN, LINE_V_EN, SHAPE_EN
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.shape_targets import (
    NOT_APPLICABLE,
    SHAPE_TARGETS,
    shape_target_label,
)
from grid_ice_vision.features.ice_type.classifier import SklearnClassifierAdapter


def _rec(**labels: object) -> ManifestRecord:
    base: dict[str, object] = {
        "ice_type": "rime",
        "insulator_shape_h": "uniform",
        "insulator_shape_v": "all",
        "line_shape_h": "none",
        "line_shape_v": "none",
        "object_type": "两者均包含",
    }
    base.update(labels)
    return ManifestRecord(
        image_id="x",
        path="2018/x.jpg",
        site_id="s",
        camera_id="c",
        weather_event_id="2018",
        timestamp="2018-01-02 03:04:05",
        labels=base,
    )


def test_manifest_vocabulary_is_covered_by_targets() -> None:
    assert set(SHAPE_EN.values()) == set(SHAPE_TARGETS["insulator_dist_v"])
    assert set(INSULATOR_H_EN.values()) == set(SHAPE_TARGETS["insulator_dist_h"])
    assert set(LINE_H_EN.values()) == set(SHAPE_TARGETS["line_ice_shape"])
    assert set(LINE_V_EN.values()) == set(SHAPE_TARGETS["line_ice_profile"])
    assert len(SHAPE_TARGETS) == 7


def test_icing_targets_take_the_union_of_both_directions() -> None:
    assert (
        shape_target_label(
            _rec(insulator_shape_h="none", insulator_shape_v="none"), "insulator_icing"
        )
        == 0
    )
    assert shape_target_label(_rec(insulator_shape_h="left_heavy"), "insulator_icing") == 1
    assert shape_target_label(_rec(insulator_shape_v="top"), "insulator_icing") == 1
    assert shape_target_label(_rec(), "line_icing") == 0
    assert shape_target_label(_rec(line_shape_h="elliptical"), "line_icing") == 1
    assert shape_target_label(_rec(line_shape_v="saw_shaped"), "line_icing") == 1


def test_line_targets_are_not_applicable_without_lines() -> None:
    r = _rec(object_type="未包含线路", line_shape_h="near_circular")
    assert shape_target_label(r, "line_icing") == NOT_APPLICABLE
    assert shape_target_label(r, "line_ice_shape") == NOT_APPLICABLE
    assert shape_target_label(r, "line_ice_profile") == NOT_APPLICABLE
    assert shape_target_label(r, "insulator_icing") == 1


def test_distribution_targets_map_every_class() -> None:
    for i, cls in enumerate(SHAPE_TARGETS["insulator_dist_v"]):
        assert shape_target_label(_rec(insulator_shape_v=cls), "insulator_dist_v") == i
    for i, cls in enumerate(SHAPE_TARGETS["line_ice_shape"]):
        assert shape_target_label(_rec(line_shape_h=cls), "line_ice_shape") == i


def test_missing_or_unknown_label_is_not_applicable() -> None:
    r = _rec()
    for key in ("insulator_shape_h", "insulator_shape_v", "line_shape_h", "line_shape_v"):
        r.labels.pop(key)
    for target in SHAPE_TARGETS:
        if target != "ice_type":
            assert shape_target_label(r, target) == NOT_APPLICABLE, target
    with pytest.raises(ValueError, match="未知 target"):
        shape_target_label(_rec(), "no_such_target")


def test_binary_linear_head_keeps_two_column_logits() -> None:
    """回归：二分类的逻辑回归只输出一列分数，下游按两列取 argmax 时越界（2026-12-06 实测）。"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression().fit(scaler.transform(X), y)

    logits = SklearnClassifierAdapter(scaler, clf).predict_logits(X)

    assert logits.shape == (60, 2)
    assert (logits.argmax(axis=1) == clf.predict(scaler.transform(X))).all()
