"""分组 bootstrap 与分组级指标单测：CI 行为、配对差值、worst-group 正确性。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.group_bootstrap import (
    bootstrap_ci,
    class_support,
    group_bootstrap_indices,
    group_indices,
    macro_f1_group_ci,
    paired_group_bootstrap_delta,
    per_class_metrics,
    per_group_macro_f1,
    worst_group_report,
)

NC = len(ICE_TYPE_FOUR_CLASSES)


def _toy(seed: int = 0, n_group: int = 12, per_group: int = 8):
    rng = np.random.default_rng(seed)
    groups = np.asarray([f"g{i:02d}" for i in range(n_group)]).repeat(per_group)
    y = rng.integers(0, NC, size=len(groups))
    return groups, y, rng


def test_group_indices_partition_rows() -> None:
    groups, _, _ = _toy(n_group=3, per_group=4)
    gi = group_indices(groups)
    assert len(gi) == 3
    assert sum(len(v) for v in gi.values()) == len(groups)
    for rows in gi.values():
        assert len(rows) == 4


def test_group_bootstrap_resamples_whole_groups() -> None:
    """重采样必须整组进、整组出：抽中的组内所有行都在，且行的相对顺序不被打散。"""
    groups, _, _ = _toy(n_group=5, per_group=3)
    gi = group_indices(groups)
    boots = group_bootstrap_indices(groups, n_resamples=5, seed=1)
    assert len(boots) == 5
    for rows in boots:
        assert len(rows) == len(groups)  # 抽样组数与原来相同
        # 每一轮里，任一 group 的行数必须是 per_group 的整数倍（整组抽样）
        counts = [len(set(rows.tolist()) & set(v.tolist())) for v in gi.values()]
        assert all(c % 3 == 0 for c in counts), counts


def test_group_bootstrap_deterministic() -> None:
    groups, _, _ = _toy()
    a = group_bootstrap_indices(groups, n_resamples=3, seed=7)
    b = group_bootstrap_indices(groups, n_resamples=3, seed=7)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)
    c = group_bootstrap_indices(groups, n_resamples=3, seed=8)
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_bootstrap_ci_brackets_truth() -> None:
    rng = np.random.default_rng(0)
    vals = rng.normal(0.7, 0.05, size=400)
    ci = bootstrap_ci(vals)
    assert ci["lo"] < 0.7 < ci["hi"]
    assert ci["lo"] < ci["mean"] < ci["hi"]


def test_bootstrap_ci_empty_is_nan() -> None:
    ci = bootstrap_ci(np.asarray([]))
    assert np.isnan(ci["lo"])


def test_macro_f1_ci_perfect_prediction() -> None:
    groups, y, _ = _toy()
    ci = macro_f1_group_ci(y, y, groups, n_resamples=50)
    assert ci["point"] == pytest.approx(1.0)
    assert ci["ci_low"] == pytest.approx(1.0)


def test_macro_f1_ci_wider_for_random() -> None:
    groups, y, rng = _toy(n_group=20, per_group=10)
    pred_random = rng.integers(0, NC, size=len(y))
    ci_bad = macro_f1_group_ci(pred_random, y, groups, n_resamples=200)
    ci_good = macro_f1_group_ci(y, y, groups, n_resamples=200)
    assert ci_good["ci_high"] - ci_good["ci_low"] < 1e-6
    assert ci_bad["ci_high"] - ci_bad["ci_low"] > 0.0


def test_paired_delta_identical_models_is_zero() -> None:
    groups, y, rng = _toy()
    pred = rng.integers(0, NC, size=len(y))
    res = paired_group_bootstrap_delta(pred, pred, y, groups, n_resamples=100)
    assert res["delta"] == pytest.approx(0.0)
    assert res["ci_low"] == pytest.approx(0.0)
    assert res["ci_high"] == pytest.approx(0.0)


def test_paired_delta_detects_better_model() -> None:
    """完美模型 vs 随机模型：差值应为正且 CI 下界也应为正（大样本下）。"""
    groups, y, rng = _toy(n_group=30, per_group=12)
    perfect = y.copy()
    random_pred = rng.integers(0, NC, size=len(y))
    res = paired_group_bootstrap_delta(perfect, random_pred, y, groups, n_resamples=300)
    assert res["delta"] > 0.5
    assert res["ci_low"] > 0.0
    assert res["p_positive"] > 0.95


def test_paired_delta_rejects_shape_mismatch() -> None:
    groups, y, _ = _toy()
    with pytest.raises(ValueError):
        paired_group_bootstrap_delta(y[:-1], y, y, groups)


def test_per_group_macro_f1_skips_small_groups() -> None:
    groups = np.asarray(["a"] * 3 + ["b"] * 10)
    y = np.asarray([0, 1, 2] + list(range(4)) * 2 + [0, 1])
    pred = y.copy()
    out = per_group_macro_f1(pred, y, groups, min_samples=5)
    assert "a" not in out
    assert "b" in out


def test_worst_group_report_structure() -> None:
    groups, y, _rng = _toy(n_group=10, per_group=10)
    pred = y.copy()
    # 让一个组全错
    bad_rows = groups == "g03"
    pred[bad_rows] = (pred[bad_rows] + 1) % NC
    rep = worst_group_report(pred, y, groups, min_samples=5, worst_k=3)
    assert rep["n_groups"] == 10
    assert "worst_groups" in rep
    assert isinstance(rep["worst_groups"], dict)
    assert len(rep["worst_groups"]) == 3
    assert rep["worst_k_mean_macro_f1"] <= rep["best_k_mean_macro_f1"]
    # 最差组应包含被破坏的那组
    assert "g03" in rep["worst_groups"]


def test_class_support_and_per_class_metrics() -> None:
    y = np.asarray([0, 0, 1, 2, 3, 3])
    p = np.asarray([0, 1, 1, 2, 3, 0])
    sup = class_support(y)
    assert sup[ICE_TYPE_FOUR_CLASSES[0]] == 2
    m = per_class_metrics(p, y)
    assert m["glaze"]["recall"] == pytest.approx(0.5)
    assert m["rime"]["recall"] == pytest.approx(1.0)
    assert 0.0 <= m["mixed"]["f1"] <= 1.0
    for cls in ICE_TYPE_FOUR_CLASSES:
        assert m[cls]["support"] >= 0
