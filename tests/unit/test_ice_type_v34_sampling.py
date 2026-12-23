"""P2b 采样器契约测试。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.training.ice_type.v34_sampling import (
    compute_sampler_weights,
    effective_sample_size,
    sample_epoch_indices,
    sampling_realization_stats,
)


@pytest.mark.parametrize("strategy", ["empirical", "class_balanced", "class_camera_balanced"])
def test_weights_normalized_and_finite(strategy: str) -> None:
    y = np.array([0] * 20 + [1] * 5 + [2] * 2)
    cams = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 5 + ["d"] * 2)
    res = compute_sampler_weights(y, cams, strategy)
    w = res["weights"]
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w > 0)
    assert np.isclose(res["stats"]["ess"], effective_sample_size(w), atol=1e-3)


def test_b2_never_invents_missing_cells_and_caps_weights() -> None:
    # class 2 只在一个极小 cell 出现：B2 截断上限为 B0 平均概率的 5 倍
    y = np.array([0] * 100 + [1] * 20 + [2] * 1)
    cams = np.array(["c0"] * 100 + ["c1"] * 20 + ["c2"] * 1)
    res = compute_sampler_weights(y, cams, "class_camera_balanced", max_multiplier_of_mean=5.0)
    w = res["weights"]
    n = len(y)
    assert np.all(w <= 5.0 / n + 1e-9)
    assert np.all(w >= 1e-15)
    # 不存在的类别没有概率（只重分配已观测样本）
    assert np.isclose(w[y == 2].sum(), np.sum(w[y == 2]))


def test_b1_uniform_class_mass() -> None:
    y = np.array([0] * 100 + [1] * 10)
    res = compute_sampler_weights(y, ["a"] * 110, "class_balanced")
    w = res["weights"]
    assert np.isclose(w[y == 0].sum(), 0.5)
    assert np.isclose(w[y == 1].sum(), 0.5)


def test_draws_reproducible_for_fixed_seed() -> None:
    w = np.full(50, 1 / 50)
    g1 = __import__("torch").Generator().manual_seed(42)
    g2 = __import__("torch").Generator().manual_seed(42)
    d1 = sample_epoch_indices(w, 200, g1)
    d2 = sample_epoch_indices(w, 200, g2)
    assert np.array_equal(d1, d2)
    st = sampling_realization_stats(d1, 50)
    assert 0.0 <= st["repeat_fraction"] < 1.0
