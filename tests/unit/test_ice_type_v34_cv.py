"""V3.4 固定评估协议与 CV 通用函数测试。"""

from __future__ import annotations

import numpy as np

from grid_ice_vision.training.ice_type.v34_protocol import (
    MONITOR_TEST_STATUS,
    PRODUCTION_GATE_G2,
    TEMPORAL_STATUS,
    paired_delta_summary,
)


def test_protocol_boundaries_fixed() -> None:
    assert MONITOR_TEST_STATUS == "development_holdout_repeatedly_observed"
    assert TEMPORAL_STATUS == "exploratory_contaminated"
    assert PRODUCTION_GATE_G2 == 0.70


def test_paired_delta_same_seed_fold_alignment() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 100)
    cams = np.array([f"c{i % 10}" for i in range(100)])
    fids = np.arange(100) % 4
    base = {42: rng.normal(size=(100, 4)), 43: rng.normal(size=(100, 4))}
    cand = {s: base[s] + np.eye(4)[y] * 2.0 for s in (42, 43)}
    res = paired_delta_summary(base, cand, y, cams, fids)
    assert res["mean_macro_f1_delta"] > 0.1
    assert res["common_seeds"] == [42, 43]
