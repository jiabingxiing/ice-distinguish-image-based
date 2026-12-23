"""V3.4 协议、fold 与 inner-dev 分组约束单测。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.training.ice_type.v34_protocol import (
    compute_oof_metrics,
    split_inner_dev_groups,
)


def test_inner_dev_never_shares_groups_with_inner_train() -> None:
    rng = np.random.default_rng(0)
    n = 600
    groups = np.asarray([f"cam{i % 40:03d}" for i in range(n)])
    y = rng.integers(0, 4, size=n)
    outer_tr = np.where(np.arange(n) < 450)[0]
    it, idev = split_inner_dev_groups(outer_tr, groups, y, seed=42)
    assert len(it) > 0 and len(idev) > 0
    assert set(it.tolist()).isdisjoint(set(idev.tolist()))
    assert set(groups[it].tolist()).isdisjoint(set(groups[idev].tolist()))


def test_inner_dev_without_enough_groups_raises() -> None:
    y = np.array([0, 1, 2, 3])
    groups = np.array(["a", "a", "a", "a"])
    with pytest.raises(ValueError):
        split_inner_dev_groups(np.arange(4), groups, y)


def test_compute_oof_metrics_handles_missing_class_support() -> None:
    y = np.array([0, 0, 1, 1])
    logits = np.zeros((4, 4), dtype=np.float32)
    logits[:, 0] = 2.0
    m = compute_oof_metrics(logits, y, np.array(["c1", "c1", "c2", "c2"]), n_bootstrap=0)
    assert m["per_class"][2]["support"] == 0
    assert m["per_class"][3]["support"] == 0
    assert m["pooled_macro_f1"] >= 0.0
