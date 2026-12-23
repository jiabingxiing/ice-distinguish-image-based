"""P3 光度扰动：几何不变与确定性测试。"""

from __future__ import annotations

import numpy as np

from grid_ice_vision.training.ice_type.v34_augment import (
    apply_photometric_perturbation,
    aug_policy_hash,
    sample_photometric_params,
    view_seed,
)


def test_photometric_perturbation_preserves_geometry_and_dtype() -> None:
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    p = sample_photometric_params(123)
    out = apply_photometric_perturbation(img, p, noise_seed=123)
    assert out.shape == img.shape and out.dtype == np.uint8
    # 均匀色块扰动后空间位置不变（同一像素位置依然非边缘），且确定性可复现
    out2 = apply_photometric_perturbation(img, p, noise_seed=123)
    assert np.array_equal(out, out2)


def test_augment_seed_and_policy_hash_stable() -> None:
    assert view_seed(42, "img1") == view_seed(42, "img1")
    assert view_seed(42, "img1") != view_seed(43, "img1")
    assert len(aug_policy_hash()) == 64
