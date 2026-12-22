"""V3.2 P5 融合头 / P6 增强 / 协议函数单测。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter
from grid_ice_vision.features.ice_type.augmentation_v32 import (
    apply_bitex_aug,
    augment_seed_for,
    clipping_stats,
    stable_uint32,
    view_seed_for,
)
from grid_ice_vision.features.ice_type.fusion_v32 import (
    FUSION_KINDS,
    GatedResidualFusion,
    build_fusion_head,
)
from grid_ice_vision.training.ice_type.v32_protocol import (
    ALL_READOUTS,
    PATCH_READOUTS,
    VisualReadoutSpec,
    log_run_header,
    seed_summary,
    select_visual_readout,
    summarize_seeds,
    visual_cache_key,
)
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32


def _ftoks(b: int = 2, nl: int = 4, n: int = 7, c: int = 8, d: int = 5) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    return {
        "patch": torch.randn(b, nl, n, c, generator=g),
        "cls": torch.randn(b, nl, c, generator=g),
        "patch_mask": torch.ones(b, n, dtype=torch.bool),
        "texture": torch.randn(b, n, d, generator=g),
    }


# ------------------------------------------------------------------ fusion


@pytest.mark.parametrize("kind", FUSION_KINDS)
def test_fusion_kinds_forward_and_backward(kind: str) -> None:
    t = _ftoks()
    head = build_fusion_head(kind, embed_dim=8, num_layers=4, texture_dim=5, hidden=16, dropout=0.0)
    out = head(t)
    assert out.shape == (2, 4)
    out.sum().backward()
    assert any(p.grad is not None for p in head.parameters())


def test_fusion_mask_blocks_padding() -> None:
    t = _ftoks()
    t["patch_mask"] = torch.ones(2, 7, dtype=torch.bool)
    t["patch_mask"][:, 4:] = False
    head = GatedResidualFusion(embed_dim=8, num_layers=4, texture_dim=5, hidden=16)
    head.eval()
    with torch.no_grad():
        o1 = head(t)
        t2 = {k: v.clone() for k, v in t.items()}
        t2["patch"][:, :, 4:, :] = 1e4
        o2 = head(t2)
    assert torch.allclose(o1, o2, atol=1e-4)


def test_gated_residual_zero_texture_changes_gate() -> None:
    t = _ftoks()
    head = GatedResidualFusion(embed_dim=8, num_layers=4, texture_dim=5, hidden=16)
    o1 = head(t)
    t2 = dict(t)
    t2["texture"] = torch.zeros_like(t["texture"])
    o2 = head(t2)
    assert o1.shape == o2.shape
    assert not torch.allclose(o1, o2)


def test_negative_controls_run() -> None:
    t = _ftoks()
    head = GatedResidualFusion(embed_dim=8, num_layers=4, texture_dim=5, hidden=16)
    perm = torch.randperm(2)
    t_shuf = dict(t)
    t_shuf["texture"] = t["texture"][perm]
    _ = head(t_shuf)
    t_perm = dict(t)
    t_perm["texture"] = t["texture"][:, torch.randperm(7), :]
    _ = head(t_perm)
    t_zero = dict(t)
    t_zero["texture"] = torch.zeros_like(t["texture"])
    _ = head(t_zero)


def test_token_head_v32_forward_and_grad() -> None:
    t = _ftoks()
    head = TokenHeadV32("ml_patch_attn", embed_dim=8, num_layers=4, hidden=16, dropout=0.0)
    out = head(t)
    assert out.shape == (2, 4)
    out.sum().backward()
    assert any(p.grad is not None for p in head.parameters())


# ------------------------------------------------------------------ protocol


def test_select_visual_readout_explicit_no_fallback() -> None:
    assert select_visual_readout("ml_patch_attn") == "ml_patch_attn"
    assert (
        select_visual_readout({"readout": "ml_patch_attn_layer_specific"})
        == "ml_patch_attn_layer_specific"
    )
    with pytest.raises(ValueError):
        select_visual_readout({"view": "R1"})  # 缺 readout，不得静默回退
    with pytest.raises(ValueError):
        select_visual_readout("not_a_readout")
    assert "ml_patch_attn" in PATCH_READOUTS and "ml_patch_attn" in ALL_READOUTS


def test_visual_cache_key_changes_with_config() -> None:
    a = visual_cache_key(
        protocol="monitor_holdout", view="R1", image_size=224, backbone="b", weight_sha256="x"
    )
    b = visual_cache_key(
        protocol="monitor_holdout", view="R3", image_size=224, backbone="b", weight_sha256="x"
    )
    c = visual_cache_key(
        protocol="monitor_holdout", view="R1", image_size=336, backbone="b", weight_sha256="x"
    )
    assert a != b and a != c
    assert a == visual_cache_key(
        protocol="monitor_holdout", view="R1", image_size=224, backbone="b", weight_sha256="x"
    )


def test_seed_summary() -> None:
    s = seed_summary([0.5, 0.6, 0.7])
    assert s["n"] == 3 and s["mean"] == 0.6 and abs(s["std"] - 0.1) < 1e-9
    assert seed_summary([0.5])["std"] == 0.0
    out = summarize_seeds([{"seed": 1, "macro_f1": 0.5}, {"seed": 2, "macro_f1": 0.7}])
    assert out["n_seeds"] == 2 and out["macro_f1"]["mean"] == 0.6


def test_log_run_header_contains_fields() -> None:
    spec = VisualReadoutSpec(readout="ml_patch_attn")
    h = log_run_header(spec, "abc")
    for token in (
        "backbone=",
        "readout=ml_patch_attn",
        "layers=",
        "image_size=224",
        "view=R1",
        "cache_key=abc",
    ):
        assert token in h


# ------------------------------------------------------------------ augmentation


def test_augmentation_seed_determinism() -> None:
    assert augment_seed_for(42, 1, "img1") == augment_seed_for(42, 1, "img1")
    assert augment_seed_for(42, 1, "img1") != augment_seed_for(42, 2, "img1")
    assert augment_seed_for(42, 1, "img1") != augment_seed_for(43, 1, "img1")
    assert view_seed_for("A1", 0, "img1") == view_seed_for("A1", 0, "img1")
    assert stable_uint32("x") == stable_uint32("x")


def test_a0_identity_and_a2_sigma_range() -> None:
    img = np.random.default_rng(0).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    a0 = BitexAugmenter(BitexAugConfig(group="A0", seed=1))(img)
    assert np.array_equal(a0, img)
    aug = BitexAugmenter(BitexAugConfig(group="A2", seed=1))
    out = aug(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    s = float(aug.last_params["noise_sigma_01"])
    assert 0.01 <= s <= 0.05


def test_apply_bitex_aug_deterministic() -> None:
    img = np.random.default_rng(0).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    a = apply_bitex_aug(img, "A1", seed=42, epoch=3, image_id="abc")
    b = apply_bitex_aug(img, "A1", seed=42, epoch=3, image_id="abc")
    assert np.array_equal(a, b)


def test_clipping_stats() -> None:
    before = np.full((8, 8, 3), 250, dtype=np.uint8)
    after = np.full((8, 8, 3), 255, dtype=np.uint8)
    st = clipping_stats(before, after)
    assert st["clipped_ratio"] == 1.0 and st["mean_abs_change"] == 5.0
