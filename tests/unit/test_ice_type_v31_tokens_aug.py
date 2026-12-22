"""V3.1 Token 读取与 BiTex 增强单测（不依赖 CUDA 与外部数据）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.tokens import (
    TokenReadout,
    forward_multilayer_tokens,
    inspect_token_layout,
    resolve_layer_indices,
    trainable_parameter_report,
)


def _tiny_vit(size: int = 64) -> IceTypeBackbone:
    return IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=size)


# --------------------------------------------------------------- token 读取
def test_layout_and_layers() -> None:
    bb = _tiny_vit()
    layout = inspect_token_layout(bb, 64)
    assert layout.n_prefix == 1 and layout.n_cls == 1 and layout.n_register == 0
    assert layout.patch_grid == (4, 4)
    assert layout.patch_size == (16, 16)
    assert layout.num_layers == 12
    assert resolve_layer_indices([3, 6, 9, 12], 12) == [2, 5, 8, 11]
    assert resolve_layer_indices(None, 12) == [11]
    with pytest.raises(ValueError):
        resolve_layer_indices([13], 12)
    with pytest.raises(ValueError):
        resolve_layer_indices([0], 12)


def test_multilayer_token_shapes() -> None:
    bb = _tiny_vit()
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        tok = forward_multilayer_tokens(bb, x, [3, 6, 9, 12], image_size=64)
    assert tuple(tok["patch"].shape) == (2, 4, 16, 192)
    assert tuple(tok["patch_mean"].shape) == (2, 4, 192)
    assert tuple(tok["cls"].shape) == (2, 4, 192)
    assert tok["layers"].tolist() == [2, 5, 8, 11]
    assert tok["patch_grid"].tolist() == [4, 4]
    assert "register" not in tok  # tiny ViT 没有 register


def test_multilayer_patch_mean_matches_patch() -> None:
    bb = _tiny_vit()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        tok = forward_multilayer_tokens(bb, x, [12], image_size=64)
    assert torch.allclose(tok["patch_mean"][:, 0], tok["patch"][:, 0].mean(dim=1), atol=1e-5)


def test_layer_indices_order_preserved() -> None:
    bb = _tiny_vit()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        tok = forward_multilayer_tokens(bb, x, [9, 3], image_size=64)
    assert tok["layers"].tolist() == [8, 2]


@pytest.mark.parametrize(
    "kind,dim",
    [
        ("cls", 192),
        ("patch_mean", 192),
        ("cls_patch_mean", 384),
        ("patch_attn", 192),
        ("cls_patch_attn", 384),
        ("layer_weighted_cls", 192),
        ("layer_weighted_patch", 192),
        ("multilayer_cls_concat", 4 * 192),
        ("multilayer_patch_mean_concat", 4 * 192),
        ("mid_patch_final_cls", 384),
        ("multilayer_patch_attn", 192),
    ],
)
def test_readout_dims(kind: str, dim: int) -> None:
    torch.manual_seed(0)
    bb = _tiny_vit()
    with torch.no_grad():
        tok = forward_multilayer_tokens(bb, torch.randn(2, 3, 64, 64), [3, 6, 9, 12], image_size=64)
    ro = TokenReadout(kind, embed_dim=192, num_layers=4)  # type: ignore[arg-type]
    out = ro(tok)
    assert tuple(out.shape) == (2, dim)
    assert torch.isfinite(out).all()


def test_register_readout_requires_register() -> None:
    bb = _tiny_vit()
    with torch.inference_mode():
        tok = forward_multilayer_tokens(bb, torch.randn(1, 3, 64, 64), [12], image_size=64)
    ro = TokenReadout("register_mean", embed_dim=192)
    with pytest.raises(ValueError):
        ro(tok)
    ro2 = TokenReadout("cls_patch_register", embed_dim=192)
    with pytest.raises(ValueError):
        ro2(tok)


def test_trainable_parameter_report_attention() -> None:
    ro = TokenReadout("patch_attn", embed_dim=16, attn_hidden=8)
    rep = trainable_parameter_report(ro)
    assert rep["trainable_params"] > 0
    assert rep["total_params"] == rep["trainable_params"]
    assert rep["trainable_ratio"] == 1.0
    assert "attn.score.0.weight" in rep["trainable_names"]


# --------------------------------------------------------------- BiTex 增强
def _img(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(20, 230, size=(48, 48, 3), dtype=np.uint8)


def test_bitex_a0_identity() -> None:
    aug = BitexAugmenter(BitexAugConfig(group="A0"))
    img = _img()
    out = aug(img)
    assert np.array_equal(out, img)
    assert aug.last_trace == []


def test_bitex_a1_hflip() -> None:
    aug = BitexAugmenter(BitexAugConfig(group="A1", hflip_p=1.0, seed=1))
    img = _img(3)
    out = aug(img)
    assert np.array_equal(out, img[:, ::-1])
    assert aug.last_trace == ["hflip"]


def test_bitex_a2_noise_range_and_clip() -> None:
    aug = BitexAugmenter(BitexAugConfig(group="A2", seed=2))
    img = np.full((32, 32, 3), 200, dtype=np.uint8)
    out = aug(img)
    assert out.dtype == np.uint8
    assert out.max() <= 255
    assert 0.01 <= aug.last_params["noise_sigma_01"] <= 0.05
    assert not np.array_equal(out, img)


def test_bitex_a3_brighten_and_a4_darken() -> None:
    img = np.full((16, 16, 3), 100, dtype=np.uint8)
    a3 = BitexAugmenter(BitexAugConfig(group="A3", seed=3))
    out3 = a3(img)
    assert 110 <= float(out3.mean()) <= 130
    a4 = BitexAugmenter(BitexAugConfig(group="A4", seed=4))
    out4 = a4(img)
    assert 70 <= float(out4.mean()) <= 90


def test_bitex_a5_trace_order_and_reproducibility() -> None:
    cfg = BitexAugConfig(
        group="A5", seed=5, a5_hflip_p=1.0, a5_noise_p=1.0, a5_brighten_p=1.0, a5_darken_p=0.0
    )
    a = BitexAugmenter(cfg)
    b = BitexAugmenter(cfg)
    img = _img(7)
    out_a = a(img)
    out_b = b(img)
    assert np.array_equal(out_a, out_b)
    assert a.last_trace == ["hflip", "gaussian_noise", "brightness_gain"]
    assert a.last_params["gain"] >= 1.1


def test_bitex_config_validation() -> None:
    with pytest.raises(ValueError):
        BitexAugConfig(group="A9").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BitexAugConfig(noise_sigma_range=(0.2, 0.1)).validate()
    with pytest.raises(ValueError):
        BitexAugConfig(bright_gain_range=(0.5, 1.0)).validate()
    with pytest.raises(ValueError):
        BitexAugConfig(darken_gain_range=(1.1, 1.3)).validate()
    with pytest.raises(ValueError):
        BitexAugConfig(hflip_p=1.5).validate()


def test_bitex_config_describe() -> None:
    d = BitexAugConfig(group="A5").describe()
    assert d["order"] == ["hflip", "gaussian_noise", "brightness_gain", "brightness_darken"]
    assert d["A2"]["noise_sigma_01"] == [0.01, 0.05]
    assert d["A3"]["bright_gain"] == [1.1, 1.3]
    assert d["A4"]["darken_gain"] == [0.7, 0.9]
