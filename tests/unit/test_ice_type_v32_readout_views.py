"""V3.2 P2 patch readout / P3 views / P4 local texture 单测（不依赖 CUDA 与外部数据）。"""

from __future__ import annotations

import numpy as np
import torch

from grid_ice_vision.features.ice_type.local_texture import (
    LocalGlcmConfig,
    LocalLbpConfig,
    _shift_pairs,
    local_glcm_tokens,
    local_lbp_tokens,
    window_valid_mask,
)
from grid_ice_vision.features.ice_type.patch_readout_v32 import (
    LayerSpecificPatchAttention,
    PatchReadoutV32,
    masked_attention_pool,
)
from grid_ice_vision.features.ice_type.texture_tokens import (
    build_texture_tokens,
    default_texture_configs,
    fit_scaler,
)
from grid_ice_vision.features.ice_type.tokens import AttentionPooling, TokenReadout
from grid_ice_vision.features.ice_type.views_v32 import (
    content_mask,
    letterbox_geometry,
    patch_coverage,
    patch_valid_mask,
    patch_valid_mask_from_hw,
)


def _tokens(b: int = 2, nl: int = 4, n: int = 7, c: int = 8) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "patch": torch.randn(b, nl, n, c, generator=g),
        "cls": torch.randn(b, nl, c, generator=g),
    }


# ------------------------------------------------------------------ readout


def test_m0_matches_v31_manual_definition() -> None:
    tr = TokenReadout("ml_patch_attn", embed_dim=8, num_layers=4, attn_hidden=16, dropout=0.0)
    v32 = PatchReadoutV32("ml_patch_attn", embed_dim=8, num_layers=4, attn_hidden=16, dropout=0.0)
    v32.shared_attn.load_state_dict(tr.layer_attn.state_dict())
    t = _tokens()
    with torch.no_grad():
        want = tr(t)
        got, info = v32.forward_with_attention(t)
    assert torch.allclose(got, want, atol=1e-6)
    # 逐层 mean 的算术平均 == 结果
    with torch.no_grad():
        pooled = [tr.layer_attn(t["patch"][:, i])[0] for i in range(4)]
        assert torch.allclose(got, torch.stack(pooled, 1).mean(1), atol=1e-6)
    assert info["patch_weights"].shape == (2, 4, 7)


def test_m1_layers_are_independent() -> None:
    m = LayerSpecificPatchAttention(8, 3, attn_hidden=16)
    assert len(m.layer_attns) == 3
    app0 = m.layer_attns[0].score[0].weight
    app1 = m.layer_attns[1].score[0].weight
    assert app0 is not app1
    assert app0.data_ptr() != app1.data_ptr()


def test_m2_layer_weight_softmax_sums_to_one() -> None:
    r = PatchReadoutV32("ml_patch_attn_layer_static", embed_dim=8, num_layers=4, attn_hidden=16)
    _, info = r.forward_with_attention(_tokens())
    lw = info["layer_weights"]
    assert torch.allclose(lw.sum(), torch.tensor(1.0), atol=1e-5)
    rd = PatchReadoutV32("ml_patch_attn_layer_dynamic", embed_dim=8, num_layers=4, attn_hidden=16)
    _, info2 = rd.forward_with_attention(_tokens())
    assert torch.allclose(info2["layer_weights"].sum(dim=1), torch.ones(2), atol=1e-5)


def test_m3_cls_guided_shapes() -> None:
    r = PatchReadoutV32("ml_patch_attn_cls_guided", embed_dim=8, num_layers=4, attn_hidden=16)
    feat, info = r.forward_with_attention(_tokens())
    assert feat.shape == (2, 8)
    assert info["patch_weights"].shape == (2, 4, 7)


def test_masked_attention_ignores_invalid_tokens() -> None:
    attn = AttentionPooling(8, 16)
    t = _tokens()["patch"][:, 0]
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[:, 3:] = False
    p1, a1 = masked_attention_pool(attn, t, mask)
    t2 = t.clone()
    t2[:, 3:] = 1e6  # 无效位置塞入大数，不得影响结果
    p2, _a2 = masked_attention_pool(attn, t2, mask)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert float(a1[:, 3:].abs().max()) == 0.0
    assert torch.allclose(a1.sum(1), torch.ones(2), atol=1e-6)


def test_register_tokens_do_not_enter_spatial_patch() -> None:
    r = PatchReadoutV32("ml_patch_attn", embed_dim=8, num_layers=4, attn_hidden=16)
    t = _tokens()
    out1 = r(t)
    t2 = dict(t)
    t2["register_mean"] = torch.randn(2, 4, 8)
    out2 = r(t2)
    assert torch.allclose(out1, out2, atol=1e-6)


# ------------------------------------------------------------------ views


def test_letterbox_geometry_matches_letterbox() -> None:
    from grid_ice_vision.data.transforms.common import letterbox

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = letterbox(img, 224, 114)
    g = letterbox_geometry(480, 640, 224)
    assert (g.nh, g.nw) == (round(480 * 224 / 640), 224)
    assert g.top == (224 - g.nh) // 2
    assert content_mask(g).sum() == g.nh * g.nw
    assert out.shape == (224, 224, 3)


def test_patch_valid_mask_edges() -> None:
    g = letterbox_geometry(480, 640, 224)
    cov = patch_coverage(g, (14, 14))
    assert cov.shape == (14, 14)
    assert (cov >= 0.5).sum() > 0
    # 全 padding 的 patch 必为 invalid（构造超小内容区）
    g2 = letterbox_geometry(100, 4000, 224)
    m = patch_valid_mask(g2, (14, 14))
    assert m.sum() == 0 or not m.all()


def test_patch_valid_mask_from_hw_shape() -> None:
    m = patch_valid_mask_from_hw(480, 640, 224, (14, 14))
    assert m.shape == (196,) and m.dtype == bool


def test_odd_size_and_non_square() -> None:
    g = letterbox_geometry(333, 517, 224)
    assert g.size == 224 and g.nh <= 224 and g.nw <= 224
    cov = patch_coverage(g, (14, 14))
    assert cov.min() >= 0 and cov.max() <= 1


# ------------------------------------------------------------------ local texture


def test_local_glcm_shape_and_const_window() -> None:
    g = np.full((224, 224), 128, dtype=np.uint8)
    cfg = LocalGlcmConfig(levels=32, window_size=24)
    x = local_glcm_tokens(g, (14, 14), cfg)
    assert x.shape == (196, cfg.feature_dim)
    # 常量窗口：contrast == 0, entropy == 0, energy == 1, homogeneity == 1
    names = cfg.feature_names()
    assert "lglcm_contrast_mean" in names
    assert float(np.abs(x[:, names.index("lglcm_contrast_mean")]).max()) < 1e-5
    assert float(x[:, names.index("lglcm_energy_mean")].min()) > 0.99


def test_local_glcm_quantize_and_distance() -> None:
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    cfg = LocalGlcmConfig(levels=8, distances=(1,), window_size=16)
    x = local_glcm_tokens(g, (2, 2), cfg)
    assert np.isfinite(x).all()
    # 距离 2 与距离 1 结果应不同（方向/距离确实进入统计）
    x2 = local_glcm_tokens(g, (2, 2), LocalGlcmConfig(levels=8, distances=(2,), window_size=16))
    assert not np.allclose(x, x2)


def test_shift_pairs() -> None:
    w = np.arange(16).reshape(1, 4, 4)
    a, b = _shift_pairs(w, 1, 1)
    assert a.shape == (1, 3, 3) and b.shape == (1, 3, 3)
    assert int(a[0, 0, 0]) == 0 and int(b[0, 0, 0]) == 5


def test_local_lbp_bins_and_normalization() -> None:
    rng = np.random.default_rng(1)
    g = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    cfg = LocalLbpConfig(points=8, radius=1, window_size=16)
    x = local_lbp_tokens(g, (4, 4), cfg)
    assert x.shape == (16, cfg.n_bins) == (16, 10)
    assert np.allclose(x.sum(axis=1), 1.0, atol=1e-4)
    assert (x >= 0).all()


def test_window_valid_mask_all_padding() -> None:
    from grid_ice_vision.features.ice_type.views_v32 import letterbox_geometry

    g = letterbox_geometry(100, 4000, 224)
    m = window_valid_mask(g, (14, 14), 24)
    assert m.dtype == bool and m.shape == (196,)
    assert not m.all()


def test_fit_scaler_uses_given_train_only() -> None:
    x = np.asarray([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]], dtype=np.float32)
    v = np.asarray([True, True, False])
    sc = fit_scaler(x, v)
    assert np.allclose(sc["mu"], [2.0, 3.0])
    assert np.allclose(sc["sd"], [1.0 + 1e-6, 1.0 + 1e-6], atol=1e-5)


def test_texture_config_registry_shape() -> None:
    cfgs = default_texture_configs()
    assert "lglcm_l32_w24" in cfgs
    c = cfgs["lglcm_l32_w24"]
    assert len(c.feature_names()) == c.feature_dim
    d = c.describe()
    assert d["glcm"]["levels"] == 32 and d["window_size"] == 24
    assert d["feature_names"] == c.feature_names()


def test_build_texture_tokens_matches_dim() -> None:
    g = np.random.default_rng(2).integers(0, 256, (224, 224), dtype=np.uint8)
    cfg = default_texture_configs()["lglcm_l32_w24"]
    out = build_texture_tokens(g, (14, 14), cfg, geom=letterbox_geometry(224, 224, 224))
    assert out["tokens"].shape[1] == cfg.feature_dim
    assert out["valid"].shape == (196,)
