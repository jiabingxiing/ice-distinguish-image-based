"""覆冰类型纹理特征单测：数值范围、确定性、方向/距离配置、量化边界与泄漏防护。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.features.ice_type.texture import (
    GLCM_FEATURE_NAMES,
    GlcmConfig,
    LbpConfig,
    extract_glcm_features,
    extract_lbp_features,
    extract_texture_vector,
    glcm_features_from_matrix,
    glcm_matrix,
    glcm_texture_map,
    quantize_gray,
    texture_feature_names,
    to_gray,
    windowed_offsets,
)


def _constant_gray(value: int = 128, size: int = 64) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def _random_gray(seed: int = 0, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def _stripes(size: int = 64, period: int = 4) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for x in range(size):
        v = 255 if (x // period) % 2 == 0 else 0
        img[:, x, :] = v
    return img


def _grain(seed: int = 7, size: int = 64) -> np.ndarray:
    """颗粒纹理：中等灰度 + 高频随机扰动。"""
    rng = np.random.default_rng(seed)
    base = np.full((size, size), 128, dtype=np.int16)
    noise = rng.integers(-40, 41, size=(size, size), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)[:, :, None].repeat(3, axis=2)


def test_to_gray_accepts_color_and_gray() -> None:
    assert to_gray(_random_gray()).shape == (64, 64)
    gray = np.full((16, 16), 9, dtype=np.uint8)
    assert to_gray(gray).shape == (16, 16)
    with pytest.raises(ValueError):
        to_gray(np.zeros((16, 16, 2), dtype=np.uint8))


def test_quantize_gray_never_overflows() -> None:
    img = np.array([[0, 1, 127, 255]], dtype=np.uint8)
    for levels in (2, 32, 64, 128, 256):
        q = quantize_gray(img, levels)
        assert q.dtype == np.uint8
        assert int(q.min()) >= 0
        assert int(q.max()) <= levels - 1, f"levels={levels} 量化越界: {q}"
    assert np.array_equal(quantize_gray(img, 256), img)
    with pytest.raises(ValueError):
        quantize_gray(img, 1)
    with pytest.raises(ValueError):
        quantize_gray(img, 257)


def test_windowed_offsets_cover_four_directions() -> None:
    offs = windowed_offsets(2)
    assert set(offs) == {0.0, 45.0, 90.0, 135.0}
    assert offs[0.0] == (0, 2)
    assert offs[90.0] == (-2, 0)
    assert offs[45.0] == (-2, 2)
    assert offs[135.0] == (-2, -2)


def test_glcm_features_on_constant_image() -> None:
    """常量图：所有像素对同灰度 → contrast/dissimilarity/homogeneity 之外全部退化。"""
    gray = to_gray(_constant_gray(128))
    q = quantize_gray(gray, 64)
    p = glcm_matrix(q, distance=1, angle=0.0, levels=64)
    assert pytest.approx(1.0) == p.sum()
    feats = glcm_features_from_matrix(p)
    assert feats["contrast"] == pytest.approx(0.0, abs=1e-9)
    assert feats["dissimilarity"] == pytest.approx(0.0, abs=1e-9)
    assert feats["homogeneity"] == pytest.approx(1.0)
    assert feats["energy"] == pytest.approx(1.0)
    assert feats["entropy"] == pytest.approx(0.0, abs=1e-12)
    # 退化：相关性无定义、峰度方差为 0 —— 都必须是 0 而不是 NaN/Inf
    assert feats["correlation"] == 0.0
    assert feats["kurtosis"] == 0.0


def test_glcm_features_on_random_image_are_finite() -> None:
    gray = to_gray(_random_gray())
    q = quantize_gray(gray, 64)
    p = glcm_matrix(q, distance=1, angle=0.0, levels=64)
    feats = glcm_features_from_matrix(p)
    for name in GLCM_FEATURE_NAMES:
        assert np.isfinite(feats[name]), f"{name} 非有限值: {feats[name]}"
    # 随机图对比度高、相关性接近 0
    assert feats["contrast"] > 100.0
    assert abs(feats["correlation"]) < 0.15


def test_glcm_discriminates_structured_textures() -> None:
    """水平条纹的方向性应体现在 0°/90° 对比度差异上（纹理语义的正确性检查）。"""
    cfg = GlcmConfig(distances=(1,), angles=(0.0, 90.0), levels=64)
    feats = extract_glcm_features(_stripes(), cfg)
    # 顺序：contrast_a0, ..., contrast_a90 ...
    contrast_a0 = float(feats[cfg.features.index("contrast") * 2 + 0])
    contrast_a90 = float(feats[cfg.features.index("contrast") * 2 + 1])
    # 竖条纹：水平相邻像素跨条纹 → 0° 对比度远大于 90°
    assert contrast_a0 > 10 * max(contrast_a90, 1e-6)


def test_glcm_grain_differs_from_constant() -> None:
    cfg = GlcmConfig(distances=(1,), angles=(0.0,))
    f_const = extract_glcm_features(_constant_gray(), cfg)
    f_grain = extract_glcm_features(_grain(), cfg)
    assert float(f_grain[0]) > float(f_const[0]) + 1.0  # contrast
    assert float(f_grain[5]) > float(f_const[5]) + 0.1  # entropy


def test_glcm_config_shapes_are_stable() -> None:
    img = _random_gray()
    for distances in [(1,), (1, 2), (1, 2, 4)]:
        for angles in [(0.0, 45.0, 90.0), (0.0, 45.0, 90.0, 135.0)]:
            for levels in (32, 64, 128):
                cfg = GlcmConfig(distances=distances, angles=angles, levels=levels)
                vec = extract_glcm_features(img, cfg)
                assert vec.shape == (cfg.feature_dim,)
                assert np.all(np.isfinite(vec))
                assert len(texture_feature_names(glcm=cfg)) == cfg.feature_dim


def test_glcm_is_deterministic() -> None:
    img = _grain()
    cfg = GlcmConfig(distances=(1, 2), angles=(0.0, 45.0, 90.0, 135.0), levels=64)
    a = extract_glcm_features(img, cfg)
    b = extract_glcm_features(img, cfg)
    assert np.array_equal(a, b)


def test_glcm_windowed_mode_matches_global_on_uniform_texture() -> None:
    img = _grain()
    global_cfg = GlcmConfig(distances=(1,), angles=(0.0,), levels=64, mode="global")
    win_cfg = GlcmConfig(distances=(1,), angles=(0.0,), levels=64, mode="windowed", window_size=16)
    g = extract_glcm_features(img, global_cfg)
    w = extract_glcm_features(img, win_cfg)
    assert g.shape == w.shape == (len(global_cfg.features),)
    # 同一平稳纹理上，窗口均值应与全局统计同量级（允许 2 倍差异）
    assert 0.5 * float(g[0]) < float(w[0]) < 2.0 * float(g[0])


def test_glcm_window_larger_than_image_does_not_crash() -> None:
    img = _random_gray(size=16)
    cfg = GlcmConfig(distances=(4,), angles=(0.0,), levels=64, mode="windowed", window_size=32)
    vec = extract_glcm_features(img, cfg)
    assert np.all(np.isfinite(vec))
    assert np.all(vec == 0.0)


def test_glcm_config_validation() -> None:
    with pytest.raises(ValueError):
        GlcmConfig(distances=(0,)).validate()
    with pytest.raises(ValueError):
        GlcmConfig(angles=(180.0,)).validate()
    with pytest.raises(ValueError):
        GlcmConfig(levels=1).validate()
    with pytest.raises(ValueError):
        GlcmConfig(window_size=1).validate()
    with pytest.raises(ValueError):
        GlcmConfig(mode="unknown").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GlcmConfig(features=("nope",)).validate()


def test_glcm_symmetric_affects_only_correlation_scale() -> None:
    """对称化不应改变 contrast/dissimilarity/homogeneity（它们对 (i,j) 与 (j,i) 对称）。"""
    gray = to_gray(_grain())
    q = quantize_gray(gray, 64)
    p_sym = glcm_matrix(q, distance=1, angle=45.0, levels=64, symmetric=True)
    p_asym = glcm_matrix(q, distance=1, angle=45.0, levels=64, symmetric=False)
    fs = glcm_features_from_matrix(p_sym)
    fa = glcm_features_from_matrix(p_asym)
    assert fs["contrast"] == pytest.approx(fa["contrast"], rel=1e-9)
    assert fs["dissimilarity"] == pytest.approx(fa["dissimilarity"], rel=1e-9)
    assert fs["homogeneity"] == pytest.approx(fa["homogeneity"], rel=1e-9)


def test_glcm_roi_only_semantics_via_crop() -> None:
    """`roi_only` 由调用方裁切实现：ROI 外内容不得影响 ROI 内纹理统计。"""
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[:, :32] = 0
    base[:, 32:] = 255
    roi = base[:, 32:]
    cfg = GlcmConfig(distances=(1,), angles=(0.0,), levels=64)
    f_roi = extract_glcm_features(roi, cfg)
    f_pure = extract_glcm_features(np.full((64, 32, 3), 255, dtype=np.uint8), cfg)
    assert np.allclose(f_roi, f_pure)


def test_lbp_config_and_features() -> None:
    cfg = LbpConfig()
    assert cfg.feature_dim == 10
    vec = extract_lbp_features(_grain(), cfg)
    assert vec.shape == (10,)
    assert vec.sum() == pytest.approx(1.0, abs=1e-5)
    assert np.all(vec >= 0.0)
    assert len(texture_feature_names(lbp=cfg, include=("lbp",))) == 10


def test_lbp_constant_image_goes_to_single_bin() -> None:
    vec = extract_lbp_features(_constant_gray(), LbpConfig())
    assert vec.sum() == pytest.approx(1.0, abs=1e-5)
    assert float(vec.max()) > 0.95


def test_extract_texture_vector_concatenation_order() -> None:
    img = _grain()
    glcm = GlcmConfig(distances=(1,), angles=(0.0, 45.0), levels=64, features=("contrast",))
    lbp = LbpConfig()
    vec = extract_texture_vector(img, glcm=glcm, lbp=lbp, include=("glcm", "lbp"))
    names = texture_feature_names(glcm=glcm, lbp=lbp, include=("glcm", "lbp"))
    assert vec.shape == (len(names),) == (2 + 10,)
    assert names[:2] == ["contrast_d1_a0", "contrast_d1_a45"]
    assert names[2] == "lbp_u0"
    with pytest.raises(ValueError):
        extract_texture_vector(img, include=())


def test_glcm_texture_map_shape_and_single_feature() -> None:
    img = _stripes()
    cfg = GlcmConfig(distances=(1,), angles=(0.0,), levels=64, window_size=8)
    m = glcm_texture_map(img, cfg=cfg, feature="contrast")
    assert m.shape == img.shape[:2]
    assert m.dtype == np.float32
    assert np.all(np.isfinite(m))
    with pytest.raises(ValueError):
        glcm_texture_map(img, cfg=cfg, feature="nope")


def test_texture_scaler_fit_only_on_train() -> None:
    """标准化统计量只能来自 train（本模块不持有 scaler，这里锁定「纯函数」性质）。"""
    train = np.stack([extract_glcm_features(_grain(seed=i), GlcmConfig()) for i in range(4)])
    mu = train.mean(axis=0)
    sd = train.std(axis=0) + 1e-6
    val = extract_glcm_features(_grain(seed=99), GlcmConfig())
    z_val = (val - mu) / sd
    # 变换后的验证向量必须用训练统计量，且不得反向修改 mu/sd
    assert z_val.shape == val.shape
    assert np.all(np.isfinite(z_val))
    mu_after = train.mean(axis=0)
    assert np.array_equal(mu, mu_after)
