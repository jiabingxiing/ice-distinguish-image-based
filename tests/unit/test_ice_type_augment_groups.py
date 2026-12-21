"""覆冰类型数据增强单测：A0–A4 行为、标签保持约束、确定性与审计。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.data.augment.ice_type_groups import (
    AugmentConfig,
    IceTypeAugmenter,
    gate_enhancement,
    label_preserving_check,
)


def _img(seed: int = 0, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(20, 230, size=(size, size, 3), dtype=np.uint8)


def _flat(value: int = 128, size: int = 64) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_a0_is_identity() -> None:
    aug = IceTypeAugmenter(AugmentConfig(group="A0"))
    img = _img()
    out = aug(img)
    assert out.dtype == np.uint8
    assert np.array_equal(out, img)
    assert aug.last_trace == []


@pytest.mark.parametrize("group", ["A1", "A2", "A3", "A4"])
def test_groups_preserve_shape_and_dtype(group: str) -> None:
    aug = IceTypeAugmenter(AugmentConfig(group=group, seed=1))
    img = _img()
    for _ in range(5):
        out = aug(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


@pytest.mark.parametrize("group", ["A1", "A2", "A3", "A4"])
def test_groups_are_deterministic_given_seed(group: str) -> None:
    img = _img()
    a = IceTypeAugmenter(AugmentConfig(group=group, seed=7))
    b = IceTypeAugmenter(AugmentConfig(group=group, seed=7))
    for _ in range(4):
        assert np.array_equal(a(img), b(img))
    c = IceTypeAugmenter(AugmentConfig(group=group, seed=9))
    # 不同 seed 至少有一次不同
    differs = any(not np.array_equal(c(img), a(img)) for _ in range(4))
    assert differs


def test_a3_geometry_keeps_content_roughly() -> None:
    """A3 只做小幅几何变换：原图与增强图的均值不应剧烈变化（无黑边引入）。"""
    img = _img()
    aug = IceTypeAugmenter(AugmentConfig(group="A3", seed=2, geom_p=1.0))
    out = aug(img)
    assert abs(float(out.mean()) - float(img.mean())) < 40.0


def test_a3_no_vertical_flip() -> None:
    """垂直翻转会破坏重力相关语义：A3 绝不能出现上下翻转。"""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:8, :, :] = 255  # 顶部亮
    aug = IceTypeAugmenter(AugmentConfig(group="A3", seed=3, geom_p=0.0))
    out = aug(img)
    assert np.array_equal(out, img)


def test_hflip_forbidden_unless_confirmed() -> None:
    """计划 §8.2：水平翻转未获专家确认前不得开启。"""
    cfg = AugmentConfig(group="A1", allow_hflip=True)
    with pytest.raises(ValueError, match="水平翻转"):
        cfg.validate()
    # A0 不涉及翻转，允许 allow_hflip 但无效
    AugmentConfig(group="A0", allow_hflip=True).validate()


def test_config_validation_bounds() -> None:
    with pytest.raises(ValueError):
        AugmentConfig(group="A9").validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AugmentConfig(group="A3", rotate_deg=30.0).validate()
    with pytest.raises(ValueError):
        AugmentConfig(group="A3", shift_scale=0.5).validate()
    with pytest.raises(ValueError):
        AugmentConfig(group="A2", gamma_range=(2.5, 3.0)).validate()
    with pytest.raises(ValueError):
        AugmentConfig(group="A2", jpeg_q_range=(90, 10)).validate()
    with pytest.raises(ValueError):
        AugmentConfig(group="A2", blur_ksize=(4,)).validate()
    with pytest.raises(ValueError):
        AugmentConfig(group="A2", bc_limit=2.0).validate()


def test_a1_brightness_uses_paper_gain_levels() -> None:
    """A1 的亮度增益必须来自论文档位（0.7–0.9 / 1.1–1.3），不是任意连续值。"""
    cfg = AugmentConfig(group="A1", seed=5)
    allowed = set(cfg.brightness_gain)
    assert allowed == {0.7, 0.8, 0.9, 1.1, 1.2, 1.3}
    aug = IceTypeAugmenter(cfg)
    img = _flat(100)
    ratios = set()
    for _ in range(30):
        out = aug(img)
        ratios.add(round(float(out.mean()) / 100.0, 1))
    # 所有实际增益都应落在档位附近（允许噪声扰动的 0.1 粒度）
    for r in ratios:
        assert any(abs(r - g) < 0.12 for g in allowed), f"异常的增益 {r}"


def test_a4_is_combination_not_everything() -> None:
    """A4 组合里单图不应同时叠满所有强扰动（计划 §8.2 最后一条）。"""
    aug = IceTypeAugmenter(AugmentConfig(group="A4", seed=11))
    traces = [len(aug(_img(i % 5))) for i in range(20)]
    assert traces  # 至少能跑
    aug2 = IceTypeAugmenter(AugmentConfig(group="A4", seed=11))
    n_ops = []
    for i in range(40):
        aug2(_img(i % 7))
        n_ops.append(len(aug2.last_trace))
    # 平均每张图的增强算子数应明显少于「全部算子」（这里最多 5 个）
    assert float(np.mean(n_ops)) < 4.0


def test_trace_records_applied_ops() -> None:
    aug = IceTypeAugmenter(AugmentConfig(group="A2", seed=13))
    aug(_img())
    tr = aug.last_trace
    assert isinstance(tr, list)
    allowed = {
        "brightness_contrast",
        "gamma",
        "color_shift",
        "sensor_noise",
        "blur",
        "jpeg",
    }
    assert all(t in allowed for t in tr)
    # last_trace 返回副本，外部修改不影响内部状态
    tr.append("hack")
    assert "hack" not in aug.last_trace


def test_label_preserving_check_reports_stats() -> None:
    r = label_preserving_check(_img())
    assert set(r) >= {"mean", "std", "max_mean_shift", "max_std_ratio"}
    assert 0 <= r["mean"] <= 255


def test_gate_enhancement_accepts_mild_rejects_extreme() -> None:
    base = _flat(120)
    ok, why = gate_enhancement(base, _flat(130))
    assert ok, why
    ok2, why2 = gate_enhancement(base, _flat(250))
    assert not ok2
    assert "亮度偏移" in why2


def test_gate_enhancement_rejects_contrast_collapse() -> None:
    base = _img(seed=3, size=32)
    collapsed = _flat(int(base.mean()))
    ok, why = gate_enhancement(base, collapsed, max_std_ratio=2.0)
    assert not ok
    assert "对比度" in why


def test_from_config_reads_augment_block() -> None:
    cfg = {"augment": {"group": "A2", "seed": 123, "bc_limit": 0.2, "jpeg_p": 0.5}}
    c = AugmentConfig.from_config(cfg)
    assert c.group == "A2"
    assert c.seed == 123
    assert c.bc_limit == 0.2
    assert c.jpeg_p == 0.5


def test_augment_never_writes_files() -> None:
    """AGENTS.md：`features/*` 无 IO；增强模块同样只能纯内存操作。"""
    import inspect

    from grid_ice_vision.data.augment import ice_type_groups as mod

    src = inspect.getsource(mod)
    for forbidden in ("open(", "imwrite", "Path(", "logging.", "print("):
        assert forbidden not in src, f"增强模块不应出现 {forbidden}"
