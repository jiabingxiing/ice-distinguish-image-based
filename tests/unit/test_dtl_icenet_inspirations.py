"""DTL-IceNet 融合改造 Stage 0 单元测试：CASP 注意力、椭圆截面厚度与 ignore_index 掩码损失。"""

from __future__ import annotations

import pytest
import torch

from grid_ice_vision.common.constants import RHO_STANDARD
from grid_ice_vision.features.ice.model import CoordAtt, StripPooling, UNetLite
from grid_ice_vision.features.severity.thickness import (
    elliptical_equivalent_thickness_mm,
    equivalent_thickness_mm,
    ice_mass_per_meter,
)
from grid_ice_vision.training.losses import (
    BoundaryLoss,
    DiceLoss,
    FocalLoss,
    SegmentationLoss,
)


# ------------------------------------------------------------------ CASP 模块与 UNetLite
def test_coordatt_and_strip_pooling_shapes_and_backward() -> None:
    for h, w in ((16, 16), (15, 20)):
        x = torch.randn(2, 64, h, w, requires_grad=True)
        ca = CoordAtt(64, 64)
        sp = StripPooling(64)
        out = sp(ca(x))
        assert out.shape == x.shape
        loss = out.sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize(("h", "w"), [(512, 512), (480, 640)])
def test_unetlite_casp_forward_and_backward(h: int, w: int) -> None:
    model = UNetLite(pretrained=False, use_casp=True)
    assert model.use_casp is True
    x = torch.randn(1, 3, h, w, requires_grad=True)
    logits = model(x)
    assert logits.shape == (1, 4, h, w)
    logits.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_unetlite_casp_onnx_export(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("onnxruntime")
    from grid_ice_vision.deployment.export import export_and_verify

    torch.manual_seed(0)
    model = UNetLite(pretrained=False, use_casp=True).eval()
    res = export_and_verify(model, tmp_path / "unet_casp.onnx", (1, 3, 64, 64))
    assert res["passed"], res


def test_unetlite_default_keeps_identity_bottleneck() -> None:
    model = UNetLite(pretrained=False)
    assert model.use_casp is False
    assert isinstance(model.bottleneck, torch.nn.Identity)


# ------------------------------------------------------------------ 椭圆截面等效厚度
def test_elliptical_matches_circular_when_a_equals_b() -> None:
    for d0 in (20.0, 30.0):
        for d_rad in (0.0, 3.0, 8.5, 15.0):
            for rho in (350.0, 600.0, 900.0):
                diam = d0 + 2.0 * d_rad
                d_ell = elliptical_equivalent_thickness_mm(diam, diam, d0, rho_ice=rho)
                d_cir = equivalent_thickness_mm(d_rad, d0, rho_ice=rho)
                assert abs(d_ell - d_cir) < 1e-9


def test_elliptical_zero_clamp_when_area_not_larger_than_bare() -> None:
    assert elliptical_equivalent_thickness_mm(30.0, 30.0, 30.0) == 0.0
    assert elliptical_equivalent_thickness_mm(25.0, 30.0, 30.0) == 0.0
    assert elliptical_equivalent_thickness_mm(40.0, 20.0, 30.0) == 0.0


def test_elliptical_monotonic_and_density_scaling() -> None:
    vals = [elliptical_equivalent_thickness_mm(a, 34.0, 30.0, 600.0) for a in (32.0, 38.0, 46.0)]
    assert vals == sorted(vals)
    assert vals[0] < vals[1] < vals[2]

    low_rho = elliptical_equivalent_thickness_mm(44.0, 36.0, 30.0, rho_ice=350.0)
    high_rho = elliptical_equivalent_thickness_mm(44.0, 36.0, 30.0, rho_ice=900.0)
    assert low_rho < high_rho


def test_elliptical_mass_conservation_roundtrip() -> None:
    import math

    a_mm, b_mm, d0_mm, rho = 48.0, 36.0, 30.0, 600.0
    d_eq = elliptical_equivalent_thickness_mm(a_mm, b_mm, d0_mm, rho_ice=rho)
    mass_ellipse = rho * (math.pi / 4.0) * (a_mm * b_mm - d0_mm**2) * 1e-6
    mass_equiv = ice_mass_per_meter(d_eq, d0_mm, RHO_STANDARD)
    assert mass_equiv == pytest.approx(mass_ellipse, rel=1e-9)


@pytest.mark.parametrize(
    ("a", "b", "d0", "rho_ice", "rho_std"),
    [
        (40.0, 40.0, 0.0, 900.0, 900.0),
        (0.0, 40.0, 30.0, 900.0, 900.0),
        (40.0, -5.0, 30.0, 900.0, 900.0),
        (40.0, 40.0, 30.0, 0.0, 900.0),
        (40.0, 40.0, 30.0, 900.0, -1.0),
    ],
)
def test_elliptical_invalid_inputs_raise(
    a: float, b: float, d0: float, rho_ice: float, rho_std: float
) -> None:
    with pytest.raises(ValueError):
        elliptical_equivalent_thickness_mm(a, b, d0, rho_ice=rho_ice, rho_std=rho_std)


# ------------------------------------------------------------------ ignore_index 掩码损失
def test_segmentation_loss_ignores_255_gradients_and_matches_masked_subset() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 4, 16, 16, requires_grad=True)
    target = torch.randint(0, 4, (2, 16, 16))
    target[:, :4, :] = 255
    target[:, :, 12:] = 255

    crit = SegmentationLoss(ignore_index=255)
    loss = crit(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    # 被 ignore_index=255 屏蔽区域的梯度必须严格为 0
    assert float(logits.grad[:, :, :4, :].abs().max()) == 0.0
    assert float(logits.grad[:, :, :, 12:].abs().max()) == 0.0
    # 有效区域仍有非零梯度
    assert float(logits.grad[:, :, 4:, :12].abs().max()) > 0.0

    # FocalLoss 在仅传入有效像素时与 ignore_index=255 一致
    valid = target != 255
    focal_masked = FocalLoss()(logits[:, 2], (target == 2).float(), valid_mask=valid)
    focal_sub = FocalLoss()(logits[:, 2][valid].detach(), (target[valid] == 2).float())
    assert float(focal_masked.detach()) == pytest.approx(float(focal_sub.detach()), abs=1e-6)


def test_segmentation_and_sublosses_all_ignored_safe_zero_no_nan() -> None:
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.full((2, 8, 8), 255, dtype=torch.long)

    crit = SegmentationLoss(ignore_index=255)
    loss = crit(logits, target)
    assert torch.isfinite(loss)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().max()) == 0.0

    zeros = torch.zeros(2, 8, 8, dtype=torch.bool)
    for sub in (DiceLoss(), FocalLoss(), BoundaryLoss()):
        l_sub = sub(logits[:, 2], (target == 2).float(), valid_mask=zeros)
        assert torch.isfinite(l_sub)
        assert float(l_sub.detach()) == 0.0
