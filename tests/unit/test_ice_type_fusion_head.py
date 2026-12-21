"""覆冰类型融合头单测：形状、梯度流、门控语义与数值稳定性。"""

from __future__ import annotations

import pytest
import torch

from grid_ice_vision.features.ice_type.fusion_head import (
    ConcatFusion,
    CrossAttentionFusion,
    GatedFusion,
    HadamardFusion,
    TextureGuidedHead,
    make_fusion,
)

VIS, TEX, B, C = 64, 24, 5, 4


def _tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return (
        torch.randn(B, VIS),
        torch.randn(B, TEX),
        torch.rand(B),
    )


@pytest.mark.parametrize("fusion", ["concat", "gated", "hadamard"])
def test_head_forward_shapes(fusion: str) -> None:
    fv, ft, q = _tensors()
    head = TextureGuidedHead(
        visual_dim=VIS,
        texture_dim=TEX,
        num_classes=C,
        fusion=fusion,  # type: ignore[arg-type]
    )
    logits = head(fv, ft, q)
    assert logits.shape == (B, C)
    assert torch.all(torch.isfinite(logits))


def test_head_visual_only() -> None:
    fv, _, _ = _tensors()
    head = TextureGuidedHead(visual_dim=VIS, num_classes=C, fusion="none")
    assert head(fv).shape == (B, C)
    with pytest.raises(ValueError):
        TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="none")


def test_head_requires_texture_for_fusion() -> None:
    fv, _, _ = _tensors()
    head = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="concat")
    with pytest.raises(ValueError):
        head(fv, None)


def test_gated_requires_quality_when_enabled() -> None:
    fv, ft, _ = _tensors()
    head = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="gated", use_quality=True)
    with pytest.raises(ValueError):
        head(fv, ft, None)
    # 关掉 quality 后必须能跑通，用于「去掉 q_image」的对照实验
    head2 = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="gated", use_quality=False)
    assert head2(fv, ft, None).shape == (B, C)


def test_gated_alpha_is_bounded_and_recorded() -> None:
    fv, ft, q = _tensors()
    head = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="gated")
    head(fv, ft, q)
    alpha = head.gate_values()
    assert alpha is not None
    assert alpha.shape == (B, 1)
    assert torch.all(alpha > 0) and torch.all(alpha < 1)


def test_gated_quality_changes_gate() -> None:
    """同类视觉/纹理输入下，质量分数不同必须改变门控（证明 q_image 真的进了门控）。"""
    torch.manual_seed(1)
    fv = torch.randn(2, VIS)
    ft = torch.randn(2, TEX)
    head = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="gated", use_quality=True)
    head.eval()
    with torch.no_grad():
        head(fv, ft, torch.tensor([0.05, 0.95]))
        a = head.gate_values()
    assert a is not None
    assert not torch.allclose(a[0], a[1], atol=1e-6)


def test_gate_values_none_for_non_gated() -> None:
    fv, ft, q = _tensors()
    head = TextureGuidedHead(visual_dim=VIS, texture_dim=TEX, fusion="concat")
    head(fv, ft, q)
    assert head.gate_values() is None


@pytest.mark.parametrize("fusion", ["concat", "gated", "hadamard"])
def test_gradients_flow_to_head_parameters(fusion: str) -> None:
    fv, ft, q = _tensors()
    head = TextureGuidedHead(
        visual_dim=VIS,
        texture_dim=TEX,
        num_classes=C,
        fusion=fusion,  # type: ignore[arg-type]
    )
    logits = head(fv, ft, q)
    loss = logits.logsumexp(dim=-1).mean()
    loss.backward()
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads if g is not None)


def test_cross_attention_needs_tokens_and_works() -> None:
    torch.manual_seed(0)
    tokens = torch.randn(B, 16, VIS)
    ft = torch.randn(B, TEX)
    head = TextureGuidedHead(
        visual_dim=VIS, texture_dim=TEX, num_classes=C, fusion="cross_attention"
    )
    assert head(tokens, ft).shape == (B, C)
    with pytest.raises(ValueError):
        head(torch.randn(B, VIS), ft)


def test_cross_attention_embed_dim_divisibility() -> None:
    with pytest.raises(ValueError):
        CrossAttentionFusion(VIS, TEX, embed_dim=100, num_heads=7)


def test_fusion_modules_io_shapes() -> None:
    fv, ft, q = _tensors()
    concat = ConcatFusion(VIS, TEX)
    assert concat(fv, ft).shape == (B, VIS + TEX)
    assert concat.out_dim == VIS + TEX

    had = HadamardFusion(VIS, TEX, proj_dim=32)
    out = had(fv, ft)
    assert out.shape == (B, 3 * 32)
    assert had.out_dim == 3 * 32

    gated = GatedFusion(VIS, TEX, proj_dim=32, use_quality=True)
    assert gated(fv, ft, q).shape == (B, 2 * 32)

    attn = CrossAttentionFusion(VIS, TEX, embed_dim=64, num_heads=4)
    assert attn(torch.randn(B, 9, VIS), ft).shape == (B, 3 * 64)


def test_make_fusion_dispatch() -> None:
    assert isinstance(make_fusion("concat", VIS, TEX), ConcatFusion)
    assert isinstance(make_fusion("gated", VIS, TEX), GatedFusion)
    assert isinstance(make_fusion("hadamard", VIS, TEX), HadamardFusion)
    assert isinstance(make_fusion("cross_attention", VIS, TEX, embed_dim=64), CrossAttentionFusion)
    assert isinstance(make_fusion("none", VIS, 0), torch.nn.Identity)
    with pytest.raises(ValueError):
        make_fusion("nope", VIS, TEX)  # type: ignore[arg-type]


def test_head_hidden_layer_and_config() -> None:
    cfg = {
        "fusion": {
            "type": "gated",
            "hidden": 32,
            "proj_dim": 16,
            "use_quality": True,
            "dropout": 0.1,
        }
    }
    head = TextureGuidedHead.from_config(visual_dim=VIS, texture_dim=TEX, cfg=cfg, num_classes=C)
    assert head.head is not None
    assert head.feat_dim == 32
    fv, ft, q = _tensors()
    assert head(fv, ft, q).shape == (B, C)


def test_extreme_inputs_stay_finite() -> None:
    """大幅值输入不应产生 NaN/Inf（小样本训练里特征尺度差异常见）。"""
    fv = torch.full((B, VIS), 1e3)
    ft = torch.full((B, TEX), 1e3)
    q = torch.ones(B)
    for fusion in ("concat", "gated", "hadamard"):
        head = TextureGuidedHead(
            visual_dim=VIS,
            texture_dim=TEX,
            num_classes=C,
            fusion=fusion,  # type: ignore[arg-type]
        )
        logits = head(fv, ft, q)
        assert torch.all(torch.isfinite(logits)), f"{fusion} 产生非有限值"
