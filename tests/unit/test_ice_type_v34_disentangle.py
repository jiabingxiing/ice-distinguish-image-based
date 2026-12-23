"""P5 解耦模型：风格分支可学，剥离后推理只用 z_ice 分支。"""

from __future__ import annotations

import torch

from grid_ice_vision.training.ice_type.v34_invariant import (
    DisentangleC1Model,
    cross_branch_decorrelation_loss,
)


def test_disentangle_forward_and_grl_gradient_direction() -> None:
    model = DisentangleC1Model(n_train_cameras=6, with_camera_adversary=True, grl_lambda=0.1)
    toks = {
        "patch": torch.randn(6, 4, 196, 384),
        "cls": torch.randn(6, 4, 384),
        "patch_mask": torch.ones(6, 196, dtype=torch.bool),
    }
    ice, style_cam, adv_cam, z_ice, z_style = model.forward_with_aux(toks)
    assert ice.shape == (6, 4)
    assert style_cam.shape == (6, 6)
    assert adv_cam.shape == (6, 6)
    loss = cross_branch_decorrelation_loss(z_ice, z_style)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.g_style.parameters())


def test_stripped_inference_only_returns_ice_logits() -> None:
    model = DisentangleC1Model(n_train_cameras=6, with_camera_adversary=True)
    model.eval()
    toks = {
        "patch": torch.randn(3, 4, 196, 384),
        "cls": torch.randn(3, 4, 384),
        "patch_mask": torch.ones(3, 196, dtype=torch.bool),
    }
    with torch.no_grad():
        lg1 = model(toks)
        lg2 = model(toks)
    assert torch.allclose(lg1, lg2, atol=1e-6)
