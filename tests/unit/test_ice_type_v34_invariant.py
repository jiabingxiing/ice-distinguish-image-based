# ruff: noqa: E501
"""P3 Patch 级不变性：梯度必须到达分类路径共享参数，且忽略无效 Patch。"""

from __future__ import annotations

import torch

from grid_ice_vision.training.ice_type.v34_invariant import (
    InvariantC1Model,
    masked_patch_cosine_loss,
    symmetric_kl_loss,
)


def test_invariance_loss_gradient_reaches_classification_path() -> None:
    torch.manual_seed(0)
    model = InvariantC1Model(use_adapter=True, dropout=0.0, adapter_dropout=0.0)
    b, num_l, n, c = 4, 4, 196, 384
    mask = torch.ones((b, n), dtype=torch.bool)
    mask[:, -10:] = False
    tok1 = {
        "patch": torch.randn(b, num_l, n, c),
        "cls": torch.randn(b, num_l, c),
        "patch_mask": mask,
    }
    tok2 = {
        "patch": torch.randn(b, num_l, n, c),
        "cls": torch.randn(b, num_l, c),
        "patch_mask": mask,
    }
    ice1, _, h1, _ = model.forward_with_aux(tok1)
    _, _, h2, _ = model.forward_with_aux(tok2)
    loss_cls = torch.nn.functional.cross_entropy(ice1, torch.tensor([0, 1, 2, 3]))
    loss_patch = masked_patch_cosine_loss(h1, h2, mask, mask)
    # 关掉分类损失，只反向传播 patch 不变性损失
    g_patch = torch.autograd.grad(loss_patch, list(model.adapter.parameters()), retain_graph=True)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in g_patch)
    # 分类头梯度也经过 adapter
    (loss_cls + 0.05 * loss_patch).backward()
    adapter_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.adapter.parameters()
    )
    head_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters()
    )
    assert adapter_has_grad and head_has_grad


def test_invalid_patches_do_not_contribute_to_loss() -> None:
    torch.manual_seed(0)
    h1 = torch.randn(2, 10, 384)
    h2 = h1.clone()
    # 改坏 mask=False 的 patch，loss 应保持 0
    h2[:, 5:] = h2[:, 5:] + 100.0
    mask = torch.tensor([[True] * 5 + [False] * 5, [True] * 5 + [False] * 5])
    loss = masked_patch_cosine_loss(h1, h2, mask, mask)
    assert float(loss) < 1e-5


def test_symmetric_kl_non_negative_and_symmetric() -> None:
    a = torch.randn(4, 4)
    b = torch.randn(4, 4)
    assert abs(float(symmetric_kl_loss(a, b)) - float(symmetric_kl_loss(b, a))) < 1e-5
    assert float(symmetric_kl_loss(a, b)) >= 0.0


def test_dual_view_loss_depends_on_patch_and_consistency_terms() -> None:
    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
    from grid_ice_vision.training.ice_type.v32_eval import seed_everything

    seed_everything(7)
    cfg = V34ModelConfig(dual_view=True, use_adapter=True, lambda_patch=0.05, lambda_cons=0.05)
    model = V34UnifiedModel(cfg)
    model.eval()
    b = 4
    toks = {
        "patch": torch.randn(b, 4, 196, 384),
        "cls": torch.randn(b, 4, 384),
        "patch_mask": torch.ones(b, 196, dtype=torch.bool),
        "patch_aug": torch.randn(b, 4, 196, 384),
    }
    out = model.forward_train(toks)
    assert "aug_ice_logits" in out and "patch_H_aug" in out
    yb = torch.tensor([0, 1, 2, 3])
    loss0 = torch.nn.functional.cross_entropy(out["ice_logits"], yb)
    l_dual = 0.5 * (loss0 + torch.nn.functional.cross_entropy(out["aug_ice_logits"], yb))
    lp = masked_patch_cosine_loss(
        out["patch_H"], out["patch_H_aug"], toks["patch_mask"], toks["patch_mask"]
    )
    lc = symmetric_kl_loss(out["ice_logits"], out["aug_ice_logits"])
    l1 = l_dual
    l3 = l_dual + 0.05 * lp
    l4 = l_dual + 0.05 * lp + 0.05 * lc
    assert float(l3 - l1) != 0.0 and float(l4 - l3) != 0.0
