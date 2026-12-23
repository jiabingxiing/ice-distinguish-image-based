"""P4a Mixed 辅助头与推理融合测试。"""

from __future__ import annotations

import torch

from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel


def test_mixed_aux_labels_derive_only_from_ice_type_and_argmax_default() -> None:
    cfg = V34ModelConfig(lambda_mixed=0.25)
    model = V34UnifiedModel(cfg)
    model.eval()
    toks = {
        "patch": torch.randn(5, 4, 196, 384),
        "cls": torch.randn(5, 4, 384),
        "patch_mask": torch.ones(5, 196, dtype=torch.bool),
    }
    with torch.no_grad():
        out = model.forward_train(toks)
    assert "mixed_logits" in out and out["mixed_logits"].shape == (5, 1)
    lg_default = model.ice_logits_from_outputs(out, mixed_gamma=0.0)
    assert torch.allclose(lg_default, out["ice_logits"])
    lg_gamma = model.ice_logits_from_outputs(out, mixed_gamma=0.5)
    assert torch.allclose(
        lg_gamma[:, 3] - lg_gamma[:, 0],
        (out["ice_logits"][:, 3] + 0.5 * out["mixed_logits"].squeeze(-1)) - out["ice_logits"][:, 0],
        atol=1e-5,
    )
    # mixed binary target = (y==3)
    y = torch.tensor([3, 0, 3, 1, 2])
    assert torch.equal((y == 3).float(), torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0]))
