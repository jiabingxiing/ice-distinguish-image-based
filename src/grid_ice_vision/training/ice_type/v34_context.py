"""PLAN V3.4 P6：ROI 局部形态 + 低分辨率全局上下文门控融合（初始门控偏向 Local）。"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from grid_ice_vision.features.ice_type.patch_readout_v32 import PatchReadoutV32
from grid_ice_vision.training.ice_type.v31_train import FeatureHead


class ROIContextFusionModel(nn.Module):
    """Local（R1 ROI token）与 Context（R0 全图 token）各自用 C1 读出，再由门控融合。

    `alpha` 由 `sigmoid(gate_net(...))` 得到并在 [0,1]，初始化 gate 偏置为 +2.0
    （`sigmoid(2)≈0.88`，初始偏向 Local）；C1 模式单独返回 Context-only 结果。
    """

    def __init__(
        self,
        mode: str = "fusion",
        *,
        embed_dim: int = 384,
        num_layers: int = 4,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
        gate_bias_init: float = 2.0,
    ) -> None:
        super().__init__()
        if mode not in ("roi_only", "context_only", "fusion"):
            raise ValueError(f"未知 mode={mode!r}")
        self.mode = mode
        self.local_readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.context_readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.head = FeatureHead(embed_dim, 4, hidden, dropout)
        self.gate_net = nn.Sequential(nn.Linear(2 * embed_dim, 128), nn.GELU(), nn.Linear(128, 1))
        last_l = self.gate_net[-1]
        assert isinstance(last_l, nn.Linear)
        nn.init.zeros_(last_l.weight)
        nn.init.constant_(last_l.bias, gate_bias_init)
        self.last_alpha: Tensor | None = None

    def forward_with_gate(
        self, local_tokens: dict[str, Tensor], context_tokens: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        lm = local_tokens.get("patch_mask")
        cm = context_tokens.get("patch_mask")
        zl = self.local_readout(local_tokens, lm.bool() if lm is not None else None)
        zc = self.context_readout(context_tokens, cm.bool() if cm is not None else None)
        if self.mode == "roi_only":
            alpha = torch.ones(zl.shape[0], 1, device=zl.device)
            z = zl
        elif self.mode == "context_only":
            alpha = torch.zeros(zl.shape[0], 1, device=zl.device)
            z = zc
        else:
            alpha = torch.sigmoid(self.gate_net(torch.cat([zl, zc], dim=1)))
            z = alpha * zl + (1.0 - alpha) * zc
        self.last_alpha = alpha.detach()
        return self.head(z), alpha

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        raise RuntimeError(
            "ROIContextFusionModel 需要 local/context 两组 tokens，请用 forward_with_gate"
        )
