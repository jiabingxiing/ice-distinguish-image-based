"""PLAN V3.2 P5：视觉 Patch 特征 + Patch 对齐纹理的双路融合头（F2–F6）。

所有融合头共享的输入 `tokens` dict：
- `patch` (B,L,N,C) 视觉 patch tokens（已按 V3.2 协议标准化/缓存）；
- `cls` (B,L,C)；
- `patch_mask` (B,N) bool（valid patch）；
- `texture` (B,N,D) 标准化后的 Patch 对齐纹理 token。

F0（visual-only）与 F1（texture-only）分别由 P1 的 M0 与 P4 的纹理基线给出。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from grid_ice_vision.features.ice_type.patch_readout_v32 import masked_attention_pool
from grid_ice_vision.features.ice_type.tokens import AttentionPooling
from grid_ice_vision.training.ice_type.v31_train import FeatureHead


def _mask(tokens: dict[str, Tensor]) -> Tensor | None:
    m = tokens.get("patch_mask")
    return m.bool() if m is not None else None


def _global_texture(tex: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return tex.mean(dim=1)
    mm = mask.unsqueeze(-1).float()
    return (tex * mm).sum(dim=1) / mm.sum(dim=1).clamp_min(1.0)


class GlobalConcatFusion(nn.Module):
    """F2：视觉 pooled 特征 + 全局纹理向量（valid patch 均值）拼接。"""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        texture_dim: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        from grid_ice_vision.features.ice_type.patch_readout_v32 import PatchReadoutV32

        self.vis = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.tex_norm = nn.LayerNorm(texture_dim)
        self.head = FeatureHead(embed_dim + texture_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = _mask(tokens)
        v = self.vis(tokens, mask)
        tg = _global_texture(tokens["texture"], mask)
        return self.head(torch.cat([v, self.tex_norm(tg)], dim=1))


class PatchConcatFusion(nn.Module):
    """F3：每个 Patch 的视觉 token 与纹理 token 拼接 → 逐层 attention pooling。"""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        texture_dim: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.tex_proj = nn.Linear(texture_dim, embed_dim)
        self.mix = nn.Sequential(
            nn.LayerNorm(2 * embed_dim), nn.Linear(2 * embed_dim, embed_dim), nn.GELU()
        )
        self.attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        self.head = FeatureHead(embed_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = _mask(tokens)
        patch = tokens["patch"].float()
        tp = self.tex_proj(tokens["texture"].float())
        pooled: list[Tensor] = []
        for li in range(self.num_layers):
            z = self.mix(torch.cat([patch[:, li], tp], dim=-1))
            p, _ = masked_attention_pool(self.attn, z, mask)
            pooled.append(p)
        return self.head(torch.stack(pooled, dim=1).mean(dim=1))


class GatedResidualFusion(nn.Module):
    """F4：Patch-wise Gated Residual：v_i + g_i * t_proj_i，g=sigmoid(MLP([v,t]))."""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        texture_dim: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.tex_proj = nn.Linear(texture_dim, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, 1)
        )
        self.attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        self.head = FeatureHead(embed_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = _mask(tokens)
        patch = tokens["patch"].float()
        tp = self.tex_proj(tokens["texture"].float())
        pooled: list[Tensor] = []
        for li in range(self.num_layers):
            v = patch[:, li]
            g = torch.sigmoid(self.gate(torch.cat([v, tp], dim=-1)))
            z = v + g * tp
            p, _ = masked_attention_pool(self.attn, z, mask)
            pooled.append(p)
        return self.head(torch.stack(pooled, dim=1).mean(dim=1))


class TextureGuidedAttentionFusion(nn.Module):
    """F5：纹理作为局部注意力 bias 引导视觉 patch attention。"""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        texture_dim: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.tex_proj = nn.Linear(texture_dim, embed_dim)
        self.attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        self.tex_bias = nn.Linear(embed_dim, 1)
        self.head = FeatureHead(embed_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = _mask(tokens)
        patch = tokens["patch"].float()
        tp = self.tex_proj(tokens["texture"].float())
        pooled: list[Tensor] = []
        for li in range(self.num_layers):
            v = patch[:, li]
            w = self.attn.score(self.attn.drop(v)).squeeze(-1) + self.tex_bias(tp).squeeze(-1)
            if mask is not None:
                w = w.masked_fill(~mask, -1.0e9)
            alpha = torch.softmax(w, dim=1)
            pooled.append(torch.sum(v * alpha.unsqueeze(-1), dim=1))
        return self.head(torch.stack(pooled, dim=1).mean(dim=1))


class CrossAttentionFusion(nn.Module):
    """F6：纹理 token 作 query、视觉 patch token 作 K/V 的轻量多头 cross-attention。"""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        texture_dim: int,
        hidden: int = 512,
        dropout: float = 0.2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.tex_proj = nn.Linear(texture_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.head = FeatureHead(2 * embed_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = _mask(tokens)
        patch = tokens["patch"].float()
        q = self.tex_proj(tokens["texture"].float())
        pooled: list[Tensor] = []
        for li in range(self.num_layers):
            v = patch[:, li]
            out, _ = self.attn(
                q,
                v,
                v,
                key_padding_mask=(~mask) if mask is not None else None,
                need_weights=False,
            )
            pooled.append(out.mean(dim=1))
        z = torch.stack(pooled, dim=1).mean(dim=1)
        return self.head(torch.cat([z, q.mean(dim=1)], dim=1))


FUSION_KINDS = (
    "global_concat",
    "patch_concat",
    "gated_residual",
    "texture_guided_attn",
    "cross_attention",
)


def build_fusion_head(
    kind: str,
    *,
    embed_dim: int,
    num_layers: int,
    texture_dim: int,
    hidden: int = 512,
    dropout: float = 0.2,
    attn_hidden: int = 128,
) -> nn.Module:
    """按实验 ID 建融合头。"""
    kw: dict[str, Any] = dict(
        embed_dim=embed_dim,
        num_layers=num_layers,
        texture_dim=texture_dim,
        hidden=hidden,
        dropout=dropout,
        attn_hidden=attn_hidden,
    )
    if kind == "global_concat":
        return GlobalConcatFusion(**kw)
    if kind == "patch_concat":
        return PatchConcatFusion(**kw)
    if kind == "gated_residual":
        return GatedResidualFusion(**kw)
    if kind == "texture_guided_attn":
        return TextureGuidedAttentionFusion(**kw)
    if kind == "cross_attention":
        return CrossAttentionFusion(
            embed_dim=embed_dim,
            num_layers=num_layers,
            texture_dim=texture_dim,
            hidden=hidden,
            dropout=dropout,
        )
    raise ValueError(f"未知 fusion kind={kind!r}；可选 {FUSION_KINDS}")
