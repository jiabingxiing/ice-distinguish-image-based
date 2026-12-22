"""PLAN V3.2 P2：多层 Patch Attention 的 M0–M3 读出模块（冻结 DINOv3 主干）。

M0 = V3.1 的 `ml_patch_attn`（共享 AttentionPooling + 层间算术平均），本模块里用
同式重建以支持 valid-mask；与 `tokens.TokenReadout('ml_patch_attn')` 数值一致。

M1 `ml_patch_attn_layer_specific`：每层独立 AttentionPooling（每层独立 score MLP），层间算术平均。
M2a `ml_patch_attn_layer_static`：共享 AttentionPooling + 可学习静态层权重 softmax。
M2b `ml_patch_attn_layer_dynamic`：每层独立池化 + 由 pooled 向量预测的样本自适应层权重。
M3 `ml_patch_attn_cls_guided`：每层 CLS 作 query 的单头缩放点积注意力，层间算术平均。

所有 kind 的输入都是 `tokens` dict：`patch` (B,L,N,C)、`cls` (B,L,C)；
可选 `patch_mask` (B,N) bool，False 的位置在 softmax 前被屏蔽。
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn
from torch import Tensor

from grid_ice_vision.features.ice_type.tokens import AttentionPooling

_NEG = -1.0e9


def masked_attention_pool(
    attn: AttentionPooling, tokens: Tensor, mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """用 `AttentionPooling` 的 score 网络做带 mask 的注意力池化。

    `tokens` (B,N,C)，`mask` (B,N) bool（True=valid）。返回 (pooled (B,C), alpha (B,N))。
    与 `AttentionPooling.forward` 在 mask=None 时逐位一致。
    """
    w = attn.score(attn.drop(tokens)).squeeze(-1)
    if mask is not None:
        w = w.masked_fill(~mask, _NEG)
    alpha = torch.softmax(w, dim=1)
    pooled = torch.sum(tokens * alpha.unsqueeze(-1), dim=1)
    return pooled, alpha


class LayerSpecificPatchAttention(nn.Module):
    """M1：每层各自一个 AttentionPooling。"""

    def __init__(
        self, embed_dim: int, num_layers: int, attn_hidden: int = 128, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.layer_attns = nn.ModuleList(
            [AttentionPooling(embed_dim, attn_hidden, dropout) for _ in range(self.num_layers)]
        )

    def forward(self, patch: Tensor, patch_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        pooled_l: list[Tensor] = []
        alpha_l: list[Tensor] = []
        for li in range(self.num_layers):
            attn = cast(AttentionPooling, self.layer_attns[li])
            p, a = masked_attention_pool(attn, patch[:, li], patch_mask)
            pooled_l.append(p)
            alpha_l.append(a)
        return torch.stack(pooled_l, dim=1).mean(dim=1), torch.stack(alpha_l, dim=1)


class StaticLayerWeightedPatchAttention(nn.Module):
    """M2a：共享 AttentionPooling 池化后，学习 L 个静态层 logits（softmax 归一）。"""

    def __init__(
        self, embed_dim: int, num_layers: int, attn_hidden: int = 128, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.shared_attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))

    def layer_weights(self) -> Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(
        self, patch: Tensor, patch_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        pooled_l: list[Tensor] = []
        alpha_l: list[Tensor] = []
        for li in range(self.num_layers):
            p, a = masked_attention_pool(self.shared_attn, patch[:, li], patch_mask)
            pooled_l.append(p)
            alpha_l.append(a)
        lw = self.layer_weights()  # (L,)
        stacked = torch.stack(pooled_l, dim=1)  # (B,L,C)
        visual = torch.einsum("l,blc->bc", lw, stacked)
        return visual, torch.stack(alpha_l, dim=1), lw


class DynamicLayerWeightedPatchAttention(nn.Module):
    """M2b：每层独立池化 + 由全部层 pooled 预测的样本自适应层权重。"""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        attn_hidden: int = 128,
        dropout: float = 0.0,
        gate_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.layer_attns = nn.ModuleList(
            [AttentionPooling(embed_dim, attn_hidden, dropout) for _ in range(self.num_layers)]
        )
        self.gate = nn.Sequential(
            nn.Linear(self.num_layers * embed_dim, gate_hidden),
            nn.Tanh(),
            nn.Linear(gate_hidden, self.num_layers),
        )

    def forward(
        self, patch: Tensor, patch_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        pooled_l: list[Tensor] = []
        alpha_l: list[Tensor] = []
        for li in range(self.num_layers):
            attn = cast(AttentionPooling, self.layer_attns[li])
            p, a = masked_attention_pool(attn, patch[:, li], patch_mask)
            pooled_l.append(p)
            alpha_l.append(a)
        stacked = torch.stack(pooled_l, dim=1)  # (B,L,C)
        gate_logits = self.gate(stacked.reshape(stacked.shape[0], -1))  # (B,L)
        lw = torch.softmax(gate_logits, dim=1)
        visual = torch.einsum("bl,blc->bc", lw, stacked)
        return visual, torch.stack(alpha_l, dim=1), lw


class ClsGuidedPatchAttention(nn.Module):
    """M3：每层用 CLS 作 query 的单头缩放点积注意力（q=Wq(CLS), k=Wk(patch), v=Wv(patch)）。"""

    def __init__(self, embed_dim: int, num_layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.embed_dim = int(embed_dim)
        self.q_proj = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim) for _ in range(self.num_layers)]
        )
        self.k_proj = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim) for _ in range(self.num_layers)]
        )
        self.v_proj = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim) for _ in range(self.num_layers)]
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        patch: Tensor,
        cls: Tensor,
        patch_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        outs: list[Tensor] = []
        alphas: list[Tensor] = []
        scale = 1.0 / math.sqrt(self.embed_dim)
        for li in range(self.num_layers):
            q = self.q_proj[li](cls[:, li]).unsqueeze(1)  # (B,1,C)
            k = self.k_proj[li](patch[:, li])  # (B,N,C)
            v = self.v_proj[li](patch[:, li])
            score = torch.einsum("bqc,bnc->bqn", q, k) * scale  # (B,1,N)
            if patch_mask is not None:
                score = score.masked_fill(~patch_mask.unsqueeze(1), _NEG)
            alpha = torch.softmax(score, dim=-1).squeeze(1)  # (B,N)
            outs.append(torch.einsum("bn,bnc->bc", alpha, v))
            alphas.append(alpha)
        return torch.stack(outs, dim=1).mean(dim=1), torch.stack(alphas, dim=1)


class PatchReadoutV32(nn.Module):
    """V3.2 统一 Patch readout：M0–M3 统一接口，返回 feature 与注意力信息。"""

    KINDS: tuple[str, ...] = (
        "ml_patch_attn",
        "ml_patch_attn_layer_specific",
        "ml_patch_attn_layer_static",
        "ml_patch_attn_layer_dynamic",
        "ml_patch_attn_cls_guided",
    )

    def __init__(
        self,
        kind: str,
        *,
        embed_dim: int,
        num_layers: int,
        attn_hidden: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"未知 PatchReadoutV32 kind={kind!r}；可选 {self.KINDS}")
        self.kind = kind
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.feature_dim = int(embed_dim)

        if kind == "ml_patch_attn":
            self.shared_attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        elif kind == "ml_patch_attn_layer_specific":
            self.core: nn.Module = LayerSpecificPatchAttention(
                embed_dim, num_layers, attn_hidden, dropout
            )
        elif kind == "ml_patch_attn_layer_static":
            self.core = StaticLayerWeightedPatchAttention(
                embed_dim, num_layers, attn_hidden, dropout
            )
        elif kind == "ml_patch_attn_layer_dynamic":
            self.core = DynamicLayerWeightedPatchAttention(
                embed_dim, num_layers, attn_hidden, dropout
            )
        else:  # cls_guided
            self.core = ClsGuidedPatchAttention(embed_dim, num_layers, dropout)

    def forward_with_attention(
        self, tokens: dict[str, Tensor], patch_mask: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        patch = tokens["patch"]
        if patch.dim() != 4:
            raise ValueError(f"tokens['patch'] 需 (B,L,N,C)，得到 {tuple(patch.shape)}")
        if self.kind == "ml_patch_attn":
            pooled_l: list[Tensor] = []
            alpha_l: list[Tensor] = []
            for li in range(patch.shape[1]):
                p, a = masked_attention_pool(self.shared_attn, patch[:, li], patch_mask)
                pooled_l.append(p)
                alpha_l.append(a)
            visual = torch.stack(pooled_l, dim=1).mean(dim=1)
            return visual, {"patch_weights": torch.stack(alpha_l, dim=1), "layer_weights": None}
        if self.kind == "ml_patch_attn_cls_guided":
            visual, alpha = self.core(patch, tokens["cls"], patch_mask)
            return visual, {"patch_weights": alpha, "layer_weights": None}
        if self.kind == "ml_patch_attn_layer_specific":
            visual, alpha = self.core(patch, patch_mask)
            return visual, {"patch_weights": alpha, "layer_weights": None}
        if self.kind == "ml_patch_attn_layer_static":
            visual, alpha, lw = self.core(patch, patch_mask)
            return visual, {"patch_weights": alpha, "layer_weights": lw}
        visual, alpha, lw = self.core(patch, patch_mask)
        return visual, {"patch_weights": alpha, "layer_weights": lw}

    def forward(self, tokens: dict[str, Tensor], patch_mask: Tensor | None = None) -> Tensor:
        return self.forward_with_attention(tokens, patch_mask)[0]


def attention_entropy(weights: Tensor, eps: float = 1e-12) -> Tensor:
    """逐样本逐层的注意力熵（nat；对 patch 维归一化）。weights: (B,L,N) 概率。"""
    w = weights.clamp_min(eps)
    return -(w * w.log()).sum(dim=-1)


def attention_topk_ratio(weights: Tensor, k: int) -> Tensor:
    """注意力质量落在 top-k patch 的比例。weights: (B,L,N)。"""
    topk = torch.topk(weights, k=min(k, weights.shape[-1]), dim=-1).values
    return topk.sum(dim=-1)
