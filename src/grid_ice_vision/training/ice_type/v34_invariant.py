"""PLAN V3.4 P3：Patch 级内容不变性表征与共享可训练 Patch adapter。

设计要点：冻结 DINOv3 输出的多层 Patch token 经过一个共享的残差线性 Patch adapter，
C1 的 `ml_patch_attn` 读出与分类头消费同一个 adapter 输出，因此
1) Patch-level 一致性损失的梯度能到达分类路径实际使用的可训练表征；
2) 训练结束后不需要额外支路，`InvariantC1Model` 本身就是完整推理模型。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.features.ice_type.patch_readout_v32 import (
    PatchReadoutV32,
    masked_attention_pool,
)
from grid_ice_vision.training.ice_type.v31_train import FeatureHead


class PatchProjectionAdapter(nn.Module):
    """共享轻量残差 Patch 映射：`h = x + Dropout(Linear(GELU(LayerNorm(x))))`。

    最后一层权重零初始化：初始时 `h = x`，与无 adapter 的 C1 起点严格接近（只有 dropout
    分支在训练时为零贡献，推理时完全恒等），训练过程中再由分类/一致性损失塑形。
    """

    def __init__(
        self, embed_dim: int = 384, dropout: float = 0.1, residual_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.residual_scale = float(residual_scale)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor) -> Tensor:
        z = self.linear(F.gelu(self.norm(x)))
        return x + self.residual_scale * self.drop(z)


class InvariantC1Model(nn.Module):
    """C1 `ml_patch_attn` 主分类模型 + 共享 Patch adapter，可选 Mixed 二分类辅助头。

    forward 输入仅为图像 token（`patch`、`cls`、可选 `patch_mask`），绝不接收任何标签。
    """

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        num_layers: int = 4,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
        use_adapter: bool = True,
        adapter_dropout: float = 0.1,
        with_mixed_aux: bool = False,
    ) -> None:
        super().__init__()
        self.use_adapter = bool(use_adapter)
        self.adapter = PatchProjectionAdapter(embed_dim, dropout=adapter_dropout)
        self.readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.head = FeatureHead(embed_dim, 4, hidden, dropout)
        self.mixed_head = nn.Linear(embed_dim, 1) if with_mixed_aux else None

    def patch_repr(self, tokens: dict[str, Tensor]) -> Tensor:
        patch = tokens["patch"]
        return self.adapter(patch) if self.use_adapter else patch

    def forward_with_aux(
        self, tokens: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """返回 `(ice_logits, mixed_logit_B1_or_None, H_patch, pooled_feat)`。"""
        h_patch = self.patch_repr(tokens)
        mask = tokens.get("patch_mask")
        mask_b = mask.bool() if mask is not None else None
        sub_tokens = {"patch": h_patch, "cls": tokens.get("cls", h_patch.mean(dim=2))}
        feat = self.readout(sub_tokens, mask_b)
        ice_logits = self.head(feat)
        mixed_logit: Tensor | None = None
        if self.mixed_head is not None:
            mixed_logit = self.mixed_head(feat)
        return ice_logits, mixed_logit, h_patch, feat

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        ice_logits, _, _, _ = self.forward_with_aux(tokens)
        return ice_logits

    def export_ice_only(self) -> InvariantC1Model:
        return self


def masked_patch_cosine_loss(h1: Tensor, h2: Tensor, mask1: Tensor, mask2: Tensor) -> Tensor:
    """仅在两视图均为 valid 的 Patch 上计算 `1 - cos(h1, h2)` 均值。

    支持 `h` 形状 `(B, N, C)` 或 `(B, L, N, C)`（多层时先对层求平均余弦相似度）。
    """
    both_valid = mask1.bool() & mask2.bool()
    count = both_valid.sum()
    if int(count.item()) == 0:
        return (h1.sum() + h2.sum()) * 0.0
    cos = F.cosine_similarity(h1.float(), h2.float(), dim=-1, eps=1e-8)
    if cos.dim() == 3:
        cos = cos.mean(dim=1)
    loss = (1.0 - cos)[both_valid].mean()
    return loss


def symmetric_kl_loss(logits1: Tensor, logits2: Tensor) -> Tensor:
    logp1 = F.log_softmax(logits1.float(), dim=1)
    logp2 = F.log_softmax(logits2.float(), dim=1)
    p1 = logp1.exp()
    p2 = logp2.exp()
    kl12 = F.kl_div(logp2, p1, reduction="batchmean", log_target=False)
    kl21 = F.kl_div(logp1, p2, reduction="batchmean", log_target=False)
    return 0.5 * (kl12 + kl21)


def patch_layer_cosine_drift(h1: Tensor, h2: Tensor, mask: Tensor) -> Tensor:
    """逐样本跨层平均的 Patch cosine drift（`1 - cos`，越大表示视图间漂移越大）。"""
    both = mask.bool()
    cos = F.cosine_similarity(h1.float(), h2.float(), dim=-1, eps=1e-8)
    if cos.dim() == 3:
        cos = cos.mean(dim=1)
    d = (1.0 - cos) * both.float()
    return d.sum(dim=1) / both.float().sum(dim=1).clamp(min=1.0)


def pairwise_mixed_rime_margin_loss(logits4: Tensor, y: Tensor, margin: float = 1.0) -> Tensor:
    """`mixed(3)` 与 `rime(1)` 的 pairwise margin（仅作用于两类真实标签样本）。"""
    m_mixed = y == 3
    m_rime = y == 1
    zero = logits4.sum() * 0.0
    l1 = (
        F.relu(margin - (logits4[m_mixed, 3] - logits4[m_mixed, 1])).mean()
        if m_mixed.any()
        else zero
    )
    l2 = F.relu(margin - (logits4[m_rime, 1] - logits4[m_rime, 3])).mean() if m_rime.any() else zero
    return 0.5 * (l1 + l2)


class DisentangleC1Model(nn.Module):
    """P5 轻量解耦：共享 Patch adapter 后分出 `z_ice` 与 `z_style` 两个投影。

    `z_ice` -> C1 Ice_Type 头 + 可选 GRL Camera 分类器；
    `z_style` -> 训练期 Camera 辅助分类器（只用训练 fold 的 Camera 索引作为训练 target，
    推理时不使用）；两分支间加 cross-covariance / NCC 解相关约束。
    """

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        num_layers: int = 4,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
        n_train_cameras: int = 2,
        with_camera_adversary: bool = False,
        grl_lambda: float = 0.05,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.grl_lambda = float(grl_lambda)
        self.use_grl = bool(with_camera_adversary)
        self.adapter = PatchProjectionAdapter(embed_dim, dropout=0.1)
        self.g_ice = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU()
        )
        self.g_style = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU()
        )
        self.ice_readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        # 对 z_ice 使用与 C1 相同的 ml_patch_attn 结构：直接在投影后的 patch 上读出
        self.ice_head = FeatureHead(embed_dim, 4, hidden, dropout)
        self.camera_style_head = nn.Linear(embed_dim, max(2, int(n_train_cameras)))
        self.camera_adv_head = nn.Linear(embed_dim, max(2, int(n_train_cameras)))

    def forward_with_aux(
        self, tokens: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h = self.adapter(tokens["patch"])
        z_ice_patch = self.g_ice(h)
        z_style_patch = self.g_style(h)
        mask = tokens.get("patch_mask")
        mask_b = mask.bool() if mask is not None else None
        ice_logits = self.ice_head(self.ice_readout({"patch": z_ice_patch}, mask_b))

        if mask_b is not None:
            mf = mask_b.float()[:, None, :, None]  # (B, 1, N, 1)
            denom = mf.sum(dim=2).clamp(min=1.0)  # (B, 1, 1)
            z_style_vec = ((z_style_patch * mf).sum(dim=2) / denom).mean(dim=1)
            z_ice_vec = ((z_ice_patch * mf).sum(dim=2) / denom).mean(dim=1)
        else:
            z_style_vec = z_style_patch.mean(dim=(1, 2))
            z_ice_vec = z_ice_patch.mean(dim=(1, 2))
        style_cam_logits = self.camera_style_head(z_style_vec)
        adv_input = _GradReverse.apply(z_ice_vec, self.grl_lambda if self.use_grl else 0.0)
        adv_cam_logits = self.camera_adv_head(adv_input)
        return ice_logits, style_cam_logits, adv_cam_logits, z_ice_vec, z_style_vec

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        ice_logits, _, _, _, _ = self.forward_with_aux(tokens)
        return ice_logits


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, lam: float) -> Tensor:  # type: ignore[override]
        ctx.lam = float(lam)  # type: ignore[attr-defined]
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return -float(ctx.lam) * grad_output, None  # type: ignore[attr-defined]


def cross_branch_decorrelation_loss(z_a: Tensor, z_b: Tensor, eps: float = 1e-6) -> Tensor:
    """标准化后两表征的交叉协方差平方和（VICReg 风格 covariance penalty）。"""
    za = (z_a.float() - z_a.float().mean(dim=0)) / z_a.float().std(dim=0).clamp(min=eps)
    zb = (z_b.float() - z_b.float().mean(dim=0)) / z_b.float().std(dim=0).clamp(min=eps)
    n = max(int(za.shape[0]) - 1, 1)
    c = (za.T @ zb) / n
    off_diag = c - torch.diag(torch.diag(c))
    return (off_diag**2).mean()


def class_conditional_mean_alignment_loss(
    z_ice: Tensor, y: Tensor, cam_idx: Tensor, min_per_group: int = 2
) -> tuple[Tensor, dict[str, float]]:
    """在 shared-support（某类在当前 batch 至少出现 >=2 个 Camera 且每 Camera >= min_per_group）

    的类别上，把该类各 Camera 均值对齐到该类总均值（仅用 outer-train 标签与 Camera）。
    """
    total = z_ice.sum() * 0.0
    n_classes_used = 0
    for c in torch.unique(y):
        mc = y == c
        if int(mc.sum().item()) < 2 * min_per_group:
            continue
        zc = z_ice[mc]
        cc = cam_idx[mc]
        uniq_c = torch.unique(cc)
        valid_means: list[Tensor] = []
        for u in uniq_c:
            mu = zc[cc == u]
            if mu.shape[0] >= min_per_group:
                valid_means.append(mu.mean(dim=0))
        if len(valid_means) < 2:
            continue
        stacked = torch.stack(valid_means, dim=0)
        target_mean = zc.mean(dim=0)
        total = total + ((stacked - target_mean) ** 2).mean()
        n_classes_used += 1
    if n_classes_used == 0:
        return z_ice.sum() * 0.0, {"n_aligned_classes": 0}
    return total / n_classes_used, {"n_aligned_classes": n_classes_used}


__all__ = [
    "DisentangleC1Model",
    "InvariantC1Model",
    "PatchProjectionAdapter",
    "class_conditional_mean_alignment_loss",
    "cross_branch_decorrelation_loss",
    "masked_attention_pool",
    "masked_patch_cosine_loss",
    "pairwise_mixed_rime_margin_loss",
    "patch_layer_cosine_drift",
    "symmetric_kl_loss",
]
