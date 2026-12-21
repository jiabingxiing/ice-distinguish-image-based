"""覆冰类型视觉-纹理特征融合头（Concat / Gated / Hadamard / Cross-Attention）。

与同目录 `fusion.py` 的分工（**两个模块不要混用**）：
- `fusion.py`：图像 + 微气象（数值气象特征）的早期融合网络 `IceTypeFusionNet`，
  服务 `scripts/train_ice_type_fusion.py` 那条链路；
- 本模块：图像**视觉特征 + 显式纹理特征**的融合头，服务 PLAN_ICE_TYPE_RESEARCH_V1
  的 P4 消融（`scripts/run_ice_type_research.py`）。

模块纪律：纯前向，不做 IO、不读配置、不打日志；所有超参由构造参数给出。

设计取舍（计划 §2 H4、§7.1）：
- 首选「单个预训练视觉骨干 + 轻量纹理向量分支 + 小型融合头」，不复制双完整骨干，
  避免小样本下的冗余与过拟合。
- 门控形式按计划 §7.2：`alpha = sigmoid(MLP([F_visual, F_texture, q_image]))`，
  `F_fused = concat(alpha · P_visual(F_visual), (1−alpha) · P_texture(F_texture))`；
  `use_quality=False` 时退化为不含 q_image 的对照，用于验证质量感知是否真有帮助。
- 二阶交互只用逐元素 Hadamard 乘或低秩双线性，绝不构建完整外积张量。
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

FusionType = Literal["concat", "gated", "hadamard", "cross_attention", "none"]


class ConcatFusion(nn.Module):
    """最简单基线：两路特征直接拼接。"""

    def __init__(self, visual_dim: int, texture_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.out_dim = visual_dim + texture_dim
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, f_visual: Tensor, f_texture: Tensor) -> Tensor:
        return self.drop(torch.cat([f_visual, f_texture], dim=-1))


class HadamardFusion(nn.Module):
    """二阶交互：两路各自投影到同一宽度后逐元素相乘，再与两路投影拼接。

    `out_dim = 3 * proj_dim`（投影视觉、投影纹理、Hadamard 交互）。
    """

    def __init__(
        self,
        visual_dim: int,
        texture_dim: int,
        proj_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.p_vis = nn.Sequential(
            nn.Linear(visual_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU()
        )
        self.p_tex = nn.Sequential(
            nn.Linear(texture_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU()
        )
        self.out_dim = 3 * proj_dim
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, f_visual: Tensor, f_texture: Tensor) -> Tensor:
        v = self.p_vis(f_visual)
        t = self.p_tex(f_texture)
        return self.drop(torch.cat([v, t, v * t], dim=-1))


class GatedFusion(nn.Module):
    """质量感知门控融合。

    `alpha` 是**逐样本标量**（不是逐维），含义是「纹理分支的权重」：
    `F_fused = concat((1-alpha)·P_visual, alpha·P_texture)`。逐维门控在小样本下
    容易退化成恒等映射，标量门控更可解释、更容易在错误分析里读出偏好。
    """

    def __init__(
        self,
        visual_dim: int,
        texture_dim: int,
        *,
        proj_dim: int = 256,
        use_quality: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_quality = use_quality
        self.p_vis = nn.Sequential(
            nn.Linear(visual_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU()
        )
        self.p_tex = nn.Sequential(
            nn.Linear(texture_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU()
        )
        gate_in = visual_dim + texture_dim + (1 if use_quality else 0)
        hidden = max(32, proj_dim // 4)
        self.gate = nn.Sequential(
            nn.Linear(gate_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.out_dim = 2 * proj_dim
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 记录最近一次前向的门控值，供错误分析与报告读取（detach，不参与反向）
        self.last_alpha: Tensor | None = None

    def forward(self, f_visual: Tensor, f_texture: Tensor, quality: Tensor | None = None) -> Tensor:
        if self.use_quality:
            if quality is None:
                raise ValueError("use_quality=True 时必须提供 quality 分数")
            q = quality.reshape(-1, 1).to(dtype=f_visual.dtype, device=f_visual.device)
            gate_in = torch.cat([f_visual, f_texture, q], dim=-1)
        else:
            gate_in = torch.cat([f_visual, f_texture], dim=-1)
        alpha = torch.sigmoid(self.gate(gate_in))
        self.last_alpha = alpha.detach()
        fused = torch.cat(
            [(1.0 - alpha) * self.p_vis(f_visual), alpha * self.p_tex(f_texture)], dim=-1
        )
        return self.drop(fused)


class CrossAttentionFusion(nn.Module):
    """轻量单头交叉注意力：纹理作为 query，视觉 token 序列作为 key/value。

    只在 Concat/Gated/Hadamard 已证实互补后使用（计划 §7.2 F5）。视觉侧要求
    `(B, N_tokens, D_vis)` 的局部特征序列，而非单个池化向量。
    """

    def __init__(
        self,
        visual_dim: int,
        texture_dim: int,
        *,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim={embed_dim} 必须能被 num_heads={num_heads} 整除")
        self.kv_proj = nn.Linear(visual_dim, embed_dim)
        self.q_proj = nn.Linear(texture_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        # 输出：注意力结果 + 视觉 token 均值 + 纹理 query 投影
        self.out_dim = 3 * embed_dim

    def forward(self, f_visual_tokens: Tensor, f_texture: Tensor) -> Tensor:
        if f_visual_tokens.ndim != 3:
            raise ValueError(
                "cross_attention 需要 (B, N, D) 的视觉 token 序列，"
                f"得到 {tuple(f_visual_tokens.shape)}"
            )
        kv = self.kv_proj(f_visual_tokens)
        q = self.q_proj(f_texture).unsqueeze(1)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        pooled = kv.mean(dim=1, keepdim=True)
        return torch.cat([attn_out.squeeze(1), pooled.squeeze(1), q.squeeze(1)], dim=-1)


class TextureGuidedHead(nn.Module):
    """视觉（可选纹理）融合分类头：融合模块 → LayerNorm → Dropout → Linear。

    `fusion="none"` 表示只走视觉单分支（F0），此时 `texture_dim` 必须为 0。
    """

    def __init__(
        self,
        *,
        visual_dim: int,
        texture_dim: int = 0,
        num_classes: int = 4,
        fusion: FusionType = "concat",
        hidden: int = 0,
        proj_dim: int = 256,
        use_quality: bool = True,
        dropout: float = 0.2,
        cross_attention_heads: int = 4,
    ) -> None:
        super().__init__()
        self.fusion_type: FusionType = fusion
        self.visual_dim = int(visual_dim)
        self.texture_dim = int(texture_dim)
        self.num_classes = int(num_classes)
        self._needs_tokens = fusion == "cross_attention"

        if fusion == "none":
            if texture_dim != 0:
                raise ValueError("fusion='none' 时不应再给 texture_dim")
            self.fusion: nn.Module | None = None
            feat_dim = visual_dim
        elif fusion == "concat":
            if texture_dim <= 0:
                raise ValueError("fusion='concat' 需要 texture_dim > 0")
            self.fusion = ConcatFusion(visual_dim, texture_dim, dropout=0.0)
            feat_dim = visual_dim + texture_dim
        elif fusion == "gated":
            if texture_dim <= 0:
                raise ValueError("fusion='gated' 需要 texture_dim > 0")
            self.fusion = GatedFusion(
                visual_dim,
                texture_dim,
                proj_dim=proj_dim,
                use_quality=use_quality,
                dropout=0.0,
            )
            feat_dim = 2 * proj_dim
        elif fusion == "hadamard":
            if texture_dim <= 0:
                raise ValueError("fusion='hadamard' 需要 texture_dim > 0")
            self.fusion = HadamardFusion(visual_dim, texture_dim, proj_dim=proj_dim)
            feat_dim = 3 * proj_dim
        elif fusion == "cross_attention":
            if texture_dim <= 0:
                raise ValueError("fusion='cross_attention' 需要 texture_dim > 0")
            self.attn_fusion = CrossAttentionFusion(
                visual_dim,
                texture_dim,
                embed_dim=max(cross_attention_heads * 32, 64),
                num_heads=cross_attention_heads,
                dropout=dropout,
            )
            self.fusion = self.attn_fusion
            feat_dim = self.attn_fusion.out_dim
        else:
            raise ValueError(f"未知 fusion={fusion!r}")

        self.norm = nn.LayerNorm(feat_dim)
        self.drop = nn.Dropout(dropout)
        if hidden and hidden > 0:
            self.head: nn.Module = nn.Sequential(
                nn.Linear(feat_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.head = nn.Linear(feat_dim, num_classes)
        self.feat_dim = feat_dim

    def forward(
        self,
        f_visual: Tensor,
        f_texture: Tensor | None = None,
        quality: Tensor | None = None,
    ) -> Tensor:
        """返回 `(B, num_classes)` logits。

        `fusion="none"` 时忽略 `f_texture`；`cross_attention` 时 `f_visual` 必须是 token 序列。
        """
        if self.fusion is None:
            feat = f_visual
        else:
            if f_texture is None:
                raise ValueError(f"fusion={self.fusion_type!r} 需要 f_texture")
            if isinstance(self.fusion, GatedFusion):
                feat = self.fusion(f_visual, f_texture, quality)
            else:
                feat = self.fusion(f_visual, f_texture)
        logits: Tensor = self.head(self.drop(self.norm(feat)))
        return logits

    def gate_values(self) -> Tensor | None:
        """门控融合最近一次前向的 alpha（形状 (B,1)），非门控返回 None。"""
        if isinstance(self.fusion, GatedFusion):
            return self.fusion.last_alpha
        return None

    @classmethod
    def from_config(
        cls,
        *,
        visual_dim: int,
        texture_dim: int,
        cfg: dict[str, Any] | None,
        num_classes: int = 4,
    ) -> TextureGuidedHead:
        c = (cfg or {}).get("fusion", cfg or {}) or {}
        return cls(
            visual_dim=visual_dim,
            texture_dim=texture_dim,
            num_classes=num_classes,
            fusion=str(c.get("type", "concat")),  # type: ignore[arg-type]
            hidden=int(c.get("hidden", 0)),
            proj_dim=int(c.get("proj_dim", 256)),
            use_quality=bool(c.get("use_quality", True)),
            dropout=float(c.get("dropout", 0.2)),
            cross_attention_heads=int(c.get("cross_attention_heads", 4)),
        )


def make_fusion(
    fusion: FusionType,
    visual_dim: int,
    texture_dim: int,
    **kwargs: Any,
) -> nn.Module:
    """按名称构造融合模块（不含分类头），便于在报告里单独测形状与梯度流。"""
    if fusion == "none":
        return nn.Identity()
    if fusion == "concat":
        return ConcatFusion(visual_dim, texture_dim, dropout=float(kwargs.get("dropout", 0.0)))
    if fusion == "gated":
        return GatedFusion(
            visual_dim,
            texture_dim,
            proj_dim=int(kwargs.get("proj_dim", 256)),
            use_quality=bool(kwargs.get("use_quality", True)),
        )
    if fusion == "hadamard":
        return HadamardFusion(visual_dim, texture_dim, proj_dim=int(kwargs.get("proj_dim", 256)))
    if fusion == "cross_attention":
        return CrossAttentionFusion(
            visual_dim,
            texture_dim,
            embed_dim=int(kwargs.get("embed_dim", 128)),
            num_heads=int(kwargs.get("num_heads", 4)),
        )
    raise ValueError(f"未知 fusion={fusion!r}")
