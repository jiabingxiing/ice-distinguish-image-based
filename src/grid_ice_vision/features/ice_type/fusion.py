"""图像与微气象早期融合网络及温度缩放包装。"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone

FusionVariant = Literal["concat", "film", "residual"]
ViewMode = Literal["full", "roi", "dual"]


class _MetModalityDropout(nn.Module):
    """训练时按样本将整个气象模态置零，评估时保留输入。"""

    def __init__(self, p: float) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("met_dropout 必须位于 [0, 1)")
        self.p = float(p)

    def forward(self, met_input: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return met_input
        keep = (torch.rand(met_input.shape[0], 1, device=met_input.device) >= self.p).to(
            met_input.dtype
        )
        return met_input * keep


class IceTypeFusionHead(nn.Module):
    """气象编码器与 concat/FiLM 融合分类头。"""

    def __init__(
        self,
        visual_dim: int,
        *,
        variant: FusionVariant,
        num_classes: int,
        met_dim: int,
        dropout: float,
        met_dropout: float,
    ) -> None:
        super().__init__()
        if variant not in ("concat", "film", "residual"):
            raise ValueError(f"不支持的融合方式: {variant!r}")
        if visual_dim < 1 or met_dim < 1 or num_classes < 1:
            raise ValueError("visual_dim、met_dim 和 num_classes 必须为正数")
        if not 0.0 <= dropout < 1.0 or not 0.0 <= met_dropout < 1.0:
            raise ValueError("dropout 与 met_dropout 必须位于 [0, 1)")

        self.variant = variant
        self.visual_dim = visual_dim
        self.met_dim = met_dim
        self.met_dropout = _MetModalityDropout(met_dropout)
        self.met_encoder = nn.Sequential(
            nn.Linear(54, 64),
            nn.SiLU(),
            nn.Linear(64, met_dim),
            nn.SiLU(),
        )
        if variant == "residual":
            self.visual_head = nn.Linear(visual_dim, num_classes)
            self.met_head = nn.Linear(met_dim, num_classes)
            nn.init.zeros_(self.met_head.weight)
            nn.init.zeros_(self.met_head.bias)
        elif variant == "concat":
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(visual_dim + met_dim, 128),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )
        else:
            self.film = nn.Linear(met_dim, 2 * visual_dim)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(visual_dim, 128),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

    def forward(self, visual: Tensor, met_input: Tensor) -> Tensor:
        """将 54 维气象值/可用掩码编码后融合视觉特征。"""
        if met_input.ndim != 2 or met_input.shape[1] != 54:
            raise ValueError(f"气象输入形状应为 (B, 54)，得到 {tuple(met_input.shape)}")
        met_input = self.met_dropout(met_input)
        available = (met_input[:, 27:].sum(dim=1) > 0).to(visual.dtype).unsqueeze(1)
        met = self.met_encoder(met_input) * available
        if self.variant == "residual":
            return self.visual_head(visual) + self.met_head(met)
        if self.variant == "concat":
            fused = torch.cat([visual, met], dim=1)
        else:
            gamma, beta = self.film(met).chunk(2, dim=1)
            fused = visual * (1.0 + gamma * available) + beta * available
        return self.classifier(fused)


class IceTypeFusionNet(nn.Module):
    """复用覆冰视觉骨干，将图像特征与 27 维微气象早期融合。"""

    def __init__(
        self,
        backbone: IceTypeBackbone,
        variant: FusionVariant = "concat",
        num_classes: int = 4,
        met_dim: int = 32,
        dropout: float = 0.2,
        met_dropout: float = 0.1,
        *,
        view_mode: ViewMode = "full",
    ) -> None:
        super().__init__()
        if view_mode not in ("full", "roi", "dual"):
            raise ValueError(f"不支持的视角: {view_mode!r}")
        self.backbone = backbone
        self.variant = variant
        self.view_mode = view_mode
        self.num_classes = num_classes
        self.met_dim = met_dim
        self.dropout = dropout
        self.met_dropout_p = met_dropout
        visual_dim = int(backbone.feature_dim) * (2 if view_mode == "dual" else 1)
        self.visual_dim = visual_dim
        self.head = IceTypeFusionHead(
            visual_dim,
            variant=variant,
            num_classes=num_classes,
            met_dim=met_dim,
            dropout=dropout,
            met_dropout=met_dropout,
        )

    def forward(
        self,
        x: Tensor,
        weather: Tensor,
        weather_mask: Tensor,
        roi: Tensor | None = None,
    ) -> Tensor:
        """返回四分类 logits；``roi`` 仅用于 roi/dual 视角。"""
        if weather.ndim != 2 or weather.shape[1] != 27:
            raise ValueError(f"气象值形状应为 (B, 27)，得到 {tuple(weather.shape)}")
        if weather_mask.shape != weather.shape:
            raise ValueError(
                f"气象掩码形状 {tuple(weather_mask.shape)} 与值 {tuple(weather.shape)} 不一致"
            )
        image = roi if self.view_mode == "roi" and roi is not None else x
        visual = self.backbone(image, roi if self.view_mode == "dual" else None)
        met_input = torch.cat([weather, weather_mask.to(dtype=weather.dtype)], dim=1)
        return self.head(visual, met_input)


class IceTypeFusionTorchModel(nn.Module):
    """在融合网络外包装固定温度缩放，供推理与评估复用。"""

    def __init__(self, model: IceTypeFusionNet, temperature: float = 1.0) -> None:
        super().__init__()
        if not torch.isfinite(torch.tensor(temperature)) or temperature <= 0.0:
            raise ValueError("temperature 必须为正有限数")
        self.model = model
        self.temperature = float(temperature)

    def forward(
        self,
        x: Tensor,
        weather: Tensor,
        weather_mask: Tensor,
        roi: Tensor | None = None,
    ) -> Tensor:
        return self.model(x, weather, weather_mask, roi) / self.temperature
