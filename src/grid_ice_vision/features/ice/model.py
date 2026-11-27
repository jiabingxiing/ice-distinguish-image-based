"""T3 覆冰分割 + T4 类型/程度头（§10.4、§10.5）。

分割默认 UNet-lite 而非 LR-ASPP：覆冰边界就是厚度精度的上限，
ASPP 的全局池化会把边界糊掉。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.common.constants import ICE_TYPES, VISUAL_GRADES
from grid_ice_vision.features.backbone import Backbone, ConvBNAct, build_backbone
from grid_ice_vision.training.losses import CoralHead


class CoordAtt(nn.Module):
    """Coordinate Attention：沿 H/W 方向分别池化并协同编码长程位置注意力。"""

    def __init__(self, inp: int, oup: int, reduction: int = 32) -> None:
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return x * self.conv_h(x_h).sigmoid() * self.conv_w(x_w).sigmoid()


class StripPooling(nn.Module):
    """Strip Pooling：正交条形池化 + (1,3)/(3,1) 卷积捕获细长结构上下文。"""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        inter = max(8, in_channels // 4)
        self.pool_h = nn.AdaptiveAvgPool2d((1, None))
        self.pool_v = nn.AdaptiveAvgPool2d((None, 1))
        self.reduce = ConvBNAct(in_channels, inter, 1)
        self.conv_h = nn.Sequential(
            nn.Conv2d(inter, inter, (1, 3), 1, (0, 1), bias=False), nn.BatchNorm2d(inter)
        )
        self.conv_v = nn.Sequential(
            nn.Conv2d(inter, inter, (3, 1), 1, (1, 0), bias=False), nn.BatchNorm2d(inter)
        )
        self.fuse = ConvBNAct(inter, inter, 3)
        self.expand = nn.Sequential(
            nn.Conv2d(inter, in_channels, 1, bias=False), nn.BatchNorm2d(in_channels)
        )

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.size()
        x1 = self.reduce(x)
        xh = F.interpolate(
            self.conv_h(self.pool_h(x1)), size=(h, w), mode="bilinear", align_corners=False
        )
        xv = F.interpolate(
            self.conv_v(self.pool_v(x1)), size=(h, w), mode="bilinear", align_corners=False
        )
        out = self.expand(self.fuse(F.relu(xh + xv)))
        return F.relu(x + out)


class _UpBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(cin + cskip, cout, 3)
        self.conv2 = ConvBNAct(cout, cout, 3)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv2(self.conv1(torch.cat([x, skip], dim=1)))


class UNetLite(nn.Module):
    """轻量 UNet：timm 编码器 + 可选 CASP 瓶颈 + 三级跳连解码器，输出 stride=4 后上采样。"""

    def __init__(
        self,
        backbone_name: str = "mobilenetv4_conv_small",
        pretrained: bool = False,
        num_classes: int = 4,
        decoder_channels: int = 64,
        use_casp: bool = False,
    ) -> None:
        super().__init__()
        self.backbone: Backbone = build_backbone(backbone_name, pretrained)
        chans = list(self.backbone.spec.channels)
        c1, c2, c3, c4 = chans[-4:]
        d = decoder_channels
        self.use_casp = use_casp
        self.bottleneck: nn.Module = (
            nn.Sequential(CoordAtt(c4, c4), StripPooling(c4)) if use_casp else nn.Identity()
        )
        self.up3 = _UpBlock(c4, c3, d)
        self.up2 = _UpBlock(d, c2, d)
        self.up1 = _UpBlock(d, c1, d)
        self.head = nn.Sequential(ConvBNAct(d, d, 3), nn.Conv2d(d, num_classes, 1))
        self.num_classes = num_classes

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        f1, f2, f3, f4 = self.backbone(x)[-4:]
        f4 = self.bottleneck(f4)
        d3 = self.up3(f4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)
        logits = self.head(d1)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


class IceTypeGradeNet(nn.Module):
    """T4：ROI 图像 + 4 类掩码 → 覆冰类型（len(ICE_TYPES) 类）+ 视觉等级（G0–G4, CORAL）。"""

    def __init__(
        self,
        backbone_name: str = "mobilenetv4_conv_small",
        pretrained: bool = False,
        num_types: int = len(ICE_TYPES),
        num_grades: int = len(VISUAL_GRADES),
        mask_classes: int = 4,
    ) -> None:
        super().__init__()
        self.backbone: Backbone = build_backbone(backbone_name, pretrained)
        feat_dim = self.backbone.spec.channels[-1]
        self.mask_encoder = nn.Sequential(
            ConvBNAct(mask_classes, 32, 3, 2),
            ConvBNAct(32, 64, 3, 2),
            ConvBNAct(64, 64, 3, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(feat_dim + 64, 256), nn.SiLU(inplace=True), nn.Dropout(0.2)
        )
        self.type_head = nn.Linear(256, num_types)
        self.grade_head = CoralHead(256, num_grades)
        self.num_types = num_types
        self.num_grades = num_grades

    def forward(self, roi: Tensor, mask_onehot: Tensor) -> dict[str, Tensor]:
        f_img = F.adaptive_avg_pool2d(self.backbone(roi)[-1], 1).flatten(1)
        f_mask = self.mask_encoder(mask_onehot).flatten(1)
        f = self.fuse(torch.cat([f_img, f_mask], dim=1))
        return {"type_logits": self.type_head(f), "grade_logits": self.grade_head(f)}
