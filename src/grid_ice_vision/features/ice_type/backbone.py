"""覆冰类型识别的视觉骨干：MobileNetV3-Small 576 维特征，及更强的冻结特征（v2.2 T22）。

只做前向计算；严禁在本模块内进行磁盘文件读写或环境变量修改。
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.features.backbone import BackboneSpec, ConvBNAct

PoolMode = Literal["gap", "cls", "token_mean", "cls+token_mean"]
"""特征取法：`gap` 对末层特征图做全局均值池化（CNN 默认）；`cls` 取 ViT 的 CLS token；
`token_mean` 对 ViT 的 patch token 取均值；`cls+token_mean` 把两者拼接输出（2 倍维数），
用于一次前向同时缓存两种特征。后三种只适用于带 token 的骨干。"""


class BackboneConfigError(ValueError):
    """骨干配置错误（例如给 CNN 指定 `pool="cls"`）。不降级到兜底骨干，直接报错。"""


class _FallbackConv576(nn.Module):
    """离线无权重且不允许网络下载时的最小 576 通道单测兜底骨干。"""

    def __init__(self) -> None:
        super().__init__()
        self.s1 = ConvBNAct(3, 32, 3, 2)
        self.s2 = ConvBNAct(32, 96, 3, 2)
        self.s3 = ConvBNAct(96, 256, 3, 2)
        self.s4 = ConvBNAct(256, 576, 3, 2)

    def forward(self, x: Tensor) -> Tensor:
        return self.s4(self.s3(self.s2(self.s1(x))))


def _normalize_timm_name(name: str) -> str:
    aliases = {
        "mobilenet_v3_small": "mobilenetv3_small_100",
        "mobilenetv3_small": "mobilenetv3_small_100",
    }
    return aliases.get(name, name)


class IceTypeBackbone(nn.Module):
    """覆冰类型识别轻量视觉骨干。

    - 支持 `timm`（默认 `mobilenetv3_small_100`，`features_only=True` 末层精确 576 维）
      与 `torchvision`（`mobilenet_v3_small.features` 576 维）；
    - 默认 `forward(x)` 输出 `(B, 576)`；传入 `roi` 时共享权重输出双视角拼接 `(B, 1152)`；
    - 严禁在本模块内进行磁盘文件读写或环境变量修改。
    """

    def __init__(
        self,
        name: str = "mobilenetv3_small_100",
        *,
        provider: Literal["timm", "torchvision"] = "timm",
        pretrained: bool = False,
        allow_fallback: bool = False,
        pool: PoolMode = "gap",
        image_size: int | None = None,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.pool: PoolMode = pool
        self.spec: BackboneSpec
        self.body: nn.Module
        self.feature_dim: int = 576

        reason = ""
        if provider == "timm":
            timm_name = _normalize_timm_name(name)
            kwargs: dict[str, Any] = {"img_size": image_size} if image_size is not None else {}
            try:
                import timm

                if pool != "gap":
                    self._init_token_backbone(timm_name, pretrained, pool, kwargs)
                    return
                body = timm.create_model(
                    timm_name, pretrained=pretrained, features_only=True, **kwargs
                )
                feat_info: Any = body.feature_info
                chans = tuple(int(c) for c in feat_info.channels())
                strides = tuple(int(s) for s in feat_info.reduction())
                self.body = body
                self.feature_dim = int(chans[-1])
                self.spec = BackboneSpec(
                    name=timm_name,
                    channels=chans,
                    strides=strides,
                    is_fallback=False,
                    pretrained=pretrained,
                )
                return
            except BackboneConfigError:
                raise
            except Exception as exc:
                reason = f"timm {type(exc).__name__}: {str(exc)[:200]}"
        elif provider == "torchvision":
            try:
                import torchvision.models as tvm

                weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
                tv_model = tvm.mobilenet_v3_small(weights=weights)
                self.body = tv_model.features
                self.feature_dim = 576
                self.spec = BackboneSpec(
                    name="torchvision_mobilenet_v3_small",
                    channels=(16, 16, 24, 48, 576),
                    strides=(2, 4, 8, 16, 32),
                    is_fallback=False,
                    pretrained=pretrained,
                )
                return
            except Exception as exc:
                reason = f"torchvision {type(exc).__name__}: {str(exc)[:200]}"
        else:
            raise ValueError(f"不支持的 provider: {provider!r}")

        if pretrained and not allow_fallback:
            raise RuntimeError(
                f"覆冰类型骨干 {name} ({provider}) 预训练权重加载失败（{reason}）。"
                "请先调用 common.config.configure_hf_mirror() 或检查本地权重缓存。"
            )

        self.body = _FallbackConv576()
        self.feature_dim = 576
        self.pool = "gap"  # 兜底骨干没有 token，只能走特征图池化
        self.spec = BackboneSpec(
            name="fallback_conv576",
            channels=(32, 96, 256, 576),
            strides=(2, 4, 8, 16),
            is_fallback=True,
            pretrained=False,
            fallback_reason=reason,
        )

    def _init_token_backbone(
        self,
        timm_name: str,
        pretrained: bool,
        pool: PoolMode,
        kwargs: dict[str, Any],
    ) -> None:
        """建 `num_classes=0` 的完整模型，特征从输出 token 里取（v2.2 T22）。"""
        import timm

        body: Any = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, **kwargs)
        if not (hasattr(body, "forward_features") and hasattr(body, "num_prefix_tokens")):
            raise BackboneConfigError(
                f"{timm_name} 不是带 token 的骨干；pool={pool!r} 只适用于 ViT 类模型"
            )
        self.body = body
        self.feature_dim = int(body.num_features) * (2 if pool == "cls+token_mean" else 1)
        self.spec = BackboneSpec(
            name=timm_name,
            channels=(self.feature_dim,),
            strides=(int(body.patch_embed.patch_size[0]),),
            is_fallback=False,
            pretrained=pretrained,
        )

    def extract_map(self, x: Tensor) -> Tensor:
        if self.spec.is_fallback or self.provider == "torchvision":
            return self.body(x)
        feats = self.body(x)
        return feats[-1]

    def forward_tokens(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """返回 `(prefix_tokens, patch_tokens)`；只适用于带 token 的 ViT 类骨干。

        `prefix_tokens` 形状 `(B, num_prefix_tokens, C)`（CLS 等），`patch_tokens` 形状
        `(B, N, C)` 为展平的 patch token 序列；CNN/兜底骨干没有 patch token，返回
        `(pooled_unsqueeze, None)`，调用方据此降级到池化特征。
        """
        if self.pool == "gap":
            return self.forward_single(x).unsqueeze(1), None
        body: Any = self.body
        tokens = body.forward_features(x)
        n_prefix = int(body.num_prefix_tokens)
        prefix = tokens[:, :n_prefix]
        patch = tokens[:, n_prefix:]
        return prefix, patch

    def forward_patch_grid(self, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        """返回保留二维空间结构的 patch token 网格 `(B, C, H, W)` 与 `(H, W)`。

        供局部 attention / ROI mask / 局部池化使用；打乱 token 顺序会丢失空间对应关系，
        因此这里显式 reshape 成网格，而不是返回一维序列。CNN/兜底骨干降级为特征图。
        """
        if self.pool == "gap":
            fmap = self.extract_map(x)
            return fmap, (int(fmap.shape[-2]), int(fmap.shape[-1]))
        body: Any = self.body
        tokens = body.forward_features(x)
        n_prefix = int(body.num_prefix_tokens)
        patch = tokens[:, n_prefix:]
        b, n, c = patch.shape
        side = round(n**0.5)
        if side * side != n:
            raise ValueError(f"patch token 数 {n} 不是完全平方，无法还原二维网格")
        grid = patch.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
        return grid, (side, side)

    def forward_single(self, x: Tensor) -> Tensor:
        if self.pool != "gap":
            body: Any = self.body
            tokens = body.forward_features(x)
            if self.pool == "cls":
                return tokens[:, 0]
            token_mean = tokens[:, body.num_prefix_tokens :].mean(dim=1)
            if self.pool == "token_mean":
                return token_mean
            return torch.cat([tokens[:, 0], token_mean], dim=1)
        fmap = self.extract_map(x)
        return F.adaptive_avg_pool2d(fmap, 1).flatten(1)

    def forward_dual(self, x_full: Tensor, x_roi: Tensor) -> Tensor:
        return torch.cat([self.forward_single(x_full), self.forward_single(x_roi)], dim=1)

    def forward(self, x: Tensor, roi: Tensor | None = None) -> Tensor:
        if roi is None:
            return self.forward_single(x)
        return self.forward_dual(x, roi)

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def _stage_modules(self) -> list[nn.Module]:
        if self.spec.is_fallback:
            fb = self.body
            assert isinstance(fb, _FallbackConv576)
            return [fb.s1, fb.s2, fb.s3, fb.s4]
        if self.provider == "timm" and hasattr(self.body, "blocks"):
            blocks = self.body.blocks
            if isinstance(blocks, nn.Sequential):
                return list(blocks.children())
            if isinstance(blocks, nn.ModuleList):
                # DINOv3 (timm Eva) 的 blocks 是 ModuleList：按 block 切分 stage，
                # 否则 unfreeze_last_stages(1) 会把整个 backbone 解冻（V3.1 P0 发现）。
                return list(blocks)
        if self.provider == "torchvision" and isinstance(self.body, nn.Sequential):
            children = list(self.body.children())
            # torchvision features 0..12，按末端通道语义聚合最后若干阶段
            return [
                nn.Sequential(*children[:4]),
                nn.Sequential(*children[4:9]),
                nn.Sequential(*children[9:12]),
                children[12],
            ]
        return [self.body]

    def unfreeze_last_stages(self, n_stages: int = 1) -> int:
        """冻结前置全部层，仅解冻最后 n_stages 个特征阶段，返回可训练参数量。"""
        self.freeze_all()
        if n_stages <= 0:
            return 0
        stages = self._stage_modules()
        k = min(n_stages, len(stages))
        for stage in stages[-k:]:
            for p in stage.parameters():
                p.requires_grad_(True)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def stage_parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        head: nn.Module | None = None,
    ) -> list[dict[str, Any]]:
        """构造分层学习率优化器参数组（主干小学习率 + 分类头大学习率）。"""
        groups: list[dict[str, Any]] = []
        bb_params = [p for p in self.parameters() if p.requires_grad]
        if bb_params:
            groups.append({"params": bb_params, "lr": float(backbone_lr)})
        if head is not None:
            hd_params = [p for p in head.parameters() if p.requires_grad]
            if hd_params:
                groups.append({"params": hd_params, "lr": float(head_lr)})
        return groups
