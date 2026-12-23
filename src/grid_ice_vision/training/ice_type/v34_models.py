"""PLAN V3.4 统一可训练模型：在 C1 Patch 表征上按预注册配置组合轻量机制。

所有 forward 的模型输入 dict 只包含图像张量（`patch`/`cls`/`patch_mask` 及可选
`context_*`），从不包含 `ice_type`、Shape label、`ObjectType`、Camera ID 或气象值。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from grid_ice_vision.features.ice_type.patch_readout_v32 import PatchReadoutV32
from grid_ice_vision.training.ice_type.v31_train import FeatureHead
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32
from grid_ice_vision.training.ice_type.v34_invariant import (
    PatchProjectionAdapter,
    _GradReverse,
)


@dataclass
class V34ModelConfig:
    candidate_id: str = "C1"
    use_adapter: bool = False
    dual_view: bool = False
    lambda_patch: float = 0.0
    lambda_cons: float = 0.0
    lambda_mixed: float = 0.0
    mixed_class_weight_pos: float = 1.0
    pairwise_margin_weight: float = 0.0
    pairwise_margin: float = 1.0
    aux_targets: tuple[str, ...] = ()
    shape_num_classes: dict[str, int] = field(default_factory=dict)
    lambda_shape: float = 0.10
    shape_layer_1based: int = 6
    disentangle: str = "none"  # none | d1 | d2 | d3
    n_train_cameras: int = 2
    grl_lambda: float = 0.05
    lambda_style: float = 0.2
    lambda_decorr: float = 0.05
    lambda_align: float = 0.05
    context_mode: str = "none"  # none | roi_only | context_only | fusion
    hidden: int = 512
    dropout: float = 0.2
    attn_hidden: int = 128
    embed_dim: int = 384
    num_layers: int = 4

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["aux_targets"] = list(self.aux_targets)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> V34ModelConfig:
        import dataclasses

        valid_keys = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in valid_keys}
        kwargs["aux_targets"] = tuple(kwargs.get("aux_targets", ()))
        return cls(**kwargs)


class V34UnifiedModel(nn.Module):
    """支持 P2/P2b/P3/P4a/P4b/P5/P6 的统一可训练模型。

    - `use_adapter=False` 且无扩展时等价于 V3.3 `TokenHeadV32(ml_patch_attn)`。
    - 当 `use_adapter=True` 或有 Shape 辅助任务时，启用共享 `PatchProjectionAdapter`，
      主 Ice_Type 头的 `ml_patch_attn` 与所有辅助头都消费该 adapter 的输出。
    """

    def __init__(self, cfg: V34ModelConfig, layers_1based: tuple[int, ...] = (3, 6, 9, 12)) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers_1based = tuple(layers_1based)
        self.adapter = PatchProjectionAdapter(cfg.embed_dim, dropout=0.1)
        self.readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=cfg.embed_dim,
            num_layers=cfg.num_layers,
            attn_hidden=cfg.attn_hidden,
            dropout=cfg.dropout,
        )
        self.head = FeatureHead(cfg.embed_dim, 4, cfg.hidden, cfg.dropout)
        shape_layer_idx = (
            self.layers_1based.index(cfg.shape_layer_1based)
            if cfg.shape_layer_1based in self.layers_1based
            else 1
        )
        self.shape_layer_idx = shape_layer_idx

        # P5 解耦分支
        self.g_ice = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim), nn.Linear(cfg.embed_dim, cfg.embed_dim), nn.GELU()
        )
        self.g_style = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim), nn.Linear(cfg.embed_dim, cfg.embed_dim), nn.GELU()
        )
        n_cam = max(2, int(cfg.n_train_cameras))
        self.camera_style_head = nn.Linear(cfg.embed_dim, n_cam)
        self.camera_adv_head = nn.Linear(cfg.embed_dim, n_cam)

        # P6 Context 分支
        self.context_readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=cfg.embed_dim,
            num_layers=cfg.num_layers,
            attn_hidden=cfg.attn_hidden,
            dropout=cfg.dropout,
        )
        self.context_head = FeatureHead(cfg.embed_dim, 4, cfg.hidden, cfg.dropout)
        self.gate_net = nn.Sequential(
            nn.Linear(2 * cfg.embed_dim, 128), nn.GELU(), nn.Linear(128, 1)
        )
        last_linear = self.gate_net[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.constant_(last_linear.bias, 2.0)
        self._strip_inactive_heads()
        # 辅助头放在最后创建：保证不带辅助头的控制组与带辅助头模型共享 adapter/readout/head 的初始化 RNG 序列完全一致
        self.mixed_head = nn.Linear(cfg.embed_dim, 1) if cfg.lambda_mixed > 0 else None
        self.shape_heads = nn.ModuleDict(
            {t: nn.Linear(cfg.embed_dim, int(cfg.shape_num_classes[t])) for t in cfg.aux_targets}
        )

    def _strip_inactive_heads(self) -> None:
        if self.cfg.disentangle == "none":
            del self.g_ice
            del self.g_style
            del self.camera_style_head
            del self.camera_adv_head
        if self.cfg.context_mode in ("none", "roi_only"):
            del self.context_readout
            del self.context_head
            del self.gate_net

    def _adapt_and_pool(
        self, patch: Tensor, patch_mask: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        h = (
            self.adapter(patch)
            if (self.cfg.use_adapter or len(self.cfg.aux_targets) > 0)
            else patch
        )
        mb = patch_mask.bool() if patch_mask is not None else None
        pooled = self.readout({"patch": h}, mb)
        # h 为 (B, L, N, C)，layer-6 对应层维索引 shape_layer_idx（1），故取 h[:, self.shape_layer_idx]
        return h, pooled, h[:, self.shape_layer_idx]

    def forward_train(self, inputs: Mapping[str, Tensor]) -> dict[str, Any]:
        """训练态前向：`inputs` 只含图像 token 张量。"""
        out: dict[str, Any] = {}
        patch = inputs["patch"]
        pmask = inputs.get("patch_mask")

        # P6 Context 单独模式
        if self.cfg.context_mode == "context_only" and hasattr(self, "context_readout"):
            cm = inputs.get("context_patch_mask")
            zc = self.context_readout(
                {"patch": inputs["context_patch"]}, cm.bool() if cm is not None else None
            )
            logits = self.context_head(zc)
            out["ice_logits"] = logits
            out["patch_H"] = inputs["patch"][:, 0] * 0.0  # 保持参数计算图存在但不依赖 local
            return out

        h, pooled, h_mid = self._adapt_and_pool(patch, pmask)
        out["patch_H"] = h
        out["ice_pooled"] = pooled

        if self.cfg.disentangle in ("d1", "d2", "d3") and hasattr(self, "g_ice"):
            mb = pmask.bool() if pmask is not None else None
            z_ice_patch = self.g_ice(h)
            z_style_patch = self.g_style(h)
            ice_feat = self.readout({"patch": z_ice_patch}, mb)
            logits = self.head(ice_feat)
            out["ice_logits"] = logits
            if mb is not None:
                mf = mb.float()[:, None, :, None]  # (B, 1, N, 1)
                denom = mf.sum(dim=2).clamp(min=1.0)  # (B, 1, 1)
                z_style_vec = ((z_style_patch * mf).sum(dim=2) / denom).mean(dim=1)
                z_ice_vec = ((z_ice_patch * mf).sum(dim=2) / denom).mean(dim=1)
            else:
                z_style_vec = z_style_patch.mean(dim=(1, 2))
                z_ice_vec = z_ice_patch.mean(dim=(1, 2))
            out["style_cam_logits"] = self.camera_style_head(z_style_vec)
            lam = self.cfg.grl_lambda if self.cfg.disentangle in ("d2", "d3") else 0.0
            adv_in = _GradReverse.apply(z_ice_vec, lam)
            out["adv_cam_logits"] = self.camera_adv_head(adv_in)
            out["z_ice_vec"] = z_ice_vec
            out["z_style_vec"] = z_style_vec
            out["ice_cam_vec"] = z_ice_vec
        elif self.cfg.context_mode == "fusion" and hasattr(self, "context_readout"):
            cm = inputs.get("context_patch_mask")
            zc = self.context_readout(
                {"patch": inputs["context_patch"]}, cm.bool() if cm is not None else None
            )
            alpha = torch.sigmoid(self.gate_net(torch.cat([pooled, zc], dim=1)))
            logits = self.head(alpha * pooled + (1.0 - alpha) * zc)
            out["ice_logits"] = logits
            out["gate_alpha"] = alpha
            out["z_context"] = zc
        elif self.cfg.context_mode == "roi_only" and hasattr(self, "context_readout"):
            out["ice_logits"] = self.head(pooled)
            out["gate_alpha"] = torch.ones(pooled.shape[0], 1, device=pooled.device)
        else:
            out["ice_logits"] = self.head(pooled)

        # Shape 辅助头：从 layer 6 的共享 adapter 表征做轻量 masked mean pooling
        if len(self.cfg.aux_targets) > 0:
            s_logits: dict[str, Tensor] = {}
            # h_mid 已经是单层 layer-6 特征 (B, N, C)
            if pmask is not None:
                mf = pmask.bool().float().unsqueeze(-1)  # (B, N, 1)
                h_pool = (h_mid * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            else:
                h_pool = h_mid.mean(dim=1)
            for t, head in self.shape_heads.items():
                s_logits[t] = head(h_pool)
            out["shape_logits"] = s_logits

        # P3 双视图
        if self.cfg.dual_view and "patch_aug" in inputs:
            h_aug, pooled_aug, _ = self._adapt_and_pool(inputs["patch_aug"], pmask)
            out["aug_ice_logits"] = self.head(pooled_aug)
            out["patch_H_aug"] = h_aug
            out["aug_pooled"] = pooled_aug

        # P4a Mixed 辅助
        if self.mixed_head is not None:
            out["mixed_logits"] = self.mixed_head(pooled)
        return out

    def ice_logits_from_outputs(self, out: Mapping[str, Any], mixed_gamma: float = 0.0) -> Tensor:
        logits = out["ice_logits"]
        if mixed_gamma != 0.0 and "mixed_logits" in out:
            lg = logits.clone()
            lg[:, 3] = lg[:, 3] + float(mixed_gamma) * out["mixed_logits"].squeeze(-1)
            return lg
        return logits

    def forward(self, tokens: Mapping[str, Tensor]) -> Tensor:
        return self.forward_train(tokens)["ice_logits"]

    def ice_only_model(self) -> IceOnlyInferenceModel:
        """导出剥离全部辅助头、无标签元数据依赖的纯图像推理模型。"""
        return IceOnlyInferenceModel(self)


class IceOnlyInferenceModel(nn.Module):
    """部署推理形态：只保留冻结 token 到 Ice_Type logits 的计算路径。"""

    def __init__(self, trained: V34UnifiedModel) -> None:
        super().__init__()
        self.adapter = trained.adapter
        self.readout = trained.readout
        self.head = trained.head
        self.use_adapter = bool(trained.cfg.use_adapter or len(trained.cfg.aux_targets) > 0)
        self.has_disentangle = trained.cfg.disentangle in ("d1", "d2", "d3")
        if self.has_disentangle:
            self.g_ice = trained.g_ice
        self.has_context = trained.cfg.context_mode == "fusion"
        if self.has_context:
            self.context_readout = trained.context_readout
            self.gate_net = trained.gate_net

    def forward(
        self,
        tokens: Mapping[str, Tensor],
        context_tokens: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        h = self.adapter(tokens["patch"]) if self.use_adapter else tokens["patch"]
        mb = tokens.get("patch_mask")
        mb = mb.bool() if mb is not None else None
        if self.has_disentangle:
            z_ice_patch = self.g_ice(h)
            return self.head(self.readout({"patch": z_ice_patch}, mb))
        pooled = self.readout({"patch": h}, mb)
        if self.has_context and context_tokens is not None:
            cm = context_tokens.get("patch_mask")
            zc = self.context_readout(
                {"patch": context_tokens["patch"]}, cm.bool() if cm is not None else None
            )
            alpha = torch.sigmoid(self.gate_net(torch.cat([pooled, zc], dim=1)))
            return self.head(alpha * pooled + (1.0 - alpha) * zc)
        return self.head(pooled)


def build_c1_token_head(seed: int | None = None) -> TokenHeadV32:
    from grid_ice_vision.training.ice_type.v32_eval import seed_everything

    if seed is not None:
        seed_everything(seed)
    return TokenHeadV32(
        "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2, attn_hidden=128
    )
