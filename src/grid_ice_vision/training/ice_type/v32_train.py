"""PLAN V3.2 的 V3.2 token 头（TokenHeadV32）与注意力导出工具。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from grid_ice_vision.features.ice_type.patch_readout_v32 import (
    PatchReadoutV32,
    attention_entropy,
    attention_topk_ratio,
)
from grid_ice_vision.training.ice_type.v31_train import FeatureHead


class TokenHeadV32(nn.Module):
    """PatchReadoutV32 + 轻量分类头（与 V3.1 TokenHead 的 head 结构一致）。"""

    def __init__(
        self,
        kind: str,
        *,
        embed_dim: int,
        num_layers: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.readout = PatchReadoutV32(
            kind,
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.head = FeatureHead(self.readout.feature_dim, 4, hidden, dropout)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        mask = tokens.get("patch_mask")
        mask_t = mask.bool() if mask is not None else None
        return self.head(self.readout(tokens, mask_t))

    def forward_with_attention(
        self, tokens: dict[str, Tensor], patch_mask: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        feat, info = self.readout.forward_with_attention(tokens, patch_mask)
        return self.head(feat), info


def make_token_inputs(cache: dict[str, Any], mask: np.ndarray | None = None) -> dict[str, Tensor]:
    """从 V3.1 缓存 dict 组装 TokenHead 的输入（含可选 patch_mask）。"""
    out: dict[str, Tensor] = {
        "cls": torch.from_numpy(np.asarray(cache["cls"], dtype=np.float16)),
        "patch": torch.from_numpy(np.asarray(cache["patch"], dtype=np.float16)),
    }
    if mask is not None:
        out["patch_mask"] = torch.from_numpy(np.asarray(mask, dtype=bool))
    return out


@torch.no_grad()
def predict_with_attention(
    head: TokenHeadV32,
    inputs: dict[str, Any],
    *,
    device: str = "cpu",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """跑 `forward_with_attention`，返回 (logits, patch_weights (N,L,grid), layer_weights)。"""
    toks = inputs["tokens"]
    n = int(next(iter(toks.values())).shape[0])
    logits_parts: list[np.ndarray] = []
    pw_parts: list[np.ndarray] = []
    lw_parts: list[np.ndarray] = []
    head.to(device).eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = {k: v[start:end].to(device) for k, v in toks.items() if k != "layers"}
        for kk in list(batch.keys()):
            batch[kk] = batch[kk].bool() if kk == "patch_mask" else batch[kk].float()
        logits, info = head.forward_with_attention(batch)
        logits_parts.append(logits.float().cpu().numpy())
        pw_parts.append(info["patch_weights"].float().cpu().numpy())
        lw = info.get("layer_weights")
        if lw is not None:
            lw_parts.append(lw.float().cpu().numpy())
    pw = np.concatenate(pw_parts, axis=0) if pw_parts else np.zeros((0, 0, 0))
    lw_arr = np.concatenate(lw_parts, axis=0) if lw_parts else None
    return np.concatenate(logits_parts, axis=0), pw, lw_arr


def attention_metrics(patch_weights: np.ndarray, k: int = 20) -> dict[str, float]:
    """注意力统计：平均熵（nat）、top-k 质量占比、最大权重。patch_weights: (N,L,G)。"""
    w = torch.from_numpy(np.asarray(patch_weights, dtype=np.float32))
    ent = attention_entropy(w).mean().item()
    topk = attention_topk_ratio(w, k).mean().item()
    return {
        "mean_entropy": round(float(ent), 4),
        "topk_ratio": round(float(topk), 4),
        "max_weight": round(float(w.max().item()), 4),
    }


class DualViewHeadV32(nn.Module):
    """R5 Full+ROI 双视角：同一个 PatchReadoutV32（共享权重）分别读两路，拼接后分类。

    两路 token 来自同一冻结 DINOv3 backbone（同一缓存模型），不复制第二套骨干。
    tokens key 约定：`patch_full/cls_full/patch_mask_full` 与 `patch_roi/cls_roi/patch_mask_roi`。
    """

    def __init__(
        self,
        *,
        embed_dim: int,
        num_layers: int,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.head = FeatureHead(2 * embed_dim, 4, hidden, dropout)

    @staticmethod
    def _sub(tokens: dict[str, Tensor], suffix: str) -> tuple[dict[str, Tensor], Tensor | None]:
        sub = {"patch": tokens[f"patch_{suffix}"], "cls": tokens[f"cls_{suffix}"]}
        m = tokens.get(f"patch_mask_{suffix}")
        return sub, (m.bool() if m is not None else None)

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        a, ma = self._sub(tokens, "full")
        b, mb = self._sub(tokens, "roi")
        va = self.readout(a, ma)
        vb = self.readout(b, mb)
        return self.head(torch.cat([va, vb], dim=1))
