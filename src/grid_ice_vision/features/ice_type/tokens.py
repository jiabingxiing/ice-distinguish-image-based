"""DINOv3/DINOv2 多层 Token 读取与读出（PLAN_ICE_TYPE_RESEARCH_V3_1 §7）。

纯函数 / 纯前向，不做文件 I/O、不读配置、不打印日志。

Token 语义（与 §7.2 一致）：
- CLS token：图像级全局表征（prefix 的第 0 个 token）；
- Patch tokens：带二维空间对应的局部表征（`patch_grid` 由 `sqrt(N)` 还原）；
- Register tokens：辅助 Transformer 的特殊 token，不对应真实图像位置，只作诊断对照。

DINOv3 ViT-S/16 在 timm 中实现为 `Eva`：`num_prefix_tokens = 1(CLS) + 4(Register)`。
本模块的 `forward_multilayer_tokens` 一次前向返回选中层的 CLS / Register / Patch tokens，
避免为每层单独跑一次前向。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

ReadoutKind = Literal[
    "cls",
    "patch_mean",
    "cls_patch_mean",
    "patch_attn",
    "cls_patch_attn",
    "register_mean",
    "cls_patch_register",
    "multilayer_cls_concat",
    "multilayer_patch_mean_concat",
    "mid_patch_final_cls",
    "layer_weighted_cls",
    "layer_weighted_patch",
    "multilayer_patch_attn",
    "ml_patch_attn",
]


@dataclass(frozen=True)
class TokenLayout:
    """一次前向的 token 布局（全部来自骨干本体，不猜）。"""

    n_prefix: int
    n_cls: int
    n_register: int
    patch_grid: tuple[int, int]
    patch_size: tuple[int, int]
    num_layers: int
    embed_dim: int

    @property
    def n_patch(self) -> int:
        return int(self.patch_grid[0] * self.patch_grid[1])


def inspect_token_layout(backbone: Any, image_size: int) -> TokenLayout:
    """读取骨干的 token 布局；只接受带 token 的 ViT 类骨干。"""
    body = getattr(backbone, "body", None)
    if body is None or not hasattr(body, "forward_features"):
        raise ValueError("骨干没有 token 路径（forward_features）；请使用 ViT 类骨干")
    if not hasattr(body, "num_prefix_tokens"):
        raise ValueError("骨干缺少 num_prefix_tokens，无法区分 CLS/Register/Patch")
    n_prefix = int(body.num_prefix_tokens)
    has_cls = getattr(body, "cls_token", None) is not None
    n_cls = 1 if has_cls else 0
    n_register = max(n_prefix - n_cls, 0)
    patch_embed = getattr(body, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", (16, 16))
    if isinstance(patch_size, int):
        patch_size = (patch_size, patch_size)
    ps = (int(patch_size[0]), int(patch_size[1]))
    if image_size % ps[0] or image_size % ps[1]:
        raise ValueError(f"image_size={image_size} 不能被 patch_size={ps} 整除")
    grid = (image_size // ps[0], image_size // ps[1])
    num_layers = len(body.blocks) if hasattr(body, "blocks") else 0
    embed_dim = int(getattr(body, "num_features", 0) or getattr(body, "embed_dim", 0))
    return TokenLayout(
        n_prefix=n_prefix,
        n_cls=n_cls,
        n_register=n_register,
        patch_grid=grid,
        patch_size=ps,
        num_layers=num_layers,
        embed_dim=embed_dim,
    )


def resolve_layer_indices(layers: list[int] | tuple[int, ...] | None, num_layers: int) -> list[int]:
    """把 1-based 的 block 序号转换为 0-based 索引并校验范围。

    `layers=None` 时只取最后一层；`layers=[3,6,9,12]` 是计划 §7.4 的默认四层。
    """
    if not num_layers:
        raise ValueError("骨干没有 blocks，无法读取中间层")
    if layers is None:
        return [num_layers - 1]
    out: list[int] = []
    for v in layers:
        idx = int(v) - 1
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"layer {v} 越界：骨干共 {num_layers} 层（1-based 1..{num_layers}）")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("layers 不能为空")
    return out


def forward_multilayer_tokens(
    backbone: Any,
    x: Tensor,
    layers: list[int] | tuple[int, ...] | None = None,
    *,
    image_size: int | None = None,
) -> dict[str, Tensor]:
    """一次前向返回选中层的 token。

    返回 dict：
    - `cls`: `(B, L, C)`；骨干无 CLS 时为 None（dict 中不出现）；
    - `register`: `(B, L, R, C)`（R=0 时不出现）；
    - `patch`: `(B, L, N, C)`；
    - `patch_mean`: `(B, L, C)`（对 N 求均值，便于缓存）；
    - `register_mean`: `(B, L, C)`；
    - `layers`: `(L,)` 的 0-based 索引；
    - `patch_grid`: `(H, W)`。

    所有选中层都做最终 LayerNorm（timm `norm=True`），保证层间尺度可比；
    调用方不能把这个归一化当作可调项静默省略。

    本函数不内置 `torch.inference_mode()`：冻结特征抽取的调用方应自行包一层
    inference_mode；若要把 token 直接送进可训练的 `TokenReadout`，则不能用
    inference_mode（否则得到的 inference tensor 无法参与 autograd）。
    """
    body = getattr(backbone, "body", None)
    if body is None or not hasattr(body, "forward_intermediates"):
        raise ValueError("骨干不支持 forward_intermediates，无法读取多层 token")
    if not hasattr(body, "num_prefix_tokens"):
        raise ValueError("骨干缺少 num_prefix_tokens")
    if image_size is None:
        image_size = int(x.shape[-2])
        if int(x.shape[-1]) != image_size:
            raise ValueError("需要正方形输入才能还原 patch grid")
    layout = inspect_token_layout(backbone, image_size)
    idx = resolve_layer_indices(layers, layout.num_layers)
    out = body.forward_intermediates(
        x,
        indices=idx,
        return_prefix_tokens=True,
        norm=True,
        output_fmt="NLC",
        intermediates_only=True,
    )
    # timm 返回 [(patch_tokens, prefix_tokens), ...]，顺序与 indices 一致
    patch_list: list[Tensor] = []
    prefix_list: list[Tensor] = []
    for item in out:
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise ValueError("forward_intermediates 未返回 (patch, prefix) 二元组")
        p, pref = item
        patch_list.append(p)
        prefix_list.append(pref)
    patch = torch.stack(patch_list, dim=1)
    prefix = torch.stack(prefix_list, dim=1)
    result: dict[str, Tensor] = {
        "patch": patch,
        "patch_mean": patch.mean(dim=2),
        "layers": torch.tensor(idx, dtype=torch.long),
        "patch_grid": torch.tensor(layout.patch_grid, dtype=torch.long),
    }
    if layout.n_cls:
        result["cls"] = prefix[:, :, : layout.n_cls].mean(dim=2)
    if layout.n_register:
        reg = prefix[:, :, layout.n_cls : layout.n_prefix]
        result["register"] = reg
        result["register_mean"] = reg.mean(dim=2)
    if patch.shape[2] != layout.n_patch:
        raise ValueError(
            f"patch token 数 {patch.shape[2]} 与 grid {layout.patch_grid} 不一致（期望 {layout.n_patch}）"  # noqa: E501
        )
    return result


class AttentionPooling(nn.Module):
    """轻量注意力池化：对 patch token 做单头加性注意力加权。"""

    def __init__(self, embed_dim: int, hidden: int = 128, dropout: float = 0.0) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """`tokens` `(B, N, C)` → `(pooled (B,C), weights (B,N))`。"""
        w = self.score(self.drop(tokens)).squeeze(-1)
        alpha = torch.softmax(w, dim=1)
        pooled = torch.sum(tokens * alpha.unsqueeze(-1), dim=1)
        return pooled, alpha


class TokenReadout(nn.Module):
    """把多层 token 字典读成一个特征向量。

    固定读出（cls/patch_mean/...）没有可训练参数；注意力池化与层加权有可训练参数。
    输入 dict 需要 `cls`/`patch`/`register`（缺失时按配置报错，不静默替代）。
    """

    def __init__(
        self,
        kind: ReadoutKind,
        *,
        embed_dim: int,
        num_layers: int = 1,
        attn_hidden: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.kind: ReadoutKind = kind
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        if kind in ("patch_attn", "cls_patch_attn"):
            self.attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        if kind in ("multilayer_patch_attn", "ml_patch_attn"):
            self.layer_attn = AttentionPooling(embed_dim, attn_hidden, dropout)
        if kind in ("layer_weighted_cls", "layer_weighted_patch"):
            self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        if kind in ("multilayer_cls_concat", "multilayer_patch_mean_concat") and num_layers < 1:
            raise ValueError("多层拼接需要 num_layers >= 1")
        self.feature_dim = self._infer_dim(kind, embed_dim, num_layers)

    @staticmethod
    def _infer_dim(kind: ReadoutKind, embed_dim: int, num_layers: int) -> int:
        if kind in ("cls", "patch_mean", "register_mean"):
            return embed_dim
        if kind in ("cls_patch_mean", "cls_patch_attn"):
            return 2 * embed_dim
        if kind in ("layer_weighted_cls", "layer_weighted_patch"):
            return embed_dim
        if kind == "patch_attn":
            return embed_dim
        if kind == "cls_patch_register":
            return 3 * embed_dim
        if kind in ("multilayer_cls_concat", "multilayer_patch_mean_concat"):
            return num_layers * embed_dim
        if kind == "mid_patch_final_cls":
            return 2 * embed_dim
        if kind in ("multilayer_patch_attn", "ml_patch_attn"):
            return embed_dim
        raise ValueError(f"未知 readout kind={kind!r}")

    def _final(self, tokens: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """取最后一层的 (cls, patch, register)。"""
        patch = tokens["patch"]
        cls = tokens["cls"]
        reg = tokens.get("register")
        last_cls = cls[:, -1]
        last_patch = patch[:, -1]
        last_reg = reg[:, -1].mean(dim=1) if reg is not None else None
        if last_reg is None:
            raise ValueError("该 readout 需要 Register tokens，但骨干没有返回 register")
        return last_cls, last_patch, last_reg

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        kind = self.kind
        patch = tokens["patch"]  # (B, L, N, C)
        b, _l, _n, _c = patch.shape
        if kind == "cls":
            return tokens["cls"][:, -1]
        if kind == "patch_mean":
            return patch[:, -1].mean(dim=1)
        if kind == "cls_patch_mean":
            return torch.cat([tokens["cls"][:, -1], patch[:, -1].mean(dim=1)], dim=1)
        if kind == "patch_attn":
            pooled, _ = self.attn(patch[:, -1])
            return pooled
        if kind == "cls_patch_attn":
            pooled, _ = self.attn(patch[:, -1])
            return torch.cat([tokens["cls"][:, -1], pooled], dim=1)
        if kind == "register_mean":
            reg = tokens.get("register")
            if reg is None:
                raise ValueError("register_mean 需要 register tokens")
            return reg[:, -1].mean(dim=1)
        if kind == "cls_patch_register":
            reg = tokens.get("register")
            if reg is None:
                raise ValueError("cls_patch_register 需要 register tokens")
            return torch.cat(
                [tokens["cls"][:, -1], patch[:, -1].mean(dim=1), reg[:, -1].mean(dim=1)], dim=1
            )
        if kind == "multilayer_cls_concat":
            return tokens["cls"].reshape(b, -1)
        if kind == "multilayer_patch_mean_concat":
            return patch.mean(dim=2).reshape(b, -1)
        if kind == "mid_patch_final_cls":
            if patch.shape[1] < 2:
                raise ValueError("mid_patch_final_cls 需要至少 2 层 token")
            return torch.cat([patch[:, 0].mean(dim=1), tokens["cls"][:, -1]], dim=1)
        if kind == "layer_weighted_cls":
            w = torch.softmax(self.layer_logits, dim=0)
            return torch.einsum("l,blc->bc", w, tokens["cls"])
        if kind == "layer_weighted_patch":
            w = torch.softmax(self.layer_logits, dim=0)
            pm = patch.mean(dim=2)
            return torch.einsum("l,blc->bc", w, pm)
        if kind in ("multilayer_patch_attn", "ml_patch_attn"):
            # 每层做 patch attention pooling，再对层做 softmax 加权
            pooled_layers = []
            for li in range(patch.shape[1]):
                pooled, _ = self.layer_attn(patch[:, li])
                pooled_layers.append(pooled)
            stacked = torch.stack(pooled_layers, dim=1)
            return stacked.mean(dim=1)
        raise ValueError(f"未知 readout kind={kind!r}")


def trainable_parameter_report(module: nn.Module) -> dict[str, Any]:
    """按参数名统计可训练/总参数量（计划 §19 要求，不信任配置标签）。"""
    trainable = [(n, int(p.numel())) for n, p in module.named_parameters() if p.requires_grad]
    total = sum(int(p.numel()) for p in module.parameters())
    n_train = sum(v for _, v in trainable)
    return {
        "total_params": total,
        "trainable_params": n_train,
        "trainable_ratio": round(n_train / total, 6) if total else 0.0,
        "trainable_names": [n for n, _ in trainable],
        "trainable_by_name": {n: v for n, v in trainable},
    }
