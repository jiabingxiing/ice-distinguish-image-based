"""V3.1 P5 参数高效微调（PEFT）模块：LoRA（Q/V 切片）与 Adapter。

纯模块 / 纯前向，不做文件 I/O、不读配置、不打印日志。
DINOv3 ViT-S/16（timm Eva）的注意力是**融合 QKV**：`attn.qkv` 是
`Linear(384, 1152, bias=False)`，前 384 为 Q、中 384 为 K、后 384 为 V。
`LoRAQKVLinear` 只在 Q 与 V 的两个切片上加低秩增量（K 不动），并支持
merge / unmerge 与 state_dict 往返。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LoRAQKVLinear(nn.Module):
    """把 timm Eva 的融合 qkv Linear 包成 Q/V 切片 LoRA。

    参数：
    - `rank`：低秩维数 r；`alpha`：缩放（`scaling = alpha / rank`）；
    - `dropout`：LoRA 输入的 dropout（标准 LoRA 做法，训练时开）。
    初始化：A ~ kaiming_uniform，B = 0 → 初始增量为 0，与原始网络等价。
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if base.out_features % 3 != 0:
            raise ValueError(f"融合 qkv 的 out_features 必须能被 3 整除，得到 {base.out_features}")
        if rank <= 0:
            raise ValueError(f"rank 必须 > 0，得到 {rank}")
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.slice_dim = self.out_features // 3
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2 * rank)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = float(dropout)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d = self.in_features
        self.lora_A_q = nn.Parameter(torch.empty(self.rank, d))
        self.lora_B_q = nn.Parameter(torch.zeros(self.slice_dim, self.rank))
        self.lora_A_v = nn.Parameter(torch.empty(self.rank, d))
        self.lora_B_v = nn.Parameter(torch.zeros(self.slice_dim, self.rank))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))
        self.merged = False

    def _delta(self, x: Tensor, a: Tensor, b: Tensor) -> Tensor:
        xd = F.dropout(x, p=self.dropout, training=self.training) if self.dropout > 0 else x
        return F.linear(F.linear(xd, a), b) * self.scaling

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        if self.merged:
            return y
        n = self.slice_dim
        dq = self._delta(x, self.lora_A_q, self.lora_B_q)
        dv = self._delta(x, self.lora_A_v, self.lora_B_v)
        y = y.clone()
        y[..., :n] = y[..., :n] + dq
        y[..., 2 * n : 3 * n] = y[..., 2 * n : 3 * n] + dv
        return y

    @torch.no_grad()
    def merge(self) -> None:
        """把 LoRA 增量写回 base 权重（推理用）；重复 merge 报错。"""
        if self.merged:
            raise RuntimeError("LoRA 已 merge")
        w = self.base.weight
        n = self.slice_dim
        w[:n] += self.scaling * (self.lora_B_q @ self.lora_A_q)
        w[2 * n : 3 * n] += self.scaling * (self.lora_B_v @ self.lora_A_v)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """撤销 merge（恢复训练态）。"""
        if not self.merged:
            raise RuntimeError("LoRA 未 merge")
        w = self.base.weight
        n = self.slice_dim
        w[:n] -= self.scaling * (self.lora_B_q @ self.lora_A_q)
        w[2 * n : 3 * n] -= self.scaling * (self.lora_B_v @ self.lora_A_v)
        self.merged = False

    @property
    def lora_parameters(self) -> list[nn.Parameter]:
        return [self.lora_A_q, self.lora_B_q, self.lora_A_v, self.lora_B_v]


class AdapterMLP(nn.Module):
    """AdaptFormer 风格的小 bottleneck adapter：`x + up(gelu(down(x)))`。"""

    def __init__(self, dim: int, bottleneck: int = 16, scale: float = 1.0) -> None:
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.scale = float(scale)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.scale * self.up(F.gelu(self.down(x)))


def inject_lora_qkv(
    backbone: nn.Module,
    *,
    last_n: int = 4,
    rank: int = 8,
    alpha: float | None = None,
    dropout: float = 0.0,
) -> list[str]:
    """在 `backbone.body.blocks` 的最后 `last_n` 个 block 的 `attn.qkv` 注入 LoRA。

    返回被替换的模块名列表（按参数名规则：`blocks.{i}.attn.qkv`）。
    """
    blocks = getattr(getattr(backbone, "body", None), "blocks", None)
    if blocks is None:
        raise ValueError("backbone 没有 body.blocks，不能注入 LoRA")
    names: list[str] = []
    n = len(blocks)
    for i in range(max(0, n - last_n), n):
        blk = blocks[i]
        qkv = blk.attn.qkv
        if isinstance(qkv, LoRAQKVLinear):
            continue
        blk.attn.qkv = LoRAQKVLinear(qkv, rank=rank, alpha=alpha, dropout=dropout)
        names.append(f"blocks.{i}.attn.qkv")
    return names


def lora_parameter_names(module: nn.Module) -> list[str]:
    return [n for n, p in module.named_parameters() if p.requires_grad]
