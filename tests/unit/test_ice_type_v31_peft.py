"""V3.1 P5 PEFT 单测：LoRA Q/V 切片、merge/unmerge、state_dict 往返。"""

from __future__ import annotations

import torch
from torch import nn

from grid_ice_vision.features.ice_type.peft import AdapterMLP, LoRAQKVLinear, inject_lora_qkv


def _linear(in_f=8, out_f=24, seed=0):
    torch.manual_seed(seed)
    return nn.Linear(in_f, out_f, bias=False)


def test_lora_initial_equals_base() -> None:
    base = _linear()
    lora = LoRAQKVLinear(base, rank=2, alpha=4)
    x = torch.randn(5, 8)
    assert torch.allclose(lora(x), base(x), atol=1e-6)


def test_lora_only_q_v_slices_change() -> None:
    base = _linear()
    lora = LoRAQKVLinear(base, rank=2, alpha=4)
    with torch.no_grad():
        lora.lora_B_q.fill_(0.1)
        lora.lora_B_v.fill_(0.1)
    x = torch.randn(5, 8)
    y0 = base(x)
    y1 = lora(x)
    n = lora.slice_dim
    # Q 和 V 切片变，K 不变
    assert not torch.allclose(y1[:, :n], y0[:, :n])
    assert torch.allclose(y1[:, n : 2 * n], y0[:, n : 2 * n])
    assert not torch.allclose(y1[:, 2 * n :], y0[:, 2 * n :])


def test_lora_merge_unmerge_equivalence() -> None:
    base = _linear()
    lora = LoRAQKVLinear(base, rank=2, alpha=4)
    with torch.no_grad():
        lora.lora_B_q.normal_()
        lora.lora_B_v.normal_()
    x = torch.randn(5, 8)
    y1 = lora(x).clone()
    lora.merge()
    y2 = lora(x)
    assert torch.allclose(y1, y2, atol=1e-5)
    lora.unmerge()
    y3 = lora(x)
    assert torch.allclose(y1, y3, atol=1e-4)


def test_lora_state_dict_roundtrip() -> None:
    base = _linear()
    lora = LoRAQKVLinear(base, rank=2, alpha=4)
    with torch.no_grad():
        lora.lora_B_q.normal_()
    sd = lora.state_dict()
    base2 = _linear()
    lora2 = LoRAQKVLinear(base2, rank=2, alpha=4)
    lora2.load_state_dict(sd)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), lora2(x), atol=1e-6)


class _Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 24, bias=False)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _Attn()


class _Body(nn.Module):
    def __init__(self, n: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(n)])


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = _Body()


def test_inject_lora_qkv_only_last_n() -> None:
    bb = _Backbone()
    names = inject_lora_qkv(bb, last_n=2, rank=2, alpha=4)
    assert names == ["blocks.2.attn.qkv", "blocks.3.attn.qkv"]
    assert isinstance(bb.body.blocks[2].attn.qkv, LoRAQKVLinear)
    assert not isinstance(bb.body.blocks[0].attn.qkv, LoRAQKVLinear)


def test_adapter_identity_at_init() -> None:
    a = AdapterMLP(16, bottleneck=4)
    x = torch.randn(3, 16)
    assert torch.allclose(a(x), x)
