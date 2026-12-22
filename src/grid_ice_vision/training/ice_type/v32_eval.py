"""PLAN V3.2 统一评测工具：逐 seed 的 TokenHeadV32 训练/评估与预期结果结构。

与 V3.1 的区别（逐项记录在报告里）：
- 统一 seed 协议：在构造任何模块之前 `seed_everything(seed)`（V3.1 在 head 构造之后才设种子）；
- 统一 valid-mask：patch attention 在 softmax 前屏蔽 letterbox padding patch；
- 结果 dict 里写入 readout / layers / image_size / view / cache_key。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grid_ice_vision.training.ice_type.v31_train import (
    TrainConfig,
    evaluate_predictions,
    predict_torch_head,
    train_torch_head,
)
from grid_ice_vision.training.ice_type.v32_cache import load_valid_mask, valid_mask_path
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32, make_token_inputs


def seed_everything(seed: int) -> None:
    """统一记录并固定 Python / NumPy / PyTorch / CUDA 随机数。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_masks(
    protocol: str, view: str, image_size: int, backbone_tag: str = "dinov3s16"
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        _, m = load_valid_mask(valid_mask_path(protocol, view, image_size, backbone_tag, split))
        out[split] = m
    return out


def eval_slices(cache_test: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "year": np.asarray(cache_test["years"]).astype(str),
        "resolution": np.asarray(cache_test["resolutions"]).astype(str),
    }


def evaluate_v32(
    logits: np.ndarray,
    cache_test: dict[str, Any],
    *,
    boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """统一评价：Macro-F1 / accuracy / balanced acc / per-class / per-camera / year。"""
    y = np.asarray(cache_test["y"], dtype=np.int64)
    cams = [str(v) for v in np.asarray(cache_test["monitor_ids"]).tolist()]
    return evaluate_predictions(
        logits, y, cams, boot=boot, seed=seed, extra_slices=eval_slices(cache_test)
    )


def train_eval_token_head(
    kind: str,
    caches: dict[str, dict[str, Any]],
    masks: dict[str, np.ndarray] | None,
    *,
    seed: int,
    device: str = "cuda:2",
    epochs: int = 40,
    hidden: int = 512,
    dropout: float = 0.2,
    attn_hidden: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    boot: int = 1000,
) -> dict[str, Any]:
    """训练 TokenHeadV32 并返回 {ev, logits, head_state, info}。"""
    meta = caches["train"]["meta"]
    embed_dim = int(meta["embed_dim"])
    num_layers = len(meta["layers_1based"])
    seed_everything(seed)
    head: torch.nn.Module = TokenHeadV32(
        kind,
        embed_dim=embed_dim,
        num_layers=num_layers,
        hidden=hidden,
        dropout=dropout,
        attn_hidden=attn_hidden,
    )
    tr_in = {"tokens": make_token_inputs(caches["train"], mask=(masks or {}).get("train"))}
    va_in = {"tokens": make_token_inputs(caches["val"], mask=(masks or {}).get("val"))}
    te_in = {"tokens": make_token_inputs(caches["test"], mask=(masks or {}).get("test"))}
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        hidden=hidden,
        patience=patience,
        seed=seed,
        device=device,
    )
    y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
    y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
    head, info = train_torch_head(head, tr_in, y_tr, va_in, y_va, cfg=cfg)
    logits = predict_torch_head(head, te_in, device="cpu")
    ev = evaluate_v32(logits, caches["test"], boot=boot, seed=seed)
    ev.update(
        {
            "seed": seed,
            "readout": kind,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": int(sum(p.numel() for p in head.parameters())),
            "n_trainable_params": int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
        }
    )
    return {"ev": ev, "logits": logits, "head_state": head.state_dict(), "info": info}


def save_logits(
    path: Path,
    *,
    logits: np.ndarray,
    cache_test: dict[str, Any],
    seed: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "logits": np.asarray(logits, dtype=np.float32),
        "y": np.asarray(cache_test["y"], dtype=np.int64),
        "image_ids": np.asarray(cache_test["image_ids"]).astype(str),
        "monitor_ids": np.asarray(cache_test["monitor_ids"]).astype(str),
        "seed": np.asarray([seed]),
    }
    if extra:
        payload["meta"] = np.asarray(json.dumps(extra, ensure_ascii=False))
    np.savez(path, **payload)
    return path
