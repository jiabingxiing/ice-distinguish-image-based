"""V3.1 实验公共工具：缓存加载、固定读出矩阵、头训练与统一指标。

只被 V3.1 的 runner 脚本复用；不改变任何既有 V1/V2 模块行为。
所有比较共享同一协议：Monitor-Holdout 为主，Temporal-Holdout 仅作补充报告。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from grid_ice_vision.training.ice_type.v31_cache import load_cache
from grid_ice_vision.training.ice_type.v31_train import (
    FeatureHead,
    TrainConfig,
    evaluate_predictions,
    fixed_readout_matrix,
    path_for,
    predict_torch_head,
    train_torch_head,
)

DEFAULT_BACKBONE_TAG = "dinov3s16"


def load_view(
    protocol: str,
    view: str,
    image_size: int = 224,
    *,
    variant: str = "base",
    backbone_tag: str = DEFAULT_BACKBONE_TAG,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, dict[str, Any]]:
    """读取一个 (protocol, view, size, variant) 的三个 split 缓存。"""
    out: dict[str, dict[str, Any]] = {}
    for split in splits:
        p = path_for(
            protocol=protocol,
            view=view,
            image_size=image_size,
            backbone_tag=backbone_tag,
            variant=variant,
            split=split,
        )
        out[split] = load_cache(p)
    return out


def split_y(cache: dict[str, Any]) -> np.ndarray:
    return np.asarray(cache["y"], dtype=np.int64)


def split_cams(cache: dict[str, Any]) -> list[str]:
    return [str(v) for v in np.asarray(cache["monitor_ids"]).tolist()]


def split_years(cache: dict[str, Any]) -> np.ndarray:
    return np.asarray(cache["years"]).astype(str)


def evaluate_logits(
    logits: np.ndarray,
    cache_test: dict[str, Any],
    *,
    boot: int = 1000,
    seed: int = 42,
    extra_slices: bool = True,
) -> dict[str, Any]:
    """统一 `evaluate_predictions`：按 camera 组 bootstrap、worst-group 与 year 切片。"""
    y = split_y(cache_test)
    cams = split_cams(cache_test)
    extras = {"year": split_years(cache_test)} if extra_slices else None
    return evaluate_predictions(logits, y, cams, boot=boot, seed=seed, extra_slices=extras)


def standardize_by_train(
    x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 train 的 mean/std 做标准化（禁止用 val/test 统计）。"""
    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True) + 1e-6
    return (
        ((x_train - mu) / sd).astype(np.float32),
        ((x_val - mu) / sd).astype(np.float32),
        ((x_test - mu) / sd).astype(np.float32),
    )


@torch.no_grad()
def _predict_head_cpu(head: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    head.eval()
    return head(x).float().cpu().numpy()


def train_fixed_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    cache_test: dict[str, Any],
    *,
    seed: int = 42,
    epochs: int = 40,
    hidden: int = 512,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cuda:3",
    boot: int = 1000,
    return_logits: bool = False,
) -> dict[str, Any]:
    """在固定读出矩阵上训练 FeatureHead 并评估（标准化只用 train）。"""
    ztr, zva, zte = standardize_by_train(x_train, x_val, x_test)
    tr_in = {"x": torch.from_numpy(ztr)}
    va_in = {"x": torch.from_numpy(zva)}
    te_in = {"x": torch.from_numpy(zte)}
    head: torch.nn.Module = FeatureHead(int(x_train.shape[1]), 4, hidden=hidden, dropout=dropout)
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        hidden=hidden,
        patience=8,
        seed=seed,
        device=device,
    )
    head, info = train_torch_head(head, tr_in, y_train, va_in, y_val, cfg=cfg)
    logits = predict_torch_head(head, te_in, device="cpu")
    ev = evaluate_logits(logits, cache_test, boot=boot, seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": int(sum(p.numel() for p in head.parameters())),
        }
    )
    if return_logits:
        ev["logits"] = logits
    return ev


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    a = np.asarray(values, dtype=np.float64)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)) if a.size > 1 else 0.0, 4)


def readout_matrix(cache: dict[str, Any], readout: str) -> np.ndarray:
    """固定读出矩阵（float32），支持 v31_train 的全部固定 readout。"""
    return fixed_readout_matrix(cache, readout)


def align_texture_rows(cache: dict[str, Any], split_records: list[Any]) -> np.ndarray:
    """对齐 `X_texture` 与 `y` 的行数（历史缓存 bug 的读取侧修复）。

    早期 `extract_split` 把未过滤的 records 传给 `extract_texture_split`，导致
    `X_texture` 多出 noise_candidate/非法标签行（train 4970 vs 4964）。这里按与
    `IceTypeV31Dataset` 相同的过滤规则取 valid mask，返回与 `y` 同序的矩阵。
    """
    from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES

    x = np.asarray(cache["X_texture"], dtype=np.float32)
    if x.shape[0] == len(cache["y"]):
        return x
    mask = np.asarray(
        [
            (not bool(r.labels.get("noise_candidate", False)))
            and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
            for r in split_records
        ]
    )
    if int(mask.sum()) != len(cache["y"]):
        raise ValueError(f"无法对齐 X_texture: mask sum {mask.sum()} != y {len(cache['y'])}")
    return x[mask]
