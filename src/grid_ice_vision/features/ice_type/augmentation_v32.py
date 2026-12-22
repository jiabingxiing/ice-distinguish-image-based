"""PLAN V3.2 P6：确定性 BiTex 增强（按 seed/epoch/image_id）与多视图缓存的工具。

V3.2 明确要求：不能把“一份增强后的 embedding cache 在所有 epoch 重复训练”
称为在线随机增强。本模块只提供：
- 确定性种子派生（`stable_uint32`、`augment_seed_for`）；
- 单图增强入口 `apply_bitex_aug`（复用 V3.1 的 BitexAugmenter）；
- clipping / signal change 统计。
实际 P6 采用**多视图缓存增强**（multi-view cached augmentation）：预先生成多份
deterministic augmented view，按 epoch 选择不同 view；在报告里明确这是缓存增强、
不是在线随机增强。
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter


def stable_uint32(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def augment_seed_for(seed: int, epoch: int, image_id: str) -> int:
    """(seed, epoch, image_id) → 稳定的 32-bit 种子（计划 §10.3）。"""
    return stable_uint32("v32aug", seed, epoch, image_id)


def view_seed_for(group: str, view_index: int, image_id: str) -> int:
    """多视图缓存：group×view 的每图确定性种子。"""
    return stable_uint32("v32aug-view", group, view_index, image_id)


def apply_bitex_aug(
    image_bgr: NDArray[np.uint8], group: str, seed: int, epoch: int, image_id: str
) -> NDArray[np.uint8]:
    """按 (seed, epoch, image_id) 确定性采样并执行一组 BiTex 增强。"""
    cfg = BitexAugConfig(group=group, seed=augment_seed_for(seed, epoch, image_id))  # type: ignore[arg-type]
    return BitexAugmenter(cfg)(image_bgr)


def clipping_stats(before: NDArray[np.uint8], after: NDArray[np.uint8]) -> dict[str, float]:
    """亮度/噪声变换的像素饱和统计（clip 到 [0,255] 的比例）。"""
    a = after.astype(np.float32)
    sat = float(((a <= 0) | (a >= 255)).mean())
    return {
        "clipped_ratio": round(sat, 5),
        "mean_abs_change": round(float(np.abs(a - before.astype(np.float32)).mean()), 3),
        "mean_before": round(float(before.mean()), 2),
        "mean_after": round(float(a.mean()), 2),
    }


def describe_group(group: str) -> dict[str, Any]:
    return BitexAugConfig(group=group).describe()  # type: ignore[arg-type]
