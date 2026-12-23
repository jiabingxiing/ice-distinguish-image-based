"""PLAN V3.4 P2b：Empirical / Class-balanced / Class-conditional Camera-balanced 采样。

所有采样权重仅从调用方传入的当前层级 train split 计算；validation/OOF 永远保持自然分布。
不删除任何样本、不补不存在的 Camera×Class cell，也不按 ObjectType 过滤主任务样本。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

SAMPLER_STRATEGIES: tuple[str, ...] = ("empirical", "class_balanced", "class_camera_balanced")
DEFAULT_MAX_WEIGHT_MULTIPLIER: float = 5.0


def compute_sampler_weights(
    y_train: np.ndarray,
    cameras_train: np.ndarray | list[str],
    strategy: str = "empirical",
    *,
    max_multiplier_of_mean: float | None = None,
) -> dict[str, Any]:
    """返回抽样权重 (N,)（sum=1）、截断前后统计与 ESS。

    - empirical：B0，所有样本等概率 1/N（与 V3.3 `train_torch_head` 的等概率无放回
      shuffle 在同一 epoch 样本覆盖意义下对照；P2b 各策略统一用有放回多项式抽样，
      每 epoch 抽 N 次，保证总更新步数一致）。
    - class_balanced：B1，先均匀抽类别，再在该类样本中均匀抽。
    - class_camera_balanced：B2，先均匀抽类别，再在该类已观测 Camera 中均匀抽 Camera，
      再在 Camera×Class cell 内均匀抽。随后执行预注册单样本概率上限
      `cap = max_multiplier_of_mean / N`，超上限截断并重新归一化（迭代截断直至收敛）。
    """
    if strategy not in SAMPLER_STRATEGIES:
        raise ValueError(f"未知 sampler strategy: {strategy!r}，可选 {SAMPLER_STRATEGIES}")
    y = np.asarray(y_train, dtype=np.int64)
    cams = np.asarray([str(c) for c in cameras_train], dtype=str)
    n = len(y)
    if n == 0:
        raise ValueError("train split 为空")
    if len(cams) != n:
        raise ValueError("y_train 与 cameras_train 长度不一致")

    raw_w = np.full(n, 1.0 / n, dtype=np.float64)
    if strategy in ("class_balanced", "class_camera_balanced"):
        classes = sorted(set(y.tolist()))
        raw_w = np.zeros(n, dtype=np.float64)
        for c in classes:
            cls_idx = np.where(y == c)[0]
            p_cls = 1.0 / len(classes)
            if strategy == "class_balanced":
                raw_w[cls_idx] = p_cls / len(cls_idx)
            else:
                cls_cams = sorted(set(cams[cls_idx].tolist()))
                p_cam = p_cls / len(cls_cams)
                for cam in cls_cams:
                    cell_idx = cls_idx[cams[cls_idx] == cam]
                    raw_w[cell_idx] = p_cam / len(cell_idx)

    mean_w = 1.0 / n
    effective_cap_mult = (
        max_multiplier_of_mean
        if max_multiplier_of_mean is not None
        else (DEFAULT_MAX_WEIGHT_MULTIPLIER if strategy == "class_camera_balanced" else 0.0)
    )
    cap = (
        float(effective_cap_mult) * mean_w
        if effective_cap_mult > 0
        else float("inf")
    )
    clipped_mask = raw_w > cap + 1e-15
    w = raw_w.copy()
    n_clip = 0
    if np.isfinite(cap):
        # 迭代截断并只把溢出质量分配给未触顶样本，避免“重归一化后又超上限”
        for _ in range(50):
            over = w > cap
            n_clip = int(over.sum())
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = ~over
            under_sum = float(w[under].sum())
            if under_sum <= 0:
                w = np.full(n, 1.0 / n, dtype=np.float64)
                break
            w[under] += excess * (w[under] / under_sum)
    w = w / w.sum()
    ess = float((w.sum() ** 2) / float((w**2).sum()))
    q = np.quantile(w, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist()
    max_ratio = float(w.max() / w.min()) if w.min() > 0 else float("inf")

    # 目标类别质量与 Camera 质量（截断后实际抽样概率之和）
    cls_target: dict[str, float] = {}
    cls_actual: dict[str, float] = {}
    cam_target: dict[str, float] = {}
    cam_actual: dict[str, float] = {}
    for c in sorted(set(y.tolist())):
        m = y == c
        cls_target[str(c)] = round(float(raw_w[m].sum()), 6)
        cls_actual[str(c)] = round(float(w[m].sum()), 6)
    for cam in sorted(set(cams.tolist())):
        m = cams == cam
        cam_target[cam] = round(float(raw_w[m].sum()), 6)
        cam_actual[cam] = round(float(w[m].sum()), 6)

    weight_hash = __import__("hashlib").sha256(w.tobytes()).hexdigest()[:16]
    return {
        "strategy": strategy,
        "weights": w,
        "raw_weights": raw_w,
        "stats": {
            "n_samples": n,
            "max_multiplier_of_mean_cap": effective_cap_mult,
            "n_clipped_samples": n_clip if np.isfinite(cap) else 0,
            "n_raw_weights_above_cap": int(clipped_mask.sum()),
            "weight_min": float(q[0]),
            "weight_q05": float(q[1]),
            "weight_q25": float(q[2]),
            "weight_median": float(q[3]),
            "weight_q75": float(q[4]),
            "weight_q95": float(q[5]),
            "weight_max": float(q[6]),
            "max_to_min_weight_ratio": round(max_ratio, 4),
            "ess": round(ess, 4),
            "ess_over_n": round(ess / n, 6),
            "sampler_weight_hash": weight_hash,
            "class_mass_target_vs_actual": {"target": cls_target, "actual": cls_actual},
            "camera_mass_target_vs_actual": {"target": cam_target, "actual": cam_actual},
        },
    }


def effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    return float((w.sum() ** 2) / max(float((w**2).sum()), 1e-30))


def sample_epoch_indices(
    weights: np.ndarray, n_draws: int, generator: torch.Generator
) -> np.ndarray:
    """有放回多项式抽样 n_draws 个样本索引。"""
    w = torch.from_numpy(np.asarray(weights, dtype=np.float64))
    w = w / w.sum()
    return torch.multinomial(w, int(n_draws), replacement=True, generator=generator).numpy()


def sampling_realization_stats(drawn_indices: np.ndarray, n_samples: int) -> dict[str, Any]:
    idx = np.asarray(drawn_indices, dtype=np.int64)
    uniq, counts = np.unique(idx, return_counts=True)
    _ = uniq
    return {
        "n_draws": len(idx),
        "n_unique_drawn": len(counts),
        "repeat_fraction": round(float(1.0 - len(counts) / max(len(idx), 1)), 6),
        "max_draws_for_single_sample": int(np.max(counts)) if len(counts) else 0,
    }
