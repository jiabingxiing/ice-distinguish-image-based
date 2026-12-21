"""按分组重采样的置信区间与分组级指标（PLAN_ICE_TYPE_RESEARCH_V1 §9.3）。

为什么必须按 group 重采样：同一终端（camera）或同一天气事件下的图片高度相关，
把图片当独立样本会把置信区间估得过窄，从而高估「模型 A 优于模型 B」的把握。
本模块只做统计，不碰数据、不读配置（纯函数，可单测）。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import macro_f1


def macro_f1_from_preds(preds: np.ndarray, targets: np.ndarray, n_classes: int) -> float:
    return macro_f1(np.asarray(preds), np.asarray(targets), n_classes)


def group_indices(groups: Sequence[str]) -> dict[str, np.ndarray]:
    """把 `groups` 映射到行索引数组（保持顺序稳定，便于复现）。"""
    out: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        out.setdefault(str(g), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def group_bootstrap_indices(
    groups: Sequence[str], *, n_resamples: int, seed: int
) -> list[np.ndarray]:
    """生成 `n_resamples` 组按 group 有放回抽样的行索引。

    **以 group 为单位重采样**：抽到某 group 就把它全部行放进这一轮，而不是逐图抽。
    """
    gi = group_indices(groups)
    keys = list(gi.keys())
    if not keys:
        return []
    rng = np.random.default_rng(seed)
    n = len(keys)
    out: list[np.ndarray] = []
    for _ in range(int(n_resamples)):
        picked = rng.integers(0, n, size=n)
        out.append(np.concatenate([gi[keys[i]] for i in picked]))
    return out


def bootstrap_ci(values: np.ndarray, *, alpha: float = 0.05) -> dict[str, float]:
    """百分位法置信区间（双侧）。"""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"lo": float("nan"), "hi": float("nan"), "mean": float("nan"), "std": float("nan")}
    lo = float(np.quantile(v, alpha / 2.0))
    hi = float(np.quantile(v, 1.0 - alpha / 2.0))
    return {
        "lo": round(lo, 4),
        "hi": round(hi, 4),
        "mean": round(float(v.mean()), 4),
        "std": round(float(v.std(ddof=1)) if v.size > 1 else 0.0, 4),
    }


def macro_f1_group_ci(
    preds: np.ndarray,
    targets: np.ndarray,
    groups: Sequence[str],
    *,
    n_classes: int = len(ICE_TYPE_FOUR_CLASSES),
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Macro-F1 的点估计与按 group bootstrap 的置信区间。"""
    point = macro_f1_from_preds(preds, targets, n_classes)
    idx = group_bootstrap_indices(groups, n_resamples=n_resamples, seed=seed)
    vals = []
    for rows in idx:
        if rows.size == 0:
            continue
        vals.append(macro_f1_from_preds(preds[rows], targets[rows], n_classes))
    ci = bootstrap_ci(np.asarray(vals))
    return {
        "point": round(point, 4),
        "ci_low": ci["lo"],
        "ci_high": ci["hi"],
        "boot_mean": ci["mean"],
        "boot_std": ci["std"],
        "n_resamples": int(n_resamples),
    }


def paired_group_bootstrap_delta(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    targets: np.ndarray,
    groups: Sequence[str],
    *,
    n_classes: int = len(ICE_TYPE_FOUR_CLASSES),
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """两个模型在同一测试集上的 Macro-F1 差值 (a − b) 及其 group bootstrap CI。

    关键：**同一轮重采样同时作用于两个模型**（paired），这样差值里消掉了样本难度波动。
    """
    a = np.asarray(preds_a)
    b = np.asarray(preds_b)
    y = np.asarray(targets)
    if not (a.shape == b.shape == y.shape):
        raise ValueError(f"三个数组必须同形，得到 {a.shape} {b.shape} {y.shape}")
    point = macro_f1_from_preds(a, y, n_classes) - macro_f1_from_preds(b, y, n_classes)
    idx = group_bootstrap_indices(groups, n_resamples=n_resamples, seed=seed)
    deltas = []
    for rows in idx:
        if rows.size == 0:
            continue
        deltas.append(
            macro_f1_from_preds(a[rows], y[rows], n_classes)
            - macro_f1_from_preds(b[rows], y[rows], n_classes)
        )
    d = np.asarray(deltas)
    ci = bootstrap_ci(d)
    return {
        "delta": round(float(point), 4),
        "ci_low": ci["lo"],
        "ci_high": ci["hi"],
        "p_positive": round(float((d > 0).mean()), 4) if d.size else float("nan"),
        "n_resamples": int(n_resamples),
    }


def per_group_macro_f1(
    preds: np.ndarray,
    targets: np.ndarray,
    groups: Sequence[str],
    *,
    n_classes: int = len(ICE_TYPE_FOUR_CLASSES),
    min_samples: int = 5,
) -> dict[str, float]:
    """逐 group 的 Macro-F1；样本数不足 `min_samples` 的组跳过（指标无意义）。"""
    gi = group_indices(groups)
    out: dict[str, float] = {}
    for key, rows in gi.items():
        if rows.size < min_samples:
            continue
        out[key] = round(macro_f1_from_preds(preds[rows], targets[rows], n_classes), 4)
    return out


def worst_group_report(
    preds: np.ndarray,
    targets: np.ndarray,
    groups: Sequence[str],
    *,
    n_classes: int = len(ICE_TYPE_FOUR_CLASSES),
    min_samples: int = 5,
    worst_k: int = 10,
) -> dict[str, object]:
    """最差 group 汇总：整体、组均值、最差 k 组均值与具体组名。

    组名由调用方提供，**必须已匿名化**（不要直接传站点真实名称）。
    """
    per = per_group_macro_f1(preds, targets, groups, n_classes=n_classes, min_samples=min_samples)
    if not per:
        return {"n_groups": 0, "note": "所有组样本数都不足 min_samples"}
    vals = np.asarray(list(per.values()), dtype=np.float64)
    order = np.argsort(vals)
    keys = list(per.keys())
    k = min(int(worst_k), len(vals))
    worst = {keys[i]: float(vals[i]) for i in order[:k]}
    return {
        "n_groups": len(vals),
        "group_mean_macro_f1": round(float(vals.mean()), 4),
        "group_std_macro_f1": round(float(vals.std(ddof=1)) if vals.size > 1 else 0.0, 4),
        "worst_k_mean_macro_f1": round(float(vals[order[:k]].mean()), 4),
        "best_k_mean_macro_f1": round(float(vals[order[-k:]].mean()), 4),
        "worst_groups": worst,
        "min_samples_per_group": int(min_samples),
    }


def class_support(
    targets: np.ndarray, n_classes: int = len(ICE_TYPE_FOUR_CLASSES)
) -> dict[str, int]:
    y = np.asarray(targets, dtype=np.int64)
    return {ICE_TYPE_FOUR_CLASSES[c]: int((y == c).sum()) for c in range(n_classes)}


def per_class_metrics(
    preds: np.ndarray, targets: np.ndarray, n_classes: int = len(ICE_TYPE_FOUR_CLASSES)
) -> dict[str, dict[str, float]]:
    """逐类 precision / recall / f1 / support（零除记 0）。"""
    p = np.asarray(preds, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    out: dict[str, dict[str, float]] = {}
    for c in range(n_classes):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[ICE_TYPE_FOUR_CLASSES[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
    return out
