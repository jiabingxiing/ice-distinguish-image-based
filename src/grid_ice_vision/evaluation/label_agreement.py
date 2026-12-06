"""标注一致性统计（v2.2 T14）：κ、噪声率、逐类改动率。只做数组计算，不读写文件。

「原始标注」指清单里的标签，「复核标注」指专家重标的结果。噪声率取「被专家改动的比例」，
它是标签噪声率的估计上界：专家也会出错，且一部分改动来自类别边界本来模糊。
复核标注里允许两种特殊取值：`UNCERTAIN`（专家拿不准、部件不在画面里）不计入，单独计数；
`NONE_LABEL`（专家说画面里看不到覆冰）在四分类里没有对应类别，算作被改动，但不进混淆矩阵与 κ。
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Final

import numpy as np
from sklearn.metrics import cohen_kappa_score

UNCERTAIN: Final[int] = -1
NONE_LABEL: Final[int] = -2


def _nan_to_zero(value: float) -> float:
    return 0.0 if np.isnan(value) else float(value)


def cohen_kappa(original: np.ndarray, reviewed: np.ndarray) -> float:
    """无权重 Cohen's κ。两侧完全一致返回 1.0；一致率不高于随机水平时不高于 0.0。"""
    return _nan_to_zero(cohen_kappa_score(original, reviewed))


def quadratic_kappa(original: np.ndarray, reviewed: np.ndarray) -> float:
    """二次加权 κ。类别相邻的错判罚得轻、隔得远的罚得重；类别无序时看 `cohen_kappa`。"""
    y1 = np.asarray(original, dtype=np.int64).ravel()
    y2 = np.asarray(reviewed, dtype=np.int64).ravel()
    labels = list(range(int(max(y1.max(), y2.max())) + 1)) if y1.size else [0]
    return _nan_to_zero(cohen_kappa_score(y1, y2, labels=labels, weights="quadratic"))


def agreement_report(
    original: np.ndarray,
    reviewed: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """原始标注与复核标注的一致性报告。

    `original`、`reviewed` 是逐图类别下标，长度相同；`reviewed` 里允许出现
    `UNCERTAIN` 与 `NONE_LABEL`。
    """
    orig = np.asarray(original, dtype=np.int64).ravel()
    rev = np.asarray(reviewed, dtype=np.int64).ravel()
    if orig.shape != rev.shape:
        raise ValueError(f"长度不一致：原始 {orig.size}，复核 {rev.size}")
    if orig.size and (orig.min() < 0 or orig.max() >= len(class_names)):
        raise ValueError("原始标注含未知类别下标")
    if rev.size and ((rev < NONE_LABEL) | (rev >= len(class_names))).any():
        raise ValueError("复核标注含未知类别下标")

    certain = (rev != UNCERTAIN) & (rev != NONE_LABEL)
    n_uncertain = int((rev == UNCERTAIN).sum())
    n_none = int((rev == NONE_LABEL).sum())
    changed = (certain & (rev != orig)) | (rev == NONE_LABEL)
    per_class: dict[str, Any] = {}
    for idx, name in enumerate(class_names):
        mask = orig == idx
        if not mask.any():
            per_class[name] = {"n": 0, "changed_rate": None, "most_changed_to": None}
            continue
        moved = rev[mask & changed & certain].tolist()
        top = Counter(moved).most_common(1)
        per_class[name] = {
            "n": int(mask.sum()),
            "changed_rate": round(float(changed[mask].sum()) / float(mask.sum()), 4),
            "most_changed_to": class_names[top[0][0]] if top else None,
        }

    size = len(class_names)
    confusion = np.zeros((size, size), dtype=np.int64)
    for a, b in zip(orig[certain], rev[certain], strict=True):
        confusion[a, b] += 1

    n_compared = int(certain.sum()) + n_none
    n_changed = int(changed.sum())
    return {
        "n_total": int(orig.size),
        "n_compared": n_compared,
        "n_uncertain": n_uncertain,
        "n_none": n_none,
        "n_changed": n_changed,
        "agreement": round(float(n_compared - n_changed) / n_compared, 4) if n_compared else 0.0,
        "noise_rate": round(float(n_changed) / n_compared, 4) if n_compared else 0.0,
        "cohen_kappa": round(cohen_kappa(orig[certain], rev[certain]), 4) if certain.any() else 0.0,
        "quadratic_kappa": round(quadratic_kappa(orig[certain], rev[certain]), 4)
        if certain.any()
        else 0.0,
        "per_class": per_class,
        "confusion": confusion.tolist(),
        "class_names": list(class_names),
    }
