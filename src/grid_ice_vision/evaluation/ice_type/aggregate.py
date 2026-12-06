"""事件级评估（v2.2 T21）：把同一事件里的多帧聚合成一个预测再评估。只做数组计算，不读写文件。

逐图指标会被「同终端同一天的近重复帧」抬高。这里按三种键聚合：
- `terminal_day`：终端 × 日期；
- `terminal_season`：终端 × 冰期（同一年覆冰季）；
- `cluster`：pHash 近重复簇。

聚合方式：组内概率取均值后判类；组真值取多数标签，平票的组剔除并计数。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Final

import numpy as np

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1

GROUP_KEYS: Final[tuple[str, ...]] = ("terminal_day", "terminal_season", "cluster")


def date_key(timestamp: str) -> str:
    """把清单里的时间戳规范成 `YYYY-MM-DD`；解析不了时返回 `unknown`。

    清单里的写法不补零（如 `2018-1-2 3:04`），直接取日期部分再补零。
    """
    head = timestamp.strip().split()[0] if timestamp.strip() else ""
    parts = head.split("-")
    if len(parts) != 3:
        return "unknown"
    try:
        year, month, day = (int(p) for p in parts)
    except ValueError:
        return "unknown"
    return f"{year:04d}-{month:02d}-{day:02d}"


def group_keys(records: list[ManifestRecord]) -> dict[str, list[str]]:
    """由清单记录得到三种分组键，顺序与记录一致。"""
    out: dict[str, list[str]] = {key: [] for key in GROUP_KEYS}
    for r in records:
        season = str(r.labels.get("ice_season", r.weather_event_id))
        out["terminal_day"].append(f"{r.camera_id}|{date_key(r.timestamp)}")
        out["terminal_season"].append(f"{r.camera_id}|{season}")
        cluster = str(r.labels.get("near_dup_group", ""))
        out["cluster"].append(cluster if cluster else f"single|{r.image_id}")
    return out


def aggregate_probs(
    probs: np.ndarray, y: np.ndarray, keys: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """按 `keys` 聚合，返回 (组概率, 组真值, 组大小, 被剔除的平票组数)。"""
    members: dict[str, list[int]] = defaultdict(list)
    for idx, key in enumerate(keys):
        members[key].append(idx)
    p = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64).ravel()
    group_p: list[np.ndarray] = []
    group_y: list[int] = []
    sizes: list[int] = []
    tied = 0
    for idxs in members.values():
        top = Counter(labels[idxs].tolist()).most_common(2)
        if len(top) == 2 and top[0][1] == top[1][1]:
            tied += 1
            continue
        group_p.append(p[idxs].mean(axis=0))
        group_y.append(top[0][0])
        sizes.append(len(idxs))
    return (
        np.asarray(group_p) if group_p else np.empty((0, p.shape[1])),
        np.asarray(group_y, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
        tied,
    )


def _recall_per_class(pred: np.ndarray, y: np.ndarray, n_classes: int) -> list[float | None]:
    out: list[float | None] = []
    for c in range(n_classes):
        mask = y == c
        out.append(round(float((pred[mask] == c).mean()), 4) if mask.any() else None)
    return out


def _scores(pred: np.ndarray, y: np.ndarray, n_classes: int) -> dict[str, Any]:
    return {
        "n": len(y),
        "macro_f1": round(macro_f1(pred, y, n_classes), 4),
        "balanced_accuracy": round(balanced_accuracy(pred, y, n_classes), 4),
        "accuracy": round(float((pred == y).mean()), 4) if len(y) else 0.0,
        "recall_per_class": _recall_per_class(pred, y, n_classes),
    }


def evaluate_grouped(
    probs: np.ndarray, y: np.ndarray, keys: list[str], n_classes: int
) -> dict[str, Any]:
    """一个分组键下的事件级指标，附组数、组大小与平票剔除数。"""
    group_p, group_y, sizes, tied = aggregate_probs(probs, y, keys)
    out: dict[str, Any] = {"n_tied_groups_dropped": tied}
    if len(sizes):
        out["n_images_covered"] = int(sizes.sum())
        out["mean_group_size"] = round(float(sizes.mean()), 3)
        out["max_group_size"] = int(sizes.max())
    out.update(_scores(group_p.argmax(axis=1), group_y, n_classes))
    return out


def image_vs_grouped(
    probs: np.ndarray, y: np.ndarray, keys_by_name: dict[str, list[str]], n_classes: int
) -> dict[str, Any]:
    """逐图口径与各事件级口径并列；差异大说明逐图指标被近重复帧抬高。"""
    pred = np.asarray(probs, dtype=np.float64).argmax(axis=1)
    out: dict[str, Any] = {"image": _scores(pred, np.asarray(y), n_classes)}
    for name, keys in keys_by_name.items():
        out[name] = evaluate_grouped(probs, y, keys, n_classes)
    image_f1 = float(out["image"]["macro_f1"])
    for name in keys_by_name:
        out[name]["macro_f1_minus_image"] = round(float(out[name]["macro_f1"]) - image_f1, 4)
    return out
