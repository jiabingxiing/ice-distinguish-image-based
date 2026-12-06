"""SCUT 形状标签 → 可评估的分类目标（v2.2 T12）。

清单 `labels` 里四列形状标签各有英文映射值与 CSV 原文（见 `scripts/build_scut_manifest.py`）。
本模块把它们整理成 7 个目标，供「冻结特征 + 浅层分类头」评估真实基线。
标签下标对齐各目标的类别元组；该图不适用该目标时返回 `NOT_APPLICABLE`（例如画面里没有导线）。

模块边界：只做标签换算，不读写文件、不解析配置。
"""

from __future__ import annotations

from typing import Final

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord

NOT_APPLICABLE: Final[int] = -1
LINE_ABSENT: Final[str] = "未包含线路"

SHAPE_TARGETS: Final[dict[str, tuple[str, ...]]] = {
    "ice_type": ICE_TYPE_FOUR_CLASSES,
    "insulator_icing": ("no", "yes"),
    "insulator_dist_v": ("none", "top", "middle", "bottom", "all"),
    "insulator_dist_h": ("none", "uniform", "left_heavy", "right_heavy"),
    "line_icing": ("no", "yes"),
    "line_ice_shape": (
        "none",
        "near_circular",
        "polygonal",
        "flake",
        "polygonal_needle",
        "fan",
        "elliptical",
    ),
    "line_ice_profile": ("none", "serrated", "saw_shaped"),
}
"""目标名 → 类别元组（下标即标签值）。"""


def _mapped(r: ManifestRecord, key: str, classes: tuple[str, ...]) -> int:
    value = str(r.labels.get(key, ""))
    return classes.index(value) if value in classes else NOT_APPLICABLE


def _has_icing(r: ManifestRecord, key_v: str, key_h: str, vocab_v: str, vocab_h: str) -> int:
    """两个方向都不是「无覆冰」才算有覆冰；任一方向取值不在词表里则该图不适用。"""
    v = str(r.labels.get(key_v, ""))
    h = str(r.labels.get(key_h, ""))
    if v not in SHAPE_TARGETS[vocab_v] or h not in SHAPE_TARGETS[vocab_h]:
        return NOT_APPLICABLE
    return int(v != "none" or h != "none")


def line_in_frame(r: ManifestRecord) -> bool:
    return str(r.labels.get("object_type", "")) != LINE_ABSENT


def shape_target_label(r: ManifestRecord, target: str) -> int:
    """返回该图在目标 `target` 下的标签下标；不适用时返回 `NOT_APPLICABLE`。"""
    if target == "ice_type":
        return _mapped(r, "ice_type", ICE_TYPE_FOUR_CLASSES)
    if target == "insulator_icing":
        return _has_icing(
            r, "insulator_shape_v", "insulator_shape_h", "insulator_dist_v", "insulator_dist_h"
        )
    if target in ("insulator_dist_v", "insulator_dist_h"):
        return _mapped(r, target.replace("dist", "shape"), SHAPE_TARGETS[target])
    # 导线三项目标：画面里没有导线时不适用，不能记成「无覆冰」
    if target in ("line_icing", "line_ice_shape", "line_ice_profile"):
        if not line_in_frame(r):
            return NOT_APPLICABLE
        if target == "line_icing":
            return _has_icing(
                r, "line_shape_h", "line_shape_v", "line_ice_shape", "line_ice_profile"
            )
        column = "line_shape_h" if target == "line_ice_shape" else "line_shape_v"
        return _mapped(r, column, SHAPE_TARGETS[target])
    raise ValueError(f"未知 target={target!r}，可选 {tuple(SHAPE_TARGETS)}")
