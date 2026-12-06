"""T11（v2.2）：SCUT 清单的形状标签映射。

回归背景：`SHAPE_EN` 只映射纵向 5 个取值，横向与导线三列全部静默落成 `unknown`
（2026-12-06 实测）。现在四列都要有英文映射与 CSV 原文，词表外取值直接报错。
"""

from __future__ import annotations

import pandas as pd
import pytest
from scripts.build_scut_manifest import SHAPE_FIELDS, to_records


def _row(**over: object) -> pd.DataFrame:
    base: dict[str, object] = {
        "Year": 2018,
        "Image_Name": "img",
        "Ice_Type": "雾凇",
        "Image_Time": "2018/1/2 3:04:05",
        "InsulatorShapeH": "两侧覆冰较均匀",
        "InsulatorShapeV": "全部覆冰",
        "LineShapeH": "近圆形",
        "LineShapeV": "锯齿状",
        "Cleanness": "无污秽",
        "ObjectType": "两者均包含",
        "Bureau": "b",
        "Tower": "t",
        "monitorId": "m",
        "rel_path": "2018/img.jpg",
        "img_width": 64,
        "img_height": 48,
        "img_sha256": "x",
        "img_phash": "",
        "near_dup_group": "nd00000",
        "noise_candidate": False,
    }
    base.update(over)
    return pd.DataFrame([base])


def test_every_shape_mapping_is_complete_and_unique() -> None:
    assert [f for f, _c, _m in SHAPE_FIELDS] == [
        "insulator_shape_h",
        "insulator_shape_v",
        "line_shape_h",
        "line_shape_v",
    ]
    for _field, _column, mapping in SHAPE_FIELDS:
        assert "无覆冰" in mapping
        assert len(set(mapping.values())) == len(mapping), "英文取值不得重复"


def test_to_records_writes_english_and_raw_labels() -> None:
    labels = to_records(_row())[0].labels
    assert labels["insulator_shape_h"] == "uniform"
    assert labels["insulator_shape_v"] == "all"
    assert labels["line_shape_h"] == "near_circular"
    assert labels["line_shape_v"] == "serrated"
    assert labels["insulator_shape_h_raw"] == "两侧覆冰较均匀"
    assert labels["line_shape_h_raw"] == "近圆形"
    assert "unknown" not in {labels[f] for f, _c, _m in SHAPE_FIELDS}


def test_unknown_shape_value_fails_closed() -> None:
    with pytest.raises(ValueError, match="LineShapeH"):
        to_records(_row(LineShapeH="词表外取值"))
