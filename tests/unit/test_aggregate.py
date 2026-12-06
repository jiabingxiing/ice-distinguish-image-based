"""T21（v2.2）：事件级聚合评估。

回归背景：逐图指标会被「同终端同一天的近重复帧」抬高。本文件锁定三件事：
日期键能对齐不补零的时间戳、近重复帧确实抬高逐图指标、平票组被剔除并计数。
"""

from __future__ import annotations

import numpy as np

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.evaluation.ice_type.aggregate import (
    aggregate_probs,
    date_key,
    group_keys,
    image_vs_grouped,
)

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def _rec(
    image_id: str, camera_id: str, timestamp: str, label: int, cluster: str = ""
) -> ManifestRecord:
    return ManifestRecord(
        image_id=image_id,
        path=f"2018/{image_id}.jpg",
        site_id="s",
        camera_id=camera_id,
        weather_event_id="2018",
        timestamp=timestamp,
        labels={"ice_type": CLASSES[label], "ice_season": "2018", "near_dup_group": cluster},
    )


def test_date_key_normalises_unpadded_timestamps() -> None:
    assert date_key("2018-1-2 3:04") == "2018-01-02"
    assert date_key("2014-12-18 16:01") == "2014-12-18"
    assert date_key("not a date") == "unknown"
    assert date_key("") == "unknown"


def test_group_keys_share_a_day_across_unpadded_timestamps() -> None:
    records = [
        _rec("a", "C1", "2018-1-2 8:05", 0, cluster="nd1"),
        _rec("b", "C1", "2018-01-02 9:07", 0, cluster="nd1"),
        _rec("c", "C2", "2018-1-2 9:07", 1),
    ]
    keys = group_keys(records)
    assert keys["terminal_day"] == ["C1|2018-01-02", "C1|2018-01-02", "C2|2018-01-02"]
    assert keys["terminal_season"] == ["C1|2018", "C1|2018", "C2|2018"]
    assert keys["cluster"] == ["nd1", "nd1", "single|c"]


def test_duplicates_inflate_image_level_scores() -> None:
    # 事件 A（类 0）有 9 帧、全部判对；事件 B（类 1）只有 1 帧、判错成类 0
    probs = np.array([[0.9, 0.1]] * 9 + [[0.6, 0.4]])
    y = np.array([0] * 9 + [1])
    keys = ["A"] * 9 + ["B"]

    report = image_vs_grouped(probs, y, {"event": keys}, n_classes=2)

    assert report["image"]["n"] == 10
    assert report["image"]["accuracy"] == 0.9
    assert report["event"]["n"] == 2
    assert report["event"]["accuracy"] == 0.5
    assert report["event"]["macro_f1"] < report["image"]["macro_f1"]
    assert report["event"]["macro_f1_minus_image"] < 0
    assert report["event"]["n_images_covered"] == 10
    assert report["event"]["mean_group_size"] == 5.0


def test_tied_groups_are_dropped_and_counted() -> None:
    probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.8, 0.2]])
    y = np.array([0, 1, 0, 0])

    group_p, group_y, sizes, tied = aggregate_probs(probs, y, ["t", "t", "u", "u"])

    assert tied == 1
    assert group_y.tolist() == [0]
    assert sizes.tolist() == [2]
    assert group_p.shape == (1, 2)


def test_grouping_averages_probabilities_before_deciding() -> None:
    # 逐帧多数票判成类 0；概率均值是 [0.433, 0.567]，判成类 1
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.2, 0.8]])
    y = np.array([1, 1, 1])

    report = image_vs_grouped(probs, y, {"g": ["x", "x", "x"]}, n_classes=2)

    assert report["image"]["accuracy"] == 0.6667
    assert report["g"]["accuracy"] == 1.0
    assert report["g"]["recall_per_class"] == [None, 1.0]
