"""S4（v2.2 核查项）：Temporal-Holdout 簇锁定的敏感性分析。

回归背景：Temporal 协议按年份切分，18 个 pHash 簇跨划分。本文件锁定
`lock_clusters` 的两条不变量：锁定后没有簇跨划分；纯单簇记录的划分不被改动。
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from scripts.cluster_locked_sensitivity import cluster_of, lock_clusters  # noqa: E402

from grid_ice_vision.data.manifest import ManifestRecord  # noqa: E402

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def _rec(image_id: str, split: str, cluster: str, label: int = 0) -> ManifestRecord:
    return ManifestRecord(
        image_id=image_id,
        path=f"2018/{image_id}.jpg",
        site_id="s",
        camera_id="C1",
        weather_event_id="2018",
        timestamp="2018-01-02 08:05",
        split=split,
        labels={"ice_type": CLASSES[label], "near_dup_group": cluster},
    )


def test_cluster_of_falls_back_to_single_for_unclustered_images() -> None:
    assert cluster_of(_rec("a", "test", "nd1")) == "nd1"
    assert cluster_of(_rec("a", "test", "")) == "single|a"


def test_lock_clusters_makes_every_cluster_single_split() -> None:
    records = [
        _rec("a1", "train", "nd1"),
        _rec("a2", "val", "nd1"),
        _rec("a3", "val", "nd1"),
        _rec("b1", "test", "nd2"),
        _rec("b2", "val", "nd2"),
        _rec("c1", "test", "nd3"),
    ]

    locked, stats = lock_clusters(records)

    by_cluster: dict[str, set[str]] = {}
    for r in locked:
        by_cluster.setdefault(cluster_of(r), set()).add(r.split)
    assert all(len(splits) == 1 for splits in by_cluster.values())

    assert stats["cross_split_clusters"] == 2
    assert stats["clusters_total"] == 3
    # nd1 多数在 val（2/3）→ 整体进 val；nd2 平票按 train>val>test → val
    assert by_cluster["nd1"] == {"val"}
    assert by_cluster["nd2"] == {"val"}
    # 单簇记录不动
    assert by_cluster["nd3"] == {"test"}
    assert stats["images_moved"] == 2


def test_lock_clusters_does_not_change_records_when_no_cluster_crosses_splits() -> None:
    records = [
        _rec("a1", "train", "nd1"),
        _rec("b1", "test", "nd2"),
        _rec("c1", "test", "nd3"),
    ]

    locked, stats = lock_clusters(records)

    assert stats["cross_split_clusters"] == 0
    assert stats["images_moved"] == 0
    assert [r.split for r in locked] == [r.split for r in records]


def test_lock_clusters_prefers_train_on_a_tie() -> None:
    records = [
        _rec("a1", "train", "nd1"),
        _rec("a2", "test", "nd1"),
    ]

    locked, stats = lock_clusters(records)

    assert stats["cross_split_clusters"] == 1
    assert {r.split for r in locked} == {"train"}
    assert stats["images_moved"] == 1
