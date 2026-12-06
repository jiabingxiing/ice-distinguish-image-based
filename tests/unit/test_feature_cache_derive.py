"""T22（v2.2）：特征缓存的标签、派生与拆分。

三个函数共用一条约束：缓存里的行必须能按 `image_id` 对回清单，标签逐图相同。
对不上时必须报错，不能静默继续。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord, write_manifest
from grid_ice_vision.training.ice_type.feature_extractor import (
    SPLITS,
    cache_stem,
    derive_protocol_cache,
    load_cached_protocol,
    save_feature_cache,
    split_concatenated_cache,
)


def _rec(i: int, split: str, ice_type: str = "rime") -> ManifestRecord:
    return ManifestRecord(
        image_id=f"img{i:03d}",
        path=f"2017/{i}.jpg",
        site_id=f"S{i % 3}",
        camera_id=f"C{i}",
        weather_event_id="2017",
        timestamp="2017-01-01 00:00:00",
        split=split,
        labels={"ice_type": ice_type, "bureau": "B"},
    )


def _write_cache(
    feature_dir: Path, protocol: str, tag: str, recs: list[ManifestRecord], dim: int = 6
) -> None:
    """按 split 写缓存：特征第 j 行 = 该行图号 + 0.01 × 列号，行序错了能反查出来。"""
    for split in SPLITS:
        rows = [r for r in recs if r.split == split]
        nums = np.asarray([int(r.image_id[3:]) for r in rows], dtype=np.float32)
        feats = nums[:, None] + np.arange(dim, dtype=np.float32)[None, :] * 0.01
        save_feature_cache(
            feature_dir / f"{cache_stem(protocol, 224, tag)}_{split}_features.npz",
            {
                "X_full": feats,
                "y": np.asarray(
                    [ICE_TYPE_FOUR_CLASSES.index(str(r.labels["ice_type"])) for r in rows]
                ),
                "image_ids": np.asarray([r.image_id for r in rows]),
                "quality_scores": nums / 100.0,
            },
            {"backbone": "toy", "pool": "gap", "feature_tag": tag},
        )


def _load(path: Path, tag: str, splits: tuple[str, ...] = SPLITS) -> dict:
    return load_cached_protocol(
        "monitor_holdout", manifest_path=path, feature_dir=path.parent, tag=tag, splits=splits
    )


def test_cache_stem_separates_tags() -> None:
    assert cache_stem("monitor_holdout", 224) == "scut_monitor_holdout_224"
    assert cache_stem("monitor_holdout", 224, "vits14_cls") == "scut_monitor_holdout_224_vits14_cls"


def test_derive_protocol_cache_regroups_rows_by_target_manifest(tmp_path: Path) -> None:
    src = [_rec(i, "train" if i < 6 else "val" if i < 9 else "test") for i in range(12)]
    dst = [_rec(i, "train" if i < 9 else "val" if i < 11 else "test") for i in range(12)]
    src_path = write_manifest(src, tmp_path / "monitor.jsonl")
    dst_path = write_manifest(dst, tmp_path / "temporal.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "toy", src)

    counts = derive_protocol_cache(
        "monitor_holdout",
        "temporal_holdout",
        src_manifest=src_path,
        dst_manifest=dst_path,
        feature_dir=tmp_path,
        tag="toy",
    )

    assert counts == {"train": 9, "val": 2, "test": 1}
    derived = load_cached_protocol(
        "temporal_holdout", manifest_path=dst_path, feature_dir=tmp_path, tag="toy"
    )
    for split in SPLITS:
        want = [int(r.image_id[3:]) for r in dst if r.split == split]
        assert [int(r.image_id[3:]) for r in derived[split]["records"]] == want
        np.testing.assert_allclose(derived[split]["X"][:, 0], want, atol=1e-5)
        np.testing.assert_allclose(derived[split]["quality_scores"], np.asarray(want) / 100.0)
    assert derived["test"]["meta"]["derived_from"] == "monitor_holdout"


def test_derive_protocol_cache_rejects_label_mismatch(tmp_path: Path) -> None:
    src = [_rec(i, "train") for i in range(4)] + [_rec(i, "test") for i in range(4, 6)]
    dst = [_rec(i, "train") for i in range(5)] + [_rec(5, "test", ice_type="glaze")]
    src_path = write_manifest(src, tmp_path / "monitor.jsonl")
    dst_path = write_manifest(dst, tmp_path / "temporal.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "toy", src)

    with pytest.raises(ValueError, match="不一致"):
        derive_protocol_cache(
            "monitor_holdout",
            "temporal_holdout",
            src_manifest=src_path,
            dst_manifest=dst_path,
            feature_dir=tmp_path,
            tag="toy",
        )


def test_split_concatenated_cache_halves_features(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(4)]
    recs += [_rec(i, "val") for i in range(4, 6)]
    recs += [_rec(i, "test") for i in range(6, 8)]
    path = write_manifest(recs, tmp_path / "m.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "toy_cat", recs, dim=8)

    out = split_concatenated_cache(
        tmp_path,
        protocol="monitor_holdout",
        image_size=224,
        src_tag="toy_cat",
        out_tags=("toy_cls", "toy_mean"),
    )

    assert out == {
        "toy_cls": {"train": 4, "val": 2, "test": 2},
        "toy_mean": {"train": 4, "val": 2, "test": 2},
    }
    for split in SPLITS:
        whole = _load(path, "toy_cat", (split,))[split]["X"]
        cls = _load(path, "toy_cls", (split,))[split]
        mean = _load(path, "toy_mean", (split,))[split]
        assert cls["X"].shape == (whole.shape[0], 4)
        np.testing.assert_allclose(cls["X"], whole[:, :4])
        np.testing.assert_allclose(mean["X"], whole[:, 4:])
        assert (cls["meta"]["pool"], cls["meta"]["split_from"]) == ("cls", "toy_cat")
        assert mean["meta"]["pool"] == "token_mean"


def test_load_cached_protocol_falls_back_to_legacy_only_without_tag(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    path = write_manifest(recs, tmp_path / "m.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "roi", recs)  # 与 v1 的双视角缓存同名

    legacy = _load(path, "", ("train",))["train"]
    np.testing.assert_allclose(legacy["X"][:, 0], [0, 1, 2], atol=1e-5)

    with pytest.raises(FileNotFoundError):
        _load(path, "vits14_cls", ("train",))

    short = write_manifest(recs[:2], tmp_path / "short.jsonl")
    with pytest.raises(ValueError, match="不在清单中"):
        _load(short, "", ("train",))
