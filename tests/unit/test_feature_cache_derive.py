"""T22（v2.2）：特征缓存的标签、派生与拆分。

三个函数共用一条约束：缓存里的行必须能按 `image_id` 对回清单，标签逐图相同。
对不上时必须报错，不能静默继续。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord, sha256_file, write_manifest
from grid_ice_vision.training.ice_type.feature_extractor import (
    SPLITS,
    cache_stem,
    derive_protocol_cache,
    extract_and_cache_features,
    load_cached_protocol,
    load_feature_cache,
    load_feature_cache_with_manifest,
    save_feature_cache,
    split_concatenated_cache,
    validate_cache_manifest,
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
    feature_dir: Path,
    protocol: str,
    tag: str,
    recs: list[ManifestRecord],
    dim: int = 6,
    manifest_path: Path | None = None,
) -> None:
    """按 split 写缓存：特征第 j 行 = 该行图号 + 0.01 × 列号，行序错了能反查出来。"""
    manifest_hash = sha256_file(manifest_path) if manifest_path is not None else "a" * 64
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
            {
                "backbone": "toy",
                "pool": "gap",
                "feature_tag": tag,
                "manifest_sha256": manifest_hash,
            },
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
    _write_cache(tmp_path, "monitor_holdout", "toy", src, manifest_path=src_path)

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
    assert derived["test"]["meta"]["pool"] == "gap"
    assert derived["test"]["meta"]["feature_tag"] == "toy"
    assert derived["test"]["meta"]["manifest_sha256"] == sha256_file(dst_path)
    assert derived["train"]["meta"]["feature_dim"] == 6


def test_derive_protocol_cache_rejects_label_mismatch(tmp_path: Path) -> None:
    src = [_rec(i, "train") for i in range(4)] + [_rec(i, "test") for i in range(4, 6)]
    dst = [_rec(i, "train") for i in range(5)] + [_rec(5, "test", ice_type="glaze")]
    src_path = write_manifest(src, tmp_path / "monitor.jsonl")
    dst_path = write_manifest(dst, tmp_path / "temporal.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "toy", src, manifest_path=src_path)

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
    _write_cache(tmp_path, "monitor_holdout", "toy_cat", recs, dim=8, manifest_path=path)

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
    # 与 v1 的双视角缓存同名
    _write_cache(tmp_path, "monitor_holdout", "roi", recs, manifest_path=path)

    legacy = _load(path, "", ("train",))["train"]
    np.testing.assert_allclose(legacy["X"][:, 0], [0, 1, 2], atol=1e-5)

    with pytest.raises(FileNotFoundError):
        _load(path, "vits14_cls", ("train",))

    short = write_manifest(recs[:2], tmp_path / "short.jsonl")
    with pytest.raises(ValueError, match="清单哈希"):
        _load(short, "", ("train",))


def test_cache_loader_rejects_label_split_and_metadata_drift(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(4)] + [_rec(i, "test") for i in range(4, 6)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "toy", recs, manifest_path=manifest)
    path = tmp_path / f"{cache_stem('monitor_holdout', 224, 'toy')}_train_features.npz"
    kw = {
        "manifest_path": manifest,
        "protocol": "monitor_holdout",
        "split": "train",
        "expected_meta": {"backbone": "toy", "pool": "gap", "mask_mode": "none"},
    }
    assert load_feature_cache_with_manifest(path, **kw)["X_full"].shape[0] == 4  # type: ignore[arg-type]

    changed = [_rec(i, "train", ice_type="glaze") for i in range(4)] + recs[4:]
    write_manifest(changed, tmp_path / "m.jsonl")
    with pytest.raises(ValueError, match="清单哈希"):
        load_feature_cache_with_manifest(path, **kw)  # type: ignore[arg-type]
    cache = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in cache.items() if k != "meta"},
        {**cache["meta"], "manifest_sha256": sha256_file(tmp_path / "m.jsonl")},
    )
    with pytest.raises(ValueError, match="标签与当前清单不一致"):
        load_feature_cache_with_manifest(path, **kw)  # type: ignore[arg-type]

    # 清单内容变化后哈希不同，但逐图标签相同，仍必须拒绝旧缓存
    recs_shifted = [r.model_copy(update={"site_id": "NEW"}) for r in recs]
    write_manifest(recs_shifted, tmp_path / "m.jsonl")
    with pytest.raises(ValueError, match="清单哈希"):
        _load(tmp_path / "m.jsonl", "toy", ("train",))
    cache = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in cache.items() if k != "meta"},
        {**cache["meta"], "manifest_sha256": sha256_file(tmp_path / "m.jsonl")},
    )
    save_feature_cache(
        path,
        {k: v for k, v in cache.items() if k != "meta"},
        {**cache["meta"], "manifest_sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match=r"manifest_sha256|清单哈希"):
        load_feature_cache_with_manifest(path, **kw)  # type: ignore[arg-type]

    write_manifest(recs, tmp_path / "m.jsonl")
    original = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in original.items() if k != "meta"},
        {**original["meta"], "manifest_sha256": sha256_file(tmp_path / "m.jsonl")},
    )
    with pytest.raises(ValueError, match="骨干、池化或预处理"):
        load_feature_cache_with_manifest(
            path, **{**kw, "expected_meta": {"backbone": "other"}}  # type: ignore[arg-type]
        )


def test_extract_cnn_refuses_partial_limit_before_writing(tmp_path: Path) -> None:
    from grid_ice_vision.training.ice_type.feature_extractor import extract_and_cache_features

    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "mobilenetv3_small_100", "pool": "gap"},
    }
    with pytest.raises(ValueError, match="禁止部分写入"):
        extract_and_cache_features(cfg, limit_per_split=1)
    assert not (tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz").exists()


def test_legacy_string_bool_metadata_is_normalized(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    path = write_manifest(recs, tmp_path / "m.jsonl")
    _write_cache(tmp_path, "monitor_holdout", "legacy", recs, manifest_path=path)
    npz = tmp_path / f"{cache_stem('monitor_holdout', 224, 'legacy')}_train_features.npz"
    cache = load_feature_cache(npz)
    save_feature_cache(
        npz,
        {k: v for k, v in cache.items() if k != "meta"},
        {**cache["meta"], "roi_enabled": "False"},
    )
    loaded = load_feature_cache_with_manifest(
        npz,
        manifest_path=path,
        protocol="monitor_holdout",
        split="train",
        expected_meta={"roi_enabled": False},
    )
    assert loaded["X_full"].shape[0] == 3


def test_empty_manifest_hash_is_rejected(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    path = tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz"
    save_feature_cache(
        path,
        {
            "X_full": np.zeros((3, 2), dtype=np.float32),
            "y": np.ones(3, dtype=np.int64),
            "image_ids": np.asarray([r.image_id for r in recs]),
        },
        {"manifest_sha256": ""},
    )
    with pytest.raises(ValueError, match="manifest_sha256"):
        load_feature_cache_with_manifest(
            path, manifest_path=manifest, protocol="monitor_holdout", split="train"
        )


@pytest.mark.parametrize("key", ["X_roi", "X_classical"])
def test_optional_feature_row_count_is_validated(key: str) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    cache = {
        "y": np.ones(3, dtype=np.int64),
        "image_ids": np.asarray([r.image_id for r in recs]),
        key: np.zeros((2, 4), dtype=np.float32),
    }
    with pytest.raises(ValueError, match=f"{key} 行数"):
        validate_cache_manifest(
            cache, recs, protocol="monitor_holdout", split="train", require_x_full=False
        )


class _ToyBackbone:
    spec = type("Spec", (), {"name": "toy"})()
    feature_dim = 2

    def freeze_all(self) -> None:
        pass


def _patch_extraction(
    monkeypatch: pytest.MonkeyPatch, *, value: float
) -> None:
    def fake_extract(records: list[ManifestRecord], **kwargs: object) -> dict[str, object]:
        n = len(records)
        data: dict[str, object] = {
            "X_full": np.full((n, 2), value, dtype=np.float32),
            "X_classical": np.full((n, 3), value + 1, dtype=np.float32),
            "y": np.ones(n, dtype=np.int64),
            "image_ids": np.asarray([r.image_id for r in records]),
            "quality_scores": np.ones(n, dtype=np.float32),
            "monitor_ids": np.asarray([r.camera_id for r in records]),
            "bureaus": np.asarray(["B"] * n),
            "years": np.asarray(["2017"] * n),
            "resolutions": np.asarray(["1x1"] * n),
            "roi_available": np.zeros(n, dtype=bool),
            "elapsed_s": 0.0,
        }
        data["X_full"] = np.full((n, 2), 1.0, dtype=np.float32)
        data["y"] = np.ones(n, dtype=np.int64)
        data["image_ids"] = np.asarray([r.image_id for r in records])
        data["quality_scores"] = np.ones(n, dtype=np.float32)
        if "extract_cnn" in kwargs and not kwargs["extract_cnn"]:
            for key in ("monitor_ids", "bureaus", "years", "resolutions", "roi_available"):
                data.pop(key, None)
        elif "extract_cnn" in kwargs:
            data.pop("X_classical")
        return data

    monkeypatch.setattr(
        "grid_ice_vision.training.ice_type.feature_extractor.IceTypeBackbone",
        lambda *a, **k: _ToyBackbone(),
    )
    monkeypatch.setattr(
        "grid_ice_vision.training.ice_type.feature_extractor.extract_split_features", fake_extract
    )
    monkeypatch.setattr(
        "grid_ice_vision.training.ice_type.feature_extractor.configure_cpu_threads", lambda _: 1
    )


def test_default_cache_rejects_untagged_backbone_pool_or_mask_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    path = tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz"
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "old", "pool": "gap"},
    }
    _patch_extraction(monkeypatch, value=1.0)
    extract_and_cache_features(cfg, splits=("train",))
    assert load_feature_cache(path)["X_full"][0, 0] == 1.0
    _patch_extraction(monkeypatch, value=2.0)
    for model in (
        {"backbone": "new", "pool": "gap", "mask_mode": "none"},
        {"backbone": "old", "pool": "cls", "mask_mode": "none"},
        {"backbone": "old", "pool": "gap", "mask_mode": "roi_zero"},
    ):
        with pytest.raises(ValueError, match="feature_tag"):
            extract_and_cache_features({**cfg, "model": model}, splits=("train",))
        assert load_feature_cache(path)["X_full"][0, 0] == 1.0


def test_default_cache_missing_hash_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    path = tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz"
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "toy", "pool": "gap"},
    }
    _patch_extraction(monkeypatch, value=1.0)
    extract_and_cache_features(cfg, splits=("train",))
    old = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in old.items() if k != "meta"},
        {**old["meta"], "manifest_sha256": ""},
    )
    _patch_extraction(monkeypatch, value=2.0)
    with pytest.raises(ValueError, match="manifest_sha256"):
        extract_and_cache_features(cfg, splits=("train",))
    assert load_feature_cache(path)["X_full"][0, 0] == 1.0


def test_no_cnn_merge_preserves_cnn_and_validates_old_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    path = tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz"
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "toy", "pool": "gap"},
    }
    _patch_extraction(monkeypatch, value=1.0)
    extract_and_cache_features(cfg, splits=("train",))
    _patch_extraction(monkeypatch, value=2.0)
    extract_and_cache_features(
        cfg, splits=("train",), extract_classical=True, extract_cnn=False
    )
    merged = load_feature_cache(path)
    assert merged["X_full"][0, 0] == 1.0
    assert merged["X_classical"].shape == (3, 3)
    assert merged["meta"]["feature_dim"] == 2
    assert merged["meta"]["classical_feature_dim"] == 3
    assert merged["meta"]["backbone"] == "toy"
    assert merged["meta"]["manifest_sha256"] == sha256_file(manifest)

    old = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in old.items() if k != "meta"},
        {**old["meta"], "backbone": "different"},
    )
    with pytest.raises(ValueError, match="骨干、池化或预处理"):
        extract_and_cache_features(
            cfg, splits=("train",), extract_classical=True, extract_cnn=False
        )


def test_no_cnn_requires_classical_and_existing_cnn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "toy", "pool": "gap"},
    }
    _patch_extraction(monkeypatch, value=1.0)
    with pytest.raises(ValueError, match="传统特征"):
        extract_and_cache_features(cfg, splits=("train",), extract_cnn=False)
    assert not (tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz").exists()


def test_no_cnn_merge_rejects_partial_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    manifest = write_manifest(recs, tmp_path / "m.jsonl")
    path = tmp_path / f"{cache_stem('monitor_holdout', 224)}_train_features.npz"
    cfg = {
        "data": {"manifest": str(manifest), "image_size": 224},
        "training": {"feature_dir": str(tmp_path), "cpu_threads": 1},
        "model": {"backbone": "toy", "pool": "gap"},
    }
    _patch_extraction(monkeypatch, value=1.0)
    extract_and_cache_features(cfg, splits=("train",))
    old = load_feature_cache(path)
    save_feature_cache(
        path,
        {k: v for k, v in old.items() if k != "meta"},
        {**old["meta"], "partial": True},
    )
    _patch_extraction(monkeypatch, value=2.0)
    with pytest.raises(ValueError, match="部分抽取结果"):
        extract_and_cache_features(
            cfg, splits=("train",), extract_classical=True, extract_cnn=False
        )
    assert load_feature_cache(path)["meta"]["partial"] is True


def test_split_concatenated_cache_rejects_odd_width_and_bad_tags(tmp_path: Path) -> None:
    recs = [_rec(i, "train") for i in range(3)]
    _write_cache(tmp_path, "monitor_holdout", "toy_odd", recs, dim=7)
    kwargs = {
        "protocol": "monitor_holdout",
        "image_size": 224,
        "src_tag": "toy_odd",
        "out_tags": ("toy_cls", "toy_mean"),
    }
    with pytest.raises(ValueError, match="必须为偶数"):
        split_concatenated_cache(tmp_path, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="两个不同"):
        split_concatenated_cache(tmp_path, **{**kwargs, "out_tags": ("same", "same")})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="两个不同"):
        split_concatenated_cache(tmp_path, **{**kwargs, "out_tags": ("toy_odd", "other")})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="非空"):
        split_concatenated_cache(tmp_path, **{**kwargs, "out_tags": ("toy_cls", "")})  # type: ignore[arg-type]
