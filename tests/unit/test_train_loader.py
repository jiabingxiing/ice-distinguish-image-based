"""T34 场景分层采样开关与训练 DataLoader 单测，全部使用合成记录。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import typer
from torch.utils.data import DataLoader, Dataset, RandomSampler

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.samplers.scene_stratified import SceneStratifiedSampler
from grid_ice_vision.training.engine import build_train_loader


class _SceneDataset(Dataset[int]):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> int:
        return index


def _records(scenes: list[str]) -> list[ManifestRecord]:
    return [
        ManifestRecord(
            image_id=f"synthetic-{index}",
            path=f"synthetic-{index}.png",
            site_id="SYNTHETIC",
            camera_id="SYN_CAM",
            weather_event_id="SYN_EVENT",
            timestamp="synthetic",
            scene_group=scene,
            is_synthetic=True,
        )
        for index, scene in enumerate(scenes)
    ]


def _indices(loader: DataLoader[Any]) -> list[int]:
    return [int(index) for batch in loader for index in batch.tolist()]


def test_sampler_disabled_by_default_keeps_shuffle() -> None:
    scenes = ["clear", "adverse", "equipment", "normal"] * 4
    dataset = _SceneDataset(len(scenes))

    loader = build_train_loader(_records(scenes), dataset, {}, batch_size=4, seed=42)

    assert isinstance(loader.sampler, RandomSampler)
    indices = _indices(loader)
    assert sorted(indices) == list(range(len(scenes)))
    assert indices != list(range(len(scenes)))


def test_enabled_sampler_follows_scene_weights() -> None:
    # 三个场景的数据量相同，但权重 1:3:1，抽样比例应接近 20%:60%:20%。
    scenes = ["clear"] * 50 + ["adverse"] * 50 + ["equipment"] * 50
    dataset = _SceneDataset(len(scenes))
    config = {
        "train": {
            "sampler": {
                "enabled": True,
                "weights": {"clear": 1.0, "adverse": 3.0, "equipment": 1.0},
                "seed": 42,
                "num_samples": 15000,
            }
        }
    }

    loader = build_train_loader(_records(scenes), dataset, config, batch_size=50, seed=42)
    counts = Counter(scenes[index] for index in _indices(loader))

    assert isinstance(loader.sampler, SceneStratifiedSampler)
    for scene, expected in (("clear", 0.20), ("adverse", 0.60), ("equipment", 0.20)):
        assert counts[scene] / 15000 == pytest.approx(expected, abs=0.02)


def test_num_samples_is_configurable() -> None:
    scenes = ["clear", "adverse"] * 5
    dataset = _SceneDataset(len(scenes))
    config = {"train": {"sampler": {"enabled": True, "num_samples": 37}}}

    loader = build_train_loader(_records(scenes), dataset, config, batch_size=8)

    assert len(loader.sampler) == 37
    assert len(_indices(loader)) == 37


def test_training_sampler_section_is_supported() -> None:
    scenes = ["clear", "adverse"] * 3
    config = {"training": {"sampler": {"enabled": True, "num_samples": 9}}}

    loader = build_train_loader(_records(scenes), _SceneDataset(len(scenes)), config, batch_size=3)

    assert isinstance(loader.sampler, SceneStratifiedSampler)


@pytest.mark.parametrize(
    "sampler",
    [
        {"enabled": "true"},
        {"enabled": True, "weights": []},
        {"enabled": True, "weights": {"clear": 0}},
        {"enabled": True, "weights": {"clear": -1}},
        {"enabled": True, "weights": {"clear": float("nan")}},
        {"enabled": True, "num_samples": 0},
        {"enabled": True, "num_samples": 1.5},
        {"enabled": True, "seed": 1.5},
    ],
)
def test_invalid_sampler_config_raises(sampler: dict[str, Any]) -> None:
    scenes = ["clear", "adverse"]
    with pytest.raises(ValueError, match=r"train\.sampler"):
        build_train_loader(
            _records(scenes),
            _SceneDataset(len(scenes)),
            {"train": {"sampler": sampler}},
            batch_size=1,
        )


def test_mismatched_records_and_dataset_raise() -> None:
    with pytest.raises(ValueError, match="长度一致"):
        build_train_loader(
            _records(["clear"]),
            _SceneDataset(2),
            {"train": {"sampler": {"enabled": True}}},
            batch_size=1,
        )


def test_seg_cli_uses_shared_loader_and_preserves_default_shuffle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import grid_ice_vision.cli as cli

    records = _records(["field", "field"])
    records[0].split = "val"
    records[0].camera_id = "SYN_VAL_CAM"
    monkeypatch.setattr("grid_ice_vision.data.manifest.load_manifest", lambda _path: records)
    import grid_ice_vision.data.datasets.segmentation as seg_ds
    from grid_ice_vision.training.engine import build_train_loader as real_build_train_loader

    class _FakeSegDataset(seg_ds.SegmentationDataset):
        def __init__(self, records: list[ManifestRecord], *args: Any, **kwargs: Any) -> None:
            super().__init__(records, *args, **kwargs)
            self.records = records

    monkeypatch.setattr(seg_ds, "SegmentationDataset", _FakeSegDataset)
    built: dict[str, Any] = {}

    def _capture_loader(*args: Any, **kwargs: Any) -> Any:
        built.update({"records": args[0], "dataset": args[1], "config": args[2], **kwargs})
        loader = real_build_train_loader(*args, **kwargs)
        built["loader"] = loader
        return loader

    monkeypatch.setattr("grid_ice_vision.training.engine.build_train_loader", _capture_loader)

    loader, _, _ = cli._build_loaders(
        {"data": {"manifest": "unused.jsonl"}, "train": {"batch": 1}}, "seg"
    )

    assert len(built["records"]) == 1
    assert built["records"][0].split == "train"
    assert built["batch_size"] == 1
    assert built["collate_fn"] is seg_ds.collate
    assert built["loader"] is loader
    assert isinstance(built["dataset"], _FakeSegDataset)
    assert isinstance(loader.sampler, RandomSampler)


def test_seg_cli_validation_rejects_unmapped_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import grid_ice_vision.cli as cli

    records = _records(["field", "field", "field"])
    records[-1].split = "val"
    records[-1].camera_id = "SYN_VAL_CAM"
    monkeypatch.setattr("grid_ice_vision.data.manifest.load_manifest", lambda _path: records)
    config = {
        "data": {"manifest": "unused.jsonl"},
        "train": {"sampler": {"enabled": True, "weights": {"clear": 1.0}}},
    }

    with pytest.raises(typer.BadParameter, match="缺少 1 个训练集场景") as caught:
        cli._build_loaders(config, "seg")

    assert "field" not in str(caught.value)


def test_validate_sampler_scenes_rejects_unmapped_field() -> None:
    import grid_ice_vision.cli as cli

    records = _records(["field", "field"])
    records[0].split = "val"
    config = {
        "data": {"manifest": "unused.jsonl"},
        "train": {"sampler": {"enabled": True, "weights": {"clear": 1.0}}},
    }

    with pytest.raises(typer.BadParameter, match="缺少 1 个训练集场景") as caught:
        cli._validate_sampler_scenes(config, records)

    assert "field" not in str(caught.value)


def test_ice_type_finetune_uses_shared_loader_builder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import grid_ice_vision.training.ice_type.finetune as finetune

    calls: list[tuple[int, dict[str, Any]]] = []

    def fake_build_train_loader(
        records: list[ManifestRecord],
        dataset: Dataset[Any],
        config: dict[str, Any],
        **kwargs: Any,
    ) -> DataLoader[Any]:
        calls.append((len(records), config))
        return DataLoader(dataset, batch_size=kwargs["batch_size"], shuffle=False)

    class _StopAfterLoaderError(Exception):
        pass

    def _stop_after_loader(*args: Any, **kwargs: Any) -> None:
        raise _StopAfterLoaderError

    monkeypatch.setattr(finetune, "build_train_loader", fake_build_train_loader)
    records = _records(["clear", "adverse", "clear"])
    records[0].split = "val"
    monkeypatch.setattr(finetune, "load_manifest", lambda path: records)
    monkeypatch.setattr(finetune, "assert_no_leakage", lambda records: None)
    monkeypatch.setattr(finetune, "configure_cpu_threads", lambda n: None)

    def fake_ice_type_dataset(records: list[ManifestRecord], **kwargs: Any) -> _SceneDataset:
        dataset = _SceneDataset(len(records))
        dataset.records = records  # type: ignore[attr-defined]
        return dataset

    monkeypatch.setattr(finetune, "IceTypeDataset", fake_ice_type_dataset)
    monkeypatch.setattr(_SceneDataset, "__getitem__", lambda self, index: {"image_bgr": None})
    monkeypatch.setattr(finetune, "evaluate_ice_type_quality", _stop_after_loader)

    config = {"train": {"sampler": {"enabled": True, "num_samples": 9}}}
    with pytest.raises(_StopAfterLoaderError):
        finetune.run_finetune(config, out_dir=tmp_path)

    assert calls == [(2, config)]


def test_ice_type_finetune_sampler_validation_uses_temporal_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import grid_ice_vision.cli as cli

    temporal_records = _records(["temporal_scene"])
    loaded: list[str] = []

    def _load(path: str) -> list[ManifestRecord]:
        loaded.append(path)
        return temporal_records

    monkeypatch.setattr("grid_ice_vision.data.manifest.load_manifest", _load)
    config = {
        "data": {
            "protocol": "temporal_holdout",
            "manifest": "monitor.jsonl",
            "temporal_manifest": "temporal.jsonl",
        },
        "train": {"sampler": {"enabled": True, "weights": {"temporal_scene": 1.0}}},
    }
    monkeypatch.setattr(
        "grid_ice_vision.training.ice_type.trainer.run_training",
        lambda cfg, stage: {"stage": stage},
    )
    monkeypatch.setattr(cli, "_cfg", lambda _path: config)
    monkeypatch.setattr("grid_ice_vision.common.config.configure_hf_mirror", lambda _endpoint: None)
    monkeypatch.setattr("grid_ice_vision.common.config.configure_torch_cache", lambda: None)
    cli.train("ice_type", str(tmp_path / "config.yaml"), "p3_finetune")
    from grid_ice_vision.common import paths

    assert loaded == [str(paths.PROJ / "temporal.jsonl")]
