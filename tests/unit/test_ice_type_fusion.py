"""融合 Dataset、collate、future 配对与清单产物单测。"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest
import torch

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type_fusion import (
    IceTypeFusionDataset,
    collate_fusion,
)
from grid_ice_vision.data.manifest import ManifestRecord, load_manifest, write_manifest
from grid_ice_vision.data.weather_features import (
    TODAY_FEATURE_INDICES,
    WEATHER_CSV_COLUMNS,
    WeatherNormalizer,
)
from grid_ice_vision.features.ice_type.roi import NormalizedRoi


def _load_build_script() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts/build_ice_type_fusion_manifest.py"
    spec = importlib.util.spec_from_file_location("build_ice_type_fusion_manifest", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载清单脚本：{script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BUILD_SCRIPT = _load_build_script()
build_future_records = _BUILD_SCRIPT.build_future_records
build_manifests = _BUILD_SCRIPT.build_manifests


def _write_image(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    image = rng.integers(30, 220, (48, 64, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    path.write_bytes(buffer.tobytes())


def _record(
    image_id: str,
    *,
    camera_id: str = "M1",
    timestamp: str = "2014-12-12 00:00",
    ice_type: str = "glaze",
    noise: bool = False,
    split: str = "train",
    site_id: str = "S",
    event: str = "2014",
    target: str | None = None,
) -> ManifestRecord:
    labels: dict[str, object] = {"ice_type": ice_type, "noise_candidate": noise}
    if target is not None:
        labels["target_ice_type"] = target
    return ManifestRecord(
        image_id=image_id,
        path=f"2014/{image_id}.jpg",
        site_id=site_id,
        camera_id=camera_id,
        weather_event_id=event,
        timestamp=timestamp,
        split=split,
        labels=labels,
    )


def test_fusion_dataset_filters_noise_and_keeps_weather_aligned(tmp_path: Path) -> None:
    image_dir = tmp_path / "2014"
    image_dir.mkdir()
    for idx, image_id in enumerate(("a", "b", "c")):
        _write_image(image_dir / f"{image_id}.jpg", idx)
    records = [
        _record("a", target="rime"),
        _record("b", ice_type="mixed", noise=True),
        _record("c", ice_type="wet_snow"),
    ]
    weather = np.zeros((3, 27), dtype=np.float32)
    weather[:, 0] = [0.0, 100.0, 10.0]
    weather_mask = np.ones((3, 27), dtype=bool)
    weather_mask[1] = False
    normalizer = WeatherNormalizer().fit(weather[[0, 2]], weather_mask[[0, 2]])
    roi_map = {"M1": NormalizedRoi(monitor_id="M1", x1=0.1, y1=0.1, x2=0.9, y2=0.9)}

    dataset = IceTypeFusionDataset(
        records,
        tmp_path,
        weather_values=weather,
        weather_mask=weather_mask,
        normalizer=normalizer,
        image_size=32,
        roi_size=32,
        view_mode="dual",
        roi_map=roi_map,
    )

    assert [record.image_id for record in dataset.records] == ["a", "c"]
    assert dataset.label_values == [
        ICE_TYPE_FOUR_CLASSES.index("rime"),
        ICE_TYPE_FOUR_CLASSES.index("wet_snow"),
    ]
    assert dataset.weather_values.shape == (2, 27)
    assert dataset.weather_mask.shape == (2, 27)

    item = dataset[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["roi_image"].shape == (3, 32, 32)
    assert item["weather"].shape == (27,)
    assert item["weather"].dtype == torch.float32
    assert item["weather_mask"].shape == (27,)
    assert item["weather_mask"].dtype == torch.float32
    assert int(item["label"]) == ICE_TYPE_FOUR_CLASSES.index("rime")
    assert float(item["weather"][0]) == pytest.approx(-1.0)

    batch = collate_fusion([dataset[0], dataset[1]])
    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["roi_image"].shape == (2, 3, 32, 32)
    assert batch["weather"].shape == (2, 27)
    assert batch["weather_mask"].shape == (2, 27)
    assert batch["label"].tolist() == dataset.label_values


def test_fusion_dataset_rejects_misaligned_weather(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg", 0)
    weather = np.zeros((2, 27), dtype=np.float32)
    normalizer = WeatherNormalizer().fit(np.zeros((1, 27)), np.ones((1, 27), dtype=bool))
    with pytest.raises(ValueError, match="行数"):
        IceTypeFusionDataset(
            [_record("a")],
            tmp_path,
            weather_values=weather,
            weather_mask=np.ones_like(weather, dtype=bool),
            normalizer=normalizer,
        )


def test_future_pair_skips_noise_other_group_and_other_split() -> None:
    records = [
        _record("source", timestamp="2014-12-12 00:00"),
        _record("noise", timestamp="2014-12-12 06:00", noise=True),
        _record("other_group", timestamp="2014-12-12 06:01", event="other"),
        _record("other_split", timestamp="2014-12-12 06:02", split="val"),
        _record("target", timestamp="2014-12-12 06:30", ice_type="rime"),
    ]

    future = build_future_records(records)

    assert len(future) == 1
    labels = future[0].labels
    assert labels["target_image_id"] == "target"
    assert labels["target_ice_type"] == "rime"
    assert labels["target_split"] == "train"
    assert labels["horizon_h"] == pytest.approx(6.5)


def _csv_rows(records: list[ManifestRecord]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for record in records:
        row = {
            "Year": "2014",
            "Image_Name": record.image_id,
            "monitorId": record.camera_id,
            "Image_Time": record.timestamp.replace("-", "/"),
        }
        for column in WEATHER_CSV_COLUMNS:
            row[column] = "5" if column.endswith("Temperature") else "80"
            if column.endswith("Windspeed"):
                row[column] = "1"
        rows.append(row)
    return rows


def test_build_manifests_writes_current_future_groups_and_report(
    tmp_path: Path,
) -> None:
    records = [
        _record("tr0", timestamp="2014-12-12 00:00"),
        _record("tr1", timestamp="2014-12-12 06:00", ice_type="rime"),
        _record("tr2", timestamp="2014-12-12 12:00", ice_type="mixed"),
        _record(
            "va0",
            timestamp="2014-12-12 00:00",
            split="val",
            site_id="V",
            camera_id="MV",
        ),
        _record(
            "va1",
            timestamp="2014-12-12 06:00",
            ice_type="wet_snow",
            split="val",
            site_id="V",
            camera_id="MV",
        ),
    ]
    source = write_manifest(records, tmp_path / "source.jsonl")
    weather_csv = tmp_path / "weather.csv"
    with weather_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Year",
                "Image_Name",
                "monitorId",
                "Image_Time",
                *WEATHER_CSV_COLUMNS,
            ],
        )
        writer.writeheader()
        writer.writerows(_csv_rows(records))

    current_path = tmp_path / "current.jsonl"
    future_path = tmp_path / "future.jsonl"
    groups_path = tmp_path / "groups.json"
    report_path = tmp_path / "report.json"
    report = build_manifests(
        source_manifest=source,
        weather_csv=weather_csv,
        current_manifest=current_path,
        future_manifest=future_path,
        groups_path=groups_path,
        report_path=report_path,
        include_today=False,
    )

    current = load_manifest(current_path)
    future = load_manifest(future_path)
    assert len(current) == 5
    assert len(future) == 3
    assert report["current"]["rows"] == 5
    assert report["future6h"]["pair_count"] == 3
    assert report["include_today"] is False
    assert all(
        not record.labels["weather_mask"][idx]
        for record in current
        for idx in TODAY_FEATURE_INDICES
    )
    assert future[0].labels["target_ice_type"] == "rime"
    assert future[0].labels["horizon_h"] == pytest.approx(6.0)
    assert all(len(value) == 64 for value in report["sha256"].values())

    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    assert len(groups["groups"]) == 2
    assert set(groups["group_to_split"].values()) == {"train", "val"}
    assert json.loads(report_path.read_text(encoding="utf-8"))["future6h"]["pair_count"] == 3
