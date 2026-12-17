"""微气象清洗、严格对齐、运行时映射和 train-only 标准化单测。"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.weather_features import (
    TODAY_FEATURE_INDICES,
    WEATHER_CSV_COLUMNS,
    WEATHER_FEATURE_NAMES,
    WINDSPEED_FEATURE_INDICES,
    WeatherNormalizer,
    align_weather_to_records,
    clean_weather_values,
    extract_weather_matrix,
    weather_vector_from_history,
)


def _record(**updates: object) -> ManifestRecord:
    values: dict[str, object] = {
        "image_id": "img 1",
        "path": "2014/img 1.jpg",
        "site_id": "S",
        "camera_id": "M1",
        "weather_event_id": "2014",
        "timestamp": "2014-12-12 16:09",
        "labels": {"ice_type": "glaze"},
    }
    values.update(updates)
    return ManifestRecord(**values)  # type: ignore[arg-type]


def _csv_row(**updates: str) -> dict[str, str]:
    row = {
        "Year": "2014",
        "Image_Name": "img 1",
        "monitorId": "M1",
        "Image_Time": "2014/12/12 16:09",
    }
    for column in WEATHER_CSV_COLUMNS:
        if column.endswith("Temperature"):
            row[column] = "5"
        elif column.endswith("Humidity"):
            row[column] = "80"
        else:
            row[column] = "1"
    row.update(updates)
    return row


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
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
        writer.writerows(rows)


def test_align_weather_checks_all_identifiers_and_writes_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "weather.csv"
    _write_csv(csv_path, [_csv_row()])
    record = _record()

    aligned = align_weather_to_records([record], csv_path, include_today=True)

    assert len(aligned) == 1
    labels = aligned[0].labels
    assert labels["weather_schema"] == "scut_daily_v1"
    assert labels["weather_feature_names"] == list(WEATHER_FEATURE_NAMES)
    assert len(labels["weather_values"]) == 27
    assert all(labels["weather_mask"])
    assert labels["weather_values"][0] == 5.0
    assert "weather_values" not in record.labels


def test_align_weather_accepts_non_zero_padded_hour(tmp_path: Path) -> None:
    csv_path = tmp_path / "weather.csv"
    _write_csv(csv_path, [_csv_row(Image_Time="2014/12/19 8:09")])
    record = _record(timestamp="2014-12-19 8:09")

    aligned = align_weather_to_records([record], csv_path)

    assert len(aligned) == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Image_Name", "other"),
        ("monitorId", "M2"),
        ("Image_Time", "2014/12/12 16:10"),
    ],
)
def test_align_weather_rejects_identifier_mismatch(tmp_path: Path, field: str, value: str) -> None:
    csv_path = tmp_path / "weather.csv"
    _write_csv(csv_path, [_csv_row(**{field: value})])
    with pytest.raises(ValueError, match=r"未匹配|不一致"):
        align_weather_to_records([_record()], csv_path)


def test_align_weather_rejects_missing_and_duplicate_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "weather.csv"
    _write_csv(csv_path, [])
    with pytest.raises(ValueError, match="未匹配"):
        align_weather_to_records([_record()], csv_path)

    _write_csv(csv_path, [_csv_row(), _csv_row()])
    with pytest.raises(ValueError, match="不唯一"):
        align_weather_to_records([_record()], csv_path)


def test_clean_weather_values_ranges_frozen_cup_and_today_mask() -> None:
    raw = np.ones((2, 27), dtype=np.float64)
    raw[:, ::3] = 5.0
    raw[0, 0] = -51.0
    raw[0, 1] = 0.0
    raw[0, 2] = -1.0
    raw[0, 9] = 51.0
    raw[0, 10] = 101.0
    raw[0, 11] = 51.0
    raw[1, WINDSPEED_FEATURE_INDICES] = 0.0

    cleaned, mask = clean_weather_values(raw, include_today=True)

    assert cleaned.dtype == np.float32
    assert mask.dtype == bool
    for idx in (0, 1, 2, 9, 10, 11):
        assert not mask[0, idx]
        assert np.isnan(cleaned[0, idx])
    assert mask[0, 3:9].all()
    assert mask[1, [i for i in range(27) if i not in WINDSPEED_FEATURE_INDICES]].all()
    assert not mask[1, WINDSPEED_FEATURE_INDICES].any()

    causal_values, causal_mask = clean_weather_values(raw, include_today=False)
    assert not causal_mask[:, TODAY_FEATURE_INDICES].any()
    assert np.isnan(causal_values[:, TODAY_FEATURE_INDICES]).all()
    assert causal_mask[:, [i for i in range(27) if i not in TODAY_FEATURE_INDICES]].sum() == 24


def test_normalizer_fits_train_only_and_round_trips() -> None:
    train = np.zeros((4, 27), dtype=np.float32)
    train[:, 0] = [0.0, 1.0, 2.0, 1000.0]
    train[:, 1] = 7.0
    train_mask = np.ones_like(train, dtype=bool)
    normalizer = WeatherNormalizer().fit(train, train_mask)
    median_before = normalizer.median.copy()
    upper_before = normalizer.upper.copy()

    val = np.zeros((2, 27), dtype=np.float32)
    val[:, 0] = [10000.0, np.nan]
    val_mask = np.ones_like(val, dtype=bool)
    val_mask[1, 0] = False
    transformed = normalizer.transform(val, val_mask)

    assert transformed.shape == (2, 27)
    assert transformed.dtype == np.float32
    assert transformed[0, 0] == pytest.approx(
        (upper_before[0] - median_before[0]) / normalizer.scale[0]
    )
    assert transformed[1, 0] == pytest.approx(0.0)
    assert transformed[:, 1] == pytest.approx(0.0)
    np.testing.assert_array_equal(normalizer.median, median_before)
    np.testing.assert_array_equal(normalizer.upper, upper_before)

    restored = WeatherNormalizer.from_dict(normalizer.to_dict())
    np.testing.assert_allclose(restored.transform(val, val_mask), transformed)
    assert restored.fit_rows == 4


def test_normalizer_handles_all_missing_and_does_not_mutate_mask() -> None:
    values = np.full((3, 27), np.nan, dtype=np.float32)
    mask = np.ones((3, 27), dtype=bool)
    before = mask.copy()
    normalizer = WeatherNormalizer().fit(values, mask)
    transformed = normalizer.transform(values, mask)

    np.testing.assert_array_equal(mask, before)
    np.testing.assert_array_equal(transformed, np.zeros((3, 27), dtype=np.float32))
    assert normalizer.scale.tolist() == [1.0] * 27
    with pytest.raises(RuntimeError, match="尚未 fit"):
        WeatherNormalizer().transform(values, mask)


def test_extract_weather_matrix_preserves_missing_semantics() -> None:
    values = [1.0] * 27
    values[0] = None
    mask = [True] * 27
    mask[1] = False
    record = _record(labels={"ice_type": "glaze", "weather_values": values, "weather_mask": mask})

    matrix, matrix_mask = extract_weather_matrix([record])

    assert matrix.shape == (1, 27)
    assert matrix.dtype == np.float32
    assert not matrix_mask[0, 0]
    assert not matrix_mask[0, 1]
    assert np.isnan(matrix[0, 0])
    assert matrix_mask[0, 2:].all()


def test_weather_vector_from_history_maps_old_to_new_and_masks_today() -> None:
    def triplet(value: float) -> SimpleNamespace:
        return SimpleNamespace(
            temperature_c=value,
            relative_humidity_pct=80.0,
            wind_speed_ms=1.0,
        )

    history = SimpleNamespace(
        days=[
            SimpleNamespace(avg=triplet(1.0), max=triplet(2.0), min=triplet(0.0)),
            SimpleNamespace(avg=triplet(3.0), max=triplet(4.0), min=triplet(2.0)),
            SimpleNamespace(avg=triplet(5.0), max=triplet(6.0), min=triplet(4.0)),
        ]
    )

    values, mask = weather_vector_from_history(history)

    assert values.shape == (1, 27)
    assert values[0, 0] == 1.0
    assert values[0, 3] == 3.0
    assert not mask[0, list(TODAY_FEATURE_INDICES)].any()
    assert values[0, [0, 3, 9, 12, 18, 21]].tolist() == [1.0, 3.0, 2.0, 4.0, 0.0, 2.0]

    all_values, all_mask = weather_vector_from_history(history, include_today=True)
    assert all_mask.all()
    assert all_values[0, 6] == 5.0
