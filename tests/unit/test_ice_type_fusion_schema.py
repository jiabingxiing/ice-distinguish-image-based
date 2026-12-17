"""覆冰融合可选输入/输出字段的契约测试。"""

from __future__ import annotations

import pytest

from grid_ice_vision.common.schemas import (
    DailyWeatherSummary,
    IcingResult,
    SourceInfo,
    WeatherHistory,
    WeatherTriplet,
)


def _history() -> WeatherHistory:
    triplet = WeatherTriplet(
        temperature_c=-1.0,
        relative_humidity_pct=95.0,
        wind_speed_ms=1.2,
    )
    day = DailyWeatherSummary(date="2026-12-14", avg=triplet, min=triplet, max=triplet)
    return WeatherHistory(days=[day, day, day])


def test_source_info_weather_history_is_optional_and_additive() -> None:
    old = SourceInfo(site_id="site", camera_id="cam", timestamp="2026-12-14T00:00:00+08:00")
    assert old.weather_history is None

    new = old.model_copy(update={"weather_history": _history()})
    assert new.weather_history is not None
    assert new.weather_history.schema_version == "scut_daily_v1"


def test_weather_history_requires_exactly_three_days() -> None:
    day = DailyWeatherSummary(
        date="2026-12-14",
        avg=WeatherTriplet(),
        min=WeatherTriplet(),
        max=WeatherTriplet(),
    )
    with pytest.raises(ValueError):
        WeatherHistory(days=[day, day])
    with pytest.raises(ValueError):
        WeatherHistory(days=[day, day, day, day])


def test_weather_triplet_rejects_invalid_physical_values() -> None:
    with pytest.raises(ValueError):
        WeatherTriplet(relative_humidity_pct=101.0)
    with pytest.raises(ValueError):
        WeatherTriplet(wind_speed_ms=-0.1)


def test_icing_result_fusion_fields_default_to_visual_only() -> None:
    result = IcingResult()
    assert result.meteorological_input_used is False
    assert result.prediction_horizon_h is None
    assert result.target_timestamp is None
    assert result.weather_quality is None
    assert result.model_variant is None


def test_icing_result_accepts_future_fusion_metadata() -> None:
    result = IcingResult(
        ice_type="glaze",
        ice_type_source="model",
        prediction_horizon_h=6.0,
        target_timestamp="2026-12-14T06:00:00+08:00",
        meteorological_input_used=True,
        weather_quality="partial",
        model_variant="fusion_future",
    )
    assert result.prediction_horizon_h == 6.0
    assert result.model_variant == "fusion_future"
