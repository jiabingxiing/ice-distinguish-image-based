"""融合 runtime、schema 与缺失气象回退的端到端 smoke 测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from grid_ice_vision.common.schemas import (
    DailyWeatherSummary,
    WeatherHistory,
    WeatherTriplet,
)
from grid_ice_vision.data.weather_features import WeatherNormalizer
from grid_ice_vision.deployment.ice_type_fusion_runtime import IceTypeFusionRuntime
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.fusion import IceTypeFusionNet


def _history() -> WeatherHistory:
    triplet = WeatherTriplet(
        temperature_c=-2.0,
        relative_humidity_pct=92.0,
        wind_speed_ms=1.5,
    )
    day = DailyWeatherSummary(date="2026-12-14", avg=triplet, min=triplet, max=triplet)
    return WeatherHistory(days=[day, day, day])


def test_runtime_predicts_and_falls_back_without_weather(tmp_path: Path) -> None:
    backbone = IceTypeBackbone(
        "mobilenetv3_small_100",
        provider="timm",
        pretrained=False,
        allow_fallback=False,
        pool="gap",
    )
    model = IceTypeFusionNet(backbone, variant="concat", met_dim=8, dropout=0.0).eval()
    rng = np.random.default_rng(7)
    weather = rng.normal(size=(8, 27)).astype(np.float32)
    normalizer = WeatherNormalizer().fit(weather, np.ones_like(weather, dtype=bool))
    checkpoint = {
        "state_dict": model.state_dict(),
        "backbone": {
            "name": "mobilenetv3_small_100",
            "provider": "timm",
            "pool": "gap",
            "image_size": 32,
        },
        "image_size": 32,
        "variant": "concat",
        "classes": ["glaze", "rime", "wet_snow", "mixed"],
        "task": "current",
        "met_dim": 8,
        "dropout": 0.0,
        "met_dropout": 0.0,
        "temperature": 1.0,
        "weather_normalizer": normalizer.to_dict(),
    }
    checkpoint_path = tmp_path / "best.pt"
    torch.save(checkpoint, checkpoint_path)
    runtime = IceTypeFusionRuntime(checkpoint_path, device="cpu")
    image = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)

    with_weather = runtime.predict(image, weather_history=_history())
    without_weather = runtime.predict(image)

    assert with_weather.meteorological_input_used is True
    assert with_weather.weather_quality == "partial"
    assert with_weather.model_variant == "fusion_current"
    assert len(with_weather.class_probabilities) == 4
    assert without_weather.meteorological_input_used is False
    assert without_weather.weather_quality == "missing"
    assert without_weather.model_variant == "fusion_current"
