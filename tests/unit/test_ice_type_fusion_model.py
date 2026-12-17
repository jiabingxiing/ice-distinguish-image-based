"""图像+微气象融合模型与单步训练 smoke 测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import Dataset

from grid_ice_vision.data.weather_features import WeatherNormalizer
from grid_ice_vision.features.backbone import BackboneSpec
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.fusion import (
    IceTypeFusionNet,
    IceTypeFusionTorchModel,
)
from grid_ice_vision.training.ice_type.fusion import fit_fusion_model


class _TinyBackbone(IceTypeBackbone):
    """不下载权重的 8 维骨干，复用真实冻结与分层学习率接口。"""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.provider = "timm"
        self.pool = "gap"
        self.feature_dim = 8
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 8))
        self.spec = BackboneSpec(
            name="tiny_test_backbone",
            channels=(8,),
            strides=(1,),
            is_fallback=False,
        )

    def forward(self, x: Tensor, roi: Tensor | None = None) -> Tensor:
        visual = self.body(x)
        return torch.cat([visual, self.body(roi)], dim=1) if roi is not None else visual


class _SyntheticFusionDataset(Dataset[dict[str, Any]]):
    def __init__(self, size: int = 4, seed: int = 7) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(size, 3, 8, 8, generator=generator)
        self.weather = torch.randn(size, 27, generator=generator)
        self.weather_mask = torch.ones(size, 27)
        self.label_values = [index % 4 for index in range(size)]

    def __len__(self) -> int:
        return len(self.label_values)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "image": self.images[index],
            "label": torch.tensor(self.label_values[index], dtype=torch.long),
            "weather": self.weather[index],
            "weather_mask": self.weather_mask[index],
            "image_id": f"img-{index}",
            "monitor_id": "monitor-1",
            "bureau": "bureau-1",
            "year": "2014",
            "resolution": "704x576",
            "width": 704,
            "height": 576,
            "roi_available": False,
        }


def _normalizer() -> WeatherNormalizer:
    values = np.arange(4 * 27, dtype=np.float32).reshape(4, 27) / 10.0
    return WeatherNormalizer().fit(values, np.ones_like(values, dtype=bool))


@pytest.mark.parametrize("variant", ["concat", "film", "residual"])
def test_fusion_forward_shape(variant: str) -> None:
    model = IceTypeFusionNet(_TinyBackbone(), variant=variant, met_dim=32).eval()  # type: ignore[arg-type]
    image = torch.randn(3, 3, 8, 8)
    weather = torch.randn(3, 27)
    mask = torch.ones(3, 27)

    logits = model(image, weather, mask)

    assert logits.shape == (3, 4)
    assert model.head.met_encoder[0].in_features == 54
    assert model.head.met_encoder[0].out_features == 64
    assert model.head.met_encoder[2].out_features == 32


def test_film_missing_weather_is_visual_only_after_nonzero_film() -> None:
    torch.manual_seed(11)
    backbone = _TinyBackbone()
    model = IceTypeFusionNet(backbone, variant="film", dropout=0.0).eval()
    with torch.no_grad():
        model.head.film.weight.normal_()
        model.head.film.bias.normal_()
    image = torch.randn(2, 3, 8, 8)
    missing_values = torch.randn(2, 27)
    missing_mask = torch.zeros(2, 27)

    actual = model(image, missing_values, missing_mask)
    visual = backbone(image)
    expected = model.head.classifier(visual)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        model(image, torch.zeros_like(missing_values), missing_mask), expected
    )


def test_met_dropout_drops_whole_modality_per_sample() -> None:
    torch.manual_seed(0)
    model = IceTypeFusionNet(_TinyBackbone(), variant="concat", met_dropout=0.5)
    met_input = torch.randn(64, 54)

    dropped = model.head.met_dropout(met_input)
    kept_rows = (dropped != 0).any(dim=1)
    unchanged_rows = torch.isclose(dropped, met_input).all(dim=1)

    assert kept_rows.any()
    assert (~kept_rows).any()
    assert torch.all((dropped == 0.0).all(dim=1) | unchanged_rows)
    model.eval()
    torch.testing.assert_close(model.head.met_dropout(met_input), met_input)


def test_temperature_wrapper_scales_logits() -> None:
    model = IceTypeFusionNet(_TinyBackbone(), variant="concat").eval()
    wrapped = IceTypeFusionTorchModel(model, temperature=2.5).eval()
    image = torch.randn(2, 3, 8, 8)
    weather = torch.randn(2, 27)
    mask = torch.ones(2, 27)

    raw = model(image, weather, mask)
    scaled = wrapped(image, weather, mask)

    torch.testing.assert_close(scaled, raw / 2.5)


def test_residual_missing_weather_matches_visual_head() -> None:
    backbone = _TinyBackbone()
    model = IceTypeFusionNet(backbone, variant="residual", dropout=0.0).eval()
    image = torch.randn(2, 3, 8, 8)
    weather = torch.randn(2, 27)
    mask = torch.zeros(2, 27)

    actual = model(image, weather, mask)
    expected = model.head.visual_head(backbone(image))

    torch.testing.assert_close(actual, expected)


def test_residual_init_freezes_visual_head(tmp_path: Path) -> None:
    train_dataset = _SyntheticFusionDataset(size=4, seed=1)
    val_dataset = _SyntheticFusionDataset(size=4, seed=2)
    backbone = _TinyBackbone()
    manifest_path = tmp_path / "manifest.jsonl"
    csv_path = tmp_path / "weather.csv"
    manifest_path.write_text("{}\n", encoding="utf-8")
    csv_path.write_text("weather\n1\n", encoding="utf-8")

    fit_fusion_model(
        train_dataset,
        val_dataset,
        backbone=backbone,
        weather_normalizer=_normalizer(),
        variant="residual",
        met_dim=8,
        dropout=0.0,
        met_dropout=0.0,
        batch_size=2,
        val_batch_size=2,
        epochs=1,
        patience=1,
        amp="off",
        device="cpu",
        seed=3,
        freeze_backbone=True,
        image_size=8,
        out_dir=tmp_path / "run",
        manifest_path=manifest_path,
        csv_paths=(csv_path,),
        init_head_state={"weight": torch.zeros(4, 8), "bias": torch.zeros(4)},
    )

    checkpoint = torch.load(tmp_path / "run" / "best.pt", map_location="cpu", weights_only=False)
    assert checkpoint["init_head_loaded"] is True
    assert checkpoint["best_epoch"] in (0, 1)


def test_fit_fusion_model_one_step_smoke(tmp_path: Path) -> None:
    train_dataset = _SyntheticFusionDataset(size=4, seed=1)
    val_dataset = _SyntheticFusionDataset(size=4, seed=2)
    backbone = _TinyBackbone()
    manifest_path = tmp_path / "manifest.jsonl"
    csv_path = tmp_path / "weather.csv"
    manifest_path.write_text("{}\n", encoding="utf-8")
    csv_path.write_text("weather\n1\n", encoding="utf-8")

    result = fit_fusion_model(
        train_dataset,
        val_dataset,
        backbone=backbone,
        weather_normalizer=_normalizer(),
        variant="concat",
        met_dim=8,
        dropout=0.0,
        met_dropout=0.0,
        batch_size=2,
        val_batch_size=2,
        epochs=1,
        patience=1,
        amp="off",
        device="cpu",
        seed=3,
        freeze_backbone=True,
        image_size=8,
        out_dir=tmp_path / "run",
        manifest_path=manifest_path,
        csv_paths=(csv_path,),
        metadata={"smoke": True},
    )

    assert result["best_epoch"] in (0, 1)
    assert len(result["history"]) == 2
    for name in ("best.pt", "history.json", "best_metrics.json", "model_config.yaml"):
        assert (tmp_path / "run" / name).is_file()
    history = json.loads((tmp_path / "run" / "history.json").read_text(encoding="utf-8"))
    assert history[0]["epoch"] == 0
    assert history[1]["epoch"] == 1
    model_config = yaml.safe_load(
        (tmp_path / "run" / "model_config.yaml").read_text(encoding="utf-8")
    )
    assert model_config["freeze_backbone"] is True
    assert model_config["trainable_backbone_params"] == 0
    checkpoint = torch.load(tmp_path / "run" / "best.pt", map_location="cpu", weights_only=False)
    assert checkpoint["backbone"]["name"] == "tiny_test_backbone"
    assert checkpoint["image_size"] == 8
    assert checkpoint["temperature"] == 1.0
    assert checkpoint["manifest_sha256"]
    assert checkpoint["csv_sha256"]
    assert checkpoint["weather_normalizer"]["fit_rows"] == 4
    restored = IceTypeFusionNet(_TinyBackbone(), variant="concat", met_dim=8)
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
