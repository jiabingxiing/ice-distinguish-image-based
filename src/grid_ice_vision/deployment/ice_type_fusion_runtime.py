"""覆冰图像+微气象融合模型的离线/影子运行时。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.common.schemas import IceType, IcingResult, WeatherHistory
from grid_ice_vision.data.transforms.common import letterbox, to_chw
from grid_ice_vision.data.weather_features import (
    WeatherNormalizer,
    weather_vector_from_history,
)
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.calibrate import (
    RejectionThresholds,
    softmax_numpy,
)
from grid_ice_vision.features.ice_type.fusion import IceTypeFusionNet


class IceTypeFusionRuntime:
    """加载融合 checkpoint，并输出与现有 `IcingResult` 兼容的结果。"""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "cpu",
        rejection: RejectionThresholds | None = None,
    ) -> None:
        self.device = torch.device(device)
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=False)
        self.checkpoint = checkpoint
        self.classes = tuple(str(x) for x in checkpoint.get("classes", ICE_TYPE_FOUR_CLASSES))
        self.task = str(checkpoint.get("task", "current"))
        self.variant = str(checkpoint.get("variant", "concat"))
        self.image_size = int(checkpoint.get("image_size", 384))
        self.temperature = float(checkpoint.get("temperature", 1.0))
        self.rejection = rejection or RejectionThresholds()

        backbone_cfg = dict(checkpoint.get("backbone") or {})
        backbone_name = str(backbone_cfg.get("name", "vit_small_patch14_dinov2.lvd142m"))
        self.backbone = IceTypeBackbone(
            backbone_name,
            provider=str(backbone_cfg.get("provider", "timm")),  # type: ignore[arg-type]
            pretrained=False,
            allow_fallback=False,
            pool=str(backbone_cfg.get("pool", "gap")),  # type: ignore[arg-type]
            image_size=self.image_size if "vit" in backbone_name else None,
        )
        self.model = IceTypeFusionNet(
            self.backbone,
            variant=self.variant,  # type: ignore[arg-type]
            num_classes=len(self.classes),
            met_dim=int(checkpoint.get("met_dim", 32)),
            dropout=float(checkpoint.get("dropout", 0.2)),
            met_dropout=float(checkpoint.get("met_dropout", 0.1)),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.normalizer = WeatherNormalizer.from_dict(checkpoint["weather_normalizer"])

    def _weather_array(self, history: WeatherHistory | None) -> tuple[np.ndarray, np.ndarray]:
        if history is None:
            values = np.zeros(27, dtype=np.float32)
            mask = np.zeros(27, dtype=bool)
        else:
            raw_values, raw_mask = weather_vector_from_history(history)
            values = raw_values.reshape(-1)
            mask = raw_mask.reshape(-1)
        normalized = self.normalizer.transform(values[None, :], mask[None, :])[0]
        return normalized.astype(np.float32), mask.astype(np.float32)

    @torch.no_grad()
    def predict(
        self,
        image_bgr: np.ndarray,
        *,
        weather_history: WeatherHistory | None = None,
        source_timestamp: str | None = None,
    ) -> IcingResult:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("image_bgr 不能为空")
        weather, mask = self._weather_array(weather_history)
        image = letterbox(image_bgr, self.image_size, pad_value=114)
        chw = to_chw(image, normalize=True)
        x = torch.from_numpy(chw[None, ...]).to(self.device)
        w = torch.from_numpy(weather[None, ...]).to(self.device)
        m = torch.from_numpy(mask[None, ...]).to(self.device)
        logits = self.model(x, w, m).float().cpu().numpy()[0]
        probs = softmax_numpy(logits, temperature=self.temperature)
        pred = int(probs.argmax(axis=0))
        conf = float(probs[pred])
        sorted_probs = np.sort(probs)
        margin = float(sorted_probs[-1] - sorted_probs[-2])
        rejected = conf < self.rejection.tau_p or margin < self.rejection.tau_m

        observed = int(mask.sum())
        weather_quality: Literal["complete", "partial", "missing"] = (
            "missing" if observed == 0 else ("complete" if observed == 27 else "partial")
        )
        horizon = 6.0 if self.task == "future" else None
        target_timestamp = None
        if horizon is not None and source_timestamp:
            target_timestamp = (
                datetime.fromisoformat(source_timestamp) + timedelta(hours=horizon)
            ).isoformat()

        ice_type = IceType.UNKNOWN if rejected else IceType(self.classes[pred])
        return IcingResult(
            ice_type=ice_type,
            ice_type_conf=0.0 if rejected else round(conf, 6),
            ice_type_source="unavailable" if rejected else "model",
            class_probabilities={
                name: round(float(p), 6) for name, p in zip(self.classes, probs, strict=True)
            },
            requires_review=rejected,
            review_reason=(
                "low_confidence" if conf < self.rejection.tau_p else "ambiguous_prediction"
            )
            if rejected
            else None,
            prediction_horizon_h=horizon,
            target_timestamp=target_timestamp,
            meteorological_input_used=observed > 0,
            weather_quality=weather_quality,
            model_variant="fusion_future" if self.task == "future" else "fusion_current",
        )


def load_image_bgr(path: str | Path) -> np.ndarray:
    """读取图像；失败时抛错，不使用随机图像兜底。"""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"图像不可读: {path}")
    return image
