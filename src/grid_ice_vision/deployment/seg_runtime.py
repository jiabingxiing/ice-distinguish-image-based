"""纯 CPU 语义分割 ONNX Runtime 推理封装（与 IceSegInferencer 契约同构）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.deployment.runtime import OnnxRuntimeModel
from grid_ice_vision.features.ice.infer import (
    SegInferConfig,
    SegPrediction,
    finalize_seg_prediction,
    normalize_seg_rgb,
    resolve_roi_bbox,
)


def _softmax_chw(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=0, keepdims=True)).astype(np.float32, copy=False)


class OnnxSegInferencer:
    """使用 ONNXRuntimeSession 推理 4 类分割掩码，输出标准 `SegPrediction`。"""

    def __init__(
        self,
        onnx_model: Any,
        cfg: SegInferConfig | None = None,
        model_name: str = "onnx:unetlite",
    ) -> None:
        self.onnx_model = onnx_model
        self.cfg = cfg or SegInferConfig()
        self.model_name = model_name

    def predict(
        self,
        image_bgr: np.ndarray,
        roi_bbox: tuple[float, float, float, float] | None = None,
        is_insulator: bool = False,
    ) -> SegPrediction:
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = resolve_roi_bbox(h, w, roi_bbox)
        crop = image_bgr[y1:y2, x1:x2]
        crop_h, crop_w = crop.shape[:2]

        rgb = normalize_seg_rgb(crop)
        resized = cv2.resize(
            rgb,
            (self.cfg.input_size, self.cfg.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        inp = np.ascontiguousarray(resized.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        logits = self.onnx_model(inp)[0][0]
        probs = _softmax_chw(logits)
        probs_hwc = cv2.resize(
            probs.transpose(1, 2, 0),
            (crop_w, crop_h),
            interpolation=cv2.INTER_LINEAR,
        )
        prob_np = np.ascontiguousarray(probs_hwc.transpose(2, 0, 1), dtype=np.float32)
        return finalize_seg_prediction(
            prob_np, (x1, y1, x2, y2), self.cfg, is_insulator=is_insulator
        )


def load_onnx_seg_inferencer(
    onnx_path: str | Path,
    cfg: SegInferConfig | None = None,
    *,
    intra_op_threads: int = 4,
    providers: list[str] | None = None,
    model_name: str = "onnx:unetlite",
) -> OnnxSegInferencer:
    """加载导出后的 ONNX 分割权重并构造 `OnnxSegInferencer`。"""
    model_p = Path(onnx_path)
    if not model_p.is_absolute():
        model_p = paths.PROJ / model_p
    runtime = OnnxRuntimeModel(model_p, providers=providers, intra_op_threads=intra_op_threads)
    return OnnxSegInferencer(runtime, cfg=cfg, model_name=model_name)
