"""T2 部件检测 Ultralytics YOLO 后端（v2.1 性能寻优主引擎）。

保持与 `DetectorInferencer` 完全一致的接口与输出契约（`predict_boxes` / `predict -> list[Asset]`），
支持同口径对比 GFLHead 与 YOLO11 / YOLOv8，并可作为“强检测 + CASP 精分割”级联的上游 ROI 提供器。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from grid_ice_vision.common.constants import ASSET_CLASSES
from grid_ice_vision.common.schemas import Asset, AssetClass

_DEFAULT_ALIASES: dict[str, str] = {
    "conductor": "conductor",
    "cable": "conductor",
    "wire": "conductor",
    "line": "conductor",
    "insulator": "insulator_string",
    "insulator_string": "insulator_string",
    "tower": "tower",
    "pylon": "tower",
    "reference_fitting": "reference_fitting",
    "fitting": "reference_fitting",
}


@dataclass(frozen=True)
class YoloDetectorConfig:
    score_thr: float = 0.25
    nms_thr: float = 0.50
    imgsz: int = 640
    max_dets: int = 300
    device: str = "cpu"
    class_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> YoloDetectorConfig:
        if not cfg:
            return cls()
        d = cfg.get("detector", cfg)
        raw_map = d.get("class_map") or {}
        return cls(
            score_thr=float(d.get("score_thr", 0.25)),
            nms_thr=float(d.get("nms_thr", 0.50)),
            imgsz=int(d.get("imgsz", d.get("tile", 640))),
            max_dets=int(d.get("max_dets", 300)),
            device=str(d.get("device", "cpu")),
            class_map={str(k).lower(): str(v) for k, v in raw_map.items()},
        )


def _map_class_index(cls_id: int, names: Any, extra_map: dict[str, str]) -> int | None:
    raw_name: str | None = None
    if isinstance(names, dict):
        raw_name = names.get(cls_id)
    elif isinstance(names, list | tuple) and 0 <= cls_id < len(names):
        raw_name = str(names[cls_id])

    if raw_name is not None:
        key = str(raw_name).strip().lower()
        target = extra_map.get(key) or _DEFAULT_ALIASES.get(key)
        if target in ASSET_CLASSES:
            return ASSET_CLASSES.index(target)

    if 0 <= cls_id < len(ASSET_CLASSES) and raw_name is None:
        return cls_id
    return None


class YoloDetectorBackend:
    """包装已加载的 `ultralytics.YOLO` 模型，输出与 `DetectorInferencer` 同构。"""

    def __init__(
        self,
        model: Any,
        cfg: YoloDetectorConfig | None = None,
        model_label: str = "ultralytics_yolo_detect",
    ) -> None:
        self.model = model
        self.cfg = cfg or YoloDetectorConfig()
        self.model_name = model_label

    def predict_boxes(self, image_bgr: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
        """返回整图像素坐标下的 `(boxes xyxy, scores, labels)`。"""
        h, w = image_bgr.shape[:2]
        results = self.model.predict(
            image_bgr,
            conf=self.cfg.score_thr,
            iou=self.cfg.nms_thr,
            imgsz=self.cfg.imgsz,
            max_det=self.cfg.max_dets,
            device=self.cfg.device,
            verbose=False,
        )
        if not results:
            return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)

        res = results[0]
        boxes_obj = getattr(res, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)

        xyxy = boxes_obj.xyxy.detach().cpu().to(torch.float32)
        confs = boxes_obj.conf.detach().cpu().to(torch.float32)
        clss = boxes_obj.cls.detach().cpu().to(torch.long)
        names = getattr(res, "names", getattr(self.model, "names", None))

        kept_boxes: list[Tensor] = []
        kept_scores: list[float] = []
        kept_labels: list[int] = []
        for box, score, cid in zip(xyxy, confs, clss, strict=True):
            mapped = _map_class_index(int(cid), names, self.cfg.class_map)
            if mapped is None:
                continue
            bx = box.clone()
            bx[0::2] = bx[0::2].clamp(0.0, float(w))
            bx[1::2] = bx[1::2].clamp(0.0, float(h))
            if float(bx[2] - bx[0]) <= 1.0 or float(bx[3] - bx[1]) <= 1.0:
                continue
            kept_boxes.append(bx)
            kept_scores.append(float(score))
            kept_labels.append(mapped)

        if not kept_boxes:
            return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)

        return (
            torch.stack(kept_boxes, dim=0),
            torch.tensor(kept_scores, dtype=torch.float32),
            torch.tensor(kept_labels, dtype=torch.long),
        )

    def predict(self, image_bgr: np.ndarray) -> list[Asset]:
        boxes, scores, labels = self.predict_boxes(image_bgr)
        assets: list[Asset] = []
        for i, (box, score, label) in enumerate(
            zip(boxes.tolist(), scores.tolist(), labels.tolist(), strict=True)
        ):
            cls_name = ASSET_CLASSES[label] if 0 <= label < len(ASSET_CLASSES) else ASSET_CLASSES[0]
            assets.append(
                Asset(
                    cls=AssetClass(cls_name),
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=float(min(max(score, 0.0), 1.0)),
                    roi_id=f"r{i}",
                )
            )
        return assets


def build_yolo_detector(
    weights_path: str, cfg: YoloDetectorConfig | None = None
) -> YoloDetectorBackend:
    """加载 Ultralytics YOLO 权重并构建检测后端。"""
    from ultralytics import YOLO  # type: ignore[attr-defined]

    yolo = YOLO(weights_path)
    return YoloDetectorBackend(yolo, cfg=cfg, model_label=f"yolo:{weights_path}")
