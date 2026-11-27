"""T3 覆冰分割 Ultralytics YOLO-Seg 后端（v2.1 寻优对照）。

将 YOLO-Seg 实例分割掩码投影到 4 类语义网格（background / exposed_asset / ice_accretion /
icicle_bridge），输出与 `IceSegInferencer` 完全同构的 `SegPrediction`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from grid_ice_vision.common.constants import SEG_CLASSES
from grid_ice_vision.features.ice.infer import SegPrediction
from grid_ice_vision.features.severity.geometry import bridge_ratio, coverage_ratio


@dataclass(frozen=True)
class YoloSegConfig:
    input_size: int = 640
    conf_thr: float = 0.25
    iou_thr: float = 0.50
    min_coverage: float = 0.03
    device: str = "cpu"

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> YoloSegConfig:
        if not cfg:
            return cls()
        s = cfg.get("seg", cfg)
        return cls(
            input_size=int(s.get("input_size", 640)),
            conf_thr=float(s.get("conf_thr", s.get("ice_conf_thr", 0.25))),
            iou_thr=float(s.get("iou_thr", 0.50)),
            min_coverage=float(s.get("min_coverage", 0.03)),
            device=str(s.get("device", "cpu")),
        )


def _resolve_seg_class_idx(cid: int, names: Any) -> int | None:
    """将 YOLO-Seg 实例类别映射到项目 4 类索引；忽略 background(0)。"""
    raw_name: str | None = None
    if isinstance(names, dict):
        raw_name = names.get(cid)
    elif isinstance(names, list | tuple) and 0 <= cid < len(names):
        raw_name = str(names[cid])

    if raw_name is not None:
        key = str(raw_name).strip().lower()
        if key in SEG_CLASSES:
            return SEG_CLASSES.index(key)
        aliases = {
            "exposed": 1,
            "bare": 1,
            "conductor": 1,
            "cable": 1,
            "ice": 2,
            "icing": 2,
            "icicle": 3,
            "bridge": 3,
        }
        if key in aliases:
            return aliases[key]
    if 1 <= cid < len(SEG_CLASSES):
        return cid
    # 兼容仅标前景 0/1/2 的数据集（默认 0->exposed_asset, 1->ice_accretion, 2->icicle_bridge）
    if 0 <= cid <= 2 and raw_name is None:
        return cid + 1
    return None


class YoloSegBackend:
    """包装已加载的 `ultralytics.YOLO` 分割模型，输出同构 `SegPrediction`。"""

    def __init__(
        self,
        model: Any,
        cfg: YoloSegConfig | None = None,
        model_label: str = "ultralytics_yolo_seg",
    ) -> None:
        self.model = model
        self.cfg = cfg or YoloSegConfig()
        self.model_name = model_label

    def predict(
        self,
        image_bgr: np.ndarray,
        roi_bbox: tuple[float, float, float, float] | None = None,
        is_insulator: bool = False,
    ) -> SegPrediction:
        h, w = image_bgr.shape[:2]
        if roi_bbox is None:
            x1, y1, x2, y2 = 0, 0, w, h
        else:
            x1, y1, x2, y2 = (round(v) for v in roi_bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, max(x2, x1 + 1)), min(h, max(y2, y1 + 1))
        crop = image_bgr[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]

        mask = np.zeros((ch, cw), dtype=np.uint8)
        probs = np.zeros((4, ch, cw), dtype=np.float32)
        probs[0] = 1.0

        results = self.model.predict(
            crop,
            conf=self.cfg.conf_thr,
            iou=self.cfg.iou_thr,
            imgsz=self.cfg.input_size,
            device=self.cfg.device,
            retina_masks=True,
            verbose=False,
        )
        if results:
            res = results[0]
            masks_obj = getattr(res, "masks", None)
            boxes_obj = getattr(res, "boxes", None)
            names = getattr(res, "names", getattr(self.model, "names", None))
            if masks_obj is not None and boxes_obj is not None and len(boxes_obj) > 0:
                m_data = masks_obj.data.detach().cpu().numpy()
                confs = boxes_obj.conf.detach().cpu().numpy().tolist()
                clss = boxes_obj.cls.detach().cpu().numpy().astype(int).tolist()
                # 按置信度升序绘制，确保高置信度实例与冰层覆盖优先级一致
                order = np.argsort(confs)
                for idx in order:
                    seg_cls = _resolve_seg_class_idx(clss[idx], names)
                    if seg_cls is None or seg_cls == 0:
                        continue
                    inst = m_data[idx]
                    if inst.shape != (ch, cw):
                        inst = cv2.resize(
                            inst.astype(np.float32), (cw, ch), interpolation=cv2.INTER_NEAREST
                        )
                    active = inst > 0.5
                    if not np.any(active):
                        continue
                    conf = float(np.clip(confs[idx], 0.05, 0.99))
                    mask[active] = seg_cls
                    probs[:, active] = (1.0 - conf) / 3.0
                    probs[seg_cls, active] = conf

        ice = int(((mask == 2) | (mask == 3)).sum())
        exposed = int((mask == 1).sum())
        cov: float | None
        try:
            cov = coverage_ratio(ice, exposed)
        except ValueError:
            cov = None

        conf_out = float(probs[2:4][:, mask >= 2].mean()) if ice > 0 else float(probs[0].mean())

        bridge: float | None = None
        if is_insulator:
            gap = exposed + ice
            bridge = bridge_ratio(int((mask == 3).sum()), gap)

        return SegPrediction(
            mask=mask,
            probs=probs,
            coverage=cov,
            ice_present=bool(cov is not None and cov >= self.cfg.min_coverage),
            confidence=round(min(max(conf_out, 0.0), 1.0), 4),
            bridge=bridge,
            roi_bbox=(x1, y1, x2, y2),
        )


def build_yolo_seg(weights_path: str, cfg: YoloSegConfig | None = None) -> YoloSegBackend:
    """加载 Ultralytics YOLO-Seg 权重并构建分割后端。"""
    from ultralytics import YOLO  # type: ignore[attr-defined]

    yolo = YOLO(weights_path)
    return YoloSegBackend(yolo, cfg=cfg, model_label=f"yolo_seg:{weights_path}")
