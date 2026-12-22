"""终端归一化 ROI 裁切与视角偏移检查（纯函数，无文件 I/O）。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class NormalizedRoi:
    """归一化坐标框 [0, 1]。"""

    monitor_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    asset_type: str = "unknown"
    view_version: str = "v1"

    def __post_init__(self) -> None:
        if not (0.0 <= self.x1 < self.x2 <= 1.0 and 0.0 <= self.y1 < self.y2 <= 1.0):
            raise ValueError(
                f"归一化 ROI 越界或非正面积（monitor={self.monitor_id}）: "
                f"({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )


def crop_normalized_roi(
    image_bgr: np.ndarray,
    roi: NormalizedRoi,
    *,
    min_side: int = 16,
) -> np.ndarray:
    """按归一化坐标裁切 BGR 区域，自动钳位并保证最小边长。"""
    h, w = image_bgr.shape[:2]
    px1 = max(0, min(w - 1, round(roi.x1 * w)))
    py1 = max(0, min(h - 1, round(roi.y1 * h)))
    px2 = max(px1 + 1, min(w, round(roi.x2 * w)))
    py2 = max(py1 + 1, min(h, round(roi.y2 * h)))

    if px2 - px1 < min_side and w >= min_side:
        cx = (px1 + px2) // 2
        px1 = max(0, min(w - min_side, cx - min_side // 2))
        px2 = px1 + min_side
    if py2 - py1 < min_side and h >= min_side:
        cy = (py1 + py2) // 2
        py1 = max(0, min(h - min_side, cy - min_side // 2))
        py2 = py1 + min_side

    return np.ascontiguousarray(image_bgr[py1:py2, px1:px2])


IMAGENET_MEAN_BGR = (104, 116, 124)
"""ImageNet 均值色的 BGR uint8 近似。经 `to_chw()` 归一化后约为 0，即「无信息」。"""


def mask_outside_roi(
    image_bgr: np.ndarray,
    roi: NormalizedRoi,
    *,
    margin: float = 0.15,
    fill: tuple[int, int, int] = IMAGENET_MEAN_BGR,
) -> np.ndarray:
    """把 ROI 外的区域置为均值色，抑制终端背景（v2.2 T23）。不修改入参。

    保留框在 ROI 四周各外扩 `margin` 倍 ROI 宽/高，容忍预置位的小偏移。
    """
    h, w = image_bgr.shape[:2]
    rw, rh = roi.x2 - roi.x1, roi.y2 - roi.y1
    x1 = max(0, round((roi.x1 - margin * rw) * w))
    y1 = max(0, round((roi.y1 - margin * rh) * h))
    x2 = min(w, round((roi.x2 + margin * rw) * w))
    y2 = min(h, round((roi.y2 + margin * rh) * h))
    out = np.full_like(image_bgr, np.asarray(fill, dtype=image_bgr.dtype))
    out[y1:y2, x1:x2] = image_bgr[y1:y2, x1:x2]
    return out


def center_fallback_crop(image_bgr: np.ndarray, crop_ratio: float = 0.70) -> np.ndarray:
    """缺失终端 ROI 时的中心保护性裁切（聚焦杆塔/绝缘子常驻中心区）。"""
    h, w = image_bgr.shape[:2]
    ratio = float(np.clip(crop_ratio, 0.2, 1.0))
    ch = max(1, round(h * ratio))
    cw = max(1, round(w * ratio))
    top = (h - ch) // 2
    left = (w - cw) // 2
    return np.ascontiguousarray(image_bgr[top : top + ch, left : left + cw])


def compute_view_signature(roi_bgr: np.ndarray, size: int = 48) -> np.ndarray:
    """计算 ROI 零均值结构边缘指纹（用于检测同终端机位变焦/预置位偏移）。"""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    vec = mag.reshape(-1)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def detect_view_drift(
    roi_bgr: np.ndarray,
    ref_signature: np.ndarray,
    *,
    corr_min: float = 0.35,
    size: int = 48,
) -> tuple[bool, float]:
    """比较当前 ROI 与参考视角边缘指纹相似度；低于 corr_min 视为视角偏移。"""
    cur = compute_view_signature(roi_bgr, size=size)
    ref = np.asarray(ref_signature, dtype=np.float32).reshape(-1)
    if cur.shape != ref.shape:
        raise ValueError(f"指纹维度不匹配: {cur.shape} vs {ref.shape}")
    score = float(np.clip(np.dot(cur, ref), 0.0, 1.0))
    return score < corr_min, round(score, 4)


def expand_normalized_roi(roi: NormalizedRoi, factor: float) -> NormalizedRoi:
    """把归一化 ROI 以中心为基准外扩 `factor` 倍（1.2 / 1.5 用于上下文视图）。

    结果钳位到 [0,1]；`factor >= 1` 时面积增大，`factor < 1` 时收缩。
    """
    if factor <= 0:
        raise ValueError(f"factor 必须为正，得到 {factor}")
    cx = (roi.x1 + roi.x2) / 2.0
    cy = (roi.y1 + roi.y2) / 2.0
    half_w = (roi.x2 - roi.x1) * factor / 2.0
    half_h = (roi.y2 - roi.y1) * factor / 2.0
    x1 = max(0.0, cx - half_w)
    y1 = max(0.0, cy - half_h)
    x2 = min(1.0, cx + half_w)
    y2 = min(1.0, cy + half_h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"外扩后 ROI 面积非正: factor={factor}")
    return NormalizedRoi(
        monitor_id=roi.monitor_id,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        asset_type=roi.asset_type,
        view_version=roi.view_version,
    )
