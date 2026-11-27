"""覆冰外观增强（C 组，仅 train）。

红线：任何改变「是否存在覆冰」语义的增强（例如给晴天图强加冰层却保留
`ice_type=none`）必须同步更新标签，否则禁止使用。
"""

from __future__ import annotations

import cv2
import numpy as np

from grid_ice_vision.data.transforms.common import letterbox, random_hflip, random_scale_crop


def _hsv_jitter(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-10, 10))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.8, 1.25)), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.8, 1.2)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _degrade_lowres(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    blur_p: float = 0.25,
    downscale_range: tuple[float, float] = (0.35, 0.75),
    jpeg_quality_range: tuple[int, int] = (45, 85),
) -> np.ndarray:
    """模拟 SCUT 现场低清、模糊与 JPEG 压缩退化（仅作用于图像，不改变掩码语义）。"""
    h, w = img_bgr.shape[:2]
    out = img_bgr
    if rng.random() < blur_p:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    scale = float(rng.uniform(*downscale_range))
    dw, dh = max(16, round(w * scale)), max(16, round(h * scale))
    out = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    q = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if dec is not None:
            out = dec
    return out


class IceAugment:
    """图像 + 掩码同步增强（支持 §6.3 域对齐画质退化与 Letterbox）。"""

    def __init__(
        self,
        out_size: int = 512,
        scale: tuple[float, float] = (0.8, 1.3),
        hflip_p: float = 0.5,
        vflip_p: float = 0.0,
        hsv_p: float = 0.0,
        degrade_p: float = 0.0,
        letterbox_p: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.out_size = out_size
        self.scale = scale
        self.hflip_p = hflip_p
        self.vflip_p = vflip_p
        self.hsv_p = hsv_p
        self.degrade_p = degrade_p
        self.letterbox_p = letterbox_p
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.letterbox_p > 0.0 and self.rng.random() < self.letterbox_p:
            img = letterbox(image, self.out_size, pad_value=114)
            h, w = mask.shape[:2]
            sc = self.out_size / max(h, w)
            nh, nw = round(h * sc), round(w * sc)
            top, left = (self.out_size - nh) // 2, (self.out_size - nw) // 2
            m = np.zeros((self.out_size, self.out_size), dtype=mask.dtype)
            m[top : top + nh, left : left + nw] = cv2.resize(
                mask, (nw, nh), interpolation=cv2.INTER_NEAREST
            )
        else:
            img, m_opt = random_scale_crop(image, mask, self.scale, self.out_size, self.rng)
            assert m_opt is not None
            m = m_opt

        img, m = random_hflip(img, m, p=self.hflip_p, rng=self.rng)
        if self.rng.random() < self.vflip_p:
            img = np.ascontiguousarray(img[::-1])
            m = np.ascontiguousarray(m[::-1])
        if self.rng.random() < 0.5:
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
                m = np.ascontiguousarray(np.rot90(m, k))
        if self.hsv_p > 0.0 and self.rng.random() < self.hsv_p:
            img = _hsv_jitter(img, self.rng)
        if self.degrade_p > 0.0 and self.rng.random() < self.degrade_p:
            img = _degrade_lowres(img, self.rng)
        return img, m


def dilate_ice_mask(mask: np.ndarray, ice_class: int = 2, ksize: int = 3) -> np.ndarray:
    """把冰类边界扩一圈，用于 boundary loss 的容差带可视化（不用于训练标签）。"""
    m = (mask == ice_class).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(m, k)
