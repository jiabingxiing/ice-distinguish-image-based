"""PLAN V3.4 P3：保持几何坐标不变的内容保持型成像扰动（photometric only）。

只改变亮度/对比度/Gamma/白平衡/饱和度/轻微噪声或 JPEG 压缩，不改变图像坐标、
裁切或空间几何，因此原图与扰动视图的 Patch 网格一一对应。
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
from numpy.typing import NDArray

AUG_POLICY_NAME: str = "v34_photometric_mild_v1"

# 固定的小范围预注册配置（不搜索）
AUG_RANGES: dict[str, tuple[float, float]] = {
    "brightness_scale": (0.88, 1.12),
    "contrast_alpha": (0.88, 1.12),
    "gamma": (0.88, 1.12),
    "color_temp_rgb_gain": (0.95, 1.05),
    "saturation_scale": (0.88, 1.12),
    "noise_sigma_gray": (0.0, 3.0),
    "jpeg_quality": (80, 96),
}


def aug_policy_hash() -> str:
    import json

    payload = {"policy": AUG_POLICY_NAME, "ranges": AUG_RANGES}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def view_seed(augment_seed: int, image_id: str) -> int:
    h = hashlib.sha256(f"{AUG_POLICY_NAME}|{augment_seed}|{image_id}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def sample_photometric_params(seed: int, policy_version: str = AUG_POLICY_NAME) -> dict[str, float]:
    if policy_version != AUG_POLICY_NAME:
        raise ValueError(f"未知增强策略版本: {policy_version!r}")
    rng = np.random.default_rng(seed)
    r = AUG_RANGES

    def uni(key: str) -> float:
        lo, hi = r[key]
        return float(rng.uniform(lo, hi))

    return {
        "brightness_scale": uni("brightness_scale"),
        "contrast_alpha": uni("contrast_alpha"),
        "gamma": uni("gamma"),
        "temp_r": uni("color_temp_rgb_gain"),
        "temp_g": 1.0,
        "temp_b": uni("color_temp_rgb_gain"),
        "saturation_scale": uni("saturation_scale"),
        "noise_sigma": uni("noise_sigma_gray"),
        "jpeg_quality": float(
            rng.integers(int(r["jpeg_quality"][0]), int(r["jpeg_quality"][1]) + 1)
        ),
    }


def apply_photometric_perturbation(
    image_bgr: NDArray[np.uint8],
    params: dict[str, float],
    *,
    noise_seed: int = 0,
) -> NDArray[np.uint8]:
    """对 BGR uint8 图像应用温和光度扰动，返回同形状同尺寸 uint8 BGR。"""
    h, w = image_bgr.shape[:2]
    img = image_bgr.astype(np.float32)
    # 色温白平衡（BGR 顺序）
    img[:, :, 0] *= float(params.get("temp_b", 1.0))
    img[:, :, 1] *= float(params.get("temp_g", 1.0))
    img[:, :, 2] *= float(params.get("temp_r", 1.0))
    # 饱和度（围绕每像素灰度均值）
    sat = float(params.get("saturation_scale", 1.0))
    gray_mean = (0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2])[:, :, None]
    img = gray_mean + sat * (img - gray_mean)
    # 亮度
    img = img * float(params.get("brightness_scale", 1.0))
    # 对比度（围绕均值 127.5 或均值像素值，用像素均值更接近成像对比度）
    alpha = float(params.get("contrast_alpha", 1.0))
    mean_val = float(img.mean())
    img = mean_val + alpha * (img - mean_val)
    img = np.clip(img, 0.0, 255.0) / 255.0
    # Gamma
    gamma = float(params.get("gamma", 1.0))
    img = np.power(np.clip(img, 0.0, 1.0), gamma) * 255.0
    # 轻微高斯噪声
    sigma = float(params.get("noise_sigma", 0.0))
    if sigma > 0.0:
        rng = np.random.default_rng(noise_seed)
        noise = rng.normal(0.0, sigma, size=(h, w, 3)).astype(np.float32)
        img = img + noise
    out = np.clip(np.round(img), 0, 255).astype(np.uint8)
    # JPEG 压缩扰动（模拟二次压缩伪影）
    quality = round(float(params.get("jpeg_quality", 95.0)))
    quality = max(40, min(100, quality))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is not None and decoded.shape == out.shape:
            out = decoded
    return out
