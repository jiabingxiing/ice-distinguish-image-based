"""BiTex 四种简单增强的 V3.1 独立消融实现（PLAN_ICE_TYPE_RESEARCH_V3_1 §12）。

纯函数 / 纯内存，不做文件 I/O、不读配置、不打印日志。

实验组（与计划 §12.2 一致）：
- A0：无增强；
- A1：水平翻转，p=0.5；
- A2：高斯噪声，图像在 [0,1] 时 sigma 从 0.01–0.05 采样；
- A3：亮度增强，像素乘数从 1.1–1.3 采样；
- A4：亮度降低，像素乘数从 0.7–0.9 采样；
- A5：A1–A4 按预先记录的概率独立组合，顺序固定为
  `hflip → gaussian_noise → brightness_gain → brightness_darken`。

实现约定：输入为 BGR uint8（0..255），噪声 sigma 按 `sigma_01 * 255` 换算，
亮度乘数直接作用于 0..255 像素值，所有变换后统一 `clip(0, 255)` 再转回 uint8。
这等价于在模型标准化之前、在 [0,1] 像素范围内执行并 clip。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

BitexGroup = Literal["A0", "A1", "A2", "A3", "A4", "A5"]


@dataclass(frozen=True)
class BitexAugConfig:
    """A0–A5 增强配置；所有随机范围都在配置中显式记录。"""

    group: BitexGroup = "A0"
    seed: int = 42
    hflip_p: float = 0.5
    noise_sigma_range: tuple[float, float] = (0.01, 0.05)
    bright_gain_range: tuple[float, float] = (1.1, 1.3)
    darken_gain_range: tuple[float, float] = (0.7, 0.9)
    # A5 独立触发概率（按固定顺序）
    a5_hflip_p: float = 0.5
    a5_noise_p: float = 0.5
    a5_brighten_p: float = 0.25
    a5_darken_p: float = 0.25

    def validate(self) -> None:
        if self.group not in ("A0", "A1", "A2", "A3", "A4", "A5"):
            raise ValueError(f"未知 Bitex 增强组 {self.group!r}；用 A0..A5")
        if not 0.0 <= self.hflip_p <= 1.0:
            raise ValueError(f"hflip_p 必须在 [0,1]，得到 {self.hflip_p}")
        lo, hi = self.noise_sigma_range
        if not (0.0 <= lo <= hi <= 0.25):
            raise ValueError(f"noise_sigma_range 不合法: {self.noise_sigma_range}")
        lo, hi = self.bright_gain_range
        if not (1.0 <= lo <= hi <= 2.0):
            raise ValueError(f"bright_gain_range 不合法: {self.bright_gain_range}")
        lo, hi = self.darken_gain_range
        if not (0.0 < lo <= hi <= 1.0):
            raise ValueError(f"darken_gain_range 不合法: {self.darken_gain_range}")
        for name in ("a5_hflip_p", "a5_noise_p", "a5_brighten_p", "a5_darken_p"):
            v = float(getattr(self, name))
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} 必须在 [0,1]，得到 {v}")

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> BitexAugConfig:
        c = (cfg or {}).get("augment_v31", cfg or {}) or {}
        d = cls()
        return cls(
            group=str(c.get("group", d.group)),  # type: ignore[arg-type]
            seed=int(c.get("seed", d.seed)),
            hflip_p=float(c.get("hflip_p", d.hflip_p)),
            noise_sigma_range=(
                float(c.get("noise_sigma_range", d.noise_sigma_range)[0]),
                float(c.get("noise_sigma_range", d.noise_sigma_range)[1]),
            ),
            bright_gain_range=(
                float(c.get("bright_gain_range", d.bright_gain_range)[0]),
                float(c.get("bright_gain_range", d.bright_gain_range)[1]),
            ),
            darken_gain_range=(
                float(c.get("darken_gain_range", d.darken_gain_range)[0]),
                float(c.get("darken_gain_range", d.darken_gain_range)[1]),
            ),
            a5_hflip_p=float(c.get("a5_hflip_p", d.a5_hflip_p)),
            a5_noise_p=float(c.get("a5_noise_p", d.a5_noise_p)),
            a5_brighten_p=float(c.get("a5_brighten_p", d.a5_brighten_p)),
            a5_darken_p=float(c.get("a5_darken_p", d.a5_darken_p)),
        )

    def describe(self) -> dict[str, Any]:
        """完整配置描述，写入 augmentation config registry。"""
        return {
            "group": self.group,
            "seed": self.seed,
            "pixel_space": "BGR uint8 [0,255]; 噪声 sigma 由 [0,1] 空间 sigma*255 换算",
            "order": ["hflip", "gaussian_noise", "brightness_gain", "brightness_darken"],
            "clip": "[0,255]",
            "A1": {"hflip_p": self.hflip_p},
            "A2": {"noise_sigma_01": list(self.noise_sigma_range)},
            "A3": {"bright_gain": list(self.bright_gain_range)},
            "A4": {"darken_gain": list(self.darken_gain_range)},
            "A5": {
                "hflip_p": self.a5_hflip_p,
                "noise_p": self.a5_noise_p,
                "brighten_p": self.a5_brighten_p,
                "darken_p": self.a5_darken_p,
                "order": ["hflip", "gaussian_noise", "brightness_gain", "brightness_darken"],
            },
        }


class BitexAugmenter:
    """A0–A5 增强器（train 专用，可复现 RNG）。"""

    def __init__(self, cfg: BitexAugConfig | None = None) -> None:
        c = cfg or BitexAugConfig()
        c.validate()
        self.cfg = c
        self.rng = np.random.default_rng(c.seed)
        self._last_trace: list[str] = []
        self._last_params: dict[str, Any] = {}

    @property
    def last_trace(self) -> list[str]:
        return list(self._last_trace)

    @property
    def last_params(self) -> dict[str, Any]:
        return dict(self._last_params)

    def _noise(self, img: NDArray[np.uint8]) -> NDArray[np.uint8]:
        sigma01 = float(self.rng.uniform(*self.cfg.noise_sigma_range))
        sigma = sigma01 * 255.0
        noise = self.rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        self._last_params["noise_sigma_01"] = round(sigma01, 6)
        return out

    def _gain(self, img: NDArray[np.uint8], rng_range: tuple[float, float]) -> NDArray[np.uint8]:
        gain = float(self.rng.uniform(*rng_range))
        out = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        self._last_params["gain"] = round(gain, 6)
        return out

    def _hflip(self, img: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return np.ascontiguousarray(img[:, ::-1])

    def __call__(self, image_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if image_bgr.dtype != np.uint8:
            raise TypeError(f"BitexAugmenter 需要 uint8 图像，得到 {image_bgr.dtype}")
        self._last_trace = []
        self._last_params = {}
        c = self.cfg
        img = image_bgr
        if c.group == "A0":
            return img
        if c.group == "A1":
            if self.rng.random() < c.hflip_p:
                img = self._hflip(img)
                self._last_trace.append("hflip")
            return img
        if c.group == "A2":
            img = self._noise(img)
            self._last_trace.append("gaussian_noise")
            return img
        if c.group == "A3":
            img = self._gain(img, c.bright_gain_range)
            self._last_trace.append("brightness_gain")
            return img
        if c.group == "A4":
            img = self._gain(img, c.darken_gain_range)
            self._last_trace.append("brightness_darken")
            return img
        # A5：按固定顺序独立触发
        if self.rng.random() < c.a5_hflip_p:
            img = self._hflip(img)
            self._last_trace.append("hflip")
        if self.rng.random() < c.a5_noise_p:
            img = self._noise(img)
            self._last_trace.append("gaussian_noise")
        if self.rng.random() < c.a5_brighten_p:
            img = self._gain(img, c.bright_gain_range)
            self._last_trace.append("brightness_gain")
        if self.rng.random() < c.a5_darken_p:
            img = self._gain(img, c.darken_gain_range)
            self._last_trace.append("brightness_darken")
        return img
