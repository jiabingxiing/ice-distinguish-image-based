"""覆冰类型标签保持数据增强（PLAN_ICE_TYPE_RESEARCH_V1 §8）。

设计原则（计划 §8.1）：
- **只在 train 生效**；val/test 必须用确定性变换。
- 增强是「同一张图的更多视图」，**不是新增独立观测**：统计样本数时永远数原图。
- 每个增强组可独立开关，便于 A0–A4 消融。
- 不确定是否保持标签的增强（如水平翻转）默认关闭，需数据/专家确认后才开。

与 `data/datasets/ice_type.py::IceTypeAugment` 的关系：
那份是既有产品链路的固定组合（对应本模块的 A2+A3 叠加且参数写死）；本模块把它拆成
可配置的组，供研究消融使用，不改变前者行为。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

AugGroup = Literal["A0", "A1", "A2", "A3", "A4"]


def _pair_float(raw: Any) -> tuple[float, float]:
    """把配置里的二元素序列规范成 `(float, float)`；长度不对直接报错。"""
    vals = [float(v) for v in raw]
    if len(vals) != 2:
        raise ValueError(f"需要两个 float，得到 {raw!r}")
    return vals[0], vals[1]


def _pair_int(raw: Any) -> tuple[int, int]:
    vals = [int(v) for v in raw]
    if len(vals) != 2:
        raise ValueError(f"需要两个 int，得到 {raw!r}")
    return vals[0], vals[1]


@dataclass(frozen=True)
class AugmentConfig:
    """增强超参（全部来自 configs/，本模块不内置业务默认值以外的假设）。

    | 组 | 内容 | 依据 |
    |---|---|---|
    | A0 | 无增强 | 对照 |
    | A1 | BiTex 论文复现：亮度 ±(0.7–0.9 / 1.1–1.3)、高斯噪声、可选水平翻转 | 论文 §3 |
    | A2 | 监控成像条件：亮度/对比度、Gamma、色温、噪声、JPEG、模糊 | 计划 §8.2 |
    | A3 | 受限几何：±5° 旋转、±5% 平移/缩放（不垂直翻转、不大角度旋转） | 计划 §8.2 |
    | A4 | 组合：只叠加已单独验证为 label-preserving 的组 | 计划 §8.2 |
    """

    group: AugGroup = "A0"
    seed: int = 42
    # A1
    brightness_gain: tuple[float, ...] = (0.7, 0.8, 0.9, 1.1, 1.2, 1.3)
    gaussian_sigma_range: tuple[float, float] = (2.0, 8.0)
    allow_hflip: bool = False
    hflip_p: float = 0.5
    # A2
    bc_limit: float = 0.15
    gamma_range: tuple[float, float] = (0.85, 1.15)
    color_shift_limit: float = 6.0
    jpeg_q_range: tuple[int, int] = (45, 85)
    jpeg_p: float = 0.30
    blur_p: float = 0.20
    blur_ksize: tuple[int, int] = (3, 5)
    # A3
    rotate_deg: float = 5.0
    shift_scale: float = 0.05
    geom_p: float = 0.40
    # A4 组合权重（各子组的触发概率）
    a1_p: float = 0.35
    a2_p: float = 0.65
    a3_p: float = 0.40

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> AugmentConfig:
        c = (cfg or {}).get("augment", cfg or {}) or {}
        d = cls()
        return cls(
            group=str(c.get("group", d.group)),  # type: ignore[arg-type]
            seed=int(c.get("seed", d.seed)),
            brightness_gain=tuple(float(v) for v in c.get("brightness_gain", d.brightness_gain)),
            gaussian_sigma_range=_pair_float(c.get("gaussian_sigma_range", d.gaussian_sigma_range)),
            allow_hflip=bool(c.get("allow_hflip", d.allow_hflip)),
            hflip_p=float(c.get("hflip_p", d.hflip_p)),
            bc_limit=float(c.get("bc_limit", d.bc_limit)),
            gamma_range=_pair_float(c.get("gamma_range", d.gamma_range)),
            color_shift_limit=float(c.get("color_shift_limit", d.color_shift_limit)),
            jpeg_q_range=_pair_int(c.get("jpeg_q_range", d.jpeg_q_range)),
            jpeg_p=float(c.get("jpeg_p", d.jpeg_p)),
            blur_p=float(c.get("blur_p", d.blur_p)),
            blur_ksize=_pair_int(c.get("blur_ksize", d.blur_ksize)),
            rotate_deg=float(c.get("rotate_deg", d.rotate_deg)),
            shift_scale=float(c.get("shift_scale", d.shift_scale)),
            geom_p=float(c.get("geom_p", d.geom_p)),
            a1_p=float(c.get("a1_p", d.a1_p)),
            a2_p=float(c.get("a2_p", d.a2_p)),
            a3_p=float(c.get("a3_p", d.a3_p)),
        )

    def validate(self) -> None:
        if self.group not in ("A0", "A1", "A2", "A3", "A4"):
            raise ValueError(f"未知增强组 {self.group!r}；用 A0..A4")
        if self.group != "A0" and self.allow_hflip:
            raise ValueError(
                "水平翻转会改变偏冰方向语义（计划 §8.2 A1），未获专家确认前必须保持关闭"
            )
        if not 0.0 <= self.bc_limit <= 1.0:
            raise ValueError(f"bc_limit 应在 [0,1]，得到 {self.bc_limit}")
        if self.rotate_deg < 0 or self.rotate_deg > 15:
            raise ValueError(
                f"rotate_deg 必须 <= 15°（计划限制大角度旋转），得到 {self.rotate_deg}"
            )
        if self.shift_scale < 0 or self.shift_scale > 0.15:
            raise ValueError(f"shift_scale 必须 <= 0.15，得到 {self.shift_scale}")
        lo, hi = self.gamma_range
        if not (0.5 <= lo <= hi <= 2.0):
            raise ValueError(f"gamma_range 不合法: {self.gamma_range}")
        qlo, qhi = self.jpeg_q_range
        if not (1 <= qlo <= qhi <= 100):
            raise ValueError(f"jpeg_q_range 不合法: {self.jpeg_q_range}")
        if any(k % 2 == 0 for k in self.blur_ksize):
            raise ValueError(f"模糊核必须是奇数: {self.blur_ksize}")


def _apply_brightness_gain(
    img: NDArray[np.uint8], gains: tuple[float, ...], rng: np.random.Generator
) -> NDArray[np.uint8]:
    """A1：按论文的离散增益档位调整亮度（0.7–0.9 降低、1.1–1.3 提升）。"""
    g = float(rng.choice(gains))
    out = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return out


def _apply_bc(img: NDArray[np.uint8], limit: float, rng: np.random.Generator) -> NDArray[np.uint8]:
    alpha = 1.0 + float(rng.uniform(-limit, limit))
    beta = float(rng.uniform(-limit, limit)) * 255.0
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return np.asarray(out, dtype=np.uint8)


def _apply_gamma(
    img: NDArray[np.uint8], rng_range: tuple[float, float], rng: np.random.Generator
) -> NDArray[np.uint8]:
    gamma = float(rng.uniform(*rng_range))
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255)
    return np.asarray(cv2.LUT(img, lut.astype(np.uint8)), dtype=np.uint8)


def _apply_color_shift(
    img: NDArray[np.uint8], limit: float, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """色温/白平衡轻微偏移：各通道独立加常数。"""
    b, g, r = (
        float(rng.uniform(-limit, limit)),
        float(rng.uniform(-limit, limit)),
        float(rng.uniform(-limit, limit)),
    )
    out = img.astype(np.int16)
    out[..., 0] = np.clip(out[..., 0] + b, 0, 255)
    out[..., 1] = np.clip(out[..., 1] + g, 0, 255)
    out[..., 2] = np.clip(out[..., 2] + r, 0, 255)
    return out.astype(np.uint8)


def _apply_noise(
    img: NDArray[np.uint8], sigma_range: tuple[float, float], rng: np.random.Generator
) -> NDArray[np.uint8]:
    sigma = float(rng.uniform(*sigma_range))
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _apply_jpeg(
    img: NDArray[np.uint8], q_range: tuple[int, int], rng: np.random.Generator
) -> NDArray[np.uint8]:
    q = int(rng.integers(q_range[0], q_range[1] + 1))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return img
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.asarray(out if out is not None else img, dtype=np.uint8)


def _apply_blur(
    img: NDArray[np.uint8], ksizes: tuple[int, ...], rng: np.random.Generator
) -> NDArray[np.uint8]:
    k = int(rng.choice(ksizes))
    out = cv2.GaussianBlur(img, (k, k), 0)
    return np.asarray(out, dtype=np.uint8)


def _apply_geometry(
    img: NDArray[np.uint8], rotate_deg: float, shift_scale: float, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """A3：小角度旋转 + 小比例平移缩放；边界用反射填充，避免出现黑边被当作纹理。"""
    h, w = img.shape[:2]
    angle = float(rng.uniform(-rotate_deg, rotate_deg))
    scale = float(rng.uniform(1.0 - shift_scale, 1.0 + shift_scale))
    tx = float(rng.uniform(-shift_scale, shift_scale)) * w
    ty = float(rng.uniform(-shift_scale, shift_scale)) * h
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    out = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return np.asarray(out, dtype=np.uint8)


class IceTypeAugmenter:
    """按 A0–A4 组应用的增强器（train 专用，带独立 RNG 保证可复现）。

    `trace()` 返回本次应用的增强名，供审计与「增强视图不作为独立样本」的记录。
    """

    def __init__(self, cfg: AugmentConfig | None = None) -> None:
        c = cfg or AugmentConfig()
        c.validate()
        self.cfg = c
        self.rng = np.random.default_rng(c.seed)
        self._last_trace: list[str] = []

    @property
    def last_trace(self) -> list[str]:
        return list(self._last_trace)

    def __call__(self, image_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        c = self.cfg
        self._last_trace = []
        img = image_bgr
        if c.group == "A0":
            return img

        if c.group == "A1":
            if self.rng.random() < 0.7:
                img = _apply_brightness_gain(img, c.brightness_gain, self.rng)
                self._last_trace.append("brightness_gain")
            if self.rng.random() < 0.5:
                img = _apply_noise(img, c.gaussian_sigma_range, self.rng)
                self._last_trace.append("gaussian_noise")
            if c.allow_hflip and self.rng.random() < c.hflip_p:
                img = np.ascontiguousarray(img[:, ::-1])
                self._last_trace.append("hflip")
            return img

        if c.group == "A2":
            if self.rng.random() < 0.7:
                img = _apply_bc(img, c.bc_limit, self.rng)
                self._last_trace.append("brightness_contrast")
            if self.rng.random() < 0.3:
                img = _apply_gamma(img, c.gamma_range, self.rng)
                self._last_trace.append("gamma")
            if self.rng.random() < 0.25:
                img = _apply_color_shift(img, c.color_shift_limit, self.rng)
                self._last_trace.append("color_shift")
            if self.rng.random() < 0.25:
                img = _apply_noise(img, c.gaussian_sigma_range, self.rng)
                self._last_trace.append("sensor_noise")
            if self.rng.random() < c.blur_p:
                img = _apply_blur(img, c.blur_ksize, self.rng)
                self._last_trace.append("blur")
            if self.rng.random() < c.jpeg_p:
                img = _apply_jpeg(img, c.jpeg_q_range, self.rng)
                self._last_trace.append("jpeg")
            return img

        if c.group == "A3":
            if self.rng.random() < c.geom_p:
                img = _apply_geometry(img, c.rotate_deg, c.shift_scale, self.rng)
                self._last_trace.append("geometry")
            return img

        # A4：组合，但每个子组按各自概率独立触发，单图不会同时叠满所有强扰动
        if self.rng.random() < c.a1_p and self.rng.random() < 0.6:
            img = _apply_brightness_gain(img, c.brightness_gain, self.rng)
            self._last_trace.append("brightness_gain")
        if self.rng.random() < c.a2_p:
            if self.rng.random() < 0.7:
                img = _apply_bc(img, c.bc_limit, self.rng)
                self._last_trace.append("brightness_contrast")
            if self.rng.random() < 0.3:
                img = _apply_gamma(img, c.gamma_range, self.rng)
                self._last_trace.append("gamma")
            if self.rng.random() < c.jpeg_p:
                img = _apply_jpeg(img, c.jpeg_q_range, self.rng)
                self._last_trace.append("jpeg")
        if self.rng.random() < c.a3_p:
            img = _apply_geometry(img, c.rotate_deg, c.shift_scale, self.rng)
            self._last_trace.append("geometry")
        return img


def label_preserving_check(
    image_bgr: NDArray[np.uint8], *, max_mean_shift: float = 60.0, max_std_ratio: float = 3.0
) -> dict[str, Any]:
    """增强图的粗筛：均值/对比度偏移是否在「同一类型仍可辨认」的范围内。

    这不是专家判断的替代品（计划 §8.3 要求高风险图像由专家确认），而是自动化兜底：
    均值漂移过大或对比度塌缩的增强会把冰型证据抹掉。
    """
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    return {
        "mean": round(float(g.mean()), 3),
        "std": round(float(g.std()), 3),
        "max_mean_shift": max_mean_shift,
        "max_std_ratio": max_std_ratio,
    }


def gate_enhancement(
    base: NDArray[np.uint8],
    aug: NDArray[np.uint8],
    *,
    max_mean_shift: float = 60.0,
    max_std_ratio: float = 3.0,
) -> tuple[bool, str]:
    """判定一次增强是否「可接受」（自动兜底，不替代专家复核）。"""
    gb = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) if base.ndim == 3 else base
    ga = cv2.cvtColor(aug, cv2.COLOR_BGR2GRAY) if aug.ndim == 3 else aug
    mb, sb = float(gb.mean()), float(gb.std())
    ma, sa = float(ga.mean()), float(ga.std())
    if abs(ma - mb) > max_mean_shift:
        return False, f"亮度偏移过大：{mb:.1f} → {ma:.1f}"
    if sb > 1e-6 and (sa < sb / max_std_ratio or sa > sb * max_std_ratio):
        return False, f"对比度变化过大：std {sb:.1f} → {sa:.1f}"
    if math.isnan(ma) or math.isnan(sa):
        return False, "增强后图像含 NaN"
    return True, "ok"
