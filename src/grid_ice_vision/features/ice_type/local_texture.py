"""PLAN V3.2 P4：Patch 空间对齐的局部 GLCM / LBP 纹理特征（纯函数，不读写文件）。

坐标约定：输入是已完成 letterbox 的灰度图（224×224 / 336×336 / 448×448）。
- patch grid：`grid = size // 16`；
- patch 中心：`views_v32.patch_center_xy` 的 `(i+0.5)*patch`；
- 局部窗口：以 patch 中心为中心的 `window_size×window_size` 方形窗口；
- 窗口越界用 reflect 填充（`np.pad(mode="reflect")`）；
- 窗口的 valid mask 由 letterbox 内容覆盖率给出（`window_valid_mask`）。

GLCM 的实现与 V3.1 `texture.py` 同口径（symmetric 归一化、6 个统计量），区别是
逐 patch 窗口统计、再对方向/距离求均值与标准差。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grid_ice_vision.features.ice_type.texture import quantize_gray, to_gray, windowed_offsets
from grid_ice_vision.features.ice_type.views_v32 import LetterboxGeometry, content_mask

LOCAL_GLCM_FEATURES: tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "entropy",
)


@dataclass(frozen=True)
class LocalGlcmConfig:
    """Patch 对齐 GLCM 配置（全部显式记录，写入特征 schema）。"""

    levels: int = 32
    distances: tuple[int, ...] = (1, 2)
    angles: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    window_size: int = 24
    features: tuple[str, ...] = LOCAL_GLCM_FEATURES
    pad_mode: str = "reflect"

    def validate(self) -> None:
        if not 2 <= self.levels <= 256:
            raise ValueError(f"levels 必须在 [2,256]：{self.levels}")
        if self.window_size < 2 or self.window_size % 2 != 0:
            raise ValueError(f"window_size 必须为 >=2 的偶数：{self.window_size}")
        for a in self.angles:
            if a not in windowed_offsets(1):
                raise ValueError(f"angle 只能是 0/45/90/135：{a}")
        if not self.distances or min(self.distances) < 1:
            raise ValueError(f"distances 必须为正整数：{self.distances}")
        for f in self.features:
            if f not in LOCAL_GLCM_FEATURES:
                raise ValueError(f"未知 local GLCM 特征：{f}")

    def feature_names(self) -> list[str]:
        """前 len(features) 列是各统计量的 mean，后 len(features) 列是 std。"""
        return [f"lglcm_{f}_mean" for f in self.features] + [
            f"lglcm_{f}_std" for f in self.features
        ]

    @property
    def feature_dim(self) -> int:
        return 2 * len(self.features)

    def describe(self) -> dict[str, Any]:
        return {
            "type": "local_glcm",
            "levels": self.levels,
            "distances": list(self.distances),
            "angles": list(self.angles),
            "window_size": self.window_size,
            "features": list(self.features),
            "pooling": "mean+std over directions x distances",
        }


@dataclass(frozen=True)
class LocalLbpConfig:
    """Patch 对齐 uniform LBP 配置。"""

    points: int = 8
    radius: float = 1.0
    window_size: int = 24
    method: str = "uniform"

    def validate(self) -> None:
        if self.points not in (8, 16):
            raise ValueError(f"points 只支持 8/16：{self.points}")
        if self.window_size < 2 or self.window_size % 2 != 0:
            raise ValueError(f"window_size 必须为 >=2 的偶数：{self.window_size}")

    @property
    def n_bins(self) -> int:
        """uniform LBP 的 bin 数 = P + 2（skimage method='uniform' 的约定）。"""
        return int(self.points) + 2

    def feature_names(self) -> list[str]:
        return [f"llbp_p{self.points}_r{self.radius:g}_b{i}" for i in range(self.n_bins)]

    @property
    def feature_dim(self) -> int:
        return self.n_bins

    def describe(self) -> dict[str, Any]:
        return {
            "type": "local_lbp",
            "points": self.points,
            "radius": self.radius,
            "window_size": self.window_size,
            "method": self.method,
            "n_bins": self.n_bins,
            "normalization": "histogram / window pixel count",
        }


def _patch_centres(size: int, grid: tuple[int, int]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    gy, gx = int(grid[0]), int(grid[1])
    if size % gy or size % gx:
        raise ValueError(f"size={size} 不能被 grid={grid} 整除")
    ph, pw = size // gy, size // gx
    cy = ((np.arange(gy) + 0.5) * ph).astype(np.int64)
    cx = ((np.arange(gx) + 0.5) * pw).astype(np.int64)
    yy, xx = np.meshgrid(cy, cx, indexing="ij")
    return yy.reshape(-1), xx.reshape(-1)


def _window_stack(
    img: NDArray[np.uint8], cy: NDArray[np.int64], cx: NDArray[np.int64], w: int
) -> NDArray[np.uint8]:
    """把每个 patch 中心的 w×w 窗口堆成 (N, w, w)，越界用 reflect pad。"""
    r = w // 2
    pad = np.pad(img, r, mode="reflect")
    out = np.empty((len(cy), w, w), dtype=img.dtype)
    for i in range(len(cy)):
        y = int(cy[i])
        x = int(cx[i])
        out[i] = pad[y : y + w, x : x + w]
    return out


def _shift_pairs(
    wins: NDArray[np.uint8], dy: int, dx: int
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """窗口内 (dy,dx) 偏移的像素对（裁剪到重叠区）。"""
    w = wins.shape[-1]
    if dy >= 0:
        ay, by = slice(0, w - dy), slice(dy, w)
    else:
        ay, by = slice(-dy, w), slice(0, w + dy)
    if dx >= 0:
        ax, bx = slice(0, w - dx), slice(dx, w)
    else:
        ax, bx = slice(-dx, w), slice(0, w + dx)
    return wins[:, ay, ax], wins[:, by, bx]


def _glcm_stats_from_counts(
    counts: NDArray[np.float64], levels: int, features: tuple[str, ...]
) -> dict[str, NDArray[np.float64]]:
    """counts: (N, L, L) 对称化前计数 → 归一化 p 与各统计量 (N,)。"""
    p = counts / np.maximum(counts.sum(axis=(1, 2), keepdims=True), 1.0)
    p = 0.5 * (p + np.transpose(p, (0, 2, 1)))
    i = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    diff = ii - jj
    absd = np.abs(diff)
    out: dict[str, NDArray[np.float64]] = {}
    if "contrast" in features:
        out["contrast"] = (p * diff**2).sum(axis=(1, 2))
    if "dissimilarity" in features:
        out["dissimilarity"] = (p * absd).sum(axis=(1, 2))
    if "homogeneity" in features:
        out["homogeneity"] = (p / (1.0 + diff**2)).sum(axis=(1, 2))
    if "energy" in features:
        out["energy"] = np.sqrt((p**2).sum(axis=(1, 2)))
    if "entropy" in features:
        nz = np.where(p > 0, p, 1.0)
        out["entropy"] = -(np.where(p > 0, p * np.log2(nz), 0.0)).sum(axis=(1, 2))
    if "correlation" in features:
        mu_i = (p * ii).sum(axis=(1, 2))
        mu_j = (p * jj).sum(axis=(1, 2))
        sd_i = np.sqrt(np.maximum((p * (ii - mu_i[:, None, None]) ** 2).sum(axis=(1, 2)), 0.0))
        sd_j = np.sqrt(np.maximum((p * (jj - mu_j[:, None, None]) ** 2).sum(axis=(1, 2)), 0.0))
        num = (p * (ii - mu_i[:, None, None]) * (jj - mu_j[:, None, None])).sum(axis=(1, 2))
        out["correlation"] = np.where(
            sd_i * sd_j > 1e-12, num / np.maximum(sd_i * sd_j, 1e-12), 0.0
        )
    return out


def local_glcm_tokens(
    gray: NDArray[np.uint8],
    grid: tuple[int, int],
    cfg: LocalGlcmConfig | None = None,
) -> NDArray[np.float32]:
    """Patch 对齐 GLCM 特征：返回 (N_patch, 2×len(features))，对方向/距离求 mean/std。"""
    c = cfg or LocalGlcmConfig()
    c.validate()
    if gray.dtype != np.uint8:
        raise TypeError(f"local_glcm_tokens 需要 uint8 灰度图，得到 {gray.dtype}")
    if gray.ndim != 2:
        raise ValueError(f"需要 2D 灰度图，得到 shape={gray.shape}")
    size = int(gray.shape[0])
    if gray.shape[1] != size:
        raise ValueError("local GLCM 需要正方形 letterbox 输入")
    q = quantize_gray(gray, c.levels)
    cy, cx = _patch_centres(size, grid)
    wins = _window_stack(q, cy, cx, c.window_size)
    n = wins.shape[0]
    per_combo: list[NDArray[np.float64]] = []
    for d in c.distances:
        offs = windowed_offsets(d)
        for a in c.angles:
            dy, dx = offs[float(a)]
            a_arr, b_arr = _shift_pairs(wins, dy, dx)
            idx = a_arr.astype(np.int64) * c.levels + b_arr.astype(np.int64)
            idx = idx + (np.arange(n) * c.levels * c.levels)[:, None, None]
            counts = np.bincount(idx.ravel(), minlength=n * c.levels * c.levels).reshape(
                n, c.levels, c.levels
            )
            stats = _glcm_stats_from_counts(counts.astype(np.float64), c.levels, c.features)
            per_combo.append(np.stack([stats[f] for f in c.features], axis=1))  # (N, F)
    arr = np.stack(per_combo, axis=0)  # (C, N, F)
    feat = np.concatenate([arr.mean(axis=0), arr.std(axis=0)], axis=1)  # (N, 2F)
    return feat.astype(np.float32)


def local_lbp_tokens(
    gray: NDArray[np.uint8],
    grid: tuple[int, int],
    cfg: LocalLbpConfig | None = None,
) -> NDArray[np.float32]:
    """Patch 对齐 uniform LBP 直方图：返回 (N_patch, n_bins)，按窗口像素数归一化。"""
    from skimage.feature import local_binary_pattern

    c = cfg or LocalLbpConfig()
    c.validate()
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise TypeError("local_lbp_tokens 需要 uint8 2D 灰度图")
    size = int(gray.shape[0])
    codes = local_binary_pattern(gray, c.points, c.radius, method=c.method).astype(np.int32)
    cy, cx = _patch_centres(size, grid)
    wins = _window_stack(codes.astype(np.uint8), cy, cx, c.window_size).astype(np.int32)
    n = wins.shape[0]
    w = c.window_size
    flat = wins.reshape(n, -1)
    base = flat.min(axis=1, keepdims=True) * 0
    idx = base + flat
    counts = np.bincount(
        (idx + (np.arange(n) * c.n_bins)[:, None]).ravel(), minlength=n * c.n_bins
    ).reshape(n, c.n_bins)
    hist = counts.astype(np.float32) / float(w * w)
    return hist.astype(np.float32)


def window_valid_mask(
    geom: LetterboxGeometry, grid: tuple[int, int], window_size: int, min_fraction: float = 0.5
) -> NDArray[np.bool_]:
    """窗口覆盖内容区比例 >= min_fraction 的 patch 为 valid（padding 窗口必须 invalid）。"""
    size = geom.size
    cm = content_mask(geom).astype(np.float64)
    cy, cx = _patch_centres(size, grid)
    r = window_size // 2
    pad = np.pad(cm, r, mode="constant", constant_values=0.0)
    frac = np.empty(len(cy), dtype=np.float64)
    for i in range(len(cy)):
        y, x = int(cy[i]), int(cx[i])
        frac[i] = float(pad[y : y + window_size, x : x + window_size].mean())
    return frac >= float(min_fraction)


def gray_from_bgr_letterboxed(image_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """统一预处理：BGR uint8（已 letterbox 到目标 size）→ 灰度 uint8。"""
    return to_gray(image_bgr)
