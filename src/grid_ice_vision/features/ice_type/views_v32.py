"""PLAN V3.2 视角 / letterbox 几何与 patch valid mask（纯函数，不读写文件）。

letterbox 的 padding 区域对应不到真实像素：V3.1 缓存没有存 patch 级 valid mask，
V3.2 用这里纯数学的几何重算：
- `letterbox_geometry(h, w, size)` 与 `data/transforms/common.letterbox` 完全同式；
- `patch_coverage(geom, grid)`：每个 patch 与有效内容区的重叠比例；
- `patch_valid_mask(geom, grid, min_fraction=0.5)`：覆盖比例 >= 阈值才算 valid。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LetterboxGeometry:
    """`letterbox(image, size, pad_value)` 的几何参数。"""

    src_h: int
    src_w: int
    size: int
    scale: float
    nh: int
    nw: int
    top: int
    left: int


def letterbox_geometry(src_h: int, src_w: int, size: int) -> LetterboxGeometry:
    """与 `grid_ice_vision.data.transforms.common.letterbox` 同式的几何。"""
    if src_h <= 0 or src_w <= 0 or size <= 0:
        raise ValueError(f"非法尺寸: h={src_h}, w={src_w}, size={size}")
    scale = size / max(src_h, src_w)
    nh, nw = round(src_h * scale), round(src_w * scale)
    top, left = (size - nh) // 2, (size - nw) // 2
    return LetterboxGeometry(
        src_h, src_w, int(size), float(scale), int(nh), int(nw), int(top), int(left)
    )


def content_mask(geom: LetterboxGeometry) -> NDArray[np.bool_]:
    """(size, size) 的 bool 掩码：True = 落在真实内容区（非 padding）。"""
    m = np.zeros((geom.size, geom.size), dtype=bool)
    m[geom.top : geom.top + geom.nh, geom.left : geom.left + geom.nw] = True
    return m


def patch_coverage(geom: LetterboxGeometry, grid: tuple[int, int]) -> NDArray[np.float64]:
    """每个 patch 与内容区的重叠比例，(grid_h, grid_w) ∈ [0,1]。"""
    gy, gx = int(grid[0]), int(grid[1])
    if geom.size % gy or geom.size % gx:
        raise ValueError(f"size={geom.size} 不能被 grid={grid} 整除")
    ph, pw = geom.size // gy, geom.size // gx
    rows = np.arange(gy) * ph
    cols = np.arange(gx) * pw
    r_overlap = np.clip(
        np.minimum(rows + ph, geom.top + geom.nh) - np.maximum(rows, geom.top), 0, ph
    )
    c_overlap = np.clip(
        np.minimum(cols + pw, geom.left + geom.nw) - np.maximum(cols, geom.left), 0, pw
    )
    return (r_overlap[:, None] / ph) * (c_overlap[None, :] / pw)


def patch_valid_mask(
    geom: LetterboxGeometry, grid: tuple[int, int], min_fraction: float = 0.5
) -> NDArray[np.bool_]:
    """覆盖比例 >= min_fraction 的 patch 为 True；全 padding patch 必为 False。"""
    if not 0.0 <= min_fraction <= 1.0:
        raise ValueError(f"min_fraction 必须在 [0,1]，得到 {min_fraction}")
    return patch_coverage(geom, grid) >= float(min_fraction)


def patch_valid_mask_from_hw(
    src_h: int, src_w: int, size: int, grid: tuple[int, int], min_fraction: float = 0.5
) -> NDArray[np.bool_]:
    return patch_valid_mask(letterbox_geometry(src_h, src_w, size), grid, min_fraction).reshape(-1)


def patch_center_xy(geom: LetterboxGeometry, grid: tuple[int, int]) -> NDArray[np.float64]:
    """每个 patch 中心在 letterbox 输出坐标系下的 (y, x)，shape (N, 2)。"""
    gy, gx = int(grid[0]), int(grid[1])
    ph, pw = geom.size // gy, geom.size // gx
    ys = (np.arange(gy) + 0.5) * ph
    xs = (np.arange(gx) + 0.5) * pw
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1)
