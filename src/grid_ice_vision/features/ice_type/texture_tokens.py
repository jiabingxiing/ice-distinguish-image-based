"""PLAN V3.2 P4：纹理 token（Patch 对齐 GLCM / LBP）与 valid mask 的组装。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grid_ice_vision.features.ice_type.local_texture import (
    LocalGlcmConfig,
    LocalLbpConfig,
    local_glcm_tokens,
    local_lbp_tokens,
    window_valid_mask,
)
from grid_ice_vision.features.ice_type.views_v32 import LetterboxGeometry


@dataclass(frozen=True)
class TextureTokenConfig:
    """一个 Patch 对齐纹理 token 配置；`name` 写进缓存 metadata / 注册表。"""

    name: str
    glcm: LocalGlcmConfig | None = None
    lbp: LocalLbpConfig | None = None
    window_size: int = 24

    def feature_names(self) -> list[str]:
        names: list[str] = []
        if self.glcm is not None:
            names.extend(self.glcm.feature_names())
        if self.lbp is not None:
            names.extend(self.lbp.feature_names())
        return names

    @property
    def feature_dim(self) -> int:
        return len(self.feature_names())

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "window_size": self.window_size,
            "glcm": self.glcm.describe() if self.glcm else None,
            "lbp": self.lbp.describe() if self.lbp else None,
            "feature_dim": self.feature_dim,
            "feature_names": self.feature_names(),
        }


def build_texture_tokens(
    gray: NDArray[np.uint8],
    grid: tuple[int, int],
    cfg: TextureTokenConfig,
    *,
    geom: LetterboxGeometry | None = None,
) -> dict[str, Any]:
    """一张图 → Patch 对齐纹理 token。

    - `tokens`: (N_patch, D) float32；`feature_names` 顺序与 cfg.feature_names() 一致；
    - `valid`: (N_patch,) bool；由 `window_valid_mask`（letterbox 覆盖率 >= 0.5）给出；
    - 若 geom=None，则 valid 用全 True（调用方必须显式提供 geom 才能得到真实 mask）。
    """
    parts: list[NDArray[np.float32]] = []
    if cfg.glcm is not None:
        parts.append(local_glcm_tokens(gray, grid, cfg.glcm))
    if cfg.lbp is not None:
        parts.append(local_lbp_tokens(gray, grid, cfg.lbp))
    if not parts:
        raise ValueError(f"TextureTokenConfig {cfg.name!r} 没有任何纹理分支")
    tokens = np.concatenate(parts, axis=1).astype(np.float32)
    if tokens.shape[1] != cfg.feature_dim:
        raise ValueError(f"纹理 token 维度 {tokens.shape[1]} != feature_dim {cfg.feature_dim}")
    if geom is None:
        valid = np.ones(tokens.shape[0], dtype=bool)
    else:
        valid = window_valid_mask(geom, grid, cfg.window_size)
    return {"tokens": tokens, "valid": valid, "feature_names": cfg.feature_names()}


def fit_scaler(train_tokens: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    """只用 train 的 valid token 拟合标准化统计（禁止 val/test 参与）。"""
    x = np.asarray(train_tokens, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-6
    return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}


def apply_scaler(tokens: np.ndarray, scaler: dict[str, np.ndarray]) -> np.ndarray:
    return ((np.asarray(tokens, dtype=np.float32) - scaler["mu"]) / scaler["sd"]).astype(np.float32)


#: P4 主实验矩阵（受控，不穷举）：32 levels，distances 1/2，4 方向，24/32 窗口；
#: 另设 64 levels 对照 与 16×16 小窗口对照。
def default_texture_configs() -> dict[str, TextureTokenConfig]:
    g = lambda w, lv=32: LocalGlcmConfig(levels=lv, window_size=w)  # noqa: E731
    b = lambda w: LocalLbpConfig(window_size=w)  # noqa: E731
    cfgs = {
        "lglcm_l32_w24": TextureTokenConfig("lglcm_l32_w24", glcm=g(24), window_size=24),
        "lglcm_l32_w32": TextureTokenConfig("lglcm_l32_w32", glcm=g(32), window_size=32),
        "lglcm_l64_w24": TextureTokenConfig("lglcm_l64_w24", glcm=g(24, 64), window_size=24),
        "lglcm_l32_w16": TextureTokenConfig("lglcm_l32_w16", glcm=g(16), window_size=16),
        "llbp_p8_w24": TextureTokenConfig("llbp_p8_w24", lbp=b(24), window_size=24),
        "llbp_p16_w24": TextureTokenConfig("llbp_p16_w24", lbp=b(24), window_size=24),
    }
    # 修正 p16 config 的 points（LocalLbpConfig 默认 p8）
    cfgs["llbp_p16_w24"] = TextureTokenConfig(
        "llbp_p16_w24", lbp=LocalLbpConfig(points=16, radius=2.0, window_size=24), window_size=24
    )
    cfgs["lglcm32_lbp8_w24"] = TextureTokenConfig(
        "lglcm32_lbp8_w24", glcm=g(24), lbp=b(24), window_size=24
    )
    return cfgs
