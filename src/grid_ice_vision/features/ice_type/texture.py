"""覆冰类型纹理特征：GLCM（灰度共生矩阵）与 LBP 纯函数实现。

模块纪律（见仓库 `AGENTS.md` §1）：**不读写文件、不解析配置、不打印日志**。
所有超参由调用方（`configs/train/ice_type_gpu.yaml::texture`）注入，本模块只做数学。

## 与 BiTex-ResNet34 论文（CRST 2026, 104845）的对应关系

论文的纹理分支在灰度图上取局部 7×7 滑窗、量化 128 级、方向 0°/45°/90°，
计算 7 个统计量（Contrast / Energy / Homogeneity / Entropy / Correlation /
Dissimilarity / Kurtosis）。本模块把每个量都实现成有明确公式的可复算函数：

| 特征 | 公式（p 为归一化且对称化的 GLCM，N 为量化级数，i,j∈[0,N-1]） |
|---|---|
| contrast | Σ p(i,j)·(i−j)² |
| dissimilarity | Σ p(i,j)·\\|i−j\\| |
| homogeneity | Σ p(i,j) / (1+(i−j)²) |
| energy | √(Σ p(i,j)²)（即 ASM 的平方根；ASM 与 energy 都在报告里给出） |
| correlation | Σ p(i,j)·(i−μᵢ)(j−μⱼ)/(σᵢσⱼ)，μ/σ 为 p 的边缘分布一阶/二阶中心矩 |
| entropy | −Σ p(i,j)·log₂ p(i,j)，p=0 记 0 |
| kurtosis | D=\\|i−j\\| 服从 p 的分布，取 Pearson 峰度 E[(D−μ_D)⁴]/σ_D⁴（正态 3，非超额） |

关于 kurtosis：Haralick 原始 14 特征里没有 kurtosis，论文也未给出公式。这里的取值口径
是「共生矩阵所诱导的灰度差分布的峰度」，与 contrast/dissimilarity 同族但刻画尾部厚度，
是本模块**显式声明**的定义，不冒充论文原式；单测锁定其数值行为（常量图 σ_D=0 时返回 0）。

## 对称化与归一化

`graycomatrix` 的常规做法是对 (dy,dx) 与其反向各计一次，等价于 `p ← (p + pᵀ)/2`；
本模块统一做该对称化并在单测里锁定（对称化后 contrast/dissimilarity/homogeneity 不变，
correlation 更稳定）。行和为零（全常量窗口）时返回全零矩阵，由调用方决定补零。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

TextureMode = Literal["global", "windowed"]


@dataclass(frozen=True)
class GlcmConfig:
    """GLCM 超参（全部由 configs/ 注入，本模块不给业务默认值以外的假设）。"""

    distances: tuple[int, ...] = (1,)
    angles: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    levels: int = 64
    window_size: int = 7
    mode: TextureMode = "global"
    symmetric: bool = True
    features: tuple[str, ...] = (
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "entropy",
        "kurtosis",
    )

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> GlcmConfig:
        c = (cfg or {}).get("texture", cfg or {}) or {}
        defaults = cls()
        return cls(
            distances=tuple(int(v) for v in c.get("distances", defaults.distances)),
            angles=tuple(float(v) for v in c.get("angles", defaults.angles)),
            levels=int(c.get("levels", defaults.levels)),
            window_size=int(c.get("window_size", defaults.window_size)),
            mode=str(c.get("mode", defaults.mode)),  # type: ignore[arg-type]
            symmetric=bool(c.get("symmetric", defaults.symmetric)),
            features=tuple(str(v) for v in c.get("features", defaults.features)),
        )

    def validate(self) -> None:
        if not self.distances or any(d < 1 for d in self.distances):
            raise ValueError(f"distances 必须是正整数序列，得到 {self.distances}")
        if not self.angles or any(a < 0 or a >= 180 for a in self.angles):
            raise ValueError(f"angles 必须在 [0, 180) 度内，得到 {self.angles}")
        if not 2 <= self.levels <= 256:
            raise ValueError(f"levels 必须在 [2, 256] 内，得到 {self.levels}")
        if self.window_size < 2:
            raise ValueError(f"window_size 必须 >= 2，得到 {self.window_size}")
        if self.mode not in ("global", "windowed"):
            raise ValueError(f"未知 mode={self.mode!r}")
        unknown = [f for f in self.features if f not in GLCM_FEATURE_NAMES]
        if unknown:
            raise ValueError(f"未知 GLCM 特征: {unknown}；可选 {list(GLCM_FEATURE_NAMES)}")

    @property
    def feature_dim(self) -> int:
        """单视角特征维数 = 特征数 × 距离数 × 方向数。"""
        return len(self.features) * len(self.distances) * len(self.angles)

    def names(self) -> list[str]:
        return [
            f"{f}_d{d}_a{int(a)}"
            for f in self.features
            for d in self.distances
            for a in self.angles
        ]


GLCM_FEATURE_NAMES: tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "entropy",
    "kurtosis",
)

_LBP_BINS_UNIFORM8 = 10  # P=8 的 uniform LBP 有 P+2 = 10 个模式


def windowed_offsets(distance: int) -> dict[float, tuple[int, int]]:
    """距离 d 下各方向的 (dy, dx) 偏移（图像坐标，y 向下）。

    0°/90° 为水平/垂直；45°/135° 为对角。斜向按论文与 skimage 的习惯用整数位移表示，
    因此 45°/135° 的实际欧氏距离为 d·√2（与 `skimage.feature.graycomatrix` 的
    角度约定一致：角度由 `arctan2(dy, dx)` 决定，不强制等欧氏距离）。
    """
    d = int(distance)
    return {
        0.0: (0, d),
        45.0: (-d, d),
        90.0: (-d, 0),
        135.0: (-d, -d),
    }


def quantize_gray(gray_u8: NDArray[np.uint8], levels: int) -> NDArray[np.uint8]:
    """把 uint8 灰度图线性量化到 `levels` 级（0..levels-1，右端闭合不越界）。"""
    if gray_u8.dtype != np.uint8:
        raise TypeError(f"quantize_gray 需要 uint8 输入，得到 {gray_u8.dtype}")
    if not 2 <= levels <= 256:
        raise ValueError(f"levels 必须在 [2, 256] 内，得到 {levels}")
    if levels == 256:
        return gray_u8.copy()
    q = (gray_u8.astype(np.uint16) * np.uint16(levels)) // np.uint16(256)
    return np.clip(q, 0, levels - 1).astype(np.uint8)


def to_gray(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """BGR 3 通道（或 BGRA 4 通道）图转灰度 uint8；已是单通道则原样返回。

    参数名刻意用 `image` 而非 `image_bgr`：它同时接受灰度输入，命名带 bgr 会误导
    调用方以为只能传彩图。
    """
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"期望 2 维灰度图或 3/4 通道彩图，得到 shape={arr.shape}")
    if arr.shape[2] == 4:
        arr = np.asarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
    return np.asarray(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def glcm_matrix(
    quantized: NDArray[np.uint8],
    *,
    distance: int,
    angle: float,
    levels: int,
    symmetric: bool = True,
) -> NDArray[np.float64]:
    """在已量化图像上统计单一 (距离, 方向) 的共生矩阵并归一化。

    返回 `(levels, levels)` 的 float64 矩阵，行和（除全零外）为 1。
    像素对少于 1 个（窗口过小或距离过大）时返回全零矩阵，不抛错——调用方据此补零。
    """
    if quantized.size == 0:
        return np.zeros((levels, levels), dtype=np.float64)
    offs = windowed_offsets(distance)
    key = float(angle)
    if key not in offs:
        # 允许任意角度：按最近的方向映射（配置层已限制为 0/45/90/135）
        key = min(offs, key=lambda a: abs(a - float(angle)))
    dy, dx = offs[key]

    a = _shifted(quantized, dy, dx)
    b = _shifted(quantized, -dy, -dx)
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h <= 0 or w <= 0:
        return np.zeros((levels, levels), dtype=np.float64)
    idx = a[:h, :w].astype(np.int32) * levels + b[:h, :w].astype(np.int32)
    counts = np.bincount(np.asarray(idx, dtype=np.int64).ravel(), minlength=levels * levels)
    p: NDArray[np.float64] = np.asarray(counts, dtype=np.float64).reshape(levels, levels)
    if symmetric:
        p = 0.5 * (p + p.T)
    total = p.sum()
    if total <= 0:
        return np.zeros((levels, levels), dtype=np.float64)
    return p / total


def _shifted(img: NDArray[np.uint8], dy: int, dx: int) -> NDArray[np.uint8]:
    """取 `img[y+dy, x+dx]` 视图（不复制，越界部分自然裁剪）。"""
    h, w = img.shape[:2]
    y0, y1 = max(0, dy), h + min(0, dy)
    x0, x1 = max(0, dx), w + min(0, dx)
    if y1 <= y0 or x1 <= x0:
        return img[:0, :0]
    return img[y0:y1, x0:x1]


def glcm_features_from_matrix(
    p: NDArray[np.float64],
    features: tuple[str, ...] = GLCM_FEATURE_NAMES,
) -> dict[str, float]:
    """由归一化共生矩阵计算选定统计量。全零矩阵返回全 0。"""
    n = p.shape[0]
    out = dict.fromkeys(features, 0.0)
    if n == 0 or p.sum() <= 0:
        return out

    i = np.arange(n, dtype=np.float64)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    diff = ii - jj
    abs_diff = np.abs(diff)

    if "contrast" in out:
        out["contrast"] = float(np.sum(p * diff**2))
    if "dissimilarity" in out:
        out["dissimilarity"] = float(np.sum(p * abs_diff))
    if "homogeneity" in out:
        out["homogeneity"] = float(np.sum(p / (1.0 + diff**2)))
    if "energy" in out:
        out["energy"] = float(np.sqrt(np.sum(p**2)))
    if "entropy" in out:
        nz = p[p > 0]
        out["entropy"] = float(-np.sum(nz * np.log2(nz)))
    if "correlation" in out:
        mu_i = float(np.sum(p * ii))
        mu_j = float(np.sum(p * jj))
        sd_i = float(np.sqrt(max(np.sum(p * (ii - mu_i) ** 2), 0.0)))
        sd_j = float(np.sqrt(max(np.sum(p * (jj - mu_j) ** 2), 0.0)))
        if sd_i > 1e-12 and sd_j > 1e-12:
            out["correlation"] = float(np.sum(p * (ii - mu_i) * (jj - mu_j)) / (sd_i * sd_j))
        else:
            out["correlation"] = 0.0
    if "kurtosis" in out:
        mu_d = float(np.sum(p * abs_diff))
        var_d = float(np.sum(p * (abs_diff - mu_d) ** 2))
        if var_d > 1e-12:
            out["kurtosis"] = float(np.sum(p * (abs_diff - mu_d) ** 4) / var_d**2)
        else:
            out["kurtosis"] = 0.0
    return out


def extract_glcm_features(
    image_bgr: NDArray[np.uint8],
    cfg: GlcmConfig | None = None,
) -> NDArray[np.float32]:
    """单视角 GLCM 特征向量，长度 = `cfg.feature_dim`，顺序见 `cfg.names()`。

    `mode="global"`：整幅图统计一次多尺度多方向共生矩阵（快，反映整体纹理）；
    `mode="windowed"`：按 `window_size` 不重叠切块，逐块统计后取均值（复现论文的
    局部滑窗口径；块边长小于 2·max(distances) 时该块对该距离贡献 0，属已知局限）。
    """
    c = cfg or GlcmConfig()
    c.validate()
    gray = to_gray(image_bgr)
    q = quantize_gray(gray, c.levels)
    if c.mode == "windowed":
        p_list = _windowed_matrices(q, c)
        values = _aggregate_features(p_list, c)
    else:
        values = []
        for d in c.distances:
            for a in c.angles:
                p = glcm_matrix(q, distance=d, angle=a, levels=c.levels, symmetric=c.symmetric)
                feat = glcm_features_from_matrix(p, c.features)
                values.extend(feat[f] for f in c.features)
    return np.asarray(values, dtype=np.float32)


def _window_slices(h: int, w: int, ws: int) -> list[tuple[int, int, int, int]]:
    """与 `_windowed_matrices` 完全一致的非重叠窗口切片（忽略不足一个窗口的边角）。"""
    return [
        (y, y + ws, x, x + ws) for y in range(0, h - ws + 1, ws) for x in range(0, w - ws + 1, ws)
    ]


def extract_glcm_features_fast(
    image_bgr: NDArray[np.uint8],
    cfg: GlcmConfig | None = None,
) -> NDArray[np.float32]:
    """向量化的 `mode="windowed"` GLCM 特征，数值与 `extract_glcm_features` 一致。

    动机：论文复现基线要求 128 级量化 + 7×7 局部窗口，逐窗口调用
    `glcm_matrix` 会产生上千万次 `np.bincount`，7k 张图需要数小时；这里把
    所有窗口的像素对一次性展开，按 (distance, angle) 向量化计算统计量，
    并在窗口分块上累计 energy/entropy 所需的共生频次。仅在 windowed 模式使用；
    global 模式直接走原实现。
    """
    c = cfg or GlcmConfig()
    c.validate()
    if c.mode != "windowed":
        return extract_glcm_features(image_bgr, c)
    gray = to_gray(image_bgr)
    q = quantize_gray(gray, c.levels)
    h, w = q.shape[:2]
    ws = int(c.window_size)
    slices = _window_slices(h, w, ws)
    if not slices:
        return np.zeros(c.feature_dim, dtype=np.float32)
    n_win = len(slices)
    # 一次性取出所有窗口，形状 (n_win, ws, ws)
    wins = np.stack([q[y0:y1, x0:x1] for (y0, y1, x0, x1) in slices], axis=0)
    levels = int(c.levels)
    L2 = levels * levels
    values: list[float] = []
    for d in c.distances:
        for a in c.angles:
            offs = windowed_offsets(d)
            key = float(a)
            if key not in offs:
                key = min(offs, key=lambda k: abs(k - float(a)))
            dy, dx = offs[key]
            # 正、反两个方向的像素对（与对称化后的共生矩阵一致）
            pairs_a: list[NDArray[np.uint8]] = []
            pairs_b: list[NDArray[np.uint8]] = []
            for sdy, sdx in ((dy, dx), (-dy, -dx)):
                # A[y,x] = win[y,x]，B[y,x] = win[y+sdy, x+sdx]
                ay0, ay1 = max(0, -sdy), ws + min(0, -sdy)
                ax0, ax1 = max(0, -sdx), ws + min(0, -sdx)
                by0, by1 = max(0, sdy), ws + min(0, sdy)
                bx0, bx1 = max(0, sdx), ws + min(0, sdx)
                if ay1 <= ay0 or ax1 <= ax0:
                    continue
                aa = wins[:, ay0:ay1, ax0:ax1]
                bb = wins[:, by0:by1, bx0:bx1]
                if aa.size == 0:
                    continue
                pairs_a.append(aa.reshape(n_win, -1))
                pairs_b.append(bb.reshape(n_win, -1))
            if not pairs_a:
                values.extend([0.0] * len(c.features))
                continue
            A = np.concatenate(pairs_a, axis=1).astype(np.int16)
            B = np.concatenate(pairs_b, axis=1).astype(np.int16)
            diff = A - B
            abs_diff = np.abs(diff)
            float(A.shape[1])
            # 每窗口的统计量（对非零像素对求均值；窗口内至少有一对，故无零窗口问题）
            feat_vals: dict[str, float] = {}
            if "contrast" in c.features:
                feat_vals["contrast"] = float(np.mean(diff.astype(np.float64) ** 2))
            if "dissimilarity" in c.features:
                feat_vals["dissimilarity"] = float(np.mean(abs_diff))
            if "homogeneity" in c.features:
                feat_vals["homogeneity"] = float(
                    np.mean(1.0 / (1.0 + diff.astype(np.float64) ** 2))
                )
            if "kurtosis" in c.features:
                dmean = np.mean(abs_diff, axis=1, keepdims=True)
                dvar = np.mean((abs_diff - dmean) ** 2, axis=1, keepdims=True)
                d4 = np.mean((abs_diff - dmean) ** 4, axis=1, keepdims=True)
                kurt = np.where(
                    dvar[:, 0] > 1e-12, d4[:, 0] / np.maximum(dvar[:, 0] ** 2, 1e-12), 0.0
                )
                feat_vals["kurtosis"] = float(np.mean(kurt))
            if "correlation" in c.features:
                af = A.astype(np.float64)
                bf = B.astype(np.float64)
                ma = af.mean(axis=1, keepdims=True)
                mb = bf.mean(axis=1, keepdims=True)
                va = np.mean((af - ma) ** 2, axis=1)
                vb = np.mean((bf - mb) ** 2, axis=1)
                cov = np.mean((af - ma) * (bf - mb), axis=1)
                denom = np.sqrt(va * vb)
                corr = np.where(denom > 1e-12, cov / np.maximum(denom, 1e-12), 0.0)
                feat_vals["correlation"] = float(np.mean(corr))
            if "energy" in c.features or "entropy" in c.features:
                # 分块统计每窗口 (a,b) 频次；同时计入正反方向
                energy_sum = 0.0
                entropy_sum = 0.0
                chunk = max(1, min(n_win, 128))
                for start in range(0, n_win, chunk):
                    stop = min(n_win, start + chunk)
                    A_c = A[start:stop]
                    B_c = B[start:stop]
                    n_c = stop - start
                    keys = (A_c.astype(np.int64) * levels + B_c.astype(np.int64)).ravel()
                    win_idx = np.repeat(np.arange(n_c, dtype=np.int64), A_c.shape[1])
                    # 把 window 索引并入 key 一次 bincount
                    flat = win_idx * L2 + keys
                    counts_flat = np.bincount(flat, minlength=n_c * L2).astype(np.float64)
                    counts = counts_flat.reshape(n_c, L2)
                    total = counts.sum(axis=1, keepdims=True)
                    prob = np.divide(counts, np.maximum(total, 1e-12))
                    if "energy" in c.features:
                        energy_sum += float(np.sqrt(np.sum(prob * prob, axis=1)).sum())
                    if "entropy" in c.features:
                        nz = prob > 0
                        ent = -np.sum(
                            np.where(nz, prob * np.log2(np.where(nz, prob, 1.0)), 0.0), axis=1
                        )
                        entropy_sum += float(ent.sum())
                if "energy" in c.features:
                    feat_vals["energy"] = energy_sum / n_win
                if "entropy" in c.features:
                    feat_vals["entropy"] = entropy_sum / n_win
            for f in c.features:
                values.append(feat_vals.get(f, 0.0))
    return np.asarray(values, dtype=np.float32)


def _windowed_matrices(
    quantized: NDArray[np.uint8], cfg: GlcmConfig
) -> dict[tuple[int, float], list[NDArray[np.float64]]]:
    """按窗口切块，返回每个 (distance, angle) 的共生矩阵列表（已归一化或全零）。"""
    ws = int(cfg.window_size)
    h, w = quantized.shape[:2]
    out: dict[tuple[int, float], list[NDArray[np.float64]]] = {
        (d, a): [] for d in cfg.distances for a in cfg.angles
    }
    for y in range(0, h - ws + 1, ws):
        for x in range(0, w - ws + 1, ws):
            patch = quantized[y : y + ws, x : x + ws]
            if patch.size == 0:
                continue
            for d in cfg.distances:
                for a in cfg.angles:
                    out[(d, a)].append(
                        glcm_matrix(
                            patch,
                            distance=d,
                            angle=a,
                            levels=cfg.levels,
                            symmetric=cfg.symmetric,
                        )
                    )
    return out


def _aggregate_features(
    matrices: dict[tuple[int, float], list[NDArray[np.float64]]], cfg: GlcmConfig
) -> list[float]:
    """窗口级特征的均值池化；全零窗口不参与均值（避免空白块稀释纹理差异）。"""
    values: list[float] = []
    for d in cfg.distances:
        for a in cfg.angles:
            per_feat: dict[str, list[float]] = {f: [] for f in cfg.features}
            for p in matrices.get((d, a), []):
                if p.sum() <= 0:
                    continue
                feat = glcm_features_from_matrix(p, cfg.features)
                for f in cfg.features:
                    per_feat[f].append(feat[f])
            for f in cfg.features:
                vals = per_feat[f]
                values.append(float(np.mean(vals)) if vals else 0.0)
    return values


@dataclass(frozen=True)
class LbpConfig:
    """uniform LBP 超参。`constants` 控制是否保留常量窗口（LBP 值 0 的平坦区）。"""

    radius: int = 1
    points: int = 8
    method: str = "uniform"
    resize: int = 128

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> LbpConfig:
        c = (cfg or {}).get("texture", cfg or {}) or {}
        d = cls()
        return cls(
            radius=int(c.get("lbp_radius", d.radius)),
            points=int(c.get("lbp_points", d.points)),
            method=str(c.get("lbp_method", d.method)),
            resize=int(c.get("lbp_resize", d.resize)),
        )

    def validate(self) -> None:
        if self.points < 2:
            raise ValueError(f"points 必须 >= 2，得到 {self.points}")
        if self.radius < 1:
            raise ValueError(f"radius 必须 >= 1，得到 {self.radius}")
        if self.resize < 8:
            raise ValueError(f"resize 必须 >= 8，得到 {self.resize}")

    @property
    def feature_dim(self) -> int:
        """uniform 模式为 points+2 个模式；非 uniform 为 2**points 个。"""
        return self.points + 2 if self.method == "uniform" else 2**self.points


def extract_lbp_features(
    image_bgr: NDArray[np.uint8],
    cfg: LbpConfig | None = None,
) -> NDArray[np.float32]:
    """uniform LBP 归一化直方图（长度 `cfg.feature_dim`），纯函数。"""
    from skimage.feature import local_binary_pattern

    c = cfg or LbpConfig()
    c.validate()
    gray = to_gray(image_bgr)
    if c.resize and (gray.shape[0] != c.resize or gray.shape[1] != c.resize):
        resized = cv2.resize(gray, (c.resize, c.resize), interpolation=cv2.INTER_AREA)
        gray = np.asarray(resized, dtype=np.uint8)
    lbp = local_binary_pattern(gray, P=c.points, R=c.radius, method=c.method)
    n_bins = c.feature_dim
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=False)
    total = hist.sum()
    out = hist.astype(np.float32) / float(total) if total > 0 else hist.astype(np.float32)
    return out


def extract_texture_vector(
    image_bgr: NDArray[np.uint8],
    *,
    glcm: GlcmConfig | None = None,
    lbp: LbpConfig | None = None,
    include: tuple[str, ...] = ("glcm",),
) -> NDArray[np.float32]:
    """按需拼接 GLCM 与 LBP，返回一维纹理向量。`include` 决定子分支。"""
    parts: list[NDArray[np.float32]] = []
    if "glcm" in include:
        parts.append(extract_glcm_features(image_bgr, glcm))
    if "lbp" in include:
        parts.append(extract_lbp_features(image_bgr, lbp))
    if not parts:
        raise ValueError(f"include 至少要有 glcm 或 lbp，得到 {include}")
    return np.concatenate(parts).astype(np.float32)


def texture_feature_names(
    *,
    glcm: GlcmConfig | None = None,
    lbp: LbpConfig | None = None,
    include: tuple[str, ...] = ("glcm",),
) -> list[str]:
    """与 `extract_texture_vector` 严格同序的特征名，供标准化/统计报告对齐。"""
    names: list[str] = []
    if "glcm" in include:
        names.extend((glcm or GlcmConfig()).names())
    if "lbp" in include:
        c = lbp or LbpConfig()
        names.extend(f"lbp_u{i}" for i in range(c.feature_dim))
    return names


def glcm_texture_map(
    image_bgr: NDArray[np.uint8],
    *,
    cfg: GlcmConfig | None = None,
    feature: str = "contrast",
) -> NDArray[np.float32]:
    """生成单通道纹理图（计划 §5.2 的「增强纹理图」），逐窗口取指定统计量。

    返回与输入同尺寸的 float32 图（非重叠窗口写入同一统计值）；用于可视化与
    诊断，不参与主特征向量。
    """
    c = cfg or GlcmConfig()
    c.validate()
    if feature not in GLCM_FEATURE_NAMES:
        raise ValueError(f"未知 GLCM 特征 {feature!r}")
    gray = to_gray(image_bgr)
    q = quantize_gray(gray, c.levels)
    h, w = q.shape[:2]
    ws = int(c.window_size)
    out = np.zeros((h, w), dtype=np.float32)
    d0 = c.distances[0]
    a0 = c.angles[0]
    for y in range(0, max(h - ws + 1, 1), ws):
        for x in range(0, max(w - ws + 1, 1), ws):
            patch = q[y : y + ws, x : x + ws]
            p = glcm_matrix(patch, distance=d0, angle=a0, levels=c.levels, symmetric=c.symmetric)
            val = float(glcm_features_from_matrix(p, (feature,))[feature])
            out[y : y + ws, x : x + ws] = val
    return out
