"""PLAN V3.3 P3：Patch Attention 行为诊断的纯计算工具。

不读文件、不写文件；所有函数对 shape、mask、空分组做显式校验。
注意力权重形状约定 `(N, L, G)`（N 样本、L 选定 Block、G=grid_h*grid_w 个 Patch），
每行对有效 Patch 求和为 1（softmax 前已屏蔽 padding）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from grid_ice_vision.features.ice_type.views_v32 import LetterboxGeometry, letterbox_geometry


def _validate_weights(
    weights: NDArray[np.floating[Any]], mask: NDArray[np.bool_] | None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"patch_weights 需 (N,L,G)，得到 {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("patch_weights 含 NaN/Inf")
    if (w < -1e-9).any():
        raise ValueError("patch_weights 含负值")
    n, _, g = w.shape
    if mask is None:
        m = np.ones((n, g), dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (n, g):
            raise ValueError(f"patch_mask 需 ({n},{g})，得到 {m.shape}")
    return w, m


def attention_entropy_nat(w: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """逐样本逐层的注意力熵（nat）。"""
    a = np.clip(np.asarray(w, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(a * np.log(a), axis=-1)


def attention_topk_mass(w: NDArray[np.floating[Any]], k: int = 20) -> NDArray[np.float64]:
    """逐样本逐层 top-k 注意力质量占比。"""
    a = np.asarray(w, dtype=np.float64)
    kk = min(int(k), a.shape[-1])
    part = np.partition(a, -kk, axis=-1)[..., -kk:]
    return part.sum(axis=-1)


def attention_stats(
    weights: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None,
    *,
    grid: tuple[int, int] = (14, 14),
    topk: int = 20,
) -> dict[str, NDArray[np.float64]]:
    """逐样本注意力统计：熵、top-k mass、有效 patch 比例、空间中心、有效质量占比。"""
    w, m = _validate_weights(weights, mask)
    n, n_layers, g = w.shape
    if grid[0] * grid[1] != g:
        raise ValueError(f"grid {grid} 与 G={g} 不一致")
    valid_frac = m.mean(axis=1)
    ent = attention_entropy_nat(w)
    topk_mass = attention_topk_mass(w, topk)
    mass_on_valid = np.sum(w * m[:, None, :], axis=-1)
    # 空间中心（仅在有效 patch 上按质量加权；坐标为归一化 [0,1]）
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, grid[0]), np.linspace(0.0, 1.0, grid[1]), indexing="ij"
    )
    cy = np.zeros((n, n_layers), dtype=np.float64)
    cx = np.zeros((n, n_layers), dtype=np.float64)
    for li in range(n_layers):
        a = w[:, li, :]
        tot = np.maximum(a.sum(axis=1), 1e-12)
        cy[:, li] = (a @ yy.reshape(-1)) / tot
        cx[:, li] = (a @ xx.reshape(-1)) / tot
    # 汇总（层间平均）
    return {
        "entropy_mean_layers": ent.mean(axis=1),
        "topk_mass_mean_layers": topk_mass.mean(axis=1),
        "valid_patch_ratio": valid_frac,
        "mass_on_valid_patches": mass_on_valid.mean(axis=1),
        "centroid_y": cy.mean(axis=1),
        "centroid_x": cx.mean(axis=1),
        "entropy_per_layer": ent,
        "topk_mass_per_layer": topk_mass,
    }


def grid_centers_normalized(grid: tuple[int, int] = (14, 14)) -> NDArray[np.float64]:
    """Patch 中心在 letterbox 输出中的归一化坐标 (G,2)：[y_norm, x_norm]。"""
    gy, gx = int(grid[0]), int(grid[1])
    ys = (np.arange(gy) + 0.5) / gy
    xs = (np.arange(gx) + 0.5) / gx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1)


def patch_centers_to_original_normalized(
    grid: tuple[int, int],
    *,
    crop_h: int,
    crop_w: int,
    image_h: int,
    image_w: int,
    crop_x1: int,
    crop_y1: int,
    image_size: int,
) -> NDArray[np.float64]:
    """把 letterbox 网格中心映射回原图归一化坐标 (G,2)：[y, x]。

    `crop_x1/crop_y1` 是裁切区域在原图中的左上像素；`crop_h/crop_w` 是裁切尺寸。
    映射与 `data/transforms/common.letterbox` 同式（缩放后居中 padding）。
    """
    geom: LetterboxGeometry = letterbox_geometry(int(crop_h), int(crop_w), int(image_size))
    norm = grid_centers_normalized(grid)  # (G,2) in [0,1] letterbox coords
    y_lb = norm[:, 0] * image_size
    x_lb = norm[:, 1] * image_size
    y_crop = (y_lb - geom.top) / geom.scale
    x_crop = (x_lb - geom.left) / geom.scale
    y_orig = (crop_y1 + y_crop) / float(image_h)
    x_orig = (crop_x1 + x_crop) / float(image_w)
    return np.stack([y_orig, x_orig], axis=1)


def roi_overlap_fractions(
    centers_norm: NDArray[np.floating[Any]],
    weights: NDArray[np.floating[Any]],
    *,
    roi: tuple[float, float, float, float],
    edge_margin: float = 0.10,
    valid: NDArray[np.bool_] | None = None,
) -> dict[str, float]:
    """按注意力质量统计落在 ROI 内 / ROI 边缘 / ROI 外的比例。

    `centers_norm` (G,2) = [y_norm, x_norm] 原图归一化坐标；`weights` (G,) 或 (N,G) 时
    会先按样本求均值（调用方通常传入单样本或平均注意力）；`roi=(x1,y1,x2,y2)`；
    `edge_margin` 为 ROI 宽/高的相对边缘环宽度（0.10 表示外侧 10% 环）。
    """
    c = np.asarray(centers_norm, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2:
        raise ValueError(f"centers_norm 需 (G,2)，得到 {c.shape}")
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 2:
        w = w.mean(axis=0)
    if w.shape[0] != c.shape[0]:
        raise ValueError(f"weights 长度 {w.shape[0]} 与 patch 数 {c.shape[0]} 不一致")
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape[0] != c.shape[0]:
            raise ValueError("valid 长度与 patch 数不一致")
        w = np.where(v, w, 0.0)
    x1, y1, x2, y2 = (float(v) for v in roi)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"ROI 越界: {roi}")
    mx = edge_margin * (x2 - x1)
    my = edge_margin * (y2 - y1)
    y, x = c[:, 0], c[:, 1]
    inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    inner = (x >= x1 + mx) & (x <= x2 - mx) & (y >= y1 + my) & (y <= y2 - my)
    edge = inside & ~inner
    outside = ~inside
    tot = float(w.sum())
    if tot <= 0:
        return {
            "mass_in_roi": 0.0,
            "mass_in_roi_edge": 0.0,
            "mass_outside_roi": 0.0,
            "mass_in_roi_inner": 0.0,
            "patch_in_roi_frac": round(float(inside.mean()), 4),
        }
    return {
        "mass_in_roi": round(float(w[inside].sum() / tot), 4),
        "mass_in_roi_edge": round(float(w[edge].sum() / tot), 4),
        "mass_outside_roi": round(float(w[outside].sum() / tot), 4),
        "mass_in_roi_inner": round(float(w[inner].sum() / tot), 4),
        "patch_in_roi_frac": round(float(inside.mean()), 4),
    }


def cross_seed_consistency(weights_by_seed: dict[int, NDArray[np.floating[Any]]]) -> dict[str, Any]:
    """跨 Seed 注意力一致性：逐样本平均成对 Pearson 与 top-k Jaccard。

    `weights_by_seed` 的值形状 `(N, L, G)`；先对层求平均得到 `(N,G)`。
    """
    if len(weights_by_seed) < 2:
        return {"n_seeds": len(weights_by_seed), "note": "少于 2 个 seed，无法计算一致性"}
    seeds = sorted(weights_by_seed)
    arrs = [np.asarray(weights_by_seed[s], dtype=np.float64).mean(axis=1) for s in seeds]
    n = arrs[0].shape[0]
    for a in arrs:
        if a.shape != arrs[0].shape:
            raise ValueError("各 seed 的 attention 形状不一致")
    # 逐样本成对 Pearson（层平均权重）
    corr_sum = np.zeros(n, dtype=np.float64)
    corr_cnt = np.zeros(n, dtype=np.int64)
    topk = min(20, int(arrs[0].shape[1]))
    jac_sum = np.zeros(n, dtype=np.float64)
    jac_cnt = np.zeros(n, dtype=np.int64)
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            a, b = arrs[i], arrs[j]
            am = a - a.mean(axis=1, keepdims=True)
            bm = b - b.mean(axis=1, keepdims=True)
            den = np.sqrt((am**2).sum(1) * (bm**2).sum(1))
            r = np.where(den > 0, (am * bm).sum(1) / np.maximum(den, 1e-12), 0.0)
            corr_sum += r
            corr_cnt += 1
            ta = np.argpartition(-a, topk - 1, axis=1)[:, :topk]
            tb = np.argpartition(-b, topk - 1, axis=1)[:, :topk]
            inter = np.zeros(n, dtype=np.float64)
            for row in range(n):
                inter[row] = len(set(ta[row].tolist()) & set(tb[row].tolist()))
            jac_sum += inter / (2 * topk - inter)
            jac_cnt += 1
    return {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "topk": topk,
        "mean_pairwise_pearson": round(float((corr_sum / np.maximum(corr_cnt, 1)).mean()), 4),
        "mean_pairwise_topk_jaccard": round(float((jac_sum / np.maximum(jac_cnt, 1)).mean()), 4),
        "per_sample_pearson": (corr_sum / np.maximum(corr_cnt, 1)),
        "per_sample_topk_jaccard": (jac_sum / np.maximum(jac_cnt, 1)),
    }


def select_occlusion_patches(
    weights: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
    *,
    mode: str,
    k_frac: float = 0.10,
    grid: tuple[int, int] = (14, 14),
    seed: int = 20261223,
) -> NDArray[np.bool_]:
    """按模式选遮挡 Patch：`topk` / `low` / `random`；数量按样本有效 Patch 数同预算。

    `weights` (N,L,G) 或 (N,G) 的注意力（层平均）；返回 (N,G) bool。
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 3:
        w = w.mean(axis=1)
    m = np.asarray(mask, dtype=bool)
    n, g = w.shape
    if m.shape != (n, g):
        raise ValueError("mask 与 weights 形状不一致")
    if mode not in ("topk", "low", "random"):
        raise ValueError(f"未知 mode={mode!r}")
    rng = np.random.default_rng(seed)
    sel = np.zeros((n, g), dtype=bool)
    for i in range(n):
        valid = np.where(m[i])[0]
        if valid.size == 0:
            continue
        k = max(1, round(k_frac * valid.size))
        k = min(k, valid.size)
        if mode == "topk":
            order = valid[np.argsort(-w[i][valid], kind="stable")]
            sel[i, order[:k]] = True
        elif mode == "low":
            order = valid[np.argsort(w[i][valid], kind="stable")]
            sel[i, order[:k]] = True
        else:
            sel[i, rng.choice(valid, size=k, replace=False)] = True
    return sel


def neighbor_mean_fill(
    patch: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
    selected: NDArray[np.bool_],
    *,
    grid: tuple[int, int] = (14, 14),
) -> NDArray[np.float32]:
    """邻域替换：被选 Patch 的 token 替换为其 8 邻域内有效且未被选 Patch 的均值。

    `patch` (N,L,G,C)；无可用邻域时回退为全零向量。返回新数组（不修改入参）。
    """
    p = np.array(patch, dtype=np.float32, copy=True)
    m = np.asarray(mask, dtype=bool)
    s = np.asarray(selected, dtype=bool)
    n, _n_layers, g, _c = p.shape
    gy, gx = int(grid[0]), int(grid[1])
    if gy * gx != g:
        raise ValueError(f"grid {grid} 与 G={g} 不一致")
    for i in range(n):
        for idx in np.where(s[i])[0].tolist():
            r, col = divmod(idx, gx)
            nb = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, col + dc
                    if 0 <= rr < gy and 0 <= cc < gx:
                        j = rr * gx + cc
                        if m[i, j] and not s[i, j]:
                            nb.append(j)
            if nb:
                p[i, :, idx, :] = p[i][:, nb, :].mean(axis=1)
            else:
                p[i, :, idx, :] = 0.0
    return p
