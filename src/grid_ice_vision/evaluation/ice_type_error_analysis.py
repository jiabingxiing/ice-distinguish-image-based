"""PLAN V3.3 P2/P4：错误分析、多 Seed 稳定性、Camera×Class 覆盖与特征几何。

纯计算模块：不读文件、不写文件、不依赖全局 GPU 状态。所有函数对空分组、类别
缺失、NaN/Inf 与 shape 不一致做显式校验，保证研究报表可复算。

术语：
- `y` / `pred` 为 0..K-1 的类别下标，顺序固定为 `ICE_TYPE_FOUR_CLASSES`
  （`glaze, rime, wet_snow, mixed`）；
- 混淆矩阵行 = 真实标签，列 = 预测标签（与 `ice_type/confusion_matrix.py` 一致）。
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, silhouette_score

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1

CLASSES: tuple[str, ...] = ICE_TYPE_FOUR_CLASSES
N_CLASSES: int = len(CLASSES)


def _check_1d(a: Any, name: str) -> NDArray[np.int64]:
    arr = np.asarray(a, dtype=np.int64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} 为空")
    return arr


def softmax(logits: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"logits 需二维 (N,K)，得到 {z.shape}")
    if not np.isfinite(z).all():
        raise ValueError("logits 含 NaN/Inf")
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ metrics


def per_class_metrics(
    y: NDArray[np.int64], pred: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> dict[str, dict[str, Any]]:
    yy = _check_1d(y, "y")
    pp = _check_1d(pred, "pred")
    if yy.shape != pp.shape:
        raise ValueError(f"y 与 pred 长度不一致: {yy.shape} vs {pp.shape}")
    out: dict[str, dict[str, Any]] = {}
    for c in range(n_classes):
        tp = int(((pp == c) & (yy == c)).sum())
        fp = int(((pp == c) & (yy != c)).sum())
        fn = int(((pp != c) & (yy == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[CLASSES[c]] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "error_count": fp + fn,
        }
    return out


def confusion_matrices(
    y: NDArray[np.int64], pred: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> dict[str, Any]:
    yy = _check_1d(y, "y")
    pp = _check_1d(pred, "pred")
    if yy.shape != pp.shape:
        raise ValueError(f"y 与 pred 长度不一致: {yy.shape} vs {pp.shape}")
    mat = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(yy.tolist(), pp.tolist(), strict=True):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            mat[t, p] += 1
    rows = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    cols = np.maximum(mat.sum(axis=0, keepdims=True), 1)
    return {
        "labels": list(CLASSES[:n_classes]),
        "counts": mat.tolist(),
        "row_normalized": np.round(mat.astype(np.float64) / rows, 4).tolist(),
        "col_normalized": np.round(mat.astype(np.float64) / cols, 4).tolist(),
        "row_support": mat.sum(axis=1).tolist(),
        "col_support": mat.sum(axis=0).tolist(),
    }


def main_confusion_destinations(
    y: NDArray[np.int64], pred: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> dict[str, Any]:
    """每类最主要的混淆去向（不含正确格）及比例。"""
    yy = _check_1d(y, "y")
    pp = _check_1d(pred, "pred")
    out: dict[str, Any] = {}
    for c in range(n_classes):
        m = yy == c
        support = int(m.sum())
        if support == 0:
            out[CLASSES[c]] = {"support": 0, "errors": 0, "destinations": []}
            continue
        wrong = pp[m]
        wrong = wrong[wrong != c]
        cnt = Counter(int(v) for v in wrong.tolist())
        dests = [
            {
                "to": CLASSES[k],
                "count": int(v),
                "rate_of_true_class": round(int(v) / support, 4),
                "share_of_errors": round(int(v) / max(len(wrong), 1), 4),
            }
            for k, v in cnt.most_common()
        ]
        out[CLASSES[c]] = {
            "support": support,
            "errors": len(wrong),
            "error_rate": round(len(wrong) / support, 4),
            "destinations": dests,
        }
    return out


def macro_precision_recall(
    y: NDArray[np.int64], pred: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> dict[str, float]:
    p = per_class_metrics(y, pred, n_classes=n_classes)
    precs = [
        p[c]["precision"]
        for c in CLASSES[:n_classes]
        if p[c]["support"] > 0 or p[c]["tp"] + p[c]["fp"] > 0
    ]
    recs = [p[c]["recall"] for c in CLASSES[:n_classes] if p[c]["support"] > 0]
    return {
        "macro_precision": round(float(np.mean(precs)), 4) if precs else 0.0,
        "macro_recall": round(float(np.mean(recs)), 4) if recs else 0.0,
    }


def per_class_pr_auc(
    probs: NDArray[np.floating[Any]], y: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    yy = _check_1d(y, "y")
    if p.ndim != 2 or p.shape[1] != n_classes:
        raise ValueError(f"probs 需 (N,{n_classes})，得到 {p.shape}")
    if p.shape[0] != yy.shape[0]:
        raise ValueError("probs 与 y 行数不一致")
    per: dict[str, float | None] = {}
    vals: list[float] = []
    for c in range(n_classes):
        y_bin = (yy == c).astype(np.int32)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            per[CLASSES[c]] = None
            continue
        ap = float(average_precision_score(y_bin, p[:, c]))
        per[CLASSES[c]] = round(ap, 4)
        vals.append(ap)
    return {
        "macro": round(float(np.mean(vals)), 4) if vals else None,
        "per_class": per,
    }


def summarize_predictions(
    logits: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    n_classes: int = N_CLASSES,
) -> dict[str, Any]:
    """一次预测的完整总体/逐类指标（含 PR-AUC 与混淆矩阵）。"""
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    yy = _check_1d(y, "y")
    if pred.shape != yy.shape:
        raise ValueError("logits 与 y 行数不一致")
    out: dict[str, Any] = {
        "n": len(yy),
        "macro_f1": round(float(macro_f1(pred, yy, n_classes)), 4),
        "accuracy": round(float((pred == yy).mean()), 4),
        "balanced_accuracy": round(float(balanced_accuracy(pred, yy, n_classes)), 4),
        "per_class": per_class_metrics(yy, pred, n_classes=n_classes),
        "confusion": confusion_matrices(yy, pred, n_classes=n_classes),
        "confusion_destinations": main_confusion_destinations(yy, pred, n_classes=n_classes),
        "pr_auc": per_class_pr_auc(probs, yy, n_classes=n_classes),
        "support": {CLASSES[c]: int((yy == c).sum()) for c in range(n_classes)},
    }
    out.update(macro_precision_recall(yy, pred, n_classes=n_classes))
    return out


# ------------------------------------------------------------------ confidence / margin


def confidence_fields(logits: NDArray[np.floating[Any]]) -> dict[str, NDArray[np.float64]]:
    """top-1 置信度、top-1/top-2 margin、预测熵（nat）与 top-2 预测。"""
    lg = np.asarray(logits, dtype=np.float64)
    if lg.ndim != 2:
        raise ValueError(f"logits 需二维，得到 {lg.shape}")
    if not np.isfinite(lg).all():
        raise ValueError("logits 含 NaN/Inf")
    probs = softmax(lg)
    sorted_lg = np.sort(lg, axis=1)
    order = np.argsort(-lg, axis=1)
    return {
        "probs": probs,
        "pred": probs.argmax(axis=1),
        "top2_pred": order[:, 1],
        "confidence": probs.max(axis=1),
        "margin": sorted_lg[:, -1] - sorted_lg[:, -2],
        "entropy": -np.sum(np.clip(probs, 1e-12, 1.0) * np.log(np.clip(probs, 1e-12, 1.0)), axis=1),
    }


def confidence_error_relation(
    logits: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    n_bins: int = 5,
) -> dict[str, Any]:
    """把 margin / confidence / entropy 分箱，报告各箱样本数与错误率。"""
    cf = confidence_fields(logits)
    yy = _check_1d(y, "y")
    pred = cf["pred"]
    wrong = (pred != yy).astype(np.float64)
    out: dict[str, Any] = {"n": len(yy), "error_rate": round(float(wrong.mean()), 4)}
    for key in ("margin", "confidence", "entropy"):
        v = cf[key]
        qs = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1))
        bins: list[dict[str, Any]] = []
        for b in range(n_bins):
            lo, hi = float(qs[b]), float(qs[b + 1])
            m = (v >= lo) & (v <= hi) if b == n_bins - 1 else (v >= lo) & (v < hi)
            if not m.any():
                continue
            bins.append(
                {
                    "bin": b,
                    "lo": round(lo, 4),
                    "hi": round(hi, 4),
                    "n": int(m.sum()),
                    "error_rate": round(float(wrong[m].mean()), 4),
                    "mean_confidence": round(float(cf["confidence"][m].mean()), 4),
                }
            )
        out[key] = bins
    # 高置信错误 vs 低置信错误（以 confidence 中位数为界）
    med = float(np.median(cf["confidence"]))
    high = (cf["confidence"] >= med) & (pred != yy)
    low = (cf["confidence"] < med) & (pred != yy)
    out["high_confidence_error_count"] = int(high.sum())
    out["low_confidence_error_count"] = int(low.sum())
    out["high_confidence_error_rate"] = round(
        float(high.sum() / max(((cf["confidence"] >= med).sum()), 1)), 4
    )
    out["low_confidence_error_rate"] = round(
        float(low.sum() / max(((cf["confidence"] < med).sum()), 1)), 4
    )
    return out


def error_inventory(
    *,
    image_ids: NDArray[np.str_],
    logits: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    seed: int,
    camera_ids: NDArray[np.str_] | None = None,
    years: NDArray[np.str_] | None = None,
    quality_scores: NDArray[np.floating[Any]] | None = None,
    resolutions: NDArray[np.str_] | None = None,
) -> list[dict[str, Any]]:
    """逐样本错误清单（仅保留错误样本；含置信度/边界/混淆方向）。"""
    cf = confidence_fields(logits)
    yy = _check_1d(y, "y")
    ids = np.asarray(image_ids).astype(str)
    if ids.shape[0] != yy.shape[0]:
        raise ValueError("image_ids 与 y 行数不一致")
    pred = cf["pred"]
    conf = cf["confidence"]
    margin = cf["margin"]
    ent = cf["entropy"]
    probs = cf["probs"]
    rows: list[dict[str, Any]] = []
    wrong = np.where(pred != yy)[0]
    if wrong.size:
        margin_med = float(np.median(margin))
        conf_med = float(np.median(conf))
    for i in wrong.tolist():
        row: dict[str, Any] = {
            "sample_id": str(ids[i]),
            "seed": int(seed),
            "true_label": CLASSES[int(yy[i])],
            "pred_label": CLASSES[int(pred[i])],
            "confidence": round(float(conf[i]), 4),
            "margin": round(float(margin[i]), 4),
            "entropy": round(float(ent[i]), 4),
            "true_class_prob": round(float(probs[i, int(yy[i])]), 4),
            "high_confidence_error": int(conf[i] >= conf_med),
            "boundary_sample": int(margin[i] <= margin_med),
        }
        if camera_ids is not None:
            row["camera_id_hash"] = str(camera_ids[i])
        if years is not None:
            row["year_bucket"] = str(years[i])
        if quality_scores is not None:
            row["quality_score"] = round(float(quality_scores[i]), 4)
        if resolutions is not None:
            row["resolution"] = str(resolutions[i])
        rows.append(row)
    return rows


def error_stability(
    *,
    image_ids: NDArray[np.str_],
    y: NDArray[np.int64],
    logits_by_seed: dict[int, NDArray[np.floating[Any]]],
    camera_ids: NDArray[np.str_] | None = None,
) -> list[dict[str, Any]]:
    """多 Seed 错误稳定性（P2.2）：每个样本的错误次数/预测共识/真类概率/margin。"""
    ids = np.asarray(image_ids).astype(str)
    yy = _check_1d(y, "y")
    if not logits_by_seed:
        raise ValueError("logits_by_seed 为空")
    seeds = sorted(logits_by_seed)
    preds: list[NDArray[np.int64]] = []
    ptrue: list[NDArray[np.float64]] = []
    margins: list[NDArray[np.float64]] = []
    for s in seeds:
        lg = np.asarray(logits_by_seed[s], dtype=np.float64)
        if lg.shape[0] != len(yy):
            raise ValueError(f"seed {s} logits 行数 {lg.shape[0]} != y {len(yy)}")
        cf = confidence_fields(lg)
        preds.append(cf["pred"].astype(np.int64))
        ptrue.append(cf["probs"][np.arange(len(yy)), yy])
        margins.append(cf["margin"])
    P = np.stack(preds, axis=0)  # (S,N)
    PT = np.stack(ptrue, axis=0)
    MG = np.stack(margins, axis=0)
    n_seeds = len(seeds)
    rows: list[dict[str, Any]] = []
    for i in range(len(yy)):
        err = int((P[:, i] != yy[i]).sum())
        cnt = Counter(int(v) for v in P[:, i].tolist())
        top_pred, top_cnt = cnt.most_common(1)[0]
        row: dict[str, Any] = {
            "sample_id": str(ids[i]),
            "true_label": CLASSES[int(yy[i])],
            "n_seeds": n_seeds,
            "error_count": err,
            "error_rate_across_seeds": round(err / n_seeds, 4),
            "prediction_consensus": round(top_cnt / n_seeds, 4),
            "consensus_pred": CLASSES[top_pred],
            "true_class_probability_mean": round(float(PT[:, i].mean()), 4),
            "true_class_probability_std": round(float(PT[:, i].std(ddof=0)), 4),
            "margin_mean": round(float(MG[:, i].mean()), 4),
            "margin_std": round(float(MG[:, i].std(ddof=0)), 4),
        }
        if camera_ids is not None:
            row["camera_id_hash"] = str(camera_ids[i])
        # 分类标签（互不排斥）
        row["stable_error"] = int(err == n_seeds)
        row["seed_unstable_error"] = int(0 < err < n_seeds)
        row["stable_correct"] = int(err == 0)
        rows.append(row)
    return rows


# ------------------------------------------------------------------ camera × class coverage


def entropy_of(values: NDArray[np.int64] | list[int], n_categories: int) -> float:
    """经验分布的 Shannon 熵（nat）；空样本返回 0。"""
    v = np.asarray(values, dtype=np.int64)
    if v.size == 0:
        return 0.0
    counts = np.bincount(v, minlength=n_categories).astype(np.float64)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def cramers_v(table: NDArray[np.int64], *, bias_corrected: bool = True) -> dict[str, Any]:
    """列联表 Cramér's V；可给出 Bergsma 偏差校正版本。"""
    t = np.asarray(table, dtype=np.float64)
    if t.ndim != 2:
        raise ValueError(f"table 需二维，得到 {t.shape}")
    n = t.sum()
    if n <= 0:
        return {"v": None, "v_bias_corrected": None, "chi2": None, "n": 0}
    row = t.sum(axis=1)
    col = t.sum(axis=0)
    expected = np.outer(row, col) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.nansum((t - expected) ** 2 / np.where(expected > 0, expected, np.nan)))
    r, c = t.shape
    denom = n * max(min(r - 1, c - 1), 1)
    v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0
    v_bc = None
    if bias_corrected and r > 1 and c > 1 and n > 1:
        phi2 = chi2 / n
        phi2_corr = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
        r_corr = r - (r - 1) ** 2 / (n - 1)
        c_corr = c - (c - 1) ** 2 / (n - 1)
        den = min(r_corr - 1, c_corr - 1)
        v_bc = float(np.sqrt(phi2_corr / den)) if den > 0 else None
    return {
        "v": round(v, 4),
        "v_bias_corrected": round(v_bc, 4) if v_bc is not None else None,
        "chi2": round(chi2, 4),
        "n": int(n),
        "rows": int(r),
        "cols": int(c),
        "bias_corrected": bool(bias_corrected),
    }


def camera_class_coverage(
    y: NDArray[np.int64],
    cameras: NDArray[np.str_] | list[str],
    *,
    n_classes: int = N_CLASSES,
) -> dict[str, Any]:
    """Camera×Class 交叉表与覆盖/熵/Cramér's V 诊断（P4.1）。"""
    yy = _check_1d(y, "y")
    cams = np.asarray([str(c) for c in cameras])
    if cams.shape[0] != yy.shape[0]:
        raise ValueError("cameras 与 y 长度不一致")
    uniq_cams = sorted(set(cams.tolist()))
    cam_idx = {c: i for i, c in enumerate(uniq_cams)}
    table = np.zeros((len(uniq_cams), n_classes), dtype=np.int64)
    for yv, cv in zip(yy.tolist(), cams.tolist(), strict=True):
        table[cam_idx[cv], yv] += 1
    total = int(table.sum())
    # H(Y), H(C), H(Y|C), H(C|Y)
    h_y = entropy_of(yy, n_classes)
    cam_codes = np.asarray([cam_idx[c] for c in cams.tolist()], dtype=np.int64)
    h_c = entropy_of(cam_codes, len(uniq_cams))
    h_yc = 0.0
    for r in range(table.shape[0]):
        n_r = int(table[r].sum())
        if n_r:
            h_yc += (n_r / total) * entropy_of(np.repeat(np.arange(n_classes), table[r]), n_classes)
    h_cy = 0.0
    for c in range(n_classes):
        n_c = int(table[:, c].sum())
        if n_c:
            h_cy += (n_c / total) * entropy_of(
                np.repeat(np.arange(table.shape[0]), table[:, c]), table.shape[0]
            )
    per_camera: list[dict[str, Any]] = []
    for i, c in enumerate(uniq_cams):
        row = table[i]
        n_i = int(row.sum())
        per_camera.append(
            {
                "camera_id_hash": c,
                "n": n_i,
                "class_counts": {CLASSES[k]: int(row[k]) for k in range(n_classes)},
                "n_classes_present": int((row > 0).sum()),
                "class_entropy": round(
                    entropy_of(np.repeat(np.arange(n_classes), row), n_classes), 4
                ),
            }
        )
    per_class_cameras = {
        CLASSES[k]: {
            "n_samples": int(table[:, k].sum()),
            "n_cameras": int((table[:, k] > 0).sum()),
            "n_cameras_ge2": int((table[:, k] >= 2).sum()),
            "n_cameras_ge5": int((table[:, k] >= 5).sum()),
        }
        for k in range(n_classes)
    }
    n_classes_by_cam = Counter(int((table[i] > 0).sum()) for i in range(table.shape[0]))
    return {
        "n_samples": total,
        "n_cameras": len(uniq_cams),
        "n_classes": n_classes,
        "table": table.tolist(),
        "camera_ids_hash": uniq_cams,
        "class_names": list(CLASSES[:n_classes]),
        "per_camera": per_camera,
        "per_class_cameras": per_class_cameras,
        "cameras_by_n_classes_present": {
            str(k): int(v) for k, v in sorted(n_classes_by_cam.items())
        },
        "entropy": {
            "H_Y": round(h_y, 4),
            "H_C": round(h_c, 4),
            "H_Y_given_C": round(h_yc, 4),
            "H_C_given_Y": round(h_cy, 4),
        },
        "cramers_v": cramers_v(table, bias_corrected=True),
    }


def shared_support_cameras(
    y_train: NDArray[np.int64],
    cameras_train: NDArray[np.str_] | list[str],
    *,
    min_per_class: int = 1,
    n_classes: int = N_CLASSES,
) -> list[str]:
    """在 Train 上制定筛选规则：每类至少 `min_per_class` 个样本的 Camera。"""
    yy = _check_1d(y_train, "y")
    cams = np.asarray([str(c) for c in cameras_train])
    if cams.shape[0] != yy.shape[0]:
        raise ValueError("cameras 与 y 长度不一致")
    counts: dict[str, NDArray[np.int64]] = {}
    for c in sorted(set(cams.tolist())):
        m = cams == c
        counts[c] = np.bincount(yy[m], minlength=n_classes)
    return sorted(
        c
        for c, cnt in counts.items()
        if all(int(cnt[k]) >= min_per_class for k in range(n_classes))
    )


def subset_mask(cameras: NDArray[np.str_] | list[str], keep: set[str]) -> NDArray[np.bool_]:
    cams = np.asarray([str(c) for c in cameras])
    return np.asarray([c in keep for c in cams.tolist()], dtype=bool)


# ------------------------------------------------------------------ per-camera metrics


def per_camera_metrics(
    y: NDArray[np.int64],
    pred: NDArray[np.int64],
    cameras: NDArray[np.str_] | list[str],
    *,
    n_classes: int = N_CLASSES,
    min_samples: int = 5,
) -> list[dict[str, Any]]:
    """逐 Camera 指标（含样本数、Macro-F1、每类 recall 与支持量）。"""
    yy = _check_1d(y, "y")
    pp = _check_1d(pred, "pred")
    cams = np.asarray([str(c) for c in cameras])
    if not (yy.shape == pp.shape == cams.shape):
        raise ValueError("y/pred/cameras 长度必须一致")
    out: list[dict[str, Any]] = []
    for c in sorted(set(cams.tolist())):
        m = cams == c
        n = int(m.sum())
        ys, ps = yy[m], pp[m]
        rec: dict[str, Any] = {
            "camera_id_hash": c,
            "n": n,
            "n_classes_present": len(set(ys.tolist())),
            "sufficient_support": int(n >= min_samples),
            "unstable_small_sample": int(n < min_samples),
            "accuracy": round(float((ps == ys).mean()), 4),
            "macro_f1": round(float(macro_f1(ps, ys, n_classes)), 4),
        }
        # 二项比例 Wilson 95% 区间（样本量小时宽度大，提醒不可稳定排名）
        p_hat = float((ps == ys).mean())
        z = 1.96
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        half = (z / denom) * float(np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)))
        rec["accuracy_wilson95"] = [
            round(max(0.0, center - half), 4),
            round(min(1.0, center + half), 4),
        ]
        for k in range(n_classes):
            mk = ys == k
            rec[f"support_{CLASSES[k]}"] = int(mk.sum())
            rec[f"recall_{CLASSES[k]}"] = (
                round(float((ps[mk] == k).mean()), 4) if mk.any() else None
            )
        out.append(rec)
    return out


def camera_summary(
    rows: list[dict[str, Any]], *, min_samples: int = 5, worst_k: int = 10
) -> dict[str, Any]:
    """Camera 级汇总：macro mean、worst-k（附支持量）、组间方差。"""
    if not rows:
        return {"n_cameras": 0, "note": "无 camera 分组"}
    sufficient = [r for r in rows if r["n"] >= min_samples]
    all_vals = np.asarray([r["macro_f1"] for r in rows], dtype=np.float64)
    out: dict[str, Any] = {
        "n_cameras": len(rows),
        "n_cameras_sufficient": len(sufficient),
        "min_samples": int(min_samples),
        "camera_macro_mean": round(float(all_vals.mean()), 4),
        "camera_macro_std": round(float(all_vals.std(ddof=1)) if all_vals.size > 1 else 0.0, 4),
        "camera_macro_var": round(float(all_vals.var(ddof=1)) if all_vals.size > 1 else 0.0, 4),
    }
    if sufficient:
        vals = np.asarray([r["macro_f1"] for r in sufficient], dtype=np.float64)
        order = np.argsort(vals)
        k = min(worst_k, len(vals))
        out["sufficient_camera_macro_mean"] = round(float(vals.mean()), 4)
        out["sufficient_camera_macro_std"] = round(
            float(vals.std(ddof=1)) if vals.size > 1 else 0.0, 4
        )
        out["worst_cameras"] = [
            {
                "camera_id_hash": sufficient[int(order[i])]["camera_id_hash"],
                "n": sufficient[int(order[i])]["n"],
                "macro_f1": sufficient[int(order[i])]["macro_f1"],
                "n_classes_present": sufficient[int(order[i])]["n_classes_present"],
            }
            for i in range(k)
        ]
        out["best_cameras"] = [
            {
                "camera_id_hash": sufficient[int(order[-1 - i])]["camera_id_hash"],
                "n": sufficient[int(order[-1 - i])]["n"],
                "macro_f1": sufficient[int(order[-1 - i])]["macro_f1"],
            }
            for i in range(k)
        ]
        per_class: dict[str, Any] = {}
        for cls in CLASSES[:N_CLASSES]:
            key = f"recall_{cls}"
            valid = [r for r in sufficient if r.get(key) is not None]
            if not valid:
                continue
            arr = np.asarray([r[key] for r in valid], dtype=np.float64)
            w = valid[int(np.argmin(arr))]
            b = valid[int(np.argmax(arr))]
            per_class[cls] = {
                "n_cameras_with_class": len(valid),
                "mean_recall": round(float(arr.mean()), 4),
                "worst_camera": {
                    "camera_id_hash": w["camera_id_hash"],
                    "n": w["n"],
                    "support": w.get(f"support_{cls}"),
                    "recall": w[key],
                },
                "best_camera": {
                    "camera_id_hash": b["camera_id_hash"],
                    "n": b["n"],
                    "support": b.get(f"support_{cls}"),
                    "recall": b[key],
                },
            }
        out["per_class"] = per_class
    return out


# ------------------------------------------------------------------ embedding geometry


def l2_normalize(x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"features 需二维，得到 {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("features 含 NaN/Inf")
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(norm, 1e-12)


def cosine_distance(
    a: NDArray[np.floating[Any]], b: NDArray[np.floating[Any]]
) -> NDArray[np.float64]:
    """逐行余弦距离 1 - cos(a_i, b_i)（要求行数相同）。"""
    aa = l2_normalize(a)
    bb = l2_normalize(b)
    if aa.shape != bb.shape:
        raise ValueError(f"shape 不一致: {aa.shape} vs {bb.shape}")
    return (1.0 - np.sum(aa * bb, axis=1)).astype(np.float64)


def _pairwise_cosine(a: NDArray[np.float32]) -> NDArray[np.float64]:
    return (a @ a.T).astype(np.float64)


def embedding_geometry(
    features: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    cameras: NDArray[np.str_] | list[str],
    *,
    years: NDArray[np.str_] | list[str] | None = None,
    n_classes: int = N_CLASSES,
) -> dict[str, Any]:
    """特征几何诊断（P4.3）：类内/类间距离、跨 Camera 同类距离、最近类中心混淆。

    对同一类样本随机抽样（上限 300）计算同/异类与同 Camera 距离，避免 O(N^2) 爆内存。
    """
    z = l2_normalize(features)
    yy = _check_1d(y, "y")
    cams = np.asarray([str(c) for c in cameras])
    if not (z.shape[0] == yy.shape[0] == cams.shape[0]):
        raise ValueError("features/y/cameras 行数不一致")
    rng = np.random.default_rng(42)
    # 每类抽样最多 300
    sample_idx: list[int] = []
    for c in range(n_classes):
        idx = np.where(yy == c)[0]
        if idx.size > 300:
            idx = rng.choice(idx, size=300, replace=False)
        sample_idx.extend(int(i) for i in idx.tolist())
    si = np.asarray(sorted(sample_idx), dtype=np.int64)
    zs = z[si]
    ys = yy[si]
    cs = cams[si]
    sim = _pairwise_cosine(zs)
    n = len(si)
    iu = np.triu_indices(n, k=1)
    pair_sim = sim[iu]
    same_class = ys[iu[0]] == ys[iu[1]]
    same_cam = cs[iu[0]] == cs[iu[1]]

    def _stat(vals: NDArray[np.float64]) -> dict[str, Any]:
        if vals.size == 0:
            return {"n_pairs": 0, "mean": None, "median": None, "std": None}
        return {
            "n_pairs": int(vals.size),
            "mean_cosine": round(float(vals.mean()), 4),
            "median_cosine": round(float(np.median(vals)), 4),
            "std_cosine": round(float(vals.std(ddof=0)), 4),
            "mean_cosine_distance": round(float(1.0 - vals.mean()), 4),
        }

    same_class_sim = pair_sim[same_class]
    diff_class_sim = pair_sim[~same_class]
    same_class_cross_cam = pair_sim[same_class & ~same_cam]
    same_class_same_cam = pair_sim[same_class & same_cam]
    same_cam_diff_class = pair_sim[same_cam & ~same_class]
    same_cam_same_class = pair_sim[same_cam & same_class]

    # 类中心
    centroids = np.stack(
        [
            z[yy == c].mean(axis=0) if (yy == c).any() else np.zeros(z.shape[1])
            for c in range(n_classes)
        ]
    )
    centroids = l2_normalize(centroids)
    nearest_centroid = (z @ centroids.T).argmax(axis=1)
    centroid_confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(yy.tolist(), nearest_centroid.tolist(), strict=True):
        centroid_confusion[t, p] += 1

    # silhouette（样本条件：类别数>=2 且每类>=2）
    counts = np.bincount(yy, minlength=n_classes)
    sil = None
    if (counts >= 2).sum() >= 2 and n >= 10:
        sil = round(float(silhouette_score(z, yy, metric="cosine")), 4)

    per_class: dict[str, Any] = {}
    for c in range(n_classes):
        m = ys == c
        if not m.any():
            per_class[CLASSES[c]] = {"n": 0}
            continue
        sub = sim[np.ix_(m, m)]
        iuc = np.triu_indices(int(m.sum()), k=1)
        vals = sub[iuc]
        full_m = yy == c
        per_class[CLASSES[c]] = {
            "n": int(full_m.sum()),
            "n_sampled": int(m.sum()),
            "within_class_mean_cosine": round(float(vals.mean()), 4) if vals.size else None,
            "within_class_mean_cosine_distance": round(float(1.0 - vals.mean()), 4)
            if vals.size
            else None,
            "within_class_std_cosine": round(float(vals.std(ddof=0)), 4) if vals.size else None,
            "centroid_norm": round(float(np.linalg.norm(z[full_m].mean(axis=0))), 4),
            "nearest_centroid_recall": round(float((nearest_centroid[full_m] == c).mean()), 4),
        }

    return {
        "n_samples": len(yy),
        "n_sampled_for_pairs": int(n),
        "pair_sampling": "per-class cap 300, seed 42",
        "same_class": _stat(same_class_sim),
        "different_class": _stat(diff_class_sim),
        "same_class_cross_camera": _stat(same_class_cross_cam),
        "same_class_same_camera": _stat(same_class_same_cam),
        "same_camera_different_class": _stat(same_cam_diff_class),
        "same_camera_same_class": _stat(same_cam_same_class),
        "per_class": per_class,
        "silhouette_cosine": sil,
        "nearest_centroid_confusion": {
            "labels": list(CLASSES[:n_classes]),
            "counts": centroid_confusion.tolist(),
        },
        "nearest_centroid_accuracy": round(float((nearest_centroid == yy).mean()), 4),
    }


def geometry_by_subset(
    features: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    cameras: NDArray[np.str_] | list[str],
    keep_cameras: set[str],
    *,
    years: NDArray[np.str_] | list[str] | None = None,
) -> dict[str, Any]:
    m = subset_mask(cameras, keep_cameras)
    if int(m.sum()) == 0:
        return {"n_samples": 0, "note": "shared-support subset 在 Test 无样本"}
    return embedding_geometry(
        np.asarray(features)[m],
        np.asarray(y)[m],
        np.asarray(cameras)[m],
        years=years,
        n_classes=N_CLASSES,
    )
