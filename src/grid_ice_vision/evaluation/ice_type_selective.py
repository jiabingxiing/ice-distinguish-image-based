"""PLAN V3.3 P6：置信度校准、选择性预测（Risk-Coverage）与拒识分析。

纯计算模块：不读文件、不写文件。校准参数与拒识阈值只在独立 calibration 数据上
拟合，测试集只用于报告；不修改四类标签，不新增 `uncertain` 训练类别。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import macro_f1

CLASSES: tuple[str, ...] = ICE_TYPE_FOUR_CLASSES
N_CLASSES: int = len(CLASSES)


def softmax(logits: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"logits 需二维 (N,K)，得到 {z.shape}")
    if not np.isfinite(z).all():
        raise ValueError("logits 含 NaN/Inf")
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: NDArray[np.floating[Any]], y: NDArray[np.int64]) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    yy = np.asarray(y, dtype=np.int64).ravel()
    return float(-np.mean(np.log(p[np.arange(len(yy)), yy])))


def brier(
    probs: NDArray[np.floating[Any]], y: NDArray[np.int64], *, n_classes: int = N_CLASSES
) -> float:
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    onehot = np.zeros_like(p)
    onehot[np.arange(len(yy)), yy] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def ece_ew(
    probs: NDArray[np.floating[Any]], y: NDArray[np.int64], *, n_bins: int = 10
) -> dict[str, Any]:
    """等宽分箱 ECE（Top-1 置信度）。返回 ECE 与逐箱明细。"""
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == yy).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            bins.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": 0})
            continue
        acc = float(correct[m].mean())
        c = float(conf[m].mean())
        w = float(m.sum()) / len(yy)
        ece += w * abs(acc - c)
        bins.append(
            {
                "bin": b,
                "lo": round(float(edges[b]), 4),
                "hi": round(float(edges[b + 1]), 4),
                "n": int(m.sum()),
                "mean_confidence": round(c, 4),
                "accuracy": round(acc, 4),
                "gap": round(acc - c, 4),
            }
        )
    return {"ece": round(float(ece), 4), "bins": bins, "scheme": "equal_width", "n_bins": n_bins}


def ece_ef(
    probs: NDArray[np.floating[Any]], y: NDArray[np.int64], *, n_bins: int = 10
) -> dict[str, Any]:
    """等频（分位数）分箱 ECE。"""
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == yy).astype(np.float64)
    n = len(yy)
    order = np.argsort(conf, kind="stable")
    groups = np.array_split(order, min(n_bins, n))
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b, g in enumerate(groups):
        if g.size == 0:
            continue
        acc = float(correct[g].mean())
        c = float(conf[g].mean())
        w = float(g.size) / n
        ece += w * abs(acc - c)
        bins.append(
            {
                "bin": b,
                "n": int(g.size),
                "conf_lo": round(float(conf[g].min()), 4),
                "conf_hi": round(float(conf[g].max()), 4),
                "mean_confidence": round(c, 4),
                "accuracy": round(acc, 4),
                "gap": round(acc - c, 4),
            }
        )
    return {
        "ece": round(float(ece), 4),
        "bins": bins,
        "scheme": "equal_frequency",
        "n_bins": n_bins,
    }


def classwise_ece(
    probs: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    n_bins: int = 10,
    n_classes: int = N_CLASSES,
) -> dict[str, Any]:
    """One-vs-rest 逐类校准误差（每类把该类概率与 one-hot 真值比较）。"""
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    out: dict[str, Any] = {}
    for c in range(n_classes):
        pc = p[:, c]
        yc = (yy == c).astype(np.float64)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(pc, edges) - 1, 0, n_bins - 1)
        e = 0.0
        for b in range(n_bins):
            m = idx == b
            if not m.any():
                continue
            e += (m.sum() / len(yy)) * abs(float(yc[m].mean()) - float(pc[m].mean()))
        out[CLASSES[c]] = round(float(e), 4)
    return out


def calibration_metrics(
    logits: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    probs = softmax(logits)
    yy = np.asarray(y, dtype=np.int64).ravel()
    pred = probs.argmax(axis=1)
    ew = ece_ew(probs, yy, n_bins=n_bins)
    ef = ece_ef(probs, yy, n_bins=n_bins)
    return {
        "n": len(yy),
        "accuracy": round(float((pred == yy).mean()), 4),
        "macro_f1": round(float(macro_f1(pred, yy, N_CLASSES)), 4),
        "nll": round(nll(probs, yy), 4),
        "brier": round(brier(probs, yy), 4),
        "ece_equal_width": ew["ece"],
        "ece_equal_frequency": ef["ece"],
        "n_bins": n_bins,
        "classwise_ece": classwise_ece(probs, yy, n_bins=n_bins),
        "reliability_equal_width": ew["bins"],
        "reliability_equal_frequency": ef["bins"],
    }


def fit_temperature(logits: NDArray[np.floating[Any]], y: NDArray[np.int64]) -> dict[str, Any]:
    """在 calibration 数据上用 NLL 最小化拟合单一温度 T（L-BFGS 网格 + 精修）。"""
    from scipy.optimize import minimize_scalar

    lg = np.asarray(logits, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    if not np.isfinite(lg).all():
        raise ValueError("logits 含 NaN/Inf")

    def objective(t: float) -> float:
        return nll(softmax(lg / max(t, 1e-6)), yy)

    res = minimize_scalar(objective, bounds=(0.05, 10.0), method="bounded")
    t = float(res.x)
    before = calibration_metrics(lg, yy, n_bins=10)
    after = calibration_metrics(lg / t, yy, n_bins=10)
    return {
        "temperature": round(t, 4),
        "fit_objective": "nll",
        "before": before,
        "after": after,
        "argmax_unchanged": bool(
            (softmax(lg).argmax(axis=1) == softmax(lg / t).argmax(axis=1)).all()
        ),
    }


# ------------------------------------------------------------------ selective prediction


def selective_scores(
    logits: NDArray[np.floating[Any]], *, temperature: float = 1.0
) -> dict[str, NDArray[np.float64]]:
    """用于拒识的置信分数（数值越大越自信）：max_prob / margin / neg_entropy。"""
    lg = np.asarray(logits, dtype=np.float64) / float(temperature)
    probs = softmax(lg)
    sorted_lg = np.sort(lg, axis=1)
    margin = sorted_lg[:, -1] - sorted_lg[:, -2]
    ent = -np.sum(np.clip(probs, 1e-12, 1.0) * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return {
        "confidence": probs.max(axis=1),
        "margin": margin,
        "neg_entropy": -ent,
    }


def risk_coverage_curve(
    scores: NDArray[np.floating[Any]],
    pred: NDArray[np.int64],
    y: NDArray[np.int64],
    *,
    n_points: int = 50,
) -> list[dict[str, Any]]:
    """按置信分数从高到低保留样本，输出 coverage 与 selective risk。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.int64).ravel()
    yy = np.asarray(y, dtype=np.int64).ravel()
    if not (s.shape == p.shape == yy.shape):
        raise ValueError("scores/pred/y 长度必须一致")
    if s.size == 0:
        raise ValueError("scores 为空")
    wrong = (p != yy).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    n = len(s)
    ks = sorted(set(round(v) for v in np.linspace(1, n, n_points)) | {n})
    out: list[dict[str, Any]] = []
    cum_wrong = np.cumsum(wrong[order])
    for k in ks:
        kept = order[:k]
        out.append(
            {
                "coverage": round(k / n, 4),
                "k": int(k),
                "selective_risk": round(float(cum_wrong[k - 1] / k), 4),
                "selective_accuracy": round(float(1.0 - cum_wrong[k - 1] / k), 4),
                "macro_f1": round(float(macro_f1(p[kept], yy[kept], N_CLASSES)), 4),
            }
        )
    return out


def aurc(scores: NDArray[np.floating[Any]], pred: NDArray[np.int64], y: NDArray[np.int64]) -> float:
    """Area Under Risk-Coverage curve（对 coverage 积分，越低越好）。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.int64).ravel()
    yy = np.asarray(y, dtype=np.int64).ravel()
    wrong = (p != yy).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(wrong[order]) / np.arange(1, len(yy) + 1)
    return float(np.mean(cum))


def augrc(
    scores: NDArray[np.floating[Any]], pred: NDArray[np.int64], y: NDArray[np.int64]
) -> float:
    """Generalized Risk-Coverage 的归一化面积（AUGRC）：AURC 与随机基线之差归一化。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.int64).ravel()
    yy = np.asarray(y, dtype=np.int64).ravel()
    base = float((p != yy).mean())
    a = aurc(s, p, yy)
    if base <= 1e-12:
        return 0.0
    return float((a - base / 2.0) / (base - base / 2.0))


def coverage_at_risk(
    scores: NDArray[np.floating[Any]],
    pred: NDArray[np.int64],
    y: NDArray[np.int64],
    *,
    risk_levels: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3),
) -> dict[str, Any]:
    """给定 selective risk 目标，返回可达到的最大 coverage（阈值不来自 Test 调参）。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.int64).ravel()
    yy = np.asarray(y, dtype=np.int64).ravel()
    wrong = (p != yy).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(wrong[order]) / np.arange(1, len(yy) + 1)
    out: dict[str, Any] = {}
    for r in risk_levels:
        ok = np.where(cum <= r)[0]
        k = int(ok[-1] + 1) if ok.size else 0
        out[f"coverage_at_risk_{r}"] = round(k / len(yy), 4)
    return out


def reject_analysis(
    *,
    scores: NDArray[np.floating[Any]],
    pred: NDArray[np.int64],
    y: NDArray[np.int64],
    cameras: NDArray[np.str_] | list[str],
    threshold: float,
) -> dict[str, Any]:
    """按固定阈值拒识：报告 coverage/risk、类别构成、Camera 与错误分布。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.int64).ravel()
    yy = np.asarray(y, dtype=np.int64).ravel()
    cams = np.asarray([str(c) for c in cameras])
    if not (s.shape == p.shape == yy.shape == cams.shape):
        raise ValueError("scores/pred/y/cameras 长度必须一致")
    keep = s >= float(threshold)
    rej = ~keep
    wrong = p != yy

    def _dist(mask: NDArray[np.bool_], values: NDArray[np.int64]) -> dict[str, int]:
        return {CLASSES[c]: int(((values == c) & mask).sum()) for c in range(N_CLASSES)}

    per_cam: list[dict[str, Any]] = []
    for c in sorted(set(cams.tolist())):
        m = cams == c
        n = int(m.sum())
        per_cam.append(
            {
                "camera_id_hash": c,
                "n": n,
                "coverage": round(float(keep[m].mean()), 4),
                "rejected": int(rej[m].sum()),
                "rejected_wrong": int((rej & wrong & m).sum()),
                "kept_wrong": int((keep & wrong & m).sum()),
            }
        )
    return {
        "threshold": round(float(threshold), 4),
        "coverage": round(float(keep.mean()), 4),
        "reject_rate": round(float(rej.mean()), 4),
        "selective_risk": round(float(wrong[keep].mean()), 4) if keep.any() else None,
        "accepted_accuracy": round(float((~wrong)[keep].mean()), 4) if keep.any() else None,
        "rejected_count": int(rej.sum()),
        "rejected_wrong_count": int((rej & wrong).sum()),
        "kept_wrong_count": int((keep & wrong).sum()),
        "rejected_by_true_label": _dist(rej, yy),
        "rejected_by_pred_label": _dist(rej, p),
        "rejected_wrong_by_true_label": _dist(rej & wrong, yy),
        "per_camera": per_cam,
    }


def conformal_sets(
    probs: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    calibration_probs: NDArray[np.floating[Any]],
    calibration_y: NDArray[np.int64],
    alpha: float = 0.1,
) -> dict[str, Any]:
    """轻量 split-conformal 候选集合（边际覆盖，不保证每类/每 Camera 条件覆盖）。"""
    cp = np.asarray(calibration_probs, dtype=np.float64)
    cy = np.asarray(calibration_y, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    scores = 1.0 - cp[np.arange(len(cy)), cy]
    n = len(cy)
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = float(np.quantile(scores, q_level, method="higher"))
    sets = (1.0 - p) <= q
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(len(yy)), yy]
    per_class: dict[str, Any] = {}
    for c in range(N_CLASSES):
        m = yy == c
        per_class[CLASSES[c]] = {
            "n": int(m.sum()),
            "coverage": round(float(covered[m].mean()), 4) if m.any() else None,
            "mean_set_size": round(float(sizes[m].mean()), 4) if m.any() else None,
        }
    return {
        "alpha": alpha,
        "n_calibration": int(n),
        "q_hat": round(q, 4),
        "marginal_coverage": round(float(covered.mean()), 4),
        "mean_set_size": round(float(sizes.mean()), 4),
        "singleton_rate": round(float((sizes == 1).mean()), 4),
        "empty_set_rate": round(float((sizes == 0).mean()), 4),
        "per_class": per_class,
        "note": "split-conformal 只保证边际覆盖，不保证每类/每 Camera 条件覆盖",
    }


def calibration_by_groups(
    logits: NDArray[np.floating[Any]],
    y: NDArray[np.int64],
    *,
    cameras: NDArray[np.str_] | list[str] | None = None,
    min_group: int = 30,
) -> dict[str, Any]:
    """按真实类别 / 预测类别 / Camera 的校准统计（样本不足标记 `unstable=True`）。

    `cameras` 传入前须脱敏为 hash；本函数不写文件。
    """
    lg = np.asarray(logits, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64).ravel()
    if lg.ndim != 2 or lg.shape[0] != yy.shape[0] or lg.shape[1] != N_CLASSES:
        raise ValueError(f"logits/y shape 不匹配: logits={lg.shape}, y={yy.shape}")
    if not np.isfinite(lg).all():
        raise ValueError("logits 含 NaN/Inf")
    pred = lg.argmax(axis=1)
    p = softmax(lg)

    def _stat(mask: NDArray[np.bool_]) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "unstable": True}
        sub = calibration_metrics(lg[mask], yy[mask], n_bins=10)
        return {
            "n": n,
            "unstable": bool(n < min_group),
            "accuracy": sub["accuracy"],
            "mean_confidence": round(float(p[mask].max(axis=1).mean()), 4),
            "nll": sub["nll"],
            "brier": sub["brier"],
            "ece_equal_width": sub["ece_equal_width"],
            "ece_equal_frequency": sub["ece_equal_frequency"],
        }

    by_true = {CLASSES[c]: _stat(yy == c) for c in range(N_CLASSES)}
    by_pred = {CLASSES[c]: _stat(pred == c) for c in range(N_CLASSES)}
    by_cam: list[dict[str, Any]] = []
    if cameras is not None:
        cams = np.asarray([str(c) for c in cameras])
        if cams.shape[0] != yy.shape[0]:
            raise ValueError("cameras 长度必须与 y 一致")
        for c in sorted(set(cams.tolist())):
            m = cams == c
            by_cam.append({"camera_id_hash": c, **_stat(m)})
    return {
        "min_group": int(min_group),
        "by_true_label": by_true,
        "by_pred_label": by_pred,
        "by_camera": by_cam,
        "n_cameras": len(by_cam),
        "n_cameras_unstable": sum(1 for r in by_cam if r["unstable"]),
    }
