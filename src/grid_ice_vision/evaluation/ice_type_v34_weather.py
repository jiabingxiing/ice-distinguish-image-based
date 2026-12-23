"""PLAN V3.4 气象支线评估：OOF 指标、W1 基线配置与缺失掩码捷径诊断。

约定：
- 所有 mask 均为 canonical ``valid_mask``（``1/True = 值有效``，``0/False = 缺失``）。
- XGBoost 早停只使用调用方从 outer-train 内部按 group 切分好的 ``fit_idx`` / ``es_idx``
  子集，绝不使用 outer-validation 早停。
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mutual_info_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from grid_ice_vision.training.ice_type.v34_weather import (
    CAUSAL18_FEATURE_NAMES,
    CAUSAL18_TH_INDICES,
    CLASSES,
    WIND_CAUSAL18_INDICES,
)

W1_CONFIG_IDS: tuple[str, ...] = ("W1-A", "W1-B", "W1-C", "W1-D", "W1-E")


def _hash_id(text: str, length: int = 16) -> str:
    """非可逆审计标识的短哈希（仅用于本地报告索引）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _per_camera_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cam_arr: np.ndarray,
    n_classes: int,
) -> dict[str, tuple[float, int]]:
    """计算每个 camera 的 macro-F1。

    口径约定：对每个 camera 子集，只在真实标签 support > 0 的类别上计算 F1 并取
    平均（未在该 camera 出现的类别不参与分母）；若某类 support > 0 但无预测命中，
    其 F1 计为 0。返回 ``camera -> (macro_f1, support_count)``。
    """
    out: dict[str, tuple[float, int]] = {}
    for cam in sorted(set(str(c) for c in cam_arr)):
        sel = cam_arr == cam
        yt_c = y_true[sel]
        yp_c = y_pred[sel]
        supports = np.bincount(yt_c, minlength=n_classes)
        present = [c for c in range(n_classes) if supports[c] > 0]
        if not present:
            continue
        f1s_c = f1_score(yt_c, yp_c, labels=present, average=None, zero_division=0)
        out[cam] = (float(np.mean(f1s_c)), int(sel.sum()))
    return out


def weather_oof_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    cameras: Sequence[str] | np.ndarray,
    n_classes: int = 4,
) -> dict[str, Any]:
    """计算气象支线统一 OOF 指标。

    - ``macro_f1`` / ``accuracy``：全样本 pooled 指标。
    - ``per_class``：每个类别的 precision/recall/f1/support（同时给出平铺列表键）。
    - ``camera_macro_f1``：先对每个 camera 计算「仅在该 camera 有真实 support 的类别」
      上的 macro-F1，再对所有 camera 等权取平均（每个 camera 权重相同，不受样本量影响）。
    - ``worst_camera_macro_f1``：上述 per-camera macro-F1 的最小值，附最小 camera 的
      摘要哈希与样本数（不在报告中暴露明文 camera_id）。
    - ``confusion_matrix``：行=真实类、列=预测类的整数矩阵列表。
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    cam_arr = np.asarray([str(c) for c in cameras], dtype=np.str_).ravel()
    if not (len(yt) == len(yp) == len(cam_arr)):
        raise ValueError("y_true、y_pred、cameras 长度必须一致")
    if len(yt) == 0:
        raise ValueError("weather_oof_metrics 至少需要 1 个样本")

    labels = list(range(n_classes))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    macro_f1 = float(np.mean(f1s))
    acc = float(accuracy_score(yt, yp))
    cm = confusion_matrix(yt, yp, labels=labels).tolist()

    per_cam = _per_camera_macro_f1(yt, yp, cam_arr, n_classes)

    cam_scores = {cam: v[0] for cam, v in per_cam.items()}
    worst_cam = min(cam_scores, key=lambda k: (cam_scores[k], k))
    worst_score, worst_support = per_cam[worst_cam]

    per_class_list = [
        {
            "class_index": c,
            "class_name": CLASSES[c] if c < len(CLASSES) else str(c),
            "precision": float(prec[c]),
            "recall": float(rec[c]),
            "f1": float(f1s[c]),
            "support": int(sup[c]),
        }
        for c in range(n_classes)
    ]
    return {
        "n_samples": len(yt),
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class": {row["class_name"]: row for row in per_class_list},
        "per_class_list": per_class_list,
        "per_class_precision": [float(v) for v in prec],
        "per_class_recall": [float(v) for v in rec],
        "per_class_f1": [float(v) for v in f1s],
        "per_class_support": [int(v) for v in sup],
        "camera_macro_f1": float(np.mean([v[0] for v in per_cam.values()])) if per_cam else 0.0,
        "n_cameras": len(per_cam),
        "camera_macro_f1_convention": (
            "per-camera mean of F1 over classes with true support > 0 on that camera; "
            "equal-weight mean across cameras"
        ),
        "worst_camera_macro_f1": float(worst_score),
        "worst_camera_hash": _hash_id(worst_cam),
        "worst_camera_sample_count": int(worst_support),
        "confusion_matrix": cm,
    }


def build_w1_feature_matrix(
    config_id: str,
    values18: np.ndarray,
    valid18: np.ndarray,
) -> np.ndarray:
    """按 W1-A/B/C/D 契约构造输入特征矩阵（均为 float32，NaN 保留给树模型）。

    - W1-A：18 个因果数值（原生 NaN，由 XGBoost 处理）。
    - W1-B：18 个因果数值 + 18 个 ``valid_mask`` 浮点（True->1.0 有效）。
    - W1-C：12 个因果温/湿数值 + 对应 12 个 ``valid_mask`` 浮点（共 24 维）。
    - W1-D：仅 18 个 canonical ``valid_mask`` 浮点（True=1.0 表示有效，False=0.0）。
    - W1-E：不使用气象特征，返回 ``(N, 1)`` 占位常数列（由多数类规则覆盖）。
    """
    vals = np.asarray(values18, dtype=np.float32)
    mask = np.asarray(valid18, dtype=bool)
    if vals.ndim != 2 or vals.shape[1] != 18 or mask.shape != vals.shape:
        raise ValueError("values18 / valid18 必须为同形状的 (N, 18) 数组")
    mask_f = mask.astype(np.float32)
    if config_id == "W1-A":
        return vals
    if config_id == "W1-B":
        return np.concatenate([vals, mask_f], axis=1)
    if config_id == "W1-C":
        th = np.asarray(CAUSAL18_TH_INDICES, dtype=np.int64)
        return np.concatenate([vals[:, th], mask_f[:, th]], axis=1)
    if config_id == "W1-D":
        return mask_f
    if config_id == "W1-E":
        return np.ones((vals.shape[0], 1), dtype=np.float32)
    raise ValueError(f"未知 W1 config_id：{config_id!r}，可选 {W1_CONFIG_IDS}")


def run_w1_xgboost_configs(
    values18_train: np.ndarray,
    valid18_train: np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    values18_val: np.ndarray,
    valid18_val: np.ndarray,
    fit_idx: Sequence[int] | np.ndarray,
    es_idx: Sequence[int] | np.ndarray,
    *,
    y_val: Sequence[int] | np.ndarray | None = None,
    cameras_val: Sequence[str] | np.ndarray | None = None,
    config_ids: Sequence[str] = W1_CONFIG_IDS,
    seed: int = 42,
    n_classes: int = 4,
    n_estimators: int = 300,
    early_stopping_rounds: int = 30,
) -> dict[str, dict[str, Any]]:
    """在一个 outer fold 上运行 W1-A 至 W1-E。

    ``fit_idx`` 与 ``es_idx`` 是 outer-train 内部的位置索引（调用方必须保证它们来自
    互不共享 Camera / weather_record_key 连通组件的 inner-train 与 inner-dev 子集）。
    本函数绝不使用 ``y_val`` / outer-val 做 early stopping 或选择超参。
    """
    ytr = np.asarray(y_train, dtype=np.int64).ravel()
    vals_tr = np.asarray(values18_train, dtype=np.float32)
    mask_tr = np.asarray(valid18_train, dtype=bool)
    if len(ytr) != vals_tr.shape[0]:
        raise ValueError("y_train 与 values18_train 行数不一致")
    fit_arr = np.asarray(fit_idx, dtype=np.int64).ravel()
    es_arr = np.asarray(es_idx, dtype=np.int64).ravel()
    if fit_arr.size == 0:
        raise ValueError("fit_idx 不能为空")
    if int(np.min(fit_arr)) < 0 or int(np.max(fit_arr)) >= vals_tr.shape[0]:
        raise ValueError("fit_idx 超出 outer-train 范围")
    if es_arr.size and (int(np.min(es_arr)) < 0 or int(np.max(es_arr)) >= vals_tr.shape[0]):
        raise ValueError("es_idx 超出 outer-train 范围")

    # W1-E 多数类只由当前训练折决定（平票取最小类别索引）。
    counts = np.bincount(ytr, minlength=n_classes)
    majority_class = int(np.argmax(counts))

    results: dict[str, dict[str, Any]] = {}
    for cfg in config_ids:
        if cfg not in W1_CONFIG_IDS:
            raise ValueError(f"未知 W1 config：{cfg}")
        x_all = build_w1_feature_matrix(cfg, vals_tr, mask_tr)
        x_val = build_w1_feature_matrix(cfg, values18_val, valid18_val)
        info: dict[str, Any] = {
            "config_id": cfg,
            "seed": int(seed),
            "include_today": False,
        }
        if cfg == "W1-E":
            preds = np.full(x_val.shape[0], majority_class, dtype=np.int64)
            info.update(
                {
                    "input_features": "none (constant majority class from outer-train)",
                    "majority_class_index": majority_class,
                    "majority_class_name": CLASSES[majority_class]
                    if majority_class < len(CLASSES)
                    else str(majority_class),
                    "best_iteration": None,
                }
            )
        else:
            clf = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                n_jobs=4,
                random_state=seed,
                eval_metric="mlogloss",
                early_stopping_rounds=early_stopping_rounds if es_arr.size else None,
            )
            # XGBClassifier sklearn 封装不会重映射 eval_set 原始标签；若 fit 子集
            # 缺某类别（非连续 0..K-1），显式映射到 0..K-1 并在预测后映射回原类索引。
            fit_labels_present = np.unique(ytr[fit_arr])
            label_to_contig = {int(c): i for i, c in enumerate(fit_labels_present)}
            y_fit_contig = np.asarray([label_to_contig[int(c)] for c in ytr[fit_arr]])
            es_keep = es_arr[np.isin(ytr[es_arr], fit_labels_present)] if es_arr.size else es_arr
            if es_keep.size:
                y_es_contig = np.asarray([label_to_contig[int(c)] for c in ytr[es_keep]])
                clf.fit(
                    x_all[fit_arr],
                    y_fit_contig,
                    eval_set=[(x_all[es_keep], y_es_contig)],
                    verbose=False,
                )
            else:
                clf.fit(x_all[fit_arr], y_fit_contig, verbose=False)
            preds_contig = np.asarray(clf.predict(x_val), dtype=np.int64)
            preds = fit_labels_present[preds_contig].astype(np.int64)
            feat_names = list(CAUSAL18_FEATURE_NAMES)
            if cfg == "W1-A":
                used_names = feat_names
            elif cfg == "W1-B":
                used_names = feat_names + [f"valid__{n}" for n in feat_names]
            elif cfg == "W1-C":
                th_names = [feat_names[j] for j in CAUSAL18_TH_INDICES]
                used_names = th_names + [f"valid__{n}" for n in th_names]
            else:
                used_names = [f"valid__{n}" for n in feat_names]
            for name in used_names:
                if "today" in name.lower():
                    raise ValueError(f"W1 特征名泄漏 Today 字段：{name}")
            info.update(
                {
                    "input_features": used_names,
                    "feature_dim": x_val.shape[1],
                    "best_iteration": (
                        int(clf.best_iteration)
                        if getattr(clf, "best_iteration", None) is not None
                        else None
                    ),
                    "n_fit_rows": int(fit_arr.size),
                    "n_es_rows": int(es_arr.size),
                }
            )
        if cfg == "W1-D":
            info["mask_polarity"] = "1.0 = valid (present), 0.0 = missing (canonical valid_mask)"

        info["y_pred"] = preds.tolist()
        if y_val is not None:
            cam_val = cameras_val if cameras_val is not None else ["all"] * len(preds)
            info["metrics"] = weather_oof_metrics(y_val, preds, cam_val, n_classes=n_classes)
        results[cfg] = info
    return results


def fit_eval_w1_fold(
    y_train: Sequence[int] | np.ndarray,
    y_val: Sequence[int] | np.ndarray,
    values18_train: np.ndarray,
    valid18_train: np.ndarray,
    values18_val: np.ndarray,
    valid18_val: np.ndarray,
    fit_idx: Sequence[int] | np.ndarray,
    es_idx: Sequence[int] | np.ndarray,
    *,
    config_id: str = "W1-B",
    seed: int = 42,
    cameras_val: Sequence[str] | np.ndarray | None = None,
    n_classes: int = 4,
) -> dict[str, Any]:
    """单配置 W1 便捷入口，内部复用 ``run_w1_xgboost_configs``。"""
    out = run_w1_xgboost_configs(
        values18_train,
        valid18_train,
        y_train,
        values18_val,
        valid18_val,
        fit_idx,
        es_idx,
        y_val=y_val,
        cameras_val=cameras_val,
        config_ids=(config_id,),
        seed=seed,
        n_classes=n_classes,
    )
    return out[config_id]


def _mi_of_feature(feature: np.ndarray, target: np.ndarray) -> float:
    enc = LabelEncoder()
    t_enc = enc.fit_transform(target)
    if len(np.unique(t_enc)) < 2:
        return 0.0
    return float(mutual_info_score(feature, t_enc))


def mask_shortcut_diagnostics(
    values18: np.ndarray,
    valid18: np.ndarray,
    y: Sequence[int] | np.ndarray,
    cameras: Sequence[str] | np.ndarray,
    bureaus: Sequence[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """量化 18 位缺失掩码与类别、Camera、Bureau 的捷径相关性。

    返回：
    - 18 个 mask bit 与类别 / Camera 的平均互信息（nats，离散 MI）；
    - 6 个因果风速全缺失指示（冻杯/全风速缺失）与类别/Camera/Bureau 的互信息；
    - 每个类别的风速全缺失率与温度/湿度/风速平均有效率；
    - 按 Bureau 哈希统计的风速缺失率；
    - 仅用 mask 预测 Camera 的分层交叉验证 LogisticRegression 准确率 vs Camera 多数类基线
      （衡量 mask 对终端身份的泄露程度；类样本过少时使用多数类比例作保守基线）。
    """
    mask = np.asarray(valid18, dtype=bool)
    y_arr = np.asarray(y).ravel()
    cam_arr = np.asarray([str(c) for c in cameras]).ravel()
    if mask.ndim != 2 or mask.shape[1] != 18 or mask.shape[0] != y_arr.shape[0]:
        raise ValueError("valid18 必须为 (N, 18)，且 N 与 y/cameras 一致")
    if cam_arr.shape[0] != mask.shape[0]:
        raise ValueError("cameras 长度必须与 valid18 行数一致")

    mi_class = [_mi_of_feature(mask[:, j].astype(np.int64), y_arr) for j in range(18)]
    mi_cam = [_mi_of_feature(mask[:, j].astype(np.int64), cam_arr) for j in range(18)]
    w_cols = np.asarray(WIND_CAUSAL18_INDICES, dtype=np.int64)
    wind_all_missing = np.all(~mask[:, w_cols], axis=1)

    per_class: dict[str, Any] = {}
    for cls_val in sorted(set(y_arr.tolist())):
        sel = y_arr == cls_val
        cname = (
            CLASSES[int(cls_val)]
            if isinstance(cls_val, (int, np.integer)) and 0 <= int(cls_val) < len(CLASSES)
            else str(cls_val)
        )
        per_class[cname] = {
            "support": int(sel.sum()),
            "wind_all_missing_rate": float(wind_all_missing[sel].mean()),
            "valid_rate_by_feature": [float(v) for v in mask[sel].mean(axis=0)],
            "valid_rate_temp": float(
                mask[sel][
                    :, [j for j in range(18) if CAUSAL18_FEATURE_NAMES[j].endswith("temperature")]
                ].mean()
            ),
            "valid_rate_humidity": float(
                mask[sel][
                    :, [j for j in range(18) if CAUSAL18_FEATURE_NAMES[j].endswith("humidity")]
                ].mean()
            ),
            "valid_rate_wind": float(mask[sel][:, w_cols].mean()),
        }

    bureau_stats: dict[str, Any] = {}
    if bureaus is not None:
        b_arr = np.asarray([str(b) for b in bureaus]).ravel()
        if b_arr.shape[0] != mask.shape[0]:
            raise ValueError("bureaus 长度必须与 valid18 行数一致")
        grouped: dict[str, list[int]] = {}
        for i, b in enumerate(b_arr):
            grouped.setdefault(b, []).append(i)
        for b, idxs in sorted(grouped.items()):
            arr_idx = np.asarray(idxs, dtype=np.int64)
            bureau_stats[_hash_id(b)] = {
                "support": len(idxs),
                "wind_all_missing_rate": float(wind_all_missing[arr_idx].mean()),
                "overall_valid_rate": float(mask[arr_idx].mean()),
            }
        mi_bureau = _mi_of_feature(wind_all_missing.astype(np.int64), b_arr)
    else:
        mi_bureau = None

    # Camera 可预测性：stratified CV（折数不超过最小 Camera 样本数，至少 2 折）。
    classes_cam, counts_cam = np.unique(cam_arr, return_counts=True)
    majority_cam_acc = float(np.max(counts_cam) / cam_arr.shape[0]) if cam_arr.size else 0.0
    min_cam_count = int(np.min(counts_cam)) if counts_cam.size else 0
    n_splits = min(5, min_cam_count)
    cam_cv_acc: float | None = None
    if len(classes_cam) >= 2 and n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        accs: list[float] = []
        for tr, va in skf.split(mask, cam_arr):
            lr = LogisticRegression(max_iter=1000, C=1.0)
            lr.fit(mask[tr].astype(np.float64), cam_arr[tr])
            accs.append(float(lr.score(mask[va].astype(np.float64), cam_arr[va])))
        cam_cv_acc = float(np.mean(accs))

    return {
        "mask_polarity": "True = valid (value present); False = missing",
        "mean_mi_mask_bit_with_class_nats": float(np.mean(mi_class)),
        "mi_per_mask_bit_class_nats": mi_class,
        "mean_mi_mask_bit_with_camera_nats": float(np.mean(mi_cam)),
        "mi_per_mask_bit_camera_nats": mi_cam,
        "wind_all_missing_rate": float(wind_all_missing.mean()),
        "mi_wind_all_missing_with_class_nats": _mi_of_feature(
            wind_all_missing.astype(np.int64), y_arr
        ),
        "mi_wind_all_missing_with_camera_nats": _mi_of_feature(
            wind_all_missing.astype(np.int64), cam_arr
        ),
        "mi_wind_all_missing_with_bureau_nats": mi_bureau,
        "wind_missing_by_class": per_class,
        "wind_missing_by_bureau_hash": bureau_stats,
        "camera_predictability_from_mask": {
            "logreg_cv_accuracy": cam_cv_acc,
            "majority_camera_accuracy_baseline": majority_cam_acc,
            "n_unique_cameras": len(classes_cam),
            "cv_note": (
                "StratifiedKFold on rows (diagnostic upper bound, cameras may span folds); "
                "compares mask-only camera classification against predicting most frequent camera."
            ),
        },
        "class_distribution": {str(k): int(v) for k, v in Counter(y_arr.tolist()).items()},
    }


def w3_missingness_strata(valid_mask18: np.ndarray) -> dict[str, Any]:
    """W3 缺失度分层：返回逐行分层字符串与各层布尔掩码。

    固定分箱（按 18 个因果字段中缺失个数 ``missing_n = 18 - valid_mask.sum()``）：
    - ``complete``：``missing_n == 0``；
    - ``low_missing``：``1 <= missing_n <= 3``；
    - ``moderate_missing``：``4 <= missing_n <= 8``；
    - ``high_missing``：``missing_n >= 9``。

    同时提供粗粒度 ``coarse_strata``：``complete``（0 缺失）、``partial_missing``
    （1–8 缺失）与 ``high_missing``（>=9 缺失）。风速全缺失 ``wind_all_missing``
    （6 个因果风速列全部无效）作为独立重叠标志单独返回，不覆盖上面的互斥主分层。
    """
    mask = np.asarray(valid_mask18, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != 18:
        raise ValueError(f"valid_mask18 必须为 (N, 18)，得到 {mask.shape}")
    missing_n = (~mask).sum(axis=1)
    w_cols = np.asarray(WIND_CAUSAL18_INDICES, dtype=np.int64)
    wind_all_missing = np.all(~mask[:, w_cols], axis=1)

    labels = np.empty(mask.shape[0], dtype="<U16")
    coarse = np.empty(mask.shape[0], dtype="<U16")
    for i in range(mask.shape[0]):
        m = int(missing_n[i])
        if m == 0:
            labels[i] = "complete"
            coarse[i] = "complete"
        elif m <= 3:
            labels[i] = "low_missing"
            coarse[i] = "partial_missing"
        elif m <= 8:
            labels[i] = "moderate_missing"
            coarse[i] = "partial_missing"
        else:
            labels[i] = "high_missing"
            coarse[i] = "high_missing"

    fine_names = ("complete", "low_missing", "moderate_missing", "high_missing")
    fine_masks = {name: (labels == name) for name in fine_names}
    return {
        "strata": labels.tolist(),
        "labels": labels,
        "coarse_strata": coarse.tolist(),
        "masks": fine_masks,
        "stratum_masks": fine_masks,
        "wind_all_missing": wind_all_missing,
        "wind_missing": wind_all_missing,
        "missing_count": missing_n,
        "counts": {name: int(m.sum()) for name, m in fine_masks.items()},
        "wind_all_missing_count": int(wind_all_missing.sum()),
        "wind_columns_in_causal18": [int(i) for i in WIND_CAUSAL18_INDICES],
    }
