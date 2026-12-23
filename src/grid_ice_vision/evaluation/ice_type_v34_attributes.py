"""PLAN V3.4：Shape 属性的标签分布、相机混杂（within-Camera MI）与线性探针审计。

本模块只做离线评估/统计，不读写文件，也不依赖任何待训练模型。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from grid_ice_vision.training.ice_type.v34_attributes import (
    ALL_STATUSES,
    INVALID_CANONICAL_NAME,
    NONE_CANONICAL,
    SHAPE_TASK_NAMES,
    STATUS_AMBIGUOUS_NONE,
    STATUS_NOT_IN_FRAME,
    STATUS_VALID,
    _labels_of,
    primary_ice_mask,
    semantics_from_labels,
)


def _entropy_from_counts(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=np.float64)
    total = float(c.sum())
    if total <= 0.0:
        return 0.0
    p = c[c > 0] / total
    return float(-np.sum(p * np.log2(p)))


def _encode_joint(x: Sequence[Any], y: Sequence[Any]) -> tuple[np.ndarray, int, int, np.ndarray]:
    xv = [str(v) for v in x]
    yv = [str(v) for v in y]
    ux = sorted(set(xv))
    uy = sorted(set(yv))
    mx = {v: i for i, v in enumerate(ux)}
    my = {v: i for i, v in enumerate(uy)}
    codes = np.array([mx[a] * len(uy) + my[b] for a, b in zip(xv, yv, strict=True)], dtype=np.int64)
    return (
        codes,
        len(ux),
        len(uy),
        np.bincount(codes, minlength=len(ux) * len(uy)).reshape(len(ux), len(uy)),
    )


def _mi_from_table(table: np.ndarray) -> float:
    t = table.astype(np.float64)
    n = float(t.sum())
    if n <= 0.0:
        return 0.0
    px = t.sum(axis=1, keepdims=True) / n
    py = t.sum(axis=0, keepdims=True) / n
    pxy = t / n
    nz = pxy > 0
    denom = px @ py
    return float(np.sum(pxy[nz] * np.log2(pxy[nz] / denom[nz])))


def mutual_information(x: Sequence[Any], y: Sequence[Any]) -> float:
    """互信息 `I(X; Y)`，单位 bit（log2）。空输入返回 0.0。"""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    _, _, _, table = _encode_joint(x, y)
    return _mi_from_table(table)


def conditional_mutual_information(
    shape_labels: Sequence[Any], ice_labels: Sequence[Any], camera_ids: Sequence[Any]
) -> float:
    """条件互信息 `I(Shape; Ice_Type | Camera) = sum_c p(c) * I(Shape; Ice_Type | C=c)`（bit）。"""
    by_cam: dict[str, list[int]] = defaultdict(list)
    for i, cam in enumerate(camera_ids):
        by_cam[str(cam)].append(i)
    n_total = len(shape_labels)
    if n_total == 0:
        return 0.0
    total = 0.0
    for idxs in by_cam.values():
        s = [shape_labels[i] for i in idxs]
        y = [ice_labels[i] for i in idxs]
        total += (len(idxs) / n_total) * mutual_information(s, y)
    return float(total)


def cramers_v(x: Sequence[Any], y: Sequence[Any]) -> float:
    """偏倚校正的 Cramér's V（只用于取值在 [0,1] 的非负关联度量，数值裁剪到 [0,1]）。"""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    _, k, m, table = _encode_joint(x, y)
    n = float(table.sum())
    if n <= 1.0 or k <= 1 or m <= 1:
        return 0.0
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / n
    mask = expected > 0
    chi2 = float(np.sum((table - expected)[mask] ** 2 / expected[mask]))
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - ((k - 1) * (m - 1)) / max(n - 1.0, 1.0))
    rcorr = k - ((k - 1) ** 2) / max(n - 1.0, 1.0)
    mcorr = m - ((m - 1) ** 2) / max(n - 1.0, 1.0)
    denom = min(rcorr - 1.0, mcorr - 1.0)
    if denom <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, math.sqrt(phi2corr / denom))))


def _h_given(shape: Sequence[Any], cond: Sequence[Any]) -> float:
    """条件熵 `H(Shape | cond)`（bit）。"""
    groups: dict[str, list[Any]] = defaultdict(list)
    for s, c in zip(shape, cond, strict=True):
        groups[str(c)].append(s)
    n_total = len(shape)
    if n_total == 0:
        return 0.0
    h = 0.0
    for vals in groups.values():
        cnt = Counter(vals)
        arr = np.array(list(cnt.values()), dtype=np.float64)
        h += (len(vals) / n_total) * _entropy_from_counts(arr)
    return float(h)


def _js_divergence_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _conditional_shape_variation(
    shapes: Sequence[Any], ice: Sequence[Any], cameras: Sequence[Any], min_support: int = 5
) -> dict[str, Any]:
    """`P(Shape | Ice_Type, Camera)` 跨相机变化摘要。

    对每种 `Ice_Type=y`，取样本数 >= `min_support` 的相机 c，构造离散分布
    `P(Shape | Ice_Type=y, Camera=c)`（在该 (y,c) 上出现的 Shape 值域并集上对齐）。
    统计所有相机对的平均两两 Jensen-Shannon 散度（bit）与平均 L1 距离的一半
    （total variation distance），值越大说明同一冰型在不同相机下的形状分布差异越大。
    """
    grouped: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for s, y, c in zip(shapes, ice, cameras, strict=True):
        grouped[str(y)][str(c)][str(s)] += 1
    out: dict[str, Any] = {}
    for y, cam_map in sorted(grouped.items()):
        eligible = {c: cnt for c, cnt in cam_map.items() if sum(cnt.values()) >= min_support}
        keys = sorted({k for cnt in eligible.values() for k in cnt})
        vecs = []
        cams_sorted = sorted(eligible)
        for c in cams_sorted:
            cnt = eligible[c]
            arr = np.array([cnt[k] for k in keys], dtype=np.float64)
            vecs.append(arr / arr.sum())
        js_vals: list[float] = []
        tv_vals: list[float] = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                js_vals.append(_js_divergence_bits(vecs[i], vecs[j]))
                tv_vals.append(0.5 * float(np.abs(vecs[i] - vecs[j]).sum()))
        out[y] = {
            "n_cameras_with_min_support": len(cams_sorted),
            "min_camera_samples": min_support,
            "mean_pairwise_js_divergence_bits": float(np.mean(js_vals)) if js_vals else 0.0,
            "mean_pairwise_total_variation": float(np.mean(tv_vals)) if tv_vals else 0.0,
        }
    return out


def _camera_cluster_bootstrap(
    shape: Sequence[Any], ice: Sequence[Any], cameras: Sequence[Any], n_resamples: int, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_cam: dict[str, list[int]] = defaultdict(list)
    for i, cam in enumerate(cameras):
        by_cam[str(cam)].append(i)
    unique_cams = sorted(by_cam)
    if not unique_cams:
        return {"n_resamples": n_resamples, "seed": seed}
    cam_arrays = [np.asarray(by_cam[c], dtype=np.int64) for c in unique_cams]
    s_arr = np.asarray(shape)
    y_arr = np.asarray(ice)
    mis: list[float] = []
    cvs: list[float] = []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(cam_arrays), size=len(cam_arrays))
        idx = np.concatenate([cam_arrays[j] for j in pick])
        s_sub = s_arr[idx]
        y_sub = y_arr[idx]
        mis.append(mutual_information(s_sub.tolist(), y_sub.tolist()))
        cvs.append(cramers_v(s_sub.tolist(), y_sub.tolist()))
    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "pooled_mi_bits": {
            "mean": float(np.mean(mis)),
            "ci95_low": float(np.percentile(mis, 2.5)),
            "ci95_high": float(np.percentile(mis, 97.5)),
        },
        "cramers_v": {
            "mean": float(np.mean(cvs)),
            "ci95_low": float(np.percentile(cvs, 2.5)),
            "ci95_high": float(np.percentile(cvs, 97.5)),
        },
    }


def _extract_fields(records: Sequence[Any], task: str) -> dict[str, list[str]]:
    raw_vals: list[str] = []
    canon_all: list[str] = []
    status_vals: list[str] = []
    ice_vals: list[str] = []
    cam_vals: list[str] = []
    for rec in records:
        lab = _labels_of(rec)
        sem = semantics_from_labels(lab, task)
        rv = lab.get(f"{task}_raw")
        raw_vals.append(str(rv) if rv is not None else "<missing>")
        canon_all.append(
            sem.canonical_name if sem.canonical_name != INVALID_CANONICAL_NAME else "__invalid__"
        )
        status_vals.append(sem.status)
        ice_vals.append(str(lab.get("ice_type", "__unknown__")))
        cam = (
            getattr(rec, "camera_id", None)
            if not isinstance(rec, Mapping)
            else rec.get("camera_id")
        )
        cam_vals.append(str(cam) if cam is not None else "__unknown_camera__")
    return {
        "raw": raw_vals,
        "canonical": canon_all,
        "status": status_vals,
        "ice_type": ice_vals,
        "camera": cam_vals,
    }


def _association_block(
    fields: dict[str, list[str]], mask: np.ndarray | None = None
) -> dict[str, Any]:
    s = fields["canonical"]
    y = fields["ice_type"]
    c = fields["camera"]
    if mask is not None:
        idx = np.flatnonzero(mask)
        s = [s[int(i)] for i in idx]
        y = [y[int(i)] for i in idx]
        c = [c[int(i)] for i in idx]
    n = len(s)
    h_s = _entropy_from_counts(np.array(list(Counter(s).values()), dtype=np.float64)) if n else 0.0
    mi_pooled = mutual_information(s, y)
    mi_cond = conditional_mutual_information(s, y, c)
    h_s_given_y = _h_given(s, y)
    # H(S | Y, C) = H(S | C) - I(S; Y | C)
    h_s_given_c = _h_given(s, c)
    return {
        "n_rows": n,
        "H_shape_bits": h_s,
        "pooled_mi_bits": mi_pooled,
        "pooled_cramers_v": cramers_v(s, y),
        "pooled_normalized_mi": (mi_pooled / h_s) if h_s > 0 else 0.0,
        "within_camera_conditional_mi_bits": mi_cond,
        "within_camera_conditional_nmi": (mi_cond / h_s) if h_s > 0 else 0.0,
        "H_shape_given_ice_type_bits": h_s_given_y,
        "H_shape_given_ice_type_and_camera_bits": max(0.0, h_s_given_c - mi_cond),
        "P_shape_given_ice_type_and_camera_summary": _conditional_shape_variation(s, y, c),
    }


def compute_shape_audits(
    records_by_split: Mapping[str, list[Any]],
    train_fold_indices: list[list[int]] | None = None,
    n_resamples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """对 train/val/test/all 计算四个 Shape 字段的标签、相机支持与冰型关联审计。

    - `camera_support_rows` 可直接写 CSV：每行对应 (task, split, canonical 或 status)；
    - 相机纯度同时给出含 `none`（全部已知 canonical）与不含 `none`（仅非 `none` canonical）
      两种口径；
    - `camera_none_constant`：该 split 中 `line_shape_h` 全为 `none` 的相机数（Train 与 all 同算）。
    """
    splits = [s for s in ("train", "val", "test") if s in records_by_split]
    union_records: list[Any] = []
    for s in splits:
        union_records.extend(records_by_split[s])
    combined: dict[str, list[Any]] = dict(records_by_split)
    combined["all"] = union_records
    audit_splits = [s for s in ("train", "val", "test", "all") if s in combined]

    tasks_out: dict[str, Any] = {}
    camera_support_rows: list[dict[str, Any]] = []
    all_none_cameras: dict[str, int] = {}

    for task in SHAPE_TASK_NAMES:
        task_splits: dict[str, Any] = {}
        for sp in audit_splits:
            recs = combined[sp]
            f = _extract_fields(recs, task)
            n = len(f["raw"])
            raw_ct = Counter(f["raw"])
            canon_ct = Counter(f["canonical"])
            status_ct = Counter(f["status"])
            n_not_in_frame = status_ct.get(STATUS_NOT_IN_FRAME, 0)
            n_ambig = status_ct.get(STATUS_AMBIGUOUS_NONE, 0)
            n_unknown = status_ct.get("unknown_or_missing", 0)

            # 交叉表 ice_type x canonical value
            cross: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for yv, cv in zip(f["ice_type"], f["canonical"], strict=True):
                cross[yv][cv] += 1
            cross_tab = {yv: dict(sorted(d.items())) for yv, d in sorted(cross.items())}

            # 相机级支持
            cam_labels_all: dict[str, list[str]] = defaultdict(list)
            cam_labels_non_none: dict[str, list[str]] = defaultdict(list)
            for cv, st, cam in zip(f["canonical"], f["status"], f["camera"], strict=True):
                if st in (STATUS_VALID, STATUS_AMBIGUOUS_NONE):
                    cam_labels_all[cam].append(cv)
                if st == STATUS_VALID and cv != NONE_CANONICAL:
                    cam_labels_non_none[cam].append(cv)

            # 分组支持表（按 canonical value 与 status 各给一组行）
            group_rows: list[dict[str, Any]] = []
            for key_kind, keys in (("canonical", sorted(canon_ct)), ("status", sorted(status_ct))):
                for key in keys:
                    sel = [
                        i
                        for i in range(n)
                        if (f["canonical"][i] if key_kind == "canonical" else f["status"][i]) == key
                    ]
                    cam_freq = Counter(f["camera"][i] for i in sel)
                    probs = np.array(list(cam_freq.values()), dtype=np.float64) / max(len(sel), 1)
                    ent_cam = float(-np.sum(probs * np.log2(probs))) if len(sel) else 0.0
                    group_rows.append(
                        {
                            "task": task,
                            "split": sp,
                            "group_kind": key_kind,
                            "value": key,
                            "sample_count": len(sel),
                            "distinct_cameras": len(cam_freq),
                            "camera_distribution_entropy_bits": ent_cam,
                        }
                    )
            camera_support_rows.extend(group_rows)

            # 相机内标签纯度
            purity_all_vals = []
            for vals in cam_labels_all.values():
                cnt = Counter(vals)
                purity_all_vals.append(max(cnt.values()) / len(vals))
            purity_excl_vals = []
            for vals in cam_labels_non_none.values():
                cnt = Counter(vals)
                purity_excl_vals.append(max(cnt.values()) / len(vals))

            valid_mask = np.array([st == STATUS_VALID for st in f["status"]], dtype=bool)
            assoc_all = _association_block(f)
            assoc_valid = _association_block(f, valid_mask)
            task_splits[sp] = {
                "n_samples": n,
                "raw_counts": dict(sorted(raw_ct.items())),
                "canonical_counts": dict(sorted(canon_ct.items())),
                "status_counts": {s: int(status_ct.get(s, 0)) for s in ALL_STATUSES},
                "rates": {
                    "none_rate": (n_ambig / n) if n else 0.0,
                    "ambiguous_none_rate": (n_ambig / n) if n else 0.0,
                    "invalid_rate": (n_unknown / n) if n else 0.0,
                    "not_in_frame_rate": (n_not_in_frame / n) if n else 0.0,
                    "aux_valid_rate": (int(valid_mask.sum()) / n) if n else 0.0,
                },
                "ice_type_cross_canonical": cross_tab,
                "train_only_ice_type_cross_canonical": cross_tab if sp == "train" else None,
                "camera_purity_including_none": float(np.mean(purity_all_vals))
                if purity_all_vals
                else 0.0,
                "camera_purity_excluding_none": float(np.mean(purity_excl_vals))
                if purity_excl_vals
                else 0.0,
                "cameras_evaluated_for_purity_including_none": len(purity_all_vals),
                "cameras_evaluated_for_purity_excluding_none": len(purity_excl_vals),
                "association_pooled_all_rows": assoc_all,
                "association_aux_valid_rows": assoc_valid,
            }

        # 相机全部标 line_shape_h=none 的相机数（无论 ObjectType 是否含导线，单独报告口径）
        all_none_counts: dict[str, int] = {}
        for sp in audit_splits:
            cam_to_lh: dict[str, list[str]] = defaultdict(list)
            for rec in combined[sp]:
                lab = _labels_of(rec)
                cam_raw = (
                    getattr(rec, "camera_id", None)
                    if not isinstance(rec, Mapping)
                    else rec.get("camera_id")
                )
                cam_s = str(cam_raw) if cam_raw is not None else "__unknown_camera__"
                sem_lh = semantics_from_labels(lab, "line_shape_h")
                cam_to_lh[cam_s].append(sem_lh.canonical_name)
            all_none_counts[sp] = sum(
                1 for vals in cam_to_lh.values() if vals and all(v == NONE_CANONICAL for v in vals)
            )
        all_none_cameras[task] = all_none_counts.get("train", 0) if task == "line_shape_h" else 0
        if task == "line_shape_h":
            all_none_cameras["all"] = all_none_counts.get("all", 0)

        train_f = _extract_fields(combined.get("train", []), task)
        vm_train = np.array([st == STATUS_VALID for st in train_f["status"]], dtype=bool)
        valid_rows_s = [s for s, m in zip(train_f["canonical"], vm_train, strict=True) if m]
        valid_rows_y = [y for y, m in zip(train_f["ice_type"], vm_train, strict=True) if m]
        valid_rows_c = [c for c, m in zip(train_f["camera"], vm_train, strict=True) if m]

        primary_mask_rate = 1.0
        train_recs = combined.get("train", [])
        if train_recs:
            primary_mask_rate = sum(
                1.0 for r in train_recs if primary_ice_mask(_labels_of(r))
            ) / len(train_recs)

        tasks_out[task] = {
            "splits": task_splits,
            "train_association": {
                "all_rows": task_splits["train"]["association_pooled_all_rows"]
                if "train" in task_splits
                else {},
                "aux_valid_rows": task_splits["train"]["association_aux_valid_rows"]
                if "train" in task_splits
                else {},
                "bootstrap_ci_train_aux_valid": _camera_cluster_bootstrap(
                    valid_rows_s, valid_rows_y, valid_rows_c, n_resamples, seed
                ),
                "bootstrap_ci_train_all_rows": _camera_cluster_bootstrap(
                    train_f["canonical"],
                    train_f["ice_type"],
                    train_f["camera"],
                    n_resamples,
                    seed,
                ),
            },
            "camera_none_constant_line_shape_h": all_none_counts
            if task == "line_shape_h"
            else None,
            "primary_ice_type_mask_rate_on_train": primary_mask_rate,
        }

    out: dict[str, Any] = {
        "tasks": tasks_out,
        "camera_support_rows": camera_support_rows,
        "camera_none_constant_line_shape_h": all_none_counts,
    }
    if train_fold_indices is not None:
        out["outer_train_folds_provided"] = len(train_fold_indices)
    return out


def compute_attribute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cameras: np.ndarray,
    n_classes: int,
    class_names: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """多分类指标：Macro-F1、Balanced Accuracy、逐类 P/R/F1/支持度、混淆矩阵与相机宏平均。"""
    yt = np.asarray(y_true).astype(np.int64)
    yp = np.asarray(y_pred).astype(np.int64)
    cam = np.asarray(cameras)
    labels = list(range(n_classes))
    names = list(class_names) if class_names else [str(i) for i in labels]
    if len(names) != n_classes:
        names = [str(i) for i in labels]

    per_p = precision_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_r = recall_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_f = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    sup = np.bincount(yt, minlength=n_classes)[:n_classes]
    cm = confusion_matrix(yt, yp, labels=labels)

    by_cam: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cam):
        by_cam[str(c)].append(i)
    cam_f1s: list[float] = []
    for idxs in by_cam.values():
        t = yt[idxs]
        p = yp[idxs]
        # 只在该相机出现的真实类上求宏平均（zero_division=0），相机内支持度不足 2 样本也保留
        present = sorted(set(t.tolist()))
        cam_f1s.append(
            float(
                f1_score(
                    t,
                    p,
                    labels=present,
                    average="macro",
                    zero_division=0,
                )
            )
        )

    return {
        "n_samples": len(yt),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)) if len(yt) else 0.0,
        "accuracy": float((yt == yp).mean()) if len(yt) else 0.0,
        "per_class": {
            names[i]: {
                "precision": float(per_p[i]),
                "recall": float(per_r[i]),
                "f1": float(per_f[i]),
                "support": int(sup[i]),
            }
            for i in labels
        },
        "confusion_matrix": cm.tolist(),
        "camera_macro_macro_f1": float(np.mean(cam_f1s)) if cam_f1s else 0.0,
        "camera_macro_cameras_count": len(cam_f1s),
        "camera_macro_definition": (
            "每个出现过的相机内对其真实出现类别求 macro-F1（zero_division=0）后等权平均"
        ),
    }


def linear_shape_probe_oof(
    features: np.ndarray,
    y_shape_compact: np.ndarray,
    aux_valid_mask: np.ndarray,
    camera_ids: np.ndarray,
    fold_assignments: np.ndarray | list[int],
    seed: int = 42,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """冻结 C1 池化特征上的 Shape 线性探针（Outer-fold OOF，Scaler 只在训练行拟合）。

    Camera-macro Macro-F1 定义：先在全部 aux-valid OOF 预测上逐相机收集样本，保留满足
    `distinct_true_classes >= 2` 或 `n_samples >= 5` 的相机，对每个保留相机计算
    sklearn `f1_score(y_true_c, y_pred_c, average='macro', zero_division=0)`
    （类别集合为该相机 y_true ∪ y_pred 中出现的类别），再对相机取等权均值。
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(y_shape_compact).astype(np.int64)
    mask = np.asarray(aux_valid_mask).astype(bool)
    cam = np.asarray(camera_ids).astype(str)
    folds = np.asarray(fold_assignments).astype(np.int64)

    oof_pred = np.full_like(y, -1)
    unique_folds = sorted(set(folds.tolist()))
    for f in unique_folds:
        tr = (folds != f) & mask
        va = (folds == f) & mask
        if not va.any() or not tr.any():
            continue
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[tr])
        x_va = scaler.transform(x[va])
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof_pred[va] = clf.predict(x_va)

    eval_mask = mask & (oof_pred >= 0)
    yt = y[eval_mask]
    yp = oof_pred[eval_mask]
    ecam = cam[eval_mask]
    if len(yt) == 0:
        return {"n_eval_samples": 0, "macro_f1": 0.0, "balanced_accuracy": 0.0, "accuracy": 0.0}

    max_label = max(int(np.max(yt)), int(np.max(yp)))
    n_cls = max_label + 1
    labels = list(range(n_cls))
    names = (
        list(class_names) if class_names and len(class_names) == n_cls else [str(i) for i in labels]
    )
    counts = np.bincount(yt, minlength=n_cls)[:n_cls]
    majority_acc = float(np.max(counts) / len(yt))
    recalls = recall_score(yt, yp, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)

    by_cam: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(ecam):
        by_cam[str(c)].append(i)
    cam_scores: list[float] = []
    for idxs in by_cam.values():
        t = yt[idxs]
        p = yp[idxs]
        n_distinct_true = len(set(t.tolist()))
        if n_distinct_true >= 2 or len(idxs) >= 5:
            cam_scores.append(float(f1_score(t, p, average="macro", zero_division=0)))

    return {
        "n_eval_samples": len(yt),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "accuracy": float((yt == yp).mean()),
        "majority_class_accuracy": majority_acc,
        "majority_class_index": int(np.argmax(counts)),
        "per_class_recall": {names[i]: float(recalls[i]) for i in labels},
        "per_class_support": {names[i]: int(counts[i]) for i in labels},
        "support": {names[i]: int(counts[i]) for i in labels},
        "camera_macro_macro_f1": float(np.mean(cam_scores)) if cam_scores else 0.0,
        "camera_macro_cameras_count": len(cam_scores),
        "camera_macro_definition": (
            "保留 distinct_true>=2 或 n_samples>=5 的相机，对每个相机以 y_true∪y_pred 标签集求 "
            "sklearn macro-F1（zero_division=0），再对相机等权平均"
        ),
        "confusion_matrix": cm.tolist(),
        "n_classes_inferred": n_cls,
    }
