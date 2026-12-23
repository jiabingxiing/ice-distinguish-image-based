# ruff: noqa: E501
"""PLAN V3.3 P2：基于错误的四分类诊断。

输入：P1 生成的 C1 五 Seed 预测（test / val）、本地 Manifest 与图像。
输出（artifacts/reports/）：
- ice_type_v33_confusion_matrix_{seed}.csv / .png
- ice_type_v33_per_class_metrics.csv
- ice_type_v33_error_inventory.csv
- ice_type_v33_error_stability.csv
- ice_type_v33_error_gallery/
- ice_type_v33_p2_error_analysis.md
- ice_type_v33_p2_metrics.json

用法：
    python scripts/analyze_v33_errors.py
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.data.transforms.common import letterbox, load_image
from grid_ice_vision.evaluation.ice_type_error_analysis import (
    CLASSES,
    confidence_error_relation,
    confusion_matrices,
    embedding_geometry,
    error_inventory,
    error_stability,
    main_confusion_destinations,
    summarize_predictions,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    MANIFEST_MONITOR,
    PREDICTION_DIR,
    REPORT_DIR,
    SEEDS_FINAL,
    camera_hash,
    ensure_v33_dirs,
    git_commit,
    write_csv,
    write_json,
)

FOUR = CLASSES
GALLERY_DIR = REPORT_DIR / "ice_type_v33_error_gallery"
_IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _load_seed(split: str, seed: int) -> dict[str, Any]:
    p = PREDICTION_DIR / f"c1_seed{seed}_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"缺少 P1 预测 {p}；请先运行 scripts/reproduce_v33_c1.py")
    with np.load(p, allow_pickle=False) as z:
        out = {k: np.asarray(z[k]) for k in z.files}
    out["logits"] = out["logits"].astype(np.float32)
    out["y"] = out["y"].astype(np.int64)
    out["image_ids"] = out["image_ids"].astype(str)
    out["camera_ids"] = out["camera_ids"].astype(str)
    out["years"] = out["years"].astype(str)
    out["resolutions"] = out["resolutions"].astype(str)
    return out


def _quality_buckets(q: np.ndarray, n_bins: int = 4) -> np.ndarray:
    qs = np.quantile(q, np.linspace(0.0, 1.0, n_bins + 1))
    out = np.empty(len(q), dtype=object)
    for i, v in enumerate(q.tolist()):
        b = int(np.clip(np.digitize(v, qs[1:-1], right=False), 0, n_bins - 1))
        out[i] = f"q{b + 1}"
    return out


def _to_rgb_u8(view_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    lb = letterbox(view_bgr, size, 114)
    return np.ascontiguousarray(lb[:, :, ::-1])


def _gallery(
    *,
    seeds: dict[int, dict[str, Any]],
    stability: dict[str, dict[str, Any]],
    manifest_by_id: dict[str, Any],
    roi_map: dict[str, Any],
    per_class_limit: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """错误样本可视化网格（本地研究环境；报告只引用脱敏 ID，不复制原图）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    s = seeds[seed]
    y = s["y"]
    pred = s["pred"]
    ids = s["image_ids"]
    probs = s["probs"]
    wrong_idx = np.where(pred != y)[0]
    # 每类按「稳定错误优先 + 置信度降序」取样本
    picked: list[int] = []
    for c in range(4):
        cand = [int(i) for i in wrong_idx if int(y[i]) == c]
        cand.sort(
            key=lambda i: (
                -int(stability[str(ids[i])]["error_count"]),
                -float(probs[i].max()),
            )
        )
        picked.extend(cand[:per_class_limit])
    panels: list[dict[str, Any]] = []
    for i in picked:
        sid = str(ids[i])
        rec = manifest_by_id.get(sid)
        if rec is None:
            continue
        try:
            img = load_image(paths.native_path(paths.scut_root()) / rec.path)
        except Exception:
            continue
        roi = roi_map.get(rec.camera_id)
        crop = resolve_view_crops(img, roi, "R1")["roi"]
        rgb = _to_rgb_u8(crop)
        fig, ax = plt.subplots(figsize=(4, 4.4))
        ax.imshow(rgb)
        ax.set_title(
            f"{sid[:14]}… true={FOUR[int(y[i])]} pred={FOUR[int(pred[i])]} p={probs[i].max():.2f}",
            fontsize=8,
        )
        ax.axis("off")
        fname = f"seed{seed}_{sid[:10].replace(' ', '_')}_true{int(y[i])}_pred{int(pred[i])}.png"
        fname = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in fname)
        fig.tight_layout()
        fig.savefig(GALLERY_DIR / fname, dpi=90)
        plt.close(fig)
        panels.append(
            {
                "sample_id": sid,
                "true_label": FOUR[int(y[i])],
                "pred_label": FOUR[int(pred[i])],
                "confidence": round(float(probs[i].max()), 4),
                "error_count_across_seeds": int(stability[sid]["error_count"]),
                "file": fname,
            }
        )
    # 汇总网格（只画 4x4 的类别格子）
    return {"seed": seed, "panels": panels, "n_panels": len(panels)}


def _logits_by_pair(seeds: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """主要混淆对的 logits / 特征距离（跨五 Seed 汇总）。"""
    # 以 seed42 为准挑选混淆对（按错误计数）
    s = seeds[42]
    y = s["y"]
    pred = s["pred"]
    pairs: Counter[tuple[int, int]] = Counter()
    for t, p in zip(y.tolist(), pred.tolist(), strict=True):
        if t != p:
            pairs[(t, p)] += 1
    out: dict[str, Any] = {}
    feats = s.get("features")
    for (t, p), cnt in pairs.most_common(6):
        rec: dict[str, Any] = {
            "true": FOUR[t],
            "pred": FOUR[p],
            "seed42_count": int(cnt),
            "per_seed": {},
        }
        for seed, sd in seeds.items():
            m = (sd["y"] == t) & (sd["pred"] == p)
            rec["per_seed"][str(seed)] = int(m.sum())
        # logits 分布（真实类 vs 预测类 logit 的差值），跨 seed
        diffs = []
        for sd in seeds.values():
            m = (sd["y"] == t) & (sd["pred"] == p)
            if m.any():
                diffs.extend((sd["logits"][m, p] - sd["logits"][m, t]).tolist())
        if diffs:
            d = np.asarray(diffs)
            rec["pred_minus_true_logit"] = {
                "n": int(d.size),
                "mean": round(float(d.mean()), 4),
                "std": round(float(d.std(ddof=0)), 4),
                "min": round(float(d.min()), 4),
                "max": round(float(d.max()), 4),
            }
        # 特征距离：同 seed 内，该混淆对样本与两类中心的余弦距离（seed42）
        if feats is not None:
            z = np.asarray(feats, dtype=np.float32)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            mu_t = z[y == t].mean(axis=0)
            mu_p = z[y == p].mean(axis=0)
            mu_t = mu_t / max(float(np.linalg.norm(mu_t)), 1e-12)
            mu_p = mu_p / max(float(np.linalg.norm(mu_p)), 1e-12)
            m = (y == t) & (pred == p)
            if m.any():
                zz = z[m]
                rec["feature_distance_seed42"] = {
                    "n": int(m.sum()),
                    "mean_cos_to_true_center": round(float((zz @ mu_t).mean()), 4),
                    "mean_cos_to_pred_center": round(float((zz @ mu_p).mean()), 4),
                    "center_cosine": round(float(mu_t @ mu_p), 4),
                }
        out[f"{FOUR[t]}->{FOUR[p]}"] = rec
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="gallery 使用的 seed")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    seeds: dict[int, dict[str, Any]] = {}
    for seed in SEEDS_FINAL:
        sd = _load_seed("test", seed)
        sd["features"] = sd.get("features")
        seeds[seed] = sd
    # 所有 seed 的 sample_id 顺序应一致
    ids0 = seeds[42]["image_ids"]
    for seed, sd in seeds.items():
        if not np.array_equal(sd["image_ids"], ids0):
            raise RuntimeError(f"seed {seed} test sample 顺序与 seed42 不一致")
    y = seeds[42]["y"]
    cameras = seeds[42]["camera_ids"]
    years = seeds[42]["years"]
    quality = seeds[42]["quality_scores"]
    resolutions = seeds[42]["resolutions"]

    # 1) 逐 seed 指标与混淆矩阵
    per_class_rows: list[dict[str, Any]] = []
    seed_metrics: dict[str, Any] = {}
    for seed, sd in seeds.items():
        summ = summarize_predictions(sd["logits"], y)
        seed_metrics[str(seed)] = {
            "macro_f1": summ["macro_f1"],
            "accuracy": summ["accuracy"],
            "balanced_accuracy": summ["balanced_accuracy"],
            "macro_precision": summ["macro_precision"],
            "macro_recall": summ["macro_recall"],
            "pr_auc_macro": summ["pr_auc"]["macro"],
            "per_class": summ["per_class"],
            "pr_auc": summ["pr_auc"],
            "confusion": summ["confusion"],
            "destinations": summ["confusion_destinations"],
            "support": summ["support"],
        }
        # 混淆矩阵 CSV
        cm = confusion_matrices(y, sd["pred"])
        rows = []
        for i, tl in enumerate(FOUR):
            for j, pl in enumerate(FOUR):
                rows.append(
                    {
                        "seed": seed,
                        "true_label": tl,
                        "pred_label": pl,
                        "count": cm["counts"][i][j],
                        "row_normalized": cm["row_normalized"][i][j],
                        "col_normalized": cm["col_normalized"][i][j],
                    }
                )
        write_csv(REPORT_DIR / f"ice_type_v33_confusion_matrix_{seed}.csv", rows)
        # PNG
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, mat, title, fmt in (
            (axes[0], np.asarray(cm["counts"]), f"counts (seed {seed})", "d"),
            (axes[1], np.asarray(cm["row_normalized"]), f"row-normalized (seed {seed})", ".2f"),
        ):
            im = ax.imshow(mat, cmap="Blues")
            ax.set_xticks(range(4))
            ax.set_yticks(range(4))
            ax.set_xticklabels(FOUR)
            ax.set_yticklabels(FOUR)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(title)
            for i in range(4):
                for j in range(4):
                    v = mat[i, j]
                    txt = f"{int(v)}" if fmt == "d" else f"{v:.2f}"
                    ax.text(
                        j,
                        i,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if v > mat.max() * 0.6 else "black",
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / f"ice_type_v33_confusion_matrix_{seed}.png", dpi=110)
        plt.close(fig)
        for k in FOUR:
            pc = summ["per_class"][k]
            per_class_rows.append(
                {
                    "seed": seed,
                    "class": k,
                    "precision": pc["precision"],
                    "recall": pc["recall"],
                    "f1": pc["f1"],
                    "support": pc["support"],
                    "error_count": pc["error_count"],
                    "pr_auc": summ["pr_auc"]["per_class"][k],
                }
            )
        print(f"[P2] seed {seed} macro_f1={summ['macro_f1']}", flush=True)
    write_csv(REPORT_DIR / "ice_type_v33_per_class_metrics.csv", per_class_rows)

    # 五 seed 均值/标准差 per class
    class_summary: dict[str, Any] = {}
    for k in FOUR:
        rs = [r for r in per_class_rows if r["class"] == k]
        class_summary[k] = {
            "support": rs[0]["support"],
            "precision_mean": round(float(np.mean([r["precision"] for r in rs])), 4),
            "recall_mean": round(float(np.mean([r["recall"] for r in rs])), 4),
            "f1_mean": round(float(np.mean([r["f1"] for r in rs])), 4),
            "f1_std": round(float(np.std([r["f1"] for r in rs], ddof=1)), 4),
            "f1_per_seed": {str(r["seed"]): r["f1"] for r in rs},
            "error_count_mean": round(float(np.mean([r["error_count"] for r in rs])), 2),
            "pr_auc_mean": round(float(np.mean([r["pr_auc"] for r in rs])), 4),
        }
    # 五 seed 混淆矩阵均值
    cm_sum = np.zeros((4, 4), dtype=np.float64)
    for sd in seeds.values():
        cm_sum += np.asarray(confusion_matrices(y, sd["pred"])["counts"], dtype=np.float64)
    cm_mean = cm_sum / len(seeds)
    row_support = cm_mean.sum(axis=1, keepdims=True)
    cm_mean_row = cm_mean / np.maximum(row_support, 1)
    confusion_mean = {
        "labels": list(FOUR),
        "mean_counts": np.round(cm_mean, 2).tolist(),
        "mean_row_normalized": np.round(cm_mean_row, 4).tolist(),
        "row_support": [int(v) for v in cm_mean.sum(axis=1).tolist()],
    }
    # 主要混淆去向（五 seed 平均）
    dest_mean: dict[str, Any] = {}
    for ci, cname in enumerate(FOUR):
        per_seed_dest: dict[str, dict[str, Any]] = {}
        for seed, sd in seeds.items():
            dest = main_confusion_destinations(y, sd["pred"])[cname]
            per_seed_dest[str(seed)] = dest
        # 聚合：每类每个去向的平均计数与比例
        agg: dict[str, list[float]] = defaultdict(list)
        for d in per_seed_dest.values():
            for it in d["destinations"]:
                agg[it["to"]].append(it["rate_of_true_class"])
        dest_mean[cname] = {
            "support": int((y == ci).sum()),
            "destinations": [
                {
                    "to": k,
                    "mean_rate_of_true_class": round(float(np.mean(v)), 4),
                    "n_seeds": len(v),
                }
                for k, v in sorted(agg.items(), key=lambda kv: -float(np.mean(kv[1])))
            ],
            "per_seed": per_seed_dest,
        }

    # 2) 置信度 / margin / entropy 与错误
    conf_rel: dict[str, Any] = {}
    for seed, sd in seeds.items():
        rel = confidence_error_relation(sd["logits"], y)
        conf_rel[str(seed)] = rel

    # 3) 错误清单（每个 seed 的错误样本）
    inv_rows: list[dict[str, Any]] = []
    for seed, sd in seeds.items():
        cam_hash = np.asarray([camera_hash(c) for c in sd["camera_ids"].tolist()])
        inv_rows.extend(
            error_inventory(
                image_ids=sd["image_ids"],
                logits=sd["logits"],
                y=y,
                seed=seed,
                camera_ids=cam_hash,
                years=sd["years"],
                quality_scores=sd["quality_scores"],
                resolutions=sd["resolutions"],
            )
        )
    write_csv(REPORT_DIR / "ice_type_v33_error_inventory.csv", inv_rows)

    # 4) 多 seed 错误稳定性
    logits_by_seed = {seed: sd["logits"] for seed, sd in seeds.items()}
    cam_hash = np.asarray([camera_hash(c) for c in cameras.tolist()])
    stab_rows = error_stability(
        image_ids=ids0,
        y=y,
        logits_by_seed=logits_by_seed,
        camera_ids=cam_hash,
    )
    # 附加年份/质量/分辨率
    year_by_id = {str(ids0[i]): str(years[i]) for i in range(len(ids0))}
    q_by_id = {str(ids0[i]): round(float(quality[i]), 4) for i in range(len(ids0))}
    res_by_id = {str(ids0[i]): str(resolutions[i]) for i in range(len(ids0))}
    for r in stab_rows:
        r["year_bucket"] = year_by_id.get(r["sample_id"], "")
        r["quality_score"] = q_by_id.get(r["sample_id"], "")
        r["resolution"] = res_by_id.get(r["sample_id"], "")
    write_csv(REPORT_DIR / "ice_type_v33_error_stability.csv", stab_rows)
    stability_by_id = {r["sample_id"]: r for r in stab_rows}

    # 5) 稳定错 / 不稳定错 / 高置信错 / 边界样本统计
    n = len(y)
    stable_err = [r for r in stab_rows if r["stable_error"] == 1]
    unstable_err = [r for r in stab_rows if r["seed_unstable_error"] == 1]
    stable_correct = [r for r in stab_rows if r["stable_correct"] == 1]
    err_at_least_1 = [r for r in stab_rows if r["error_count"] >= 1]
    # 高置信错误：以 seed42 的 confidence 中位数为界
    cf42 = seeds[42]["probs"].max(axis=1)
    conf_med = float(np.median(cf42))
    [r for r in stab_rows if r["error_count"] > 0 and r["margin_mean"] >= 0]
    high_conf_errors_seed42 = [
        r
        for i, r in enumerate(stab_rows)
        if int(seeds[42]["pred"][i]) != int(y[i]) and float(cf42[i]) >= conf_med
    ]
    stability_summary = {
        "n_test": n,
        "n_seeds": len(seeds),
        "n_always_correct": len(stable_correct),
        "n_always_wrong": len(stable_err),
        "n_seed_unstable_error": len(unstable_err),
        "n_error_at_least_once": len(err_at_least_1),
        "always_wrong_rate_of_test": round(len(stable_err) / n, 4),
        "always_wrong_share_of_any_error": round(len(stable_err) / max(len(err_at_least_1), 1), 4),
        "confidence_median_seed42": round(conf_med, 4),
        "high_conf_error_count_seed42": len(high_conf_errors_seed42),
        "always_wrong_by_true_label": dict(Counter(r["true_label"] for r in stable_err)),
        "always_wrong_by_consensus_pred": dict(Counter(r["consensus_pred"] for r in stable_err)),
        "unstable_by_true_label": dict(Counter(r["true_label"] for r in unstable_err)),
    }

    # 6) 正确 vs 错误：类别 / Camera / 年份 / 质量分桶（以 seed42 为准，并汇总五 seed 错误率）
    # 五 seed 平均样本级错误率
    err_rate = np.asarray([r["error_rate_across_seeds"] for r in stab_rows], dtype=np.float64)
    by_class: dict[str, Any] = {}
    for ci, c in enumerate(FOUR):
        m = y == ci
        by_class[c] = {
            "support": int(m.sum()),
            "mean_error_rate_across_seeds": round(float(err_rate[m].mean()), 4),
            "always_wrong": int(
                sum(1 for i in np.where(m)[0] if stability_by_id[str(ids0[i])]["stable_error"] == 1)
            ),
            "seed42_correct": int((seeds[42]["pred"][m] == y[m]).sum()),
            "seed42_wrong": int((seeds[42]["pred"][m] != y[m]).sum()),
        }
    by_camera: dict[str, Any] = {}
    for c in sorted(set(cameras.tolist())):
        m = cameras == c
        by_camera[camera_hash(c)] = {
            "n": int(m.sum()),
            "mean_error_rate_across_seeds": round(float(err_rate[m].mean()), 4),
            "seed42_accuracy": round(float((seeds[42]["pred"][m] == y[m]).mean()), 4),
            "always_wrong": int(
                sum(1 for i in np.where(m)[0] if stability_by_id[str(ids0[i])]["stable_error"] == 1)
            ),
        }
    by_year: dict[str, Any] = {}
    for yr in sorted(set(years.tolist())):
        m = years == yr
        by_year[yr] = {
            "n": int(m.sum()),
            "mean_error_rate_across_seeds": round(float(err_rate[m].mean()), 4),
            "seed42_accuracy": round(float((seeds[42]["pred"][m] == y[m]).mean()), 4),
        }
    qb = _quality_buckets(quality)
    by_quality: dict[str, Any] = {}
    for b in sorted(set(qb.tolist())):
        m = qb == b
        by_quality[b] = {
            "n": int(m.sum()),
            "mean_error_rate_across_seeds": round(float(err_rate[m].mean()), 4),
            "seed42_accuracy": round(float((seeds[42]["pred"][m] == y[m]).mean()), 4),
        }
    by_resolution: dict[str, Any] = {}
    for rv in sorted(set(resolutions.tolist())):
        m = resolutions == rv
        if int(m.sum()) < 5:
            continue
        by_resolution[rv] = {
            "n": int(m.sum()),
            "mean_error_rate_across_seeds": round(float(err_rate[m].mean()), 4),
            "seed42_accuracy": round(float((seeds[42]["pred"][m] == y[m]).mean()), 4),
        }

    # 7) 主要混淆对的 logits / 特征距离
    pair_diag = _logits_by_pair(seeds)

    # 8) 特征几何（整体，seed42 读出特征）
    feat = seeds[42].get("features")
    geometry = None
    if feat is not None:
        geometry = embedding_geometry(feat, y, cameras, years=years)

    # 8.5) P2.3 每个主要混淆对的实验假设记录
    pair_hypotheses: list[dict[str, Any]] = []
    pair_diag = pair_diag
    att_summary_p2 = REPORT_DIR / "ice_type_v33_attention_summary.csv"
    att_by_true_pred: dict[tuple[str, str], dict[str, float]] = {}
    if att_summary_p2.exists():
        import csv as _csv

        att_rows = list(_csv.DictReader(att_summary_p2.open(encoding="utf-8")))
        s42_att = [r for r in att_rows if r["seed"] == "42"]
        for tl in FOUR:
            for pl in FOUR:
                if tl == pl:
                    continue
                sub = [r for r in s42_att if r["true_label"] == tl and r["pred_label"] == pl]
                if sub:
                    att_by_true_pred[(tl, pl)] = {
                        "n": len(sub),
                        "entropy_mean": round(
                            float(np.mean([float(r["entropy_mean_layers"]) for r in sub])), 4
                        ),
                        "topk20_mass_mean": round(
                            float(np.mean([float(r["topk20_mass_mean_layers"]) for r in sub])), 4
                        ),
                        "mass_in_roi_mean": round(
                            float(np.mean([float(r["mass_in_roi"]) for r in sub])), 4
                        ),
                        "mass_outside_roi_mean": round(
                            float(np.mean([float(r["mass_outside_roi"]) for r in sub])), 4
                        ),
                    }
    for key, d in pair_diag.items():
        tl, pl = key.split("->")
        # 相关 Camera：在该混淆对错误中出现的 Camera 的类覆盖（Test）
        m_pair = (y == FOUR.index(tl)) & (seeds[42]["pred"] == FOUR.index(pl))
        cam_counts = Counter(seeds[42]["camera_ids"][m_pair].tolist())
        top_cams = []
        for cam, cnt in cam_counts.most_common(5):
            m_cam = seeds[42]["camera_ids"] == cam
            top_cams.append(
                {
                    "camera_id_hash": camera_hash(str(cam)),
                    "pair_error_count": int(cnt),
                    "camera_test_total": int(m_cam.sum()),
                    "camera_class_distribution": {
                        FOUR[k]: int((y[m_cam] == k).sum()) for k in range(4)
                    },
                }
            )
        # 置信度分布
        confs = [float(seeds[42]["probs"][i].max()) for i in np.where(m_pair)[0]]
        # 五 seed 平均方向比例
        rates = []
        for sd in seeds.values():
            mt = sd["y"] == FOUR.index(tl)
            mp = (sd["y"] == FOUR.index(tl)) & (sd["pred"] == FOUR.index(pl))
            rates.append(float(mp.sum() / max(int(mt.sum()), 1)))
        rec_h = {
            "pair": key,
            "direction": f"{tl} -> {pl}",
            "mean_rate_of_true_class_across_seeds": round(float(np.mean(rates)), 4),
            "seed42_count": int(d["seed42_count"]),
            "per_seed_counts": d["per_seed"],
            "related_cameras": top_cams,
            "attention_summary_seed42": att_by_true_pred.get((tl, pl)),
            "feature_distance": d.get("feature_distance_seed42"),
            "logit_diff_summary": d.get("pred_minus_true_logit"),
            "confidence_distribution_seed42": {
                "mean": round(float(np.mean(confs)), 4) if confs else None,
                "median": round(float(np.median(confs)), 4) if confs else None,
                "min": round(float(min(confs)), 4) if confs else None,
                "max": round(float(max(confs)), 4) if confs else None,
            },
            "candidate_explanations_supported": [
                "高注意力 patch 上的特征在类间中心余弦距离小（两类中心 cos 接近 1），类间决策边界接近（统计事实）",
                "错误方向在该类主要去向中占比高，且部分错误在 Camera 内集中（计数见 related_cameras）",
            ],
            "explanations_not_supported": [
                "不能据此断言某类覆冰的物理形态导致错误（未经人工物理复核）",
                "不能把混淆方向差异直接归因于类别频数偏置（需损失消融验证，见 P5/P7）",
                "不能由 Attention 位置直接证明模型在利用错误捷径（遮挡只作行为诊断）",
            ],
        }
        pair_hypotheses.append(rec_h)
    write_json(REPORT_DIR / "ice_type_v33_p2_hypothesis_records.json", pair_hypotheses)
    write_csv(
        REPORT_DIR / "ice_type_v33_p2_hypothesis_records.csv",
        [
            {
                "pair": h["pair"],
                "mean_rate_of_true_class": h["mean_rate_of_true_class_across_seeds"],
                "seed42_count": h["seed42_count"],
                "top_camera_hash": h["related_cameras"][0]["camera_id_hash"]
                if h["related_cameras"]
                else "",
                "top_camera_pair_errors": h["related_cameras"][0]["pair_error_count"]
                if h["related_cameras"]
                else 0,
                "attention_entropy_mean": (h["attention_summary_seed42"] or {}).get("entropy_mean"),
                "attention_mass_outside_roi": (h["attention_summary_seed42"] or {}).get(
                    "mass_outside_roi_mean"
                ),
                "center_cosine": (h["feature_distance"] or {}).get("center_cosine"),
                "confidence_mean": h["confidence_distribution_seed42"]["mean"],
                "confidence_median": h["confidence_distribution_seed42"]["median"],
            }
            for h in pair_hypotheses
        ],
    )
    # 保存 hypothesis records 供报告引用

    # 9) 错误样本可视化网格
    manifest = load_manifest(MANIFEST_MONITOR)
    manifest_by_id = {r.image_id: r for r in manifest}
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    gallery = _gallery(
        seeds=seeds,
        stability=stability_by_id,
        manifest_by_id=manifest_by_id,
        roi_map=roi_map,
        seed=args.seed,
    )

    # 保存 P2 metrics JSON
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "protocol": "monitor_holdout",
            "split": "test",
            "n_test": n,
            "seeds": list(SEEDS_FINAL),
            "classes": list(FOUR),
            "test_is_development_holdout": True,
        },
        "seed_metrics": seed_metrics,
        "class_summary": class_summary,
        "confusion_mean": confusion_mean,
        "confusion_destinations_mean": dest_mean,
        "confidence_error_relation": conf_rel,
        "stability_summary": stability_summary,
        "error_rate_by_class": by_class,
        "error_rate_by_camera": by_camera,
        "error_rate_by_year": by_year,
        "error_rate_by_quality_bucket": by_quality,
        "error_rate_by_resolution": by_resolution,
        "confusion_pair_diagnostics": pair_diag,
        "hypothesis_records": pair_hypotheses,
        "embedding_geometry_seed42": geometry,
        "gallery": gallery,
        "n_error_rows": len(inv_rows),
        "n_stability_rows": len(stab_rows),
    }
    write_json(REPORT_DIR / "ice_type_v33_p2_metrics.json", payload)
    write_json(REPORT_DIR / "ice_type_v33_p2_confusion_pairs.json", pair_diag)

    # 10) P2 报告
    lines: list[str] = []
    lines.append("# PLAN V3.3 P2：基于错误的四分类诊断\n")
    lines.append(
        f"> 生成时间：{payload['generated_at']}；commit `{payload['git_commit']}`；Monitor-Holdout Test n={n}（重复观测过的开发性 Holdout）\n"
    )
    lines.append(
        "> 研究阶段结论，不是生产准入；`severity.ice_type.mode` 保持 `none_rule`/shadow。\n"
    )
    lines.append("## 1. 五 Seed 总体指标（Test）\n")
    f1s = [seed_metrics[str(s)]["macro_f1"] for s in SEEDS_FINAL]
    accs = [seed_metrics[str(s)]["accuracy"] for s in SEEDS_FINAL]
    lines.append(
        f"- Macro-F1：{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}；Accuracy：{np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f}"
    )
    lines.append("| seed | Macro-F1 | Accuracy | BalancedAcc | MacroP | MacroR | PR-AUC macro |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS_FINAL:
        m = seed_metrics[str(s)]
        lines.append(
            f"| {s} | {m['macro_f1']} | {m['accuracy']} | {m['balanced_accuracy']} | {m['macro_precision']} | {m['macro_recall']} | {m['pr_auc_macro']} |"
        )
    lines.append("\n## 2. 逐类指标（五 Seed 均值 ± 标准差）\n")
    lines.append(
        "| 类别 | support | Precision | Recall | F1 | F1 std | 错误数(seed均值) | PR-AUC |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in FOUR:
        cs = class_summary[c]
        lines.append(
            f"| {c} | {cs['support']} | {cs['precision_mean']} | {cs['recall_mean']} | {cs['f1_mean']} | {cs['f1_std']} | {cs['error_count_mean']} | {cs['pr_auc_mean']} |"
        )
    lines.append("\n## 3. 五 Seed 平均混淆矩阵\n")
    lines.append("行 = 真实标签，列 = 预测标签；括号内为行归一化。\n")
    lines.append("| true\\pred | " + " | ".join(FOUR) + " | support |")
    lines.append("|---|" + "---|" * 4 + "---:|")
    for i, tl in enumerate(FOUR):
        cells = []
        for j in range(4):
            cells.append(f"{cm_mean[i, j]:.1f} ({cm_mean_row[i, j]:.2f})")
        lines.append(f"| {tl} | " + " | ".join(cells) + f" | {confusion_mean['row_support'][i]} |")
    lines.append("\n### 3.1 每类主要混淆去向（五 Seed 平均，按真实类比例）\n")
    for c in FOUR:
        ds = dest_mean[c]["destinations"]
        txt = "；".join(f"{d['to']} {d['mean_rate_of_true_class']:.4f}" for d in ds[:3])
        lines.append(
            f"- **{c}**（support {dest_mean[c]['support']}，五 seed 平均错误率 {by_class[c]['mean_error_rate_across_seeds']:.4f}）：{txt or '无错误'}"
        )
    lines.append("\n## 4. 置信度 / margin / entropy 与错误\n")
    for s in (42, 43, 44, 45, 46):
        r = conf_rel[str(s)]
        lines.append(
            f"- seed {s}: error_rate={r['error_rate']}, high_conf_error_count={r['high_confidence_error_count']} (rate {r['high_confidence_error_rate']}), low_conf_error_count={r['low_confidence_error_count']} (rate {r['low_confidence_error_rate']})"
        )
    lines.append(
        "\n（高/低置信以每个 seed 自身的 confidence 中位数为界；逐箱明细见 `ice_type_v33_p2_metrics.json` 的 `confidence_error_relation`。）"
    )
    lines.append("\n## 5. 多 Seed 错误稳定性\n")
    ss = stability_summary
    lines.append(
        f"- Test n={ss['n_test']}；五 Seed 全对 {ss['n_always_correct']}，五 Seed 全错（稳定错）{ss['n_always_wrong']}，至少错一次 {ss['n_error_at_least_once']}，Seed 不稳定错 {ss['n_seed_unstable_error']}"
    )
    lines.append(
        f"- 稳定错占 Test 比例 {ss['always_wrong_rate_of_test']:.4f}；占至少错一次样本的 {ss['always_wrong_share_of_any_error']:.4f}"
    )
    lines.append(
        f"- 稳定错按真实类别：{ss['always_wrong_by_true_label']}；按五 Seed 共识预测：{ss['always_wrong_by_consensus_pred']}"
    )
    lines.append(f"- Seed 不稳定错按真实类别：{ss['unstable_by_true_label']}")
    lines.append(
        f"- seed42 confidence 中位数 {ss['confidence_median_seed42']}；seed42 高置信错误数 {ss['high_conf_error_count_seed42']}"
    )
    lines.append("\n## 6. 按类别 / Camera / 年份 / 质量 / 分辨率\n")
    lines.append("| 维度 | 分组 | n | 五 Seed 平均错误率 | seed42 accuracy | 稳定错数 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for c in FOUR:
        b = by_class[c]
        lines.append(
            f"| class | {c} | {b['support']} | {b['mean_error_rate_across_seeds']} | {1 - b['seed42_wrong'] / max(b['support'], 1):.4f} | {b['always_wrong']} |"
        )
    for cam, b in sorted(by_camera.items(), key=lambda kv: -kv[1]["mean_error_rate_across_seeds"])[
        :10
    ]:
        lines.append(
            f"| camera(worst10) | {cam} | {b['n']} | {b['mean_error_rate_across_seeds']} | {b['seed42_accuracy']} | {b['always_wrong']} |"
        )
    for yr, b in by_year.items():
        lines.append(
            f"| year | {yr} | {b['n']} | {b['mean_error_rate_across_seeds']} | {b['seed42_accuracy']} | - |"
        )
    for bkt, b in by_quality.items():
        lines.append(
            f"| quality | {bkt} | {b['n']} | {b['mean_error_rate_across_seeds']} | {b['seed42_accuracy']} | - |"
        )
    for rv, b in by_resolution.items():
        lines.append(
            f"| resolution | {rv} | {b['n']} | {b['mean_error_rate_across_seeds']} | {b['seed42_accuracy']} | - |"
        )
    lines.append("\n## 7. 主要混淆对的 logits 与特征距离\n")
    for name, d in pair_diag.items():
        lm = d.get("pred_minus_true_logit")
        fd = d.get("feature_distance_seed42")
        lines.append(
            f"- **{name}**：seed42 错误 {d['seed42_count']}（per-seed {d['per_seed']}）"
            + (f"；pred−true logit 均值 {lm['mean']} ± {lm['std']}（n={lm['n']}）" if lm else "")
            + (
                f"；错误样本到真类中心 cos {fd['mean_cos_to_true_center']}，到预测类中心 cos {fd['mean_cos_to_pred_center']}，两类中心 cos {fd['center_cosine']}"
                if fd
                else ""
            )
        )
    lines.append("\n## 8.0 P2.3 主要混淆对的实验假设记录\n")
    for h in pair_hypotheses:
        att = h.get("attention_summary_seed42") or {}
        fd = h.get("feature_distance") or {}
        lines.append(
            f"- **{h['pair']}**：五 Seed 平均占真实类比例 {h['mean_rate_of_true_class_across_seeds']}，seed42 计数 {h['seed42_count']}；"
            f"注意力（seed42）熵 {att.get('entropy_mean', 'n/a')}、ROI 外质量 {att.get('mass_outside_roi_mean', 'n/a')}；"
            f"两类中心 cos {fd.get('center_cosine', 'n/a')}；置信度均值/中位数 {h['confidence_distribution_seed42']['mean']}/{h['confidence_distribution_seed42']['median']}。"
            "（相关 Camera 覆盖、支持/不支持解释见 `ice_type_v33_p2_hypothesis_records.json`。）"
        )
    lines.append("\n## 8. 错误样本可视化\n")
    lines.append(
        f"- `artifacts/reports/ice_type_v33_error_gallery/`（本地研究环境，共 {gallery['n_panels']} 张，按稳定错误优先、置信度降序，每类最多 4 张）。"
        "报告与公开文档不复制客户原图；面板文件名与 sample_id 仅用于本地复核。"
    )
    lines.append("\n## 9. 证据边界与解释限制\n")
    lines.append("- 以上均为统计相关；不得把混淆去向写成“某类覆冰的物理形态导致错误”。")
    lines.append("- 稳定错更可能存在系统性特征/类别边界问题；Seed 波动错更可能受训练随机性影响。")
    lines.append("- 低支持 Camera/类别组合的指标不稳定，已保留计数与分母。")
    lines.append("- 不依赖人工重标或 VLM 解释标签；所有错误来自保存的 logits。")
    lines.append("\n## 10. 复现命令\n")
    lines.append(
        "```bash\ncd grid-ice-vision\n.venv/bin/python scripts/reproduce_v33_c1.py\n.venv/bin/python scripts/analyze_v33_errors.py\n```"
    )
    (REPORT_DIR / "ice_type_v33_p2_error_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        f"[P2] done in {time.perf_counter() - t0:.1f}s; n_test={n}, errors(seed42)={len(inv_rows) // len(SEEDS_FINAL)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
