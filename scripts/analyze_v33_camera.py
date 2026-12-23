# ruff: noqa: E501
"""PLAN V3.3 P4：Camera×Class 覆盖、域偏移与特征几何诊断。

对正式 Train/Val/Test 分别生成 Camera×Class 交叉表（覆盖、熵、Cramér's V），
构建仅在 Train 上制定规则的 shared-support camera subset（Test 只应用同一规则），
用冻结 C1 读出特征做特征几何（类内/类间/跨 Camera 距离、类中心混淆、silhouette），
并训练轻量诊断 probe（embedding → ice_type；embedding → Camera），
最后逐 Seed 汇总 Camera-level 指标。

产出（artifacts/reports/）：
- ice_type_v33_camera_class_coverage.csv
- ice_type_v33_camera_entropy.json
- ice_type_v33_shared_support_manifest_local.json（本地，不入 Git）
- ice_type_v33_embedding_geometry.csv
- ice_type_v33_camera_metrics_by_seed.csv
- ice_type_v33_camera_probe.json
- ice_type_v33_p4_domain_diagnostics.md

用法：
    python scripts/analyze_v33_camera.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.evaluation.ice_type_error_analysis import (
    CLASSES,
    camera_class_coverage,
    camera_summary,
    embedding_geometry,
    geometry_by_subset,
    per_camera_metrics,
    shared_support_cameras,
    subset_mask,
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
SS_MIN_PER_CLASS = 2


def _load_split_records() -> dict[str, list[dict[str, Any]]]:
    recs = load_manifest(MANIFEST_MONITOR)
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in recs:
        lab = r.labels or {}
        if bool(lab.get("noise_candidate", False)):
            continue
        if str(lab.get("ice_type")) not in FOUR:
            continue
        out.setdefault(r.split, []).append(
            {
                "image_id": r.image_id,
                "camera_id": r.camera_id,
                "label": FOUR.index(str(lab.get("ice_type"))),
                "year": r.weather_event_id,
            }
        )
    return out


def _load_pred(split: str, seed: int) -> dict[str, Any]:
    p = PREDICTION_DIR / f"c1_seed{seed}_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"缺少 P1 预测 {p}")
    with np.load(p, allow_pickle=False) as z:
        return {
            "image_ids": np.asarray(z["image_ids"]).astype(str),
            "y": np.asarray(z["y"], dtype=np.int64),
            "logits": np.asarray(z["logits"], dtype=np.float32),
            "pred": np.asarray(z["pred"], dtype=np.int64),
            "camera_ids": np.asarray(z["camera_ids"]).astype(str),
            "years": np.asarray(z["years"]).astype(str),
            "features": np.asarray(z["features"], dtype=np.float32)
            if "features" in z.files
            else None,
        }


def _probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int = 42,
    max_iter: int = 500,
) -> dict[str, Any]:
    """轻量线性诊断 probe（LogisticRegression，L2）；按 train 标准化。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler()
    xtr = sc.fit_transform(x_train)
    xte = sc.transform(x_test)
    uniq = np.unique(y_train)
    if len(uniq) < 2:
        return {"n_train": len(y_train), "n_test": len(y_test), "note": "单类别，无法训练 probe"}
    # 把 train 中出现的标签重映射到 0..K-1（test 中未出现的标签单独计数）
    mapping = {int(v): i for i, v in enumerate(uniq.tolist())}
    ytr_enc = np.asarray([mapping[int(v)] for v in y_train.tolist()], dtype=np.int64)
    in_train = np.asarray([int(v) in mapping for v in y_test.tolist()], dtype=bool)
    yte_enc = np.asarray([mapping.get(int(v), -1) for v in y_test.tolist()], dtype=np.int64)
    clf = LogisticRegression(max_iter=max_iter, C=1.0, random_state=seed, n_jobs=None)
    clf.fit(xtr, ytr_enc)
    pred = clf.predict(xte)
    out: dict[str, Any] = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_test_in_train_classes": int(in_train.sum()),
        "n_test_unseen_classes": int((~in_train).sum()),
        "n_classes_train": len(uniq),
        "n_classes_test": len(np.unique(y_test)),
        "accuracy_all_test": round(float((pred == yte_enc).mean()), 4),
        "accuracy_seen_classes": round(float((pred[in_train] == yte_enc[in_train]).mean()), 4)
        if in_train.any()
        else None,
        "macro_f1_seen_classes": round(
            float(macro_f1(pred[in_train], yte_enc[in_train], len(uniq))), 4
        )
        if in_train.any()
        else None,
        "majority_baseline_accuracy": round(
            float((yte_enc == np.bincount(ytr_enc).argmax()).mean()), 4
        ),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-per-class", type=int, default=SS_MIN_PER_CLASS)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    by_split = _load_split_records()
    # ---------------- P4.1 覆盖矩阵 ----------------
    coverage_rows: list[dict[str, Any]] = []
    coverage_payload: dict[str, Any] = {}
    entropy_payload: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        recs = by_split[split]
        y = np.asarray([r["label"] for r in recs], dtype=np.int64)
        cams = np.asarray([r["camera_id"] for r in recs])
        cov = camera_class_coverage(y, cams)
        coverage_payload[split] = cov
        entropy_payload[split] = {
            "n_samples": cov["n_samples"],
            "n_cameras": cov["n_cameras"],
            "entropy": cov["entropy"],
            "cramers_v": cov["cramers_v"],
            "cameras_by_n_classes_present": cov["cameras_by_n_classes_present"],
            "per_class_cameras": cov["per_class_cameras"],
        }
        for pc in cov["per_camera"]:
            row = {
                "split": split,
                "camera_id_hash": pc["camera_id_hash"],
                "n": pc["n"],
                "n_classes_present": pc["n_classes_present"],
                "class_entropy": pc["class_entropy"],
            }
            for cls in FOUR:
                row[f"n_{cls}"] = pc["class_counts"][cls]
            coverage_rows.append(row)
        print(
            f"[P4] {split}: n={cov['n_samples']} cams={cov['n_cameras']} "
            f"H(Y|C)={cov['entropy']['H_Y_given_C']} V={cov['cramers_v']['v']} "
            f"V_bc={cov['cramers_v']['v_bias_corrected']}",
            flush=True,
        )
    write_csv(REPORT_DIR / "ice_type_v33_camera_class_coverage.csv", coverage_rows)
    write_json(REPORT_DIR / "ice_type_v33_camera_entropy.json", entropy_payload)

    # ---------------- P4.2 shared-support subset（规则只在 Train 制定） ----------------
    # 注意：正式 split 按 Camera 分组，Train 的 Camera 不会出现在 Val/Test。
    # 因此「规则」是支持量阈值（每 Camera 每类至少 k 个样本），在 Train 上选定 k，
    # Val/Test 只应用同一阈值（不按 Camera 身份挑选），并如实报告可用覆盖情况。
    tr = by_split["train"]
    y_tr = np.asarray([r["label"] for r in tr], dtype=np.int64)
    cams_tr = np.asarray([r["camera_id"] for r in tr])
    shared_cams_train = shared_support_cameras(y_tr, cams_tr, min_per_class=args.min_per_class)
    shared_hashed = sorted(camera_hash(c) for c in shared_cams_train)
    subset_report: dict[str, Any] = {
        "rule": (
            f"Camera 每类至少 {args.min_per_class} 个样本（四类齐全）；阈值在 Train 上选定，"
            "Val/Test 只应用同一阈值（正式 split 按 Camera 分组，Train 的 Camera 不出现在 Val/Test）"
        ),
        "min_per_class": args.min_per_class,
        "train_cameras_selected": len(shared_cams_train),
        "train_camera_ids_hash": shared_hashed,
        "by_split": {},
    }
    per_split_keep: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        recs = by_split[split]
        y = np.asarray([r["label"] for r in recs], dtype=np.int64)
        cams = np.asarray([r["camera_id"] for r in recs])
        keep = set(shared_support_cameras(y, cams, min_per_class=args.min_per_class))
        per_split_keep[split] = keep
        m = subset_mask(cams, keep)
        subset_report["by_split"][split] = {
            "n_samples": int(m.sum()),
            "n_cameras_present": len(keep),
            "n_cameras_with_samples": len(set(cams[m].tolist())),
            "camera_ids_hash": sorted(camera_hash(c) for c in keep),
            "label_distribution": {FOUR[c]: int((y[m] == c).sum()) for c in range(4)},
        }
    # 本地 manifest（不入 Git；不改正式 Manifest）
    local_rows = []
    for split in ("train", "val", "test"):
        for r in by_split[split]:
            if r["camera_id"] in per_split_keep[split]:
                local_rows.append(
                    {
                        "split": split,
                        "image_id": r["image_id"],
                        "camera_id": r["camera_id"],
                        "label": FOUR[r["label"]],
                        "year": r["year"],
                    }
                )
    write_json(REPORT_DIR / "ice_type_v33_shared_support_manifest_local.json", subset_report)
    write_csv(REPORT_DIR / "ice_type_v33_shared_support_rows_local.csv", local_rows)

    # ---------------- P4.3 特征几何（seed42 读出特征；train/val/test + shared-support） ----------------
    geom_rows: list[dict[str, Any]] = []
    geom_payload: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        d = _load_pred(split, 42)
        if d["features"] is None:
            raise RuntimeError("P1 预测缺少 features；请用当前 reproduce_v33_c1.py 重新生成")
        y = d["y"]
        cams = d["camera_ids"]
        g = embedding_geometry(d["features"], y, cams, years=d["years"])
        geom_payload[split] = g
        for scope, m in (
            ("all", np.ones(len(y), dtype=bool)),
            ("shared_support", subset_mask(cams, per_split_keep[split])),
        ):
            if int(m.sum()) == 0:
                continue
            gy = y[m]
            gc = cams[m]
            gf = d["features"][m]
            gs = embedding_geometry(gf, gy, gc)
            geom_rows.append(
                {
                    "split": split,
                    "scope": scope,
                    "n_samples": gs["n_samples"],
                    "n_sampled_for_pairs": gs["n_sampled_for_pairs"],
                    "same_class_mean_cos": gs["same_class"]["mean_cosine"],
                    "different_class_mean_cos": gs["different_class"]["mean_cosine"],
                    "same_class_cross_camera_mean_cos": gs["same_class_cross_camera"][
                        "mean_cosine"
                    ],
                    "same_class_same_camera_mean_cos": gs["same_class_same_camera"]["mean_cosine"],
                    "same_camera_diff_class_mean_cos": gs["same_camera_different_class"][
                        "mean_cosine"
                    ],
                    "silhouette_cosine": gs["silhouette_cosine"],
                    "nearest_centroid_accuracy": gs["nearest_centroid_accuracy"],
                }
            )
            for cls in FOUR:
                pc = gs["per_class"][cls]
                geom_rows.append(
                    {
                        "split": split,
                        "scope": scope,
                        "class": cls,
                        "n_samples": pc["n"],
                        "within_class_mean_cos": pc["within_class_mean_cosine"],
                        "within_class_std_cos": pc["within_class_std_cosine"],
                        "centroid_norm": pc["centroid_norm"],
                        "nearest_centroid_recall": pc["nearest_centroid_recall"],
                    }
                )
    write_csv(REPORT_DIR / "ice_type_v33_embedding_geometry.csv", geom_rows)
    # 分层（按类别/Camera/年份）的几何结果也写入 JSON
    geom_payload["shared_support_test"] = geometry_by_subset(
        _load_pred("test", 42)["features"],
        _load_pred("test", 42)["y"],
        _load_pred("test", 42)["camera_ids"],
        per_split_keep["test"],
    )
    write_json(REPORT_DIR / "ice_type_v33_embedding_geometry.json", geom_payload)

    # ---------------- P4.3 诊断 probe（embedding → ice_type；embedding → Camera） ----------------
    d_tr = _load_pred("train", 42)
    d_te = _load_pred("test", 42)
    probes: dict[str, Any] = {
        "ice_type_probe_train_to_test": _probe(
            d_tr["features"], d_tr["y"], d_te["features"], d_te["y"]
        ),
        "camera_probe_within_train": _camera_probe_within(
            d_tr["features"], d_tr["camera_ids"], seed=42
        ),
        "camera_probe_within_test": _camera_probe_within(
            d_te["features"], d_te["camera_ids"], seed=42
        ),
        "note": (
            "Train 与 Test 的 Camera 完全不重叠（split 按 Camera 分组），因此 Camera probe 只能在"
            "同一 split 内按样本随机拆分（同一 Camera 的样本同时出现在 probe 训练与测试），"
            "衡量 embedding 是否含 Camera 可辨识信息；Camera 可预测性不等于该信息一定有害，"
            "需结合分类错误与 shared-support 条件分析。"
        ),
    }
    write_json(REPORT_DIR / "ice_type_v33_camera_probe.json", probes)

    # ---------------- P4.4 逐 Seed Camera-level 指标 ----------------
    cam_metric_rows: list[dict[str, Any]] = []
    cam_summary: dict[str, Any] = {}
    for seed in SEEDS_FINAL:
        d = _load_pred("test", seed)
        y = d["y"]
        pred = d["pred"]
        cams = d["camera_ids"]
        rows = per_camera_metrics(y, pred, cams, min_samples=5)
        for r in rows:
            row = dict(r)
            row["seed"] = int(seed)
            cam_metric_rows.append(row)
        # Camera 级整体 Macro-F1 的 group bootstrap CI（重采样单位 Camera）
        from grid_ice_vision.evaluation.group_bootstrap import macro_f1_group_ci

        cam_summary[str(seed)] = {
            "camera_level_macro_f1_group_ci": macro_f1_group_ci(
                pred, y, [str(c) for c in cams.tolist()], n_classes=4, n_resamples=2000, seed=seed
            ),
            "all": camera_summary(rows, min_samples=5, worst_k=10),
            "shared_support": camera_summary(
                [
                    r
                    for r in rows
                    if r["camera_id_hash"] in {camera_hash(c) for c in per_split_keep["test"]}
                ],
                min_samples=5,
                worst_k=10,
            ),
        }
    write_csv(REPORT_DIR / "ice_type_v33_camera_metrics_by_seed.csv", cam_metric_rows)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "split": "test",
            "seeds": list(SEEDS_FINAL),
            "min_samples_per_camera": 5,
            "shared_support_rule": subset_report["rule"],
            "note": "Test 是重复观测过的开发性 Holdout；Camera×Class 覆盖只描述现有数据支持，不是泛化证明",
        },
        "coverage": {
            split: {
                "n_samples": coverage_payload[split]["n_samples"],
                "n_cameras": coverage_payload[split]["n_cameras"],
                "entropy": coverage_payload[split]["entropy"],
                "cramers_v": coverage_payload[split]["cramers_v"],
                "per_class_cameras": coverage_payload[split]["per_class_cameras"],
                "cameras_by_n_classes_present": coverage_payload[split][
                    "cameras_by_n_classes_present"
                ],
            }
            for split in ("train", "val", "test")
        },
        "shared_support": subset_report,
        "camera_metrics_by_seed": cam_summary,
        "probes": probes,
        "geometry_summary": {
            split: {
                "n_samples": geom_payload[split]["n_samples"],
                "same_class_mean_cos": geom_payload[split]["same_class"]["mean_cosine"],
                "different_class_mean_cos": geom_payload[split]["different_class"]["mean_cosine"],
                "same_class_cross_camera_mean_cos": geom_payload[split]["same_class_cross_camera"][
                    "mean_cosine"
                ],
                "silhouette_cosine": geom_payload[split]["silhouette_cosine"],
                "nearest_centroid_accuracy": geom_payload[split]["nearest_centroid_accuracy"],
            }
            for split in ("train", "val", "test")
        },
    }
    write_json(REPORT_DIR / "ice_type_v33_p4_domain.json", payload)

    # ---------------- 报告 ----------------
    lines: list[str] = []
    lines.append("# PLAN V3.3 P4：Camera×Class 覆盖、域偏移与特征几何诊断\n")
    lines.append(
        f"> 生成时间：{payload['generated_at']}；commit `{payload['git_commit']}`；Seeds={list(SEEDS_FINAL)}\n"
    )
    lines.append("> 研究阶段结论，不是生产准入；本阶段先诊断，不默认训练域适应模型。\n")
    lines.append("## 1. 类别覆盖矩阵（按 split）\n")
    lines.append(
        "| split | n | cameras | H(Y|C) | H(C|Y) | Cramér's V | V 偏差校正 | all4≥2 cameras |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("train", "val", "test"):
        c = coverage_payload[split]
        lines.append(
            f"| {split} | {c['n_samples']} | {c['n_cameras']} | {c['entropy']['H_Y_given_C']} | {c['entropy']['H_C_given_Y']} | {c['cramers_v']['v']} | {c['cramers_v']['v_bias_corrected']} | {c['cameras_by_n_classes_present'].get('4', 0)} |"
        )
    lines.append("\n每类覆盖的 Camera 数（Train / Val / Test）：\n")
    lines.append("| 类别 | split | n_samples | n_cameras | ≥2 | ≥5 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for split in ("train", "val", "test"):
        for cls in FOUR:
            pc = coverage_payload[split]["per_class_cameras"][cls]
            lines.append(
                f"| {cls} | {split} | {pc['n_samples']} | {pc['n_cameras']} | {pc['n_cameras_ge2']} | {pc['n_cameras_ge5']} |"
            )
    lines.append("\n## 2. shared-support camera subset（规则只在 Train 制定）\n")
    lines.append(f"- 规则：{subset_report['rule']}")
    lines.append(f"- Train 上满足规则的 Camera 数：{subset_report['train_cameras_selected']}")
    for split in ("train", "val", "test"):
        s = subset_report["by_split"][split]
        lines.append(
            f"- {split}: n={s['n_samples']}，cameras={s['n_cameras_present']}，labels={s['label_distribution']}"
        )
    lines.append(
        "- 说明：正式 split 按 Camera 分组（Train 的 Camera 不出现在 Val/Test），因此本规则是"
        "「每 Camera 每类至少 k 个样本」的支持量阈值；阈值 k 在 Train 上选定，Val/Test 只应用同一阈值并报告可用覆盖。"
    )
    lines.append("\n## 3. 特征几何（冻结 C1 读出特征，seed42）\n")
    lines.append(
        "| split | scope | n | same-class cos | diff-class cos | same-class cross-camera cos | same-class same-camera cos | silhouette | nearest-centroid acc |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in geom_rows:
        if "class" in r:
            continue
        lines.append(
            f"| {r['split']} | {r['scope']} | {r['n_samples']} | {r['same_class_mean_cos']} | {r['different_class_mean_cos']} | {r['same_class_cross_camera_mean_cos']} | {r['same_class_same_camera_mean_cos']} | {r['silhouette_cosine']} | {r['nearest_centroid_accuracy']} |"
        )
    lines.append("\n### 3.1 诊断 probe（embedding → ice_type / Camera）\n")
    for name in (
        "ice_type_probe_train_to_test",
        "camera_probe_within_train",
        "camera_probe_within_test",
    ):
        p = probes[name]
        lines.append(
            f"- {name}: n_train={p.get('n_train')}, n_test={p.get('n_test')}, "
            f"accuracy={p.get('accuracy', p.get('accuracy_all_test'))}, "
            f"macro_f1={p.get('macro_f1', p.get('macro_f1_seen_classes'))}, "
            f"majority_baseline={p.get('majority_baseline_accuracy')}, "
            f"n_classes_train={p.get('n_classes_train', p.get('n_classes'))}"
        )
    lines.append(f"- {probes['note']}")
    lines.append("\n## 4. 逐 Seed Camera-level 指标（Test）\n")
    lines.append(
        "| seed | n_cameras | sufficient cameras | camera macro mean | camera std | worst-10 mean |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for seed in SEEDS_FINAL:
        a = cam_summary[str(seed)]["all"]
        lines.append(
            f"| {seed} | {a['n_cameras']} | {a['n_cameras_sufficient']} | {a['camera_macro_mean']} | {a['camera_macro_std']} | {a.get('worst_cameras', [{}])[0].get('macro_f1', 'n/a') if a.get('worst_cameras') else 'n/a'} |"
        )
    lines.append(
        "\n- 逐 Camera 的 Macro-F1 / 每类 recall / support 见 `ice_type_v33_camera_metrics_by_seed.csv`；worst-10 Camera（含支持量）与每类最差/最佳组见 JSON `camera_metrics_by_seed`。"
    )
    lines.append(
        "- 样本量不足 5 的 Camera 不强行排名（标记 sufficient_support=0），保留计数并标记高不确定。"
    )
    lines.append("\n## 5. 诊断结论与边界\n")
    lines.append(
        "- 明确哪些 Camera×Class 组合有真实样本支持、哪些缺失或稀疏（见覆盖矩阵与 per_class_cameras）。"
    )
    lines.append(
        "- 当前跨 Camera 失败是否可由现有数据识别：仅对 shared-support 子集作条件分析；不能识别的部分明确写明。"
    )
    lines.append("- 若某 Camera 只覆盖一个类别，该组不适合判断同一 Camera 内的类别可分性。")
    lines.append(
        "- 不删除表现差的 Camera/类别样本；子集结果只与其样本范围一起报告，不取代全量 Monitor 结果。"
    )
    lines.append("\n## 6. 复现命令\n")
    lines.append("```bash\ncd grid-ice-vision\n.venv/bin/python scripts/analyze_v33_camera.py\n```")
    (REPORT_DIR / "ice_type_v33_p4_domain_diagnostics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[P4] done in {time.perf_counter() - t0:.1f}s")
    return 0


def _camera_probe_within(
    features: np.ndarray,
    cameras: np.ndarray,
    *,
    seed: int = 42,
    min_samples_per_camera: int = 4,
    max_cameras: int = 200,
) -> dict[str, Any]:
    """同一 split 内按 Camera 分层随机拆样本：embedding 预测 Camera（多分类）。

    只保留样本数 >= min_samples_per_camera 的 Camera，最多 max_cameras 个（按样本数降序）。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    cams = np.asarray([str(c) for c in cameras])
    uniq, counts = np.unique(cams, return_counts=True)
    keep = [
        c
        for c, n in zip(uniq.tolist(), counts.tolist(), strict=True)
        if n >= min_samples_per_camera
    ]
    if len(keep) > max_cameras:
        order = np.argsort([-int((cams == c).sum()) for c in keep])[:max_cameras]
        keep = [keep[int(i)] for i in order]
    set(keep)
    idx_tr: list[int] = []
    idx_te: list[int] = []
    for c in keep:
        idx = np.where(cams == c)[0]
        perm = rng.permutation(idx)
        n_tr = max(1, round(0.6 * len(perm)))
        n_tr = min(n_tr, len(perm) - 1) if len(perm) > 1 else 1
        idx_tr.extend(perm[:n_tr].tolist())
        idx_te.extend(perm[n_tr:].tolist())
    if not idx_tr or not idx_te:
        return {"note": "Camera 样本不足，无法做 split 内 probe"}
    mapping = {c: i for i, c in enumerate(keep)}
    ytr = np.asarray([mapping[cams[i]] for i in idx_tr], dtype=np.int64)
    yte = np.asarray([mapping[cams[i]] for i in idx_te], dtype=np.int64)
    sc = StandardScaler()
    xtr = sc.fit_transform(features[idx_tr])
    xte = sc.transform(features[idx_te])
    clf = LogisticRegression(max_iter=300, C=1.0, random_state=seed, n_jobs=None)
    clf.fit(xtr, ytr)
    proba = clf.predict_proba(xte)
    pred = proba.argmax(axis=1)
    top5 = np.argsort(-proba, axis=1)[:, : min(5, proba.shape[1])]
    top5_hit = np.mean([int(yte[i]) in top5[i].tolist() for i in range(len(yte))])
    return {
        "n_cameras": len(keep),
        "n_train": len(idx_tr),
        "n_test": len(idx_te),
        "n_classes": len(keep),
        "accuracy": round(float((pred == yte).mean()), 4),
        "top5_accuracy": round(float(top5_hit), 4),
        "chance_accuracy": round(1.0 / len(keep), 4),
        "majority_baseline_accuracy": round(float((yte == np.bincount(ytr).argmax()).mean()), 4),
        "note": "同一 split 内按 Camera 分层随机拆样本（60/40），Camera 在 train/test 两侧都出现",
    }


def hashlib_int(s: str) -> int:
    import hashlib

    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


if __name__ == "__main__":
    raise SystemExit(main())
