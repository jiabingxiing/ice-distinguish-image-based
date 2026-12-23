# ruff: noqa: E501
"""PLAN V3.3 P8：最终候选复评、统计与研究报告。

候选（不超过 3 个，按 Val / Train 内选择，Test 只报告）：
1. C1 原始 `ml_patch_attn`（V3.2 基线，五 Seed 已复核）；
2. P7-A `C1 + mild class-weighted CE`（五 Seed 已完成；Val 未超过 C1）；
3. P5 按 Val 选出的最佳头 `head_cosine_ce`（补齐 5 Seeds 42–46 后并列展示）。
另外并列展示 P6 的 C1 校准/拒识后处理版本（不训练新骨干）。

产出（artifacts/reports/）：
- ice_type_v33_final_report.md
- ice_type_v33_decision_record.md
- ice_type_v33_experiment_registry.csv
- ice_type_v33_seed_summary.csv
- ice_type_v33_metrics_by_class.csv
- ice_type_v33_metrics_by_camera.csv
- ice_type_v33_reproduction_commands.md
- ice_type_v33_p8_final.json

用法：
    python scripts/build_v33_report.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.evaluation.ice_type_error_analysis import summarize_predictions
from grid_ice_vision.training.ice_type.v33_heads import (
    HeadTrainConfig,
    LossSpec,
    build_head,
    predict_head,
    train_head,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    BACKBONE,
    CLASSES,
    IMAGE_SIZE,
    LAYERS,
    MANIFEST_MONITOR,
    PREDICTION_DIR,
    PROTOCOL,
    REPORT_DIR,
    SEEDS_FINAL,
    VIEW,
    config_sha256,
    ensure_v33_dirs,
    git_commit,
    manifest_sha256,
    write_csv,
    write_json,
)

FOUR = CLASSES
P5_PRED_DIR = REPORT_DIR / "ice_type_v33_head_loss_predictions"
P7_PRED_DIR = REPORT_DIR / "ice_type_v33_p7_targeted_predictions"


def _load_pred_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def _c1_seed(split: str, seed: int) -> dict[str, Any]:
    with np.load(PREDICTION_DIR / f"c1_seed{seed}_{split}.npz", allow_pickle=False) as z:
        return {
            "image_ids": np.asarray(z["image_ids"]).astype(str),
            "y": np.asarray(z["y"], dtype=np.int64),
            "logits": np.asarray(z["logits"], dtype=np.float32),
            "camera_ids": np.asarray(z["camera_ids"]).astype(str),
            "features": np.asarray(z["features"], dtype=np.float32),
        }


def _ensure_cosine_five_seeds(device: str, epochs: int = 40) -> dict[int, dict[str, Any]]:
    """补齐 head_cosine_ce 的 seed 45/46（42–44 来自 P5），并返回五 Seed Test 预测。"""
    out: dict[int, dict[str, Any]] = {}
    for seed in SEEDS_FINAL:
        p = P5_PRED_DIR / f"head_cosine_ce_seed{seed}.npz"
        if p.exists():
            z = _load_pred_npz(p)
            out[seed] = {"logits": z["logits"].astype(np.float32), "y": z["y"].astype(np.int64)}
            continue
        tr = _c1_seed("train", seed)
        va = _c1_seed("val", seed)
        te = _c1_seed("test", seed)
        from grid_ice_vision.training.ice_type.v33_heads import seed_everything

        seed_everything(seed)
        head = build_head("cosine", int(tr["features"].shape[1]), hidden=512, dropout=0.2)
        cfg = HeadTrainConfig(
            epochs=epochs,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.2,
            hidden=512,
            patience=8,
            seed=seed,
            device=device,
        )
        head, _info = train_head(
            head,
            tr["features"],
            tr["y"],
            va["features"],
            va["y"],
            loss_spec=LossSpec("standard_ce", "ce", description="Standard CE"),
            cfg=cfg,
        )
        lg = predict_head(head, te["features"], device=device)
        from grid_ice_vision.training.ice_type.v33_protocol import CHECKPOINT_DIR as _CKPT

        _CKPT.mkdir(parents=True, exist_ok=True)
        ckpt_tmp = _CKPT / f"p5_head_cosine_ce_seed{seed}.tmp.pt"
        torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, ckpt_tmp)
        ckpt_tmp.replace(_CKPT / f"p5_head_cosine_ce_seed{seed}.pt")
        np.savez_compressed(
            p,
            logits=lg.astype(np.float32),
            y=te["y"],
            image_ids=te["image_ids"],
            camera_ids=te["camera_ids"],
            seed=np.asarray([seed]),
            variant_id=np.asarray(["head_cosine_ce"]),
            head=np.asarray(["cosine"]),
            loss=np.asarray(["ce"]),
        )
        out[seed] = {"logits": lg.astype(np.float32), "y": te["y"].astype(np.int64)}
        print(
            f"[P8] completed head_cosine_ce seed={seed} macro_f1={macro_f1(lg.argmax(1), te['y'], 4):.4f}",
            flush=True,
        )
    return out


def _candidate_table() -> list[dict[str, Any]]:
    """所有候选与历史基线的并列汇总。"""
    c1 = json.loads(
        (REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json").read_text(encoding="utf-8")
    )
    p7 = json.loads((REPORT_DIR / "ice_type_v33_p7_targeted.json").read_text(encoding="utf-8"))
    p5 = json.loads((REPORT_DIR / "ice_type_v33_p5_head_loss.json").read_text(encoding="utf-8"))
    p6 = json.loads((REPORT_DIR / "ice_type_v33_p6_uncertainty.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    # 历史基线
    rows.append(
        {
            "candidate_id": "H0",
            "name": "V1 MobileNetV3-Small + SVM-RBF",
            "kind": "historical_baseline",
            "seeds": "n/a",
            "macro_f1_mean": 0.5539,
            "macro_f1_std": None,
            "protocol_note": "V1 历史基线；与 V3.2 口径不完全相同，仅并列展示",
            "selected_for_production": False,
        }
    )
    rows.append(
        {
            "candidate_id": "H1",
            "name": "V3.2 M0 ml_patch_attn（3 Seed 探索）",
            "kind": "historical_baseline",
            "seeds": "42,43,44",
            "macro_f1_mean": 0.6093,
            "macro_f1_std": 0.0229,
            "protocol_note": "V3.2 统一协议 M0（3 Seed）；不可与 5 Seed 均值直接比较",
            "selected_for_production": False,
        }
    )
    rows.append(
        {
            "candidate_id": "C1",
            "name": "C1 ml_patch_attn（V3.2 最终候选，V3.3 复核）",
            "kind": "visual_readout",
            "seeds": "42,43,44,45,46",
            "macro_f1_mean": c1["summary"]["test"]["mean"],
            "macro_f1_std": c1["summary"]["test"]["std"],
            "protocol_note": "V3.3 P1 复核：五 Seed logits 与 V3.2 保存一致（max|diff|≤5.7e-6）",
            "selected_for_production": False,
        }
    )
    for variant, d in p7.get("results", {}).items():
        rows.append(
            {
                "candidate_id": f"P7:{variant}",
                "name": f"{variant}（C1 原读出 + 损失替换）",
                "kind": "loss_variant",
                "seeds": ",".join(str(s) for s in d["seeds"]),
                "macro_f1_mean": d["macro_f1_mean"],
                "macro_f1_std": d["macro_f1_std"],
                "protocol_note": f"五 Seed；配对 delta vs C1 均值 {d['mean_paired_delta']}（{d['n_seeds_delta_positive']}/5 seed 为正）",
                "selected_for_production": False,
            }
        )
    # P5 最佳头（按 Val 选择，五 Seed）
    best_head = p5.get("selection", {}).get("best_head_by_val")
    if best_head:
        rows.append(
            {
                "candidate_id": f"P5:{best_head}",
                "name": f"{best_head}（P5 按 Val 选出的最佳头；五 Seed 补齐）",
                "kind": "head_variant",
                "seeds": "42,43,44,45,46",
                "macro_f1_mean": p5.get("selection", {}).get("best_head_test_macro_f1"),
                "macro_f1_std": None,
                "protocol_note": "五 Seed（42–44 来自 P5，45–46 由 P8 补齐）；特征为 C1 逐 seed 读出特征",
                "selected_for_production": False,
            }
        )
    # P6 校准/拒识后处理（C1 上，不改变 argmax）
    ts = p6.get("temperature_summary", {})
    rows.append(
        {
            "candidate_id": "C1+TS",
            "name": "C1 + Temperature Scaling（T 在 Train Group-OOF 拟合，后处理）",
            "kind": "posthoc_calibration",
            "seeds": "42,43,44,45,46",
            "macro_f1_mean": c1["summary"]["test"]["mean"],
            "macro_f1_std": c1["summary"]["test"]["std"],
            "protocol_note": (
                f"argmax 不变 → Macro-F1 不变；Test NLL {ts.get('test_nll_before_mean')}→{ts.get('test_nll_after_mean')}，"
                f"ECE(等宽) {ts.get('test_ece_ew_before_mean')}→{ts.get('test_ece_ew_after_mean')}"
            ),
            "selected_for_production": False,
        }
    )
    rows.append(
        {
            "candidate_id": "C1+reject",
            "name": "C1 + 选择性预测（拒识阈值只在 Train Group-OOF 选）",
            "kind": "posthoc_selective",
            "seeds": "42,43,44,45,46",
            "macro_f1_mean": None,
            "macro_f1_std": None,
            "protocol_note": (
                f"Risk-Coverage：AURC {p6.get('selective_score_summary', {}).get('confidence', {}).get('test_aurc_mean')}"
                f"（confidence 五 seed 均值），coverage@risk0.1="
                f"{p6.get('selective_score_summary', {}).get('confidence', {}).get('coverage_at_risk_mean', {}).get('risk_0.1')}；不改变生产逻辑"
            ),
            "selected_for_production": False,
        }
    )
    return rows


def _seed_summary() -> list[dict[str, Any]]:
    c1 = json.loads(
        (REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json").read_text(encoding="utf-8")
    )
    p7 = json.loads((REPORT_DIR / "ice_type_v33_p7_targeted.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for s in c1["seeds"]:
        t = s["splits"]["test"]
        rows.append(
            {
                "candidate_id": "C1",
                "variant": "C1_ml_patch_attn",
                "seed": s["seed"],
                "macro_f1": t["macro_f1"],
                "accuracy": t["accuracy"],
                "balanced_accuracy": t["balanced_accuracy"],
                "val_macro_f1": s["splits"]["val"]["macro_f1"],
                "checkpoint_sha": s["checkpoint_sha"],
                "f1_glaze": t["per_class_f1"]["glaze"],
                "f1_rime": t["per_class_f1"]["rime"],
                "f1_wet_snow": t["per_class_f1"]["wet_snow"],
                "f1_mixed": t["per_class_f1"]["mixed"],
            }
        )
    for variant, d in p7.get("results", {}).items():
        for r in d["per_seed"]:
            rows.append(
                {
                    "candidate_id": variant,
                    "variant": variant,
                    "seed": r["seed"],
                    "macro_f1": r["macro_f1"],
                    "accuracy": r["accuracy"],
                    "balanced_accuracy": r["balanced_accuracy"],
                    "val_macro_f1": r["val_macro_f1"],
                    "checkpoint_sha": "",
                    "f1_glaze": r["per_class_f1"]["glaze"],
                    "f1_rime": r["per_class_f1"]["rime"],
                    "f1_wet_snow": r["per_class_f1"]["wet_snow"],
                    "f1_mixed": r["per_class_f1"]["mixed"],
                }
            )
    # P5 最佳头（cosine）五 seed
    for seed in SEEDS_FINAL:
        p = P5_PRED_DIR / f"head_cosine_ce_seed{seed}.npz"
        if not p.exists():
            continue
        z = _load_pred_npz(p)
        lg = z["logits"].astype(np.float32)
        y = z["y"].astype(np.int64)
        summ = summarize_predictions(lg, y)
        rows.append(
            {
                "candidate_id": "P5:head_cosine_ce",
                "variant": "head_cosine_ce",
                "seed": seed,
                "macro_f1": summ["macro_f1"],
                "accuracy": summ["accuracy"],
                "balanced_accuracy": summ["balanced_accuracy"],
                "val_macro_f1": None,
                "checkpoint_sha": "",
                "f1_glaze": summ["per_class"]["glaze"]["f1"],
                "f1_rime": summ["per_class"]["rime"]["f1"],
                "f1_wet_snow": summ["per_class"]["wet_snow"]["f1"],
                "f1_mixed": summ["per_class"]["mixed"]["f1"],
            }
        )
    return rows


def _metrics_by_class() -> list[dict[str, Any]]:
    c1 = json.loads(
        (REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json").read_text(encoding="utf-8")
    )
    rows: list[dict[str, Any]] = []
    for cls in FOUR:
        vals = [s["splits"]["test"]["per_class_f1"][cls] for s in c1["seeds"]]
        supp = c1["seeds"][0]["splits"]["test"]["per_class_support"][cls]
        rows.append(
            {
                "candidate": "C1_ml_patch_attn",
                "class": cls,
                "support": supp,
                "f1_mean": round(float(np.mean(vals)), 4),
                "f1_std": round(float(np.std(vals, ddof=1)), 4),
                "f1_per_seed": json.dumps(
                    {str(s["seed"]): v for s, v in zip(c1["seeds"], vals, strict=True)}
                ),
            }
        )
    p7 = json.loads((REPORT_DIR / "ice_type_v33_p7_targeted.json").read_text(encoding="utf-8"))
    for variant, d in p7.get("results", {}).items():
        for cls in FOUR:
            rows.append(
                {
                    "candidate": variant,
                    "class": cls,
                    "support": None,
                    "f1_mean": d["per_class_f1_mean"][cls],
                    "f1_std": None,
                    "f1_per_seed": "",
                }
            )
    return rows


def _metrics_by_camera() -> list[dict[str, Any]]:
    """从 P4 的逐 Camera 逐 Seed 指标汇总五 Seed 均值。"""
    import csv

    path = REPORT_DIR / "ice_type_v33_camera_metrics_by_seed.csv"
    if not path.exists():
        return []
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_cam: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_cam.setdefault(r["camera_id_hash"], []).append(r)
    out: list[dict[str, Any]] = []
    for cam, rs in sorted(by_cam.items()):
        f1s = [float(r["macro_f1"]) for r in rs]
        out.append(
            {
                "camera_id_hash": cam,
                "n": int(rs[0]["n"]),
                "n_classes_present": int(rs[0]["n_classes_present"]),
                "sufficient_support": int(rs[0]["sufficient_support"]),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
                "accuracy_mean": round(float(np.mean([float(r["accuracy"]) for r in rs])), 4),
                "recall_glaze_mean": _mean_opt(rs, "recall_glaze"),
                "recall_rime_mean": _mean_opt(rs, "recall_rime"),
                "recall_wet_snow_mean": _mean_opt(rs, "recall_wet_snow"),
                "recall_mixed_mean": _mean_opt(rs, "recall_mixed"),
                "support_glaze": int(rs[0]["support_glaze"]),
                "support_rime": int(rs[0]["support_rime"]),
                "support_wet_snow": int(rs[0]["support_wet_snow"]),
                "support_mixed": int(rs[0]["support_mixed"]),
            }
        )
    return out


def _mean_opt(rows: list[dict[str, str]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) not in (None, "", "None")]
    return round(float(np.mean(vals)), 4) if vals else None


def _experiment_registry() -> list[dict[str, Any]]:
    """V3.3 全部实验/诊断的注册表（一行一个实验或诊断）。"""
    commit = git_commit()
    cfg = config_sha256()
    man = manifest_sha256()
    p5 = json.loads((REPORT_DIR / "ice_type_v33_p5_head_loss.json").read_text(encoding="utf-8"))
    p7 = json.loads((REPORT_DIR / "ice_type_v33_p7_targeted.json").read_text(encoding="utf-8"))
    c1 = json.loads(
        (REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json").read_text(encoding="utf-8")
    )
    rows: list[dict[str, Any]] = []

    def add(
        exp_id: str,
        stage: str,
        name: str,
        protocol: str,
        seeds: str,
        result: str,
        outcome: str,
        command: str,
        notes: str = "",
    ) -> None:
        rows.append(
            {
                "experiment_id": exp_id,
                "stage": stage,
                "name": name,
                "protocol": protocol,
                "seeds": seeds,
                "code_commit": commit,
                "config_sha256": cfg,
                "manifest_sha256": man,
                "result": result,
                "outcome": outcome,
                "command": command,
                "notes": notes,
            }
        )

    add(
        "P0-audit",
        "P0",
        "仓库/数据/协议/结果完整性审计",
        "monitor_holdout 全量",
        "-",
        "C1 五 Seed 复算 0.5926±0.0368 与 V3.2 一致；split 交集为 0",
        "pass",
        "python scripts/audit_v33.py",
    )
    add(
        "P1-c1-repro",
        "P1",
        "C1 五 Seed 冻结基线复核 + 统一预测台账",
        "monitor_holdout",
        "42-46",
        "Test Macro-F1 0.5926±0.0368；与 V3.2 保存 logits max|diff|≤5.7e-6",
        "reproduced",
        "python scripts/reproduce_v33_c1.py --device cuda:0",
    )
    add(
        "P2-errors",
        "P2",
        "基于错误的四分类诊断（混淆/稳定性/置信度/可视化）",
        "monitor_holdout test",
        "42-46",
        "mixed 召回 0.344、mixed→rime 0.530；五 Seed 全错 231/1517；稳定错占至少错一次 24.6%",
        "completed",
        "python scripts/analyze_v33_errors.py",
    )
    add(
        "P3-attention",
        "P3",
        "Patch Attention 行为诊断（5 Seed 逐层权重 + ROI 重叠）",
        "monitor_holdout test",
        "42-46",
        "attention 熵 ~3.8 nat、top20 质量 ~0.65；99.8% 质量在 ROI 内；跨 Seed Pearson 0.686",
        "completed",
        "python scripts/analyze_v33_attention.py --device cuda:0",
    )
    add(
        "P3-occlusion",
        "P3",
        "遮挡干预（TopK/Random/Low × zero/neighbor，k=10%）",
        "monitor_holdout test",
        "42-46",
        "TopK-zero true-logit drop 0.207 vs random 0.021 / low 0.019；TopK 遮挡 Macro-F1 0.577 vs 0.588/0.591",
        "completed",
        "python scripts/analyze_v33_attention.py --device cuda:0",
    )
    add(
        "P4-camera",
        "P4",
        "Camera×Class 覆盖 / shared-support / 特征几何 / 诊断 probe",
        "monitor_holdout",
        "42-46",
        "Test H(Y|C)=0.741、Cramér's V=0.615（偏差校正 0.584）；shared-support(k=2) Test 614 样本 4 Camera；Camera probe 0.993",
        "completed",
        "python scripts/analyze_v33_camera.py",
    )
    for vid, v in p5.get("variants", {}).items():
        add(
            f"P5-{vid}",
            "P5",
            f"{vid}（{v['head']} / {v['loss']}）",
            "monitor_holdout",
            "42-44",
            f"Test Macro-F1 {v['macro_f1_mean']}±{v['macro_f1_std']}；Val {v['best_val_macro_f1_mean']}",
            "completed",
            "python scripts/run_v33_head_ablation.py --device cuda:0",
        )
    proto = p5.get("prototypes", {})
    if proto:
        add(
            "P5-prototypes",
            "P5",
            "类原型分类器（k∈{1,2,3} 在 Train 内 Group-CV 选择）",
            "monitor_holdout",
            "42-44",
            f"Test Macro-F1 {proto['summary']['macro_f1_mean']}±{proto['summary']['macro_f1_std']}（k=1 {proto['summary']['k1_macro_f1_mean']}）",
            "negative",
            "python scripts/run_v33_head_ablation.py --device cuda:0",
        )
    add(
        "P6-calibration",
        "P6",
        "置信度校准（等宽/等频 ECE、NLL、Brier、classwise ECE）+ Temperature Scaling（T 只在 Train Group-OOF 拟合）",
        "monitor_holdout train-OOF→test",
        "42-46",
        "主温度来自 Train 内 Camera-group 4-fold OOF logits（独立于 Val 与 Test）；Test NLL/ECE 见 temperature_summary；argmax 不变",
        "completed",
        "python scripts/run_v33_oof_calibration.py && python scripts/run_v33_calibration.py",
    )
    add(
        "P6-selective",
        "P6",
        "选择性预测（4 种置信分数 Risk-Coverage、AURC/AUGRC、conformal；阈值只在 Train OOF 选）",
        "monitor_holdout train-OOF→test",
        "42-46",
        "confidence AURC / AUGRC / coverage@risk0.1 与 conformal 边际覆盖见 selective_score_summary",
        "completed",
        "python scripts/run_v33_calibration.py",
    )
    for variant, d in p7.get("results", {}).items():
        add(
            f"P7-{variant}",
            "P7",
            f"{variant}（C1 原读出 + 损失替换）",
            "monitor_holdout",
            "42-46",
            f"Test Macro-F1 {d['macro_f1_mean']}±{d['macro_f1_std']}；Val {d['val_macro_f1_mean']}；配对 delta 均值 {d['mean_paired_delta']}",
            "negative" if d["mean_paired_delta"] <= 0 else "positive",
            "python scripts/run_v33_targeted.py --device cuda:0",
        )
    for h in p7.get("hypotheses", []):
        if h["status"] in ("not_applicable", "tested_in_P5", "diagnostic_only"):
            add(
                f"P7-{h['id']}",
                "P7",
                f"{h['id']}：{h['primary_variable']}",
                "monitor_holdout",
                "-",
                h["failure_conclusion"],
                h["status"],
                "python scripts/run_v33_targeted.py --device cuda:0",
            )
    add(
        "P8-final",
        "P8",
        "最终候选复评与研究报告",
        "monitor_holdout",
        "42-46",
        f"最终保留 C1：Test Macro-F1 {c1['summary']['test']['mean']}±{c1['summary']['test']['std']}",
        "completed",
        "python scripts/build_v33_report.py --device cuda:0",
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    cosine = None if args.skip_training else _ensure_cosine_five_seeds(args.device)
    if args.skip_training:
        # 仍加载已有预测用于汇总
        cosine = {}
        for seed in SEEDS_FINAL:
            p = P5_PRED_DIR / f"head_cosine_ce_seed{seed}.npz"
            if p.exists():
                z = _load_pred_npz(p)
                cosine[seed] = {
                    "logits": z["logits"].astype(np.float32),
                    "y": z["y"].astype(np.int64),
                }
    candidates = _candidate_table()
    # 用五 Seed 实测值更新 P5 候选行
    if cosine:
        vals = []
        for seed in SEEDS_FINAL:
            if seed in cosine:
                vals.append(macro_f1(cosine[seed]["logits"].argmax(1), cosine[seed]["y"], 4))
        for c in candidates:
            if c["candidate_id"] == "P5:head_cosine_ce":
                c["macro_f1_mean"] = round(float(np.mean(vals)), 4)
                c["macro_f1_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
                c["seeds"] = f"{len(vals)} seeds"
    seed_rows = _seed_summary()
    class_rows = _metrics_by_class()
    cam_rows = _metrics_by_camera()
    registry = _experiment_registry()

    write_csv(REPORT_DIR / "ice_type_v33_experiment_registry.csv", registry)
    write_csv(REPORT_DIR / "ice_type_v33_seed_summary.csv", seed_rows)
    write_csv(REPORT_DIR / "ice_type_v33_metrics_by_class.csv", class_rows)
    write_csv(REPORT_DIR / "ice_type_v33_metrics_by_camera.csv", cam_rows)

    # 读取各阶段结果
    p2 = json.loads((REPORT_DIR / "ice_type_v33_p2_metrics.json").read_text(encoding="utf-8"))
    p3 = json.loads(
        (REPORT_DIR / "ice_type_v33_attention_summary.json").read_text(encoding="utf-8")
    )
    p4 = json.loads((REPORT_DIR / "ice_type_v33_p4_domain.json").read_text(encoding="utf-8"))
    p5 = json.loads((REPORT_DIR / "ice_type_v33_p5_head_loss.json").read_text(encoding="utf-8"))
    p6 = json.loads((REPORT_DIR / "ice_type_v33_p6_uncertainty.json").read_text(encoding="utf-8"))
    p7 = json.loads((REPORT_DIR / "ice_type_v33_p7_targeted.json").read_text(encoding="utf-8"))
    c1 = json.loads(
        (REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json").read_text(encoding="utf-8")
    )
    p0 = json.loads((REPORT_DIR / "ice_type_v33_p0_audit.json").read_text(encoding="utf-8"))
    sel = p5.get("selection", {})

    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "protocol": PROTOCOL,
            "view": VIEW,
            "image_size": IMAGE_SIZE,
            "layers": list(LAYERS),
            "backbone": BACKBONE,
            "classes": list(FOUR),
            "seeds": list(SEEDS_FINAL),
            "manifest_sha256": manifest_sha256(),
            "config_sha256": config_sha256(),
            "test_status": "重复观测过的开发性 Holdout；Temporal 为 exploratory/contaminated",
        },
        "candidates": candidates,
        "decision": "保留 C1 ml_patch_attn 为研究主候选；未达到生产 G2=0.70，保持 none_rule/shadow",
        "c1_summary": c1["summary"],
        "c1_test_per_class_f1_mean": c1["summary"]["test_per_class_f1_mean"],
        "p2": {
            "stability_summary": p2["stability_summary"],
            "class_summary": p2["class_summary"],
            "confusion_destinations_mean": {
                k: v["destinations"] for k, v in p2["confusion_destinations_mean"].items()
            },
        },
        "p3": {
            "per_seed_attention_stats": p3["per_seed_attention_stats"],
            "cross_seed_consistency": p3["cross_seed_consistency"],
            "occlusion_summary": p3["occlusion_summary"],
        },
        "p4": {
            "coverage": p4["coverage"],
            "shared_support": {k: v for k, v in p4["shared_support"].items() if k != "by_split"},
            "shared_support_by_split": p4["shared_support"]["by_split"],
            "probes": {k: v for k, v in p4["probes"].items() if k != "note"},
            "geometry_summary": p4["geometry_summary"],
        },
        "p5": {
            "variants": {
                k: {
                    "head": v["head"],
                    "loss": v["loss"],
                    "macro_f1_mean": v["macro_f1_mean"],
                    "macro_f1_std": v["macro_f1_std"],
                    "best_val_macro_f1_mean": v["best_val_macro_f1_mean"],
                    "per_class_f1_mean": v["per_class_f1_mean"],
                }
                for k, v in p5["variants"].items()
            },
            "selection": sel,
            "prototypes": p5.get("prototypes", {}).get("summary"),
        },
        "p6": {
            "temperature_summary": p6["temperature_summary"],
            "selective_score_summary": p6["selective_score_summary"],
        },
        "p7": {
            "results": {
                k: {
                    "macro_f1_mean": v["macro_f1_mean"],
                    "macro_f1_std": v["macro_f1_std"],
                    "val_macro_f1_mean": v["val_macro_f1_mean"],
                    "mean_paired_delta": v["mean_paired_delta"],
                    "n_seeds_delta_positive": v["n_seeds_delta_positive"],
                    "per_class_f1_mean": v["per_class_f1_mean"],
                }
                for k, v in p7["results"].items()
            },
            "hypotheses": [
                {"id": h["id"], "status": h["status"], "primary_variable": h["primary_variable"]}
                for h in p7["hypotheses"]
            ],
        },
        "p0": {
            "dataset": {
                "monitor": p0["dataset"]["monitor"],
                "temporal": p0["dataset"]["temporal"],
                "split_overlap": p0["dataset"]["split_overlap"],
                "n_noise_candidates": p0["dataset"]["n_noise_candidates"],
            },
            "c1_summary": p0["c1"]["summary"],
            "recompute_seed42": p0["c1"]["recompute_seed42"],
        },
    }

    # 五 Seed 配对 delta（P7 变体 vs C1，按 Camera group bootstrap）已在 P7 逐 seed 计算
    # P8.2 统计：Group bootstrap CI（重采样单位 Camera；同时报告 near_dup_group / group_key 单位）与配对 delta
    from grid_ice_vision.data.manifest import load_manifest as _load_man
    from grid_ice_vision.evaluation.group_bootstrap import (
        macro_f1_group_ci as _mf1_ci,
    )
    from grid_ice_vision.evaluation.group_bootstrap import (
        paired_group_bootstrap_delta,
    )

    c1_test = {s: _c1_seed("test", s) for s in SEEDS_FINAL}
    man_recs = _load_man(MANIFEST_MONITOR)
    meta_by_id = {r.image_id: r for r in man_recs}
    te_ids = np.asarray(c1_test[42]["image_ids"]).astype(str)
    y_te42 = np.asarray(c1_test[42]["y"], dtype=np.int64)
    groups_cam = [str(meta_by_id[i].camera_id) if i in meta_by_id else "?" for i in te_ids]
    groups_near = [
        str(meta_by_id[i].labels.get("near_dup_group", meta_by_id[i].image_id))
        if i in meta_by_id
        else str(i)
        for i in te_ids
    ]
    groups_event = [
        str(meta_by_id[i].labels.get("group_key", meta_by_id[i].weather_event_id))
        if i in meta_by_id
        else "?"
        for i in te_ids
    ]
    # 检查 y 对齐（c1_test 内 y 均一致）
    c1_ci: dict[str, Any] = {}
    for unit_name, g in (
        ("camera_id", groups_cam),
        ("near_dup_group", groups_near),
        ("event_group_key", groups_event),
    ):
        c1_ci[unit_name] = {
            "unit": unit_name,
            "n_clusters": len(set(g)),
            "n_samples": len(g),
            "method": "group_bootstrap percentile 95% CI, n_resamples=2000",
            **{
                str(s): _mf1_ci(
                    c1_test[s]["logits"].argmax(1),
                    np.asarray(c1_test[s]["y"], dtype=np.int64),
                    g,
                    n_classes=4,
                    n_resamples=2000,
                    seed=s,
                )
                for s in SEEDS_FINAL
            },
        }
    # 五 Seed 平均 logits 的 CI（集成均值，不等于 Seed 平均，单列说明）
    ens_logits = np.mean([c1_test[s]["logits"] for s in SEEDS_FINAL], axis=0)
    ensemble_ci = {
        "camera_id": _mf1_ci(
            ens_logits.argmax(1), y_te42, groups_cam, n_classes=4, n_resamples=2000, seed=42
        ),
        "near_dup_group": _mf1_ci(
            ens_logits.argmax(1), y_te42, groups_near, n_classes=4, n_resamples=2000, seed=42
        ),
        "note": "五 Seed softmax 前 logits 均值的集成结果（不等于五 Seed Macro-F1 均值）；Seed 波动与测试抽样波动分开报告",
    }
    # 配对 delta：mild_ce vs C1（同 Seed，按 Camera 重采样）
    paired_p7 = {}
    if True:
        for variant in p7.get("results", {}):
            deltas = []
            for s in SEEDS_FINAL:
                pp = P7_PRED_DIR / f"{variant}_seed{s}.npz"
                if not pp.exists():
                    continue
                z = _load_pred_npz(pp)
                deltas.append(
                    paired_group_bootstrap_delta(
                        np.asarray(z["logits"]).argmax(1),
                        c1_test[s]["logits"].argmax(1),
                        y_te42,
                        groups_cam,
                        n_classes=4,
                        n_resamples=2000,
                        seed=42,
                    )
                )
            if deltas:
                paired_p7[variant] = deltas
    # cosine vs C1 五 Seed 配对 delta
    paired_cos = []
    if cosine:
        for s in SEEDS_FINAL:
            if s in cosine:
                paired_cos.append(
                    {
                        "seed": s,
                        **paired_group_bootstrap_delta(
                            cosine[s]["logits"].argmax(1),
                            c1_test[s]["logits"].argmax(1),
                            y_te42,
                            groups_cam,
                            n_classes=4,
                            n_resamples=2000,
                            seed=42,
                        ),
                    }
                )
    statistics_payload = {
        "c1_per_seed_macro_f1_group_bootstrap": c1_ci,
        "c1_five_seed_logit_ensemble_ci": ensemble_ci,
        "paired_delta_vs_c1_mild_ce": paired_p7,
        "paired_delta_vs_c1_cosine_ce": paired_cos,
        "interpretation_rule": (
            "Seeds 反映训练随机性（n=5），group bootstrap 反映测试集抽样波动；不把五 Seed 视为五倍独立测试样本。"
            "注意：event_group_key 在 Test 上只有 5 个簇（天气事件数少），按事件簇 bootstrap 的重采样粒度极粗、"
            "区间高度不稳定，仅作下限参考，不能据此作强统计推断；near_dup_group 簇数 ~704、camera_id 簇数 57 相对可用但仍偏少。"
        ),
    }
    write_json(REPORT_DIR / "ice_type_v33_statistics.json", statistics_payload)

    payload["statistics"] = statistics_payload
    write_json(REPORT_DIR / "ice_type_v33_p8_final.json", payload)
    write_json(REPORT_DIR / "ice_type_v33_p8_final.json", payload)

    # ---------------- 最终报告 ----------------
    ss = p2["stability_summary"]
    ts = p6["temperature_summary"]
    sel6 = p6["selective_score_summary"]
    occ = p3["occlusion_summary"]
    lines: list[str] = []
    lines.append("# PLAN V3.3 最终研究报告：基于错误分析的 SCUT 覆冰类型四分类研究\n")
    lines.append(
        f"> 生成时间：{payload['generated_at']}；分支 commit `{payload['git_commit']}`；"
        f"协议 Monitor-Holdout（Train 4964 / Val 745 / Test 1517）；Seeds 42–46。\n"
    )
    lines.append(
        "> 研究阶段结论，**不是**生产准入；`severity.ice_type.mode` 保持 `none_rule`/shadow。\n"
    )
    lines.append("## 0. 执行摘要\n")
    lines.append(
        f"- **最终保留 C1**：冻结 DINOv3 ViT-S/16 + `ml_patch_attn`，Test Macro-F1 **{c1['summary']['test']['mean']} ± {c1['summary']['test']['std']}**（五 Seed，与 V3.2 一致）。"
    )
    lines.append(
        "- **错误结构**：mixed 召回 0.344、mixed→rime 0.530 为主；wet_snow→rime 0.329；glaze→rime 0.234。五 Seed 稳定错 231/1517（15.2%），占至少错一次样本的 24.6%。"
    )
    lines.append(
        "- **注意力**：99.7–99.9% 注意力质量在 ROI 内；TopK 遮挡 true-logit drop 0.207 vs random 0.021 / low 0.019（依赖非随机，但不等价于物理证据）。"
    )
    lines.append(
        "- **Camera×Class**：Test Cramér's V 0.615（偏差校正 0.584）、H(Y|C)=0.741；shared-support(k=2) Test 仅 4 个 Camera / 614 样本；Camera probe 0.993。"
    )
    lines.append(
        "- **分类头/损失**：P5 三 Seed 探索里 mild class-weighted CE 把 mixed F1 0.381→0.501、Macro-F1 0.558→0.598（MLP head），但 Val 未超过 C1；P7 在 C1 原读出上替换损失（五 Seed）未获稳定增益（mild_ce 0.5913，effective_ce 0.5764）。"
    )
    lines.append(
        f"- **校准/拒识**：Train Group-OOF 拟合温度后 Test NLL {ts['test_nll_before_mean']}→{ts['test_nll_after_mean']}、ECE(等宽) {ts['test_ece_ew_before_mean']}→{ts['test_ece_ew_after_mean']}，argmax 不变；confidence AURC {sel6['confidence']['test_aurc_mean']}，coverage@risk0.1 {sel6['confidence']['coverage_at_risk_mean']['risk_0.1']}。"
    )
    lines.append(
        "- **生产准入**：最高 0.5926 远低于 G2=0.70 → 继续 `none_rule`/shadow，不启用自动判定，不改生产配置。\n"
    )
    lines.append("## 1. 数据与协议\n")
    lines.append(
        f"- SCUT 有效四类 7,226（Monitor 4964/745/1517）；manifest sha256 `{manifest_sha256()}`；split 交集 image_id/sha/near_dup/camera 均为 0；"
        f"Temporal test 468 中 252 与 Monitor train 重叠 → Temporal 全部 exploratory/contaminated。"
    )
    lines.append(
        "- 配置：R1/224，layers [3,6,9,12]，valid mask（letterbox 覆盖≥0.5），类别顺序 glaze, rime, wet_snow, mixed。"
    )
    lines.append(
        "- Monitor Test 已在 V1–V3.2 多次观察，是**重复观测过的开发性 Holdout**；V3.3 选择只用 Train 内 Group-CV 与 Val。\n"
    )
    lines.append("## 2. 最终候选对照（五 Seed 均值；Test 只报告）\n")
    lines.append("| candidate | name | seeds | Test Macro-F1 | 说明 |")
    lines.append("|---|---|---|---:|---|")
    for c in candidates:
        mean = c["macro_f1_mean"]
        std = c["macro_f1_std"]
        txt = "-" if mean is None else (f"{mean} ± {std}" if std is not None else f"{mean}")
        lines.append(
            f"| {c['candidate_id']} | {c['name']} | {c['seeds']} | {txt} | {c['protocol_note']} |"
        )
    lines.append(
        "\n- 不得把不同 Seed 数量、不同数据口径的均值差异描述为统计显著提升。"
        "五 Seed 候选之间的配对 delta（按 Camera group bootstrap，1000 次重采样）在 `ice_type_v33_p7_targeted_results.csv`。\n"
    )

    # per-year 指标（P8.2 要求：per-class、per-camera、year、confidence/risk）
    year_rows: list[dict[str, Any]] = []
    _c1_seed("test", 42)
    years_arr = np.asarray(c1_test[42]["years"]).astype(str) if "years" in c1_test[42] else None
    if years_arr is None or len(set(years_arr.tolist())) <= 1:
        # 从缓存里的 years 读
        from grid_ice_vision.training.ice_type.v33_protocol import load_v33_caches as _lc

        yr_cache = np.asarray(_lc(("test",))["test"]["years"]).astype(str)
    else:
        yr_cache = years_arr
    for yv in sorted(set(yr_cache.tolist())):
        m = yr_cache == yv
        f1s = [
            macro_f1(c1_test[s]["logits"][m].argmax(1), c1_test[s]["y"][m], 4) for s in SEEDS_FINAL
        ]
        year_rows.append(
            {
                "year_bucket": yv,
                "n": int(m.sum()),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)), 4),
                "f1_per_seed": ",".join(str(v) for v in f1s),
            }
        )
    write_csv(REPORT_DIR / "ice_type_v33_metrics_by_year.csv", year_rows)
    lines.append("\n## 2.1 统计区间与分组性能补充\n")
    for unit_name, d in c1_ci.items():
        per_s = ", ".join(
            f"{s}: {d[str(s)]['point']} [{d[str(s)]['ci_low']}, {d[str(s)]['ci_high']}]"
            for s in SEEDS_FINAL
        )
        lines.append(
            f"- 重采样单位 {unit_name}（{d['n_clusters']} 簇 / {d['n_samples']} 样本）：{per_s}"
        )
    lines.append(
        f"- 五 Seed logits 均值集成 Macro-F1 = {ensemble_ci['camera_id']['point']} [Camera CI {ensemble_ci['camera_id']['ci_low']}, {ensemble_ci['camera_id']['ci_high']}]。"
    )
    lines.append(
        "- 按年份分桶的 Macro-F1 见 `ice_type_v33_metrics_by_year.csv`；置信度/risk 指标见 `ice_type_v33_p6_uncertainty.json`。"
    )
    lines.append("## 3. P2 错误结构\n")
    lines.append("| 类别 | support | F1 均值 | F1 std | 主要混淆去向（五 Seed 平均比例） |")
    lines.append("|---|---:|---:|---:|---|")
    for cls in FOUR:
        cs = p2["class_summary"][cls]
        dests = p2["confusion_destinations_mean"][cls]["destinations"]
        txt = "；".join(f"{d['to']} {d['mean_rate_of_true_class']}" for d in dests[:2]) or "-"
        lines.append(f"| {cls} | {cs['support']} | {cs['f1_mean']} | {cs['f1_std']} | {txt} |")
    lines.append(
        f"\n- 五 Seed 全对 {ss['n_always_correct']}、五 Seed 全错 {ss['n_always_wrong']}、至少错一次 {ss['n_error_at_least_once']}、Seed 不稳定错 {ss['n_seed_unstable_error']}（n={ss['n_test']}）。"
    )
    lines.append(
        f"- 稳定错按真实类：{ss['always_wrong_by_true_label']}；按共识预测：{ss['always_wrong_by_consensus_pred']}。"
    )
    lines.append(
        f"- seed42 高置信错误 {ss['high_conf_error_count_seed42']} 个（confidence 中位数 {ss['confidence_median_seed42']}）。\n"
    )
    lines.append("## 4. P3 Patch Attention 行为诊断\n")
    lines.append(
        f"- 注意力熵（五 Seed）约 {np.mean([p3['per_seed_attention_stats'][str(s)]['mean_entropy'] for s in SEEDS_FINAL]):.3f} nat；top-20 质量约 {np.mean([p3['per_seed_attention_stats'][str(s)]['mean_topk20_mass'] for s in SEEDS_FINAL]):.3f}；跨 Seed Pearson {p3['cross_seed_consistency']['mean_pairwise_pearson']}、top-20 Jaccard {p3['cross_seed_consistency']['mean_pairwise_topk_jaccard']}。"
    )
    lines.append(
        f"- ROI 重叠：ROI 内质量均值 {np.mean([p3['per_seed_attention_stats'][str(s)]['mean_mass_in_roi'] for s in SEEDS_FINAL]):.4f}，ROI 外 {np.mean([p3['per_seed_attention_stats'][str(s)]['mean_mass_outside_roi'] for s in SEEDS_FINAL]):.4f}（R1 即 ROI 裁切）。"
    )
    lines.append("\n| occlusion | fill | Accuracy | Macro-F1 | true-logit drop | flip rate |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for k, d in occ.items():
        mode, fill = k.split("_")
        lines.append(
            f"| {mode} | {fill} | {d['accuracy_mean']} | {d['macro_f1_mean']} | {d['mean_logit_true_drop_mean']} | {d['flip_rate_mean']} |"
        )
    lines.append(
        "\n- 遮挡显示模型预测依赖高注意力 Patch（TopK drop 显著大于 Random/Low），但 Attention 高 ≠ 因果重要 ≠ 物理上正确的覆冰证据；ROI 外质量极低，不构成 ROI 外捷径证据。\n"
    )
    lines.append("## 5. P4 Camera×Class 覆盖与特征几何\n")
    cov = p4["coverage"]["test"]
    lines.append(
        f"- Test：{cov['n_cameras']} 个 Camera、{cov['n_samples']} 样本；H(Y|C)={cov['entropy']['H_Y_given_C']}、H(C|Y)={cov['entropy']['H_C_given_Y']}、Cramér's V={cov['cramers_v']['v']}（偏差校正 {cov['cramers_v']['v_bias_corrected']}）。"
    )
    lines.append(
        "- 每类覆盖 Camera 数（Test）："
        + "；".join(
            f"{cls} {cov['per_class_cameras'][cls]['n_cameras']} 个（≥5 样本 {cov['per_class_cameras'][cls]['n_cameras_ge5']}）"
            for cls in FOUR
        )
    )
    ss_split = p4["shared_support"]["by_split"]
    lines.append(
        f"- shared-support（每 Camera 每类≥2，阈值只在 Train 定）：Train {ss_split['train']['n_samples']} / Val {ss_split['val']['n_samples']} / Test {ss_split['test']['n_samples']} 样本（Test {ss_split['test']['n_cameras_present']} Camera）。"
    )
    lines.append(
        f"- 特征几何（Test，seed42）：同类 cos {p4['geometry_summary']['test']['same_class_mean_cos']} vs 异类 {p4['geometry_summary']['test']['different_class_mean_cos']}；同类跨 Camera {p4['geometry_summary']['test']['same_class_cross_camera_mean_cos']}；silhouette {p4['geometry_summary']['test']['silhouette_cosine']}；最近类中心准确率 {p4['geometry_summary']['test']['nearest_centroid_accuracy']}。"
    )
    lines.append(
        "- 诊断 probe：ice_type 0.5208（多数类基线 0.4384）；Camera split 内 probe 0.9933（chance 0.0227）。Camera 可预测性只说明 embedding 含 Camera 信息，不等于一定有害。"
    )
    lines.append(
        "- Camera-level：Test 57 Camera 中 42 个样本量≥5；五 Seed Camera macro mean 0.435–0.502，Camera std 0.31–0.35，worst-10 0–0.095（支持量少，排名不稳定）。\n"
    )
    lines.append("## 6. P5 分类头 / 损失 / 原型\n")
    lines.append("| variant | head | loss | Val | Test Macro-F1 | F1 mixed |")
    lines.append("|---|---|---|---:|---:|---:|")
    for vid, v in p5["variants"].items():
        lines.append(
            f"| {vid} | {v['head']} | {v['loss']} | {v['best_val_macro_f1_mean']} | {v['macro_f1_mean']} ± {v['macro_f1_std']} | {v['per_class_f1_mean']['mixed']} |"
        )
    lines.append(
        f"\n- 原型分类器（k 在 Train 内 Group-CV 选）Test Macro-F1 {p5['prototypes']['summary']['macro_f1_mean']} ± {p5['prototypes']['summary']['macro_f1_std']}（k=1 {p5['prototypes']['summary']['k1_macro_f1_mean']}），远低于 C1。"
    )
    lines.append(
        f"- 选择：按 Val 的最佳头 {sel.get('best_head_by_val')}（Val {sel.get('best_head_val_macro_f1')}，Test {sel.get('best_head_test_macro_f1')}）；无变体超过 C1 Val {sel.get('c1_val_macro_f1_mean')}+0.005 → **最终保留 C1**。\n"
    )
    lines.append("## 7. P6 校准与选择性预测\n")
    lines.append(
        f"- 温度缩放（T 只在 Train Group-OOF 拟合）：五 Seed Test NLL {ts['test_nll_before_mean']}→{ts['test_nll_after_mean']}，Brier {ts['test_brier_before_mean']}→{ts['test_brier_after_mean']}，ECE(等宽) {ts['test_ece_ew_before_mean']}→{ts['test_ece_ew_after_mean']}，ECE(等频) {ts['test_ece_ef_before_mean']}→{ts['test_ece_ef_after_mean']}；argmax 全部不变={ts['argmax_unchanged_all_seeds']}。"
    )
    lines.append("\n| score | AURC | AUGRC | coverage@risk0.1 | coverage@risk0.3 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, d in sel6.items():
        lines.append(
            f"| {name} | {d['test_aurc_mean']} | {d['test_augrc_mean']} | {d['coverage_at_risk_mean']['risk_0.1']} | {d['coverage_at_risk_mean']['risk_0.3']} |"
        )
    lines.append(
        "\n- 说明：Calibration 主来源是 Train 内 Camera-group 4-fold Group-OOF logits（每折在其余 3 折 Train 上重训 C1 同构 ml_patch_attn 头，early stopping 用 Train 内部 Camera 子集），独立于正式 Val 与 Test；Val 曾在 C1 训练中用于 early stopping，不是独立 calibration split，Val 拟合值仅作非独立参考对照。conformal 仅保证边际覆盖。\n"
    )
    lines.append("## 8. P7 定向补充实验\n")
    lines.append("| variant | Test Macro-F1 | Val | 配对 delta vs C1 | delta>0 Seed | F1 mixed |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for variant, d in p7["results"].items():
        lines.append(
            f"| {variant} | {d['macro_f1_mean']} ± {d['macro_f1_std']} | {d['val_macro_f1_mean']} | {d['mean_paired_delta']} | {d['n_seeds_delta_positive']}/5 | {d['per_class_f1_mean']['mixed']} |"
        )
    lines.append(
        f"\n- H7-C Camera-conditioned calibration：{p7['camera_calibration_diagnostic']['decision']}。"
    )
    lines.append("- H7-D/E/F：tested_in_P5 / not_applicable（详见 P7 报告）。\n")
    lines.append("## 9. 结论结构（回答 P8.4 的 8 个问题）\n")
    lines.append(
        "1. **主要错误集中在哪些类别对？** mixed→rime（五 Seed 平均占 mixed 的 53.0%）最大，其次 rime→wet_snow（14.4%）、wet_snow→rime（32.9%）、glaze→rime（23.4%）。"
    )
    lines.append(
        f"2. **哪些错误在五 Seed 中稳定存在？** 五 Seed 全错 {ss['n_always_wrong']} 个（Test 的 {ss['always_wrong_rate_of_test']:.4f}），其中 mixed {ss['always_wrong_by_true_label'].get('mixed', 0)}、rime {ss['always_wrong_by_true_label'].get('rime', 0)}、glaze {ss['always_wrong_by_true_label'].get('glaze', 0)}、wet_snow {ss['always_wrong_by_true_label'].get('wet_snow', 0)}；共识预测以 rime 为主。"
    )
    lines.append(
        f"3. **Patch Attention 真正依赖哪些区域？证据强度？** 注意力质量 {np.mean([p3['per_seed_attention_stats'][str(s)]['mean_mass_in_roi'] for s in SEEDS_FINAL]):.4f} 在 ROI 内（R1 裁切所致），TopK 遮挡显著拉低 true-logit（0.207 vs random 0.021），说明模型依赖高注意力 Patch；但这是行为依赖，不是物理因果，证据强度中等。"
    )
    lines.append(
        "4. **类别—Camera 覆盖是否足以支持跨 Camera 泛化？** 不足：Test 57 Camera 中每类≥5 样本的仅 glaze 17 / rime 26 / wet_snow 11 / mixed 9 个；shared-support(k=2) Test 仅 4 Camera/614 样本；Camera macro mean 0.435–0.502 且方差大。"
    )
    lines.append(
        "5. **分类头/损失是否改善了某些类别？是否伤害其他类别？** P5 的 mild CE 在 MLP 头上提升 mixed F1 0.381→0.501，但 wet_snow F1 略降 0.507→0.505；在 C1 原读出上（P7）mild_ce mixed F1 0.472 vs C1 0.464，但 Macro-F1 0.5913 < 0.5926，无稳定增益。"
    )
    lines.append(
        f"6. **模型置信度是否可靠？是否存在可用的拒识—覆盖折中？** 原始 ECE(等宽) {ts['test_ece_ew_before_mean']}、NLL {ts['test_nll_before_mean']}；用 Train Group-OOF 拟合温度后 ECE {ts['test_ece_ew_after_mean']}、NLL {ts['test_nll_after_mean']}（argmax 不变）。Risk-Coverage 有效但保守：coverage@risk0.1 = {sel6['confidence']['coverage_at_risk_mean']['risk_0.1']}，高置信错误仍存在（seed42 {ss['high_conf_error_count_seed42']} 个）。"
    )
    lines.append(
        "7. **哪些失败属于数据覆盖限制，哪些属于模型/优化限制？** Camera×Class 覆盖稀疏（仅 20/267 Train Camera 四类齐全，Test 仅 6/57）属于数据覆盖限制；mixed→rime 的稳定错与原型分类器远低于 C1 说明存在特征/类别边界限制；Seed 不稳定错（709）属于训练随机性/小样本边界。"
    )
    lines.append(
        "8. **V3.3 是否改变研究决策？** 没有改变主候选：C1 仍是研究主候选；没有变体在 Val 上超过 C1+0.005；生产保持 none_rule/shadow；G2=0.70 未达成。"
    )
    lines.append("\n## 10. 边界与限制\n")
    lines.append(
        "- Test 是重复观测过的开发性 Holdout；Temporal 全部 exploratory/contaminated，未引用其 0.736。"
    )
    lines.append("- 五 Seed 不足以支撑强显著性声明；报告以估计值、区间、方向一致性为主。")
    lines.append(
        "- Val 曾在 C1 训练中用于 early stopping，不是完全独立的 calibration split；因此 P6 校准/拒识阈值/conformal 主结果均改用 Train 内 Camera-group OOF logits 拟合。"
    )
    lines.append("- 不依赖人工重标或 VLM 解释标签；所有错误来自保存的 logits。")
    lines.append("- 不改变生产配置；未修改正式 Manifest/Split/Test。\n")
    lines.append("## 11. 交付物清单\n")
    for name in (
        "ice_type_v33_p0_audit.json/md、ice_type_v33_environment.json",
        "ice_type_v33_c1_seed_reproduction.json、ice_type_v33_baseline_metrics.csv、ice_type_v33_p1_report.md、ice_type_v33_c1_predictions/",
        "ice_type_v33_confusion_matrix_{seed}.csv/png、ice_type_v33_per_class_metrics.csv、ice_type_v33_error_inventory.csv、ice_type_v33_error_stability.csv、ice_type_v33_error_gallery/、ice_type_v33_p2_error_analysis.md",
        "ice_type_v33_attention_maps/、ice_type_v33_attention_summary.csv、ice_type_v33_occlusion_results.csv、ice_type_v33_p3_patch_diagnostics.md",
        "ice_type_v33_camera_class_coverage.csv、ice_type_v33_camera_entropy.json、ice_type_v33_shared_support_manifest_local.json、ice_type_v33_embedding_geometry.csv、ice_type_v33_camera_metrics_by_seed.csv、ice_type_v33_p4_domain_diagnostics.md",
        "ice_type_v33_head_loss_registry.csv、ice_type_v33_head_loss_seed_summary.csv、ice_type_v33_head_loss_predictions/、ice_type_v33_p5_classifier_boundary.md",
        "ice_type_v33_calibration_metrics.csv、ice_type_v33_reliability_diagrams/、ice_type_v33_risk_coverage.csv/png、ice_type_v33_reject_analysis.csv、ice_type_v33_p6_uncertainty.md",
        "ice_type_v33_p7_hypothesis_register.md、ice_type_v33_p7_targeted_results.csv、ice_type_v33_p7_targeted_report.md",
        "ice_type_v33_final_report.md、ice_type_v33_decision_record.md、ice_type_v33_experiment_registry.csv、ice_type_v33_seed_summary.csv、ice_type_v33_metrics_by_class.csv、ice_type_v33_metrics_by_camera.csv、ice_type_v33_reproduction_commands.md",
        "docs/records/ice-type-research-v33-2026-12-23.md（公开摘要，不含本地数据）",
    ):
        lines.append(f"- {name}")
    lines.append("\n## 12. 复现\n")
    lines.append("见 `ice_type_v33_reproduction_commands.md`。")
    (REPORT_DIR / "ice_type_v33_final_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # ---------------- 决策记录 ----------------
    dlines: list[str] = []
    dlines.append("# PLAN V3.3 决策记录（2026-12-23）\n")
    dlines.append(
        "> 研究阶段：仅研究结论，不是生产准入；`severity.ice_type.mode` 未改（none_rule/shadow）。\n"
    )
    dlines.append("## 决策\n")
    dlines.append(
        "1. 最终研究主候选保留 **C1 ml_patch_attn**（冻结 DINOv3 ViT-S/16，R1/224，valid mask），五 Seed Test Macro-F1 0.5926 ± 0.0368；V3.3 复核与 V3.2 保存 logits 一致（max|diff|≤5.7e-6）。"
    )
    dlines.append(
        "2. 不采用 P5/P7 的任何分类头/损失变体作为主候选：按 Val 选择规则（需超过 C1 Val 0.6247+0.005），没有任何变体达标；P7 在 C1 原读出上替换损失的五 Seed 结果也未超过 C1（mild_ce 0.5913、effective_ce 0.5764）。"
    )
    dlines.append("3. 不采用原型分类器：Test Macro-F1 0.4491 ± 0.0252，远低于 C1。")
    dlines.append(
        f"4. 校准/拒识仅作为研究报告的后处理分析：Train Group-OOF 拟合温度使 Test ECE(等宽) {ts['test_ece_ew_before_mean']}→{ts['test_ece_ew_after_mean']}、NLL {ts['test_nll_before_mean']}→{ts['test_nll_after_mean']}，argmax 不变；不改变生产推理逻辑。"
    )
    dlines.append(
        "5. **不满足生产 G2=0.70** → 保持 `none_rule`/shadow，不启用自动判定；不改变生产配置与线上阈值。"
    )
    dlines.append(
        "6. 不修改正式 Manifest / Split / Test；不修改 SCUT 标签；Temporal 全部标记 exploratory/contaminated。\n"
    )
    dlines.append("## 依据\n")
    dlines.append(
        "- `ice_type_v33_final_report.md` §0/§2/§9；`ice_type_v33_p5_classifier_boundary.md`；`ice_type_v33_p7_targeted_report.md`；`ice_type_v33_p6_uncertainty.md`。\n"
    )
    dlines.append("## 下一步研究建议\n")
    dlines.append(
        "- 解决 mixed→rime 需要更多 mixed 类的独立 Camera 覆盖与人工复核（当前 Train mixed 仅覆盖 74 个 Camera，Test 16 个）；不通过删除难例或改标签提升指标。"
    )
    dlines.append(
        "- 若要改善跨 Camera 泛化，需要按 Camera 的独立校准/验证支持（当前 Val 与 Test Camera 无交集）；暂不做域适应/GroupDRO。"
    )
    dlines.append(
        "- 校准与拒识可在推理侧继续研究（本研究已改用 Train Group-OOF 拟合，避免 early-stopping Val 非独立问题），但仍需独立外部测试验证。\n"
    )
    dlines.append("## 未完成 / 不可行\n")
    dlines.append(
        "- H7-C Camera-conditioned calibration：not_applicable（Val 与 Test 的 Camera 无交集）。"
    )
    dlines.append("- H7-D/E/F：已检验或 not_applicable。")
    (REPORT_DIR / "ice_type_v33_decision_record.md").write_text(
        "\n".join(dlines) + "\n", encoding="utf-8"
    )

    # ---------------- 复现命令 ----------------
    rlines: list[str] = []
    rlines.append("# PLAN V3.3 复现命令\n")
    rlines.append(
        "> 所有命令在 `grid-ice-vision/` 下执行；使用项目 `.venv/bin/python`；不覆盖 V3.2 产物。\n"
    )
    rlines.append("```bash")
    rlines.append("cd grid-ice-vision")
    rlines.append("# P0 审计（只读）")
    rlines.append(".venv/bin/python scripts/audit_v33.py")
    rlines.append("# P1 C1 五 Seed 复核 + 统一预测台账（GPU 可选，默认 cpu 也可）")
    rlines.append(".venv/bin/python scripts/reproduce_v33_c1.py --device cuda:0")
    rlines.append("# P2 错误分析")
    rlines.append(".venv/bin/python scripts/analyze_v33_errors.py")
    rlines.append("# P3 注意力与遮挡干预")
    rlines.append(".venv/bin/python scripts/analyze_v33_attention.py --device cuda:0")
    rlines.append("# P4 Camera×Class 覆盖与特征几何")
    rlines.append(".venv/bin/python scripts/analyze_v33_camera.py")
    rlines.append("# P5 分类头/损失/原型（3 Seed 探索）")
    rlines.append(".venv/bin/python scripts/run_v33_head_ablation.py --device cuda:0")
    rlines.append("# P6 校准与选择性预测（先在 Train 内生成 Camera Group-OOF logits）")
    rlines.append(".venv/bin/python scripts/run_v33_oof_calibration.py --device cuda:0")
    rlines.append(".venv/bin/python scripts/run_v33_calibration.py")
    rlines.append("# P7 定向补充实验（五 Seed）")
    rlines.append(".venv/bin/python scripts/run_v33_targeted.py --device cuda:0")
    rlines.append("# P8 最终复评与报告（补齐 P5 最佳头 seed 45/46）")
    rlines.append(".venv/bin/python scripts/build_v33_report.py --device cuda:0")
    rlines.append("# 质量检查")
    rlines.append("make check")
    rlines.append("```\n")
    rlines.append("## 环境与设备\n")
    rlines.append(
        "- GPU：RTX PRO 5000 72GB × 4；脚本通过 `--device` 显式指定，不假设固定 cuda:2/3。"
    )
    rlines.append(
        "- 每次运行记录 `git_commit`、config sha256、manifest sha256、backbone weight sha256、valid mask fingerprint、cache key、seed。"
    )
    rlines.append(
        "- 不修改正式 Manifest/Split/Test；产物写 `artifacts/reports/ice_type_v33_*` 与 `artifacts/ice_type/v33/`（gitignore）。\n"
    )
    (REPORT_DIR / "ice_type_v33_reproduction_commands.md").write_text(
        "\n".join(rlines) + "\n", encoding="utf-8"
    )
    print(
        f"[P8] done in {time.perf_counter() - t0:.1f}s; candidates={len(candidates)}, registry={len(registry)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
