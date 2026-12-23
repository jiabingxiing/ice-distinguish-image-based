# ruff: noqa: E501
"""PLAN V3.3 P7：结果驱动的定向补充实验（条件性）。

先形成 `p7_hypothesis_register.md`（每项：来源证据 / 可检验假设 / 唯一主要变量 /
对照组 / 数据协议与 Seeds / 预期观察指标 / 失败时结论），再只执行有证据支持的分支：

- H7-A：P2 显示 mixed 召回最低（0.34）且 mixed→rime 为主；P5 显示温和类权重 CE
  在 MLP head 上把 mixed F1 从 0.38 提升到 0.50、Macro-F1 从 0.558 提升到 0.598。
  → 在 **C1 `ml_patch_attn` 原读出与头** 上只改损失为 mild class-weighted CE（alpha=0.5），
  五 Seed（42–46）复评；对照组 = C1（标准 CE）。
- H7-B：同源证据，改用 effective-number class-balanced CE（beta=0.999）。
- H7-C：高置信错误是否集中在少数 Camera → 只做 Camera-conditioned calibration 诊断，
  每组支持足够才报告；不训练新模型。
- H7-D：Mixed 多模态 → 已在 P5 用单/多原型分类器检验（k=1 vs k∈{2,3} 在 Train 内
  Group-CV 选择），结果远低于 C1 → not_applicable/已检验。
- H7-E：注意力 ROI 外 → P3 显示注意力质量 99.8% 在 ROI 内（R1 即 ROI 裁切）→ not_applicable。
- H7-F：组内方差高 → P4 已给出 group-wise error decomposition；不转入 GroupDRO。

产出（artifacts/reports/）：
- ice_type_v33_p7_hypothesis_register.md / .json
- ice_type_v33_p7_targeted_results.csv / .json
- ice_type_v33_p7_targeted_predictions/（本地）
- ice_type_v33_p7_targeted_report.md

用法：
    python scripts/run_v33_targeted.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.evaluation.group_bootstrap import paired_group_bootstrap_delta
from grid_ice_vision.evaluation.ice_type_error_analysis import summarize_predictions
from grid_ice_vision.training.ice_type.v31_train import TokenHead  # noqa: F401
from grid_ice_vision.training.ice_type.v32_eval import seed_everything
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32, make_token_inputs
from grid_ice_vision.training.ice_type.v33_heads import (
    HeadTrainConfig,
    LossSpec,
    train_token_head_with_loss,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    C1_HEAD_KWARGS,
    C1_READOUT,
    CHECKPOINT_DIR,
    CLASSES,
    EMBED_DIM,
    LAYERS,
    PREDICTION_DIR,
    REPORT_DIR,
    SEEDS_FINAL,
    c1_forward,
    c1_logits_path,
    camera_hash,
    ensure_v33_dirs,
    git_commit,
    load_v33_caches,
    load_v33_masks,
    write_csv,
    write_json,
)

FOUR = CLASSES
PRED_DIR = REPORT_DIR / "ice_type_v33_p7_targeted_predictions"

HYPOTHESES: list[dict[str, Any]] = [
    {
        "id": "H7-A",
        "source_evidence": (
            "P2：mixed 召回 0.344（五 Seed 均值），mixed→rime 0.530；类别频数 rime:wet_snow:glaze:mixed "
            "≈ 3.2:1.5:1.4:1。P5：MLP head 上 mild class-weighted CE 把 mixed F1 0.381→0.501、"
            "Macro-F1 0.558→0.598（三 Seed）。"
        ),
        "hypothesis": "在 C1 ml_patch_attn 原读出与头上只把损失换成 mild class-weighted CE，可提升 mixed 召回且不伤害其它类。",
        "primary_variable": "损失函数（CE → mild class-weighted CE，alpha=0.5，权重由训练集计数计算并归一化）",
        "control": "C1 ml_patch_attn + 标准 CE（V3.2 C1，五 Seed）",
        "data_protocol": "Monitor-Holdout；Train 4964 训练 / Val 745 选择 / Test 1517 报告；Seeds 42–46；其余训练控制与 V3.2 完全一致",
        "expected_metrics": "Test Macro-F1、mixed recall/F1、其余三类 F1、Val Macro-F1；逐 Seed 配对 delta（Camera group bootstrap）",
        "failure_conclusion": "若 mixed 召回未提升或 Macro-F1 未超过 C1，则该损失在 C1 读出上无稳定增益，保持 C1",
        "status": "executed",
    },
    {
        "id": "H7-B",
        "source_evidence": "同 H7-A；P5 显示 effective-number CE 同样提升 mixed F1（0.381→0.510）。",
        "hypothesis": "effective-number class-balanced CE（beta=0.999）在 C1 原读出上同样可改善 mixed 且不伤害其它类。",
        "primary_variable": "损失函数（CE → effective-number CE，beta=0.999）",
        "control": "C1 ml_patch_attn + 标准 CE（五 Seed）",
        "data_protocol": "同 H7-A",
        "expected_metrics": "同 H7-A",
        "failure_conclusion": "若无稳定增益则保持 C1；若 mild_ce 与 effective_ce 均无增益，则 P5 的 MLP 头增益不迁移到 C1 读出",
        "status": "executed",
    },
    {
        "id": "H7-C",
        "source_evidence": (
            "P2：seed42 的 181 个高置信错误中，前 4 个 Camera 占 92/181（33/151、25/143、18/159、16/229）；"
            "P4：Camera probe 在 split 内准确率 0.977/0.993（embedding 强含 Camera 信息）。"
        ),
        "hypothesis": "Camera-conditioned calibration（按 Camera 拟合温度）是否可行，取决于每 Camera 的独立 calibration 样本量。",
        "primary_variable": "无（纯诊断：按 Camera 的 calibration 样本支持量）",
        "control": "全局温度 T（P6）",
        "data_protocol": "Val 745 中每 Camera 样本数；Test 只报告",
        "expected_metrics": "每 Camera 的 Val 样本数、高置信错误数、是否达到最小支持（>=30 个 Val 样本）",
        "failure_conclusion": "若支持不足，则只报告 not_applicable，不做 Camera-conditioned calibration",
        "status": "diagnostic_only",
    },
    {
        "id": "H7-D",
        "source_evidence": "P2：mixed 类内多样（mixed→rime 0.53、mixed→glaze 0.11）。P5：单原型 k=1 Test Macro-F1 0.434，多原型（k 在 Train 内 Group-CV 选到 3）0.449，远低于 C1 0.593。",
        "hypothesis": "Mixed 多模态是否可用少量类内原型分类器解决？",
        "primary_variable": "每类原型数 k（1 vs 2–3，Train 内 near_dup_group Group-CV 选择）",
        "control": "C1 ml_patch_attn 头；单原型 k=1",
        "data_protocol": "Train 内 4-fold near_dup_group Group-CV 选 k；Test 只报告",
        "expected_metrics": "Macro-F1、mixed recall",
        "failure_conclusion": "已检验：多原型未解决 mixed 问题，原型分类器整体远低于 C1；不进入 P8 候选",
        "status": "tested_in_P5",
    },
    {
        "id": "H7-E",
        "source_evidence": "P3：五 Seed 注意力质量落在 ROI 内 99.7–99.9%，ROI 外 ≤0.3%（R1 视图本身即 ROI 裁切）。",
        "hypothesis": "是否存在注意力集中于 ROI 外需要 ROI prior/patch mask 干预？",
        "primary_variable": "无",
        "control": "无",
        "data_protocol": "无（P3 已诊断）",
        "expected_metrics": "mass_outside_roi",
        "failure_conclusion": "not_applicable：R1 裁切后 ROI 外 patch 极少，无 ROI prior 干预空间",
        "status": "not_applicable",
    },
    {
        "id": "H7-F",
        "source_evidence": "P4：Test Camera macro-F1 均值 0.435–0.502，Camera std 0.31–0.35，worst-10 0–0.095；但 57 个 Camera 中仅 42 个样本量 ≥5。",
        "hypothesis": "组内方差是否来自 Camera×Class 覆盖不足？",
        "primary_variable": "无（纯诊断）",
        "control": "无",
        "data_protocol": "P4 已给出 Camera×Class 覆盖、shared-support 子集与 group-wise error decomposition",
        "expected_metrics": "shared-support 子集 Camera macro mean、每类 Camera 覆盖数",
        "failure_conclusion": "不转入 GroupDRO；只报告覆盖限制",
        "status": "not_applicable",
    },
]


def _paired_delta(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    y: np.ndarray,
    cameras: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    a = logits_a.argmax(1)
    b = logits_b.argmax(1)
    groups = [camera_hash(str(c)) for c in cameras.tolist()]
    d = paired_group_bootstrap_delta(a, b, y, groups, n_classes=4, n_resamples=1000, seed=seed)
    return {
        "delta_macro_f1": d["delta"],
        "ci_low": d["ci_low"],
        "ci_high": d["ci_high"],
        "p_positive": d["p_positive"],
        "n_resamples": d["n_resamples"],
        "group_unit": "camera_id_hash",
    }


def _write_register() -> None:
    lines = ["# PLAN V3.3 P7 假设登记表（p7_hypothesis_register）\n"]
    lines.append(
        "> 只有对应 P2–P6 已观察证据的分支才执行；无充分证据的分支标记 not_applicable，不视为失败。\n"
    )
    for h in HYPOTHESES:
        lines.append(f"## {h['id']}（status: {h['status']}）\n")
        lines.append(f"- **来源证据**：{h['source_evidence']}")
        lines.append(f"- **可检验假设**：{h['hypothesis']}")
        lines.append(f"- **唯一主要变量**：{h['primary_variable']}")
        lines.append(f"- **对照组**：{h['control']}")
        lines.append(f"- **数据协议与 Seeds**：{h['data_protocol']}")
        lines.append(f"- **预期观察指标**：{h['expected_metrics']}")
        lines.append(f"- **失败时结论**：{h['failure_conclusion']}\n")
    (REPORT_DIR / "ice_type_v33_p7_hypothesis_register.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_json(REPORT_DIR / "ice_type_v33_p7_hypothesis_register.json", {"hypotheses": HYPOTHESES})


def _camera_calibration_diagnostic() -> dict[str, Any]:
    """H7-C：按 Camera 的 Val 样本支持量（只诊断，不拟合 Camera-conditioned T）。"""
    with np.load(PREDICTION_DIR / "c1_seed42_val.npz", allow_pickle=False) as z:
        val_cams = np.asarray(z["camera_ids"]).astype(str)
    with np.load(PREDICTION_DIR / "c1_seed42_test.npz", allow_pickle=False) as z:
        te_cams = np.asarray(z["camera_ids"]).astype(str)
        np.asarray(z["y"], dtype=np.int64)
        np.asarray(z["logits"], dtype=np.float32)
        np.asarray(z["image_ids"]).astype(str)
    import csv

    inv_rows = list(
        csv.DictReader((REPORT_DIR / "ice_type_v33_error_inventory.csv").open(encoding="utf-8"))
    )
    hc_by_cam: dict[str, int] = {}
    err_by_cam: dict[str, int] = {}
    for r in inv_rows:
        if r["seed"] != "42":
            continue
        cam = r["camera_id_hash"]
        err_by_cam[cam] = err_by_cam.get(cam, 0) + 1
        if r["high_confidence_error"] == "1":
            hc_by_cam[cam] = hc_by_cam.get(cam, 0) + 1
    from collections import Counter

    val_cam_counts = Counter(val_cams.tolist())
    test_cam_counts = Counter(te_cams.tolist())
    per_cam = []
    for cam, n_test in sorted(test_cam_counts.items(), key=lambda kv: -kv[1]):
        h = camera_hash(cam)
        per_cam.append(
            {
                "camera_id_hash": h,
                "n_test": int(n_test),
                "n_val": int(val_cam_counts.get(cam, 0)),
                "seed42_errors": int(err_by_cam.get(h, 0)),
                "seed42_high_conf_errors": int(hc_by_cam.get(h, 0)),
                # 正式 split 按 Camera 分组：Test 的 Camera 不会出现在 Val
                "val_support_ge_30": bool(val_cam_counts.get(cam, 0) >= 30),
            }
        )
    # 按 Camera 身份条件校准需要同一 Camera 有独立 calibration 样本；
    # Val 与 Test 的 Camera 集合完全不重叠（split 按 Camera 分组），因此不可行。
    overlap_cams = set(val_cam_counts) & set(test_cam_counts)
    n_supported = sum(1 for r in per_cam if r["val_support_ge_30"])
    return {
        "rule": (
            "Camera-conditioned calibration 需要同一 Camera 有独立 calibration 样本（>=30）；"
            "正式 split 按 Camera 分组，Val 与 Test 的 Camera 完全不重叠"
        ),
        "n_test_cameras": len(per_cam),
        "n_cameras_in_both_val_and_test": len(overlap_cams),
        "n_cameras_val_support_ge_30": n_supported,
        "max_val_support_per_camera": max(val_cam_counts.values()) if val_cam_counts else 0,
        "n_cameras_with_val_support": len(val_cam_counts),
        "per_camera": per_cam,
        "decision": (
            "not_applicable：Val 与 Test 的 Camera 集合无交集（split 按 Camera 分组），"
            "无法为任何 Test Camera 提供独立的 Camera 级校准样本；不做 Camera-conditioned calibration"
            if len(overlap_cams) == 0
            else (
                "partial：仅交集内且支持足够的 Camera 可做 Camera-conditioned calibration"
                if n_supported == 0
                else "partial：部分 Camera 可做 Camera-conditioned calibration"
            )
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    _write_register()

    caches = load_v33_caches()
    masks = load_v33_masks()
    tr_tokens = make_token_inputs(caches["train"], masks["train"])
    va_tokens = make_token_inputs(caches["val"], masks["val"])
    te_tokens = make_token_inputs(caches["test"], masks["test"])
    y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
    y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
    y_te = np.asarray(caches["test"]["y"], dtype=np.int64)
    te_cams = np.asarray(caches["test"]["monitor_ids"]).astype(str)
    te_ids = np.asarray(caches["test"]["image_ids"]).astype(str)
    np.asarray(caches["test"]["years"]).astype(str)
    n_layers = len(LAYERS)

    # C1 基线（五 seed 保存的 test logits 与 val logits）
    c1_test: dict[int, np.ndarray] = {}
    c1_val: dict[int, np.ndarray] = {}
    for s in SEEDS_FINAL:
        with np.load(c1_logits_path(s), allow_pickle=False) as z:
            c1_test[s] = np.asarray(z["logits"], dtype=np.float32)
        with np.load(PREDICTION_DIR / f"c1_seed{s}_val.npz", allow_pickle=False) as z:
            c1_val[s] = np.asarray(z["logits"], dtype=np.float32)

    loss_specs = {
        "mild_ce_a0.5": LossSpec(
            "mild_ce_a0.5",
            "mild_ce",
            alpha=0.5,
            description="温和类权重 CE（w ∝ (N/N_c)^0.5）",
        ),
        "effective_ce_b0.999": LossSpec(
            "effective_ce_b0.999",
            "effective_ce",
            beta=0.999,
            description="Effective-number class-balanced CE（beta=0.999）",
        ),
    }
    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, ls in loss_specs.items():
        variant = f"C1_{name}"
        seed_recs: list[dict[str, Any]] = []
        for seed in seeds:
            logits_test = None
            logits_val = None
            info: dict[str, Any] = {}
            ckpt = CHECKPOINT_DIR / f"v33_{variant}_seed{seed}.pt"
            pred_npz = PRED_DIR / f"{variant}_seed{seed}.npz"
            if args.skip_training and pred_npz.exists():
                with np.load(pred_npz, allow_pickle=False) as z:
                    logits_test = np.asarray(z["logits"], dtype=np.float32)
                with np.load(PRED_DIR / f"{variant}_seed{seed}_val.npz", allow_pickle=False) as z:
                    logits_val = np.asarray(z["logits"], dtype=np.float32)
            else:
                seed_everything(seed)
                head = TokenHeadV32(
                    C1_READOUT,
                    embed_dim=EMBED_DIM,
                    num_layers=n_layers,
                    hidden=int(C1_HEAD_KWARGS["hidden"]),
                    dropout=float(C1_HEAD_KWARGS["dropout"]),
                    attn_hidden=int(C1_HEAD_KWARGS["attn_hidden"]),
                )
                cfg = HeadTrainConfig(
                    epochs=args.epochs,
                    batch_size=64,
                    lr=1e-3,
                    weight_decay=1e-4,
                    dropout=float(C1_HEAD_KWARGS["dropout"]),
                    hidden=int(C1_HEAD_KWARGS["hidden"]),
                    patience=8,
                    seed=seed,
                    device=args.device,
                )
                head, info = train_token_head_with_loss(
                    head,
                    tr_tokens,
                    y_tr,
                    va_tokens,
                    y_va,
                    loss_spec=ls,
                    cfg=cfg,
                )
                torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, ckpt)
                logits_test = np.asarray(
                    c1_forward(head, te_tokens, device=args.device, batch_size=64)["logits"],
                    dtype=np.float32,
                )
                logits_val = np.asarray(
                    c1_forward(head, va_tokens, device=args.device, batch_size=64)["logits"],
                    dtype=np.float32,
                )
                np.savez_compressed(
                    pred_npz,
                    logits=logits_test,
                    y=y_te,
                    image_ids=te_ids,
                    camera_ids=te_cams,
                    seed=np.asarray([seed]),
                    variant=np.asarray([variant]),
                )
                np.savez_compressed(
                    PRED_DIR / f"{variant}_seed{seed}_val.npz",
                    logits=logits_val,
                    y=y_va,
                    seed=np.asarray([seed]),
                )
            summ = summarize_predictions(logits_test, y_te)
            val_f1 = round(float(macro_f1(logits_val.argmax(1), y_va, 4)), 4)
            delta = _paired_delta(logits_test, c1_test[seed], y_te, te_cams, seed=seed)
            rec = {
                "variant": variant,
                "loss": ls.kind,
                "seed": seed,
                "macro_f1": summ["macro_f1"],
                "accuracy": summ["accuracy"],
                "balanced_accuracy": summ["balanced_accuracy"],
                "macro_precision": summ["macro_precision"],
                "macro_recall": summ["macro_recall"],
                "pr_auc_macro": summ["pr_auc"]["macro"],
                "val_macro_f1": val_f1,
                "per_class_f1": {k: summ["per_class"][k]["f1"] for k in FOUR},
                "per_class_recall": {k: summ["per_class"][k]["recall"] for k in FOUR},
                "per_class_precision": {k: summ["per_class"][k]["precision"] for k in FOUR},
                "best_epoch": info.get("best_epoch"),
                "best_val_macro_f1_traininfo": info.get("best_val_macro_f1"),
                "paired_delta_vs_c1": delta,
                "c1_test_macro_f1": round(float(macro_f1(c1_test[seed].argmax(1), y_te, 4)), 4),
            }
            seed_recs.append(rec)
            rows.append(
                {
                    "variant": variant,
                    "loss": ls.kind,
                    "seed": seed,
                    "macro_f1": rec["macro_f1"],
                    "accuracy": rec["accuracy"],
                    "balanced_accuracy": rec["balanced_accuracy"],
                    "macro_precision": rec["macro_precision"],
                    "macro_recall": rec["macro_recall"],
                    "pr_auc_macro": rec["pr_auc_macro"],
                    "val_macro_f1": rec["val_macro_f1"],
                    "f1_glaze": rec["per_class_f1"]["glaze"],
                    "f1_rime": rec["per_class_f1"]["rime"],
                    "f1_wet_snow": rec["per_class_f1"]["wet_snow"],
                    "f1_mixed": rec["per_class_f1"]["mixed"],
                    "recall_glaze": rec["per_class_recall"]["glaze"],
                    "recall_rime": rec["per_class_recall"]["rime"],
                    "recall_wet_snow": rec["per_class_recall"]["wet_snow"],
                    "recall_mixed": rec["per_class_recall"]["mixed"],
                    "delta_vs_c1": delta["delta_macro_f1"],
                    "delta_ci_low": delta["ci_low"],
                    "delta_ci_high": delta["ci_high"],
                    "best_epoch": rec["best_epoch"],
                }
            )
            print(
                f"[P7] {variant} seed={seed} test_macro_f1={rec['macro_f1']} "
                f"val={val_f1} delta_vs_c1={delta['delta_macro_f1']}",
                flush=True,
            )
        f1s = [r["macro_f1"] for r in seed_recs]
        c1s = [r["c1_test_macro_f1"] for r in seed_recs]
        results[variant] = {
            "loss": ls.kind,
            "description": ls.description,
            "seeds": seeds,
            "per_seed": seed_recs,
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s, ddof=1)), 4),
            "c1_macro_f1_mean": round(float(np.mean(c1s)), 4),
            "mean_paired_delta": round(
                float(np.mean([r["paired_delta_vs_c1"]["delta_macro_f1"] for r in seed_recs])), 4
            ),
            "n_seeds_delta_positive": int(
                sum(1 for r in seed_recs if r["paired_delta_vs_c1"]["delta_macro_f1"] > 0)
            ),
            "per_class_f1_mean": {
                k: round(float(np.mean([r["per_class_f1"][k] for r in seed_recs])), 4) for k in FOUR
            },
            "per_class_recall_mean": {
                k: round(float(np.mean([r["per_class_recall"][k] for r in seed_recs])), 4)
                for k in FOUR
            },
            "val_macro_f1_mean": round(float(np.mean([r["val_macro_f1"] for r in seed_recs])), 4),
        }

    write_csv(REPORT_DIR / "ice_type_v33_p7_targeted_results.csv", rows)
    cam_cal = _camera_calibration_diagnostic()
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "hypotheses": HYPOTHESES,
        "results": results,
        "camera_calibration_diagnostic": cam_cal,
        "protocol": {
            "seeds": seeds,
            "train": "monitor_holdout train (4964)",
            "val": "monitor_holdout val (745)",
            "test": "monitor_holdout test (1517)",
            "test_used_for_selection": False,
            "selection_rule": "Val Macro-F1（与 C1 五 Seed Val 均值比较）；Test 只报告",
        },
        "notes": [
            "H7-A/B 只改变损失函数；读出（ml_patch_attn）、头结构、优化器、epoch budget、early stopping 与 V3.2 一致",
            "H7-C 只做 Camera 支持量诊断，未拟合 Camera-conditioned 温度",
            "H7-D/E/F 标记为 tested_in_P5 / not_applicable，不重复执行",
        ],
    }
    write_json(REPORT_DIR / "ice_type_v33_p7_targeted.json", payload)

    # 报告
    c1_val_mean = round(
        float(np.mean([macro_f1(c1_val[s].argmax(1), y_va, 4) for s in SEEDS_FINAL])), 4
    )
    lines = ["# PLAN V3.3 P7：结果驱动的定向补充实验\n"]
    lines.append(
        f"> 生成时间：{payload['generated_at']}；commit `{payload['git_commit']}`；Seeds={seeds}\n"
    )
    lines.append("> 仅执行有 P2–P6 证据支持的分支；负结果如实保留。\n")
    lines.append("## 1. 假设登记（摘要）\n")
    lines.append("| ID | status | 主要变量 | 对照组 |")
    lines.append("|---|---|---|---|")
    for h in HYPOTHESES:
        lines.append(f"| {h['id']} | {h['status']} | {h['primary_variable']} | {h['control']} |")
    lines.append("\n（完整登记见 `ice_type_v33_p7_hypothesis_register.md`。）\n")
    lines.append("## 2. H7-A / H7-B：C1 读出 + 温和类权重 CE / effective-number CE（五 Seed）\n")
    lines.append(
        f"- C1（标准 CE）Test Macro-F1 = 0.5926 ± 0.0368；C1 Val 五 Seed 均值 = {c1_val_mean}"
    )
    lines.append(
        "\n| variant | Test Macro-F1 mean±std | Val Macro-F1 mean | 配对 delta vs C1（均值） | delta>0 的 Seed 数 | F1 glaze | F1 rime | F1 wet_snow | F1 mixed | mixed recall |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for variant, d in results.items():
        pc = d["per_class_f1_mean"]
        pr = d["per_class_recall_mean"]
        lines.append(
            f"| {variant} | {d['macro_f1_mean']} ± {d['macro_f1_std']} | {d['val_macro_f1_mean']} | {d['mean_paired_delta']} | {d['n_seeds_delta_positive']}/5 | {pc['glaze']} | {pc['rime']} | {pc['wet_snow']} | {pc['mixed']} | {pr['mixed']} |"
        )
    lines.append(
        "\n逐 Seed 结果与 Camera group bootstrap 配对 delta 见 `ice_type_v33_p7_targeted_results.csv`。"
    )
    lines.append("\n## 3. H7-C：Camera-conditioned calibration 可行性诊断\n")
    lines.append(
        f"- 规则：{cam_cal['rule']}；Test Camera 数 {cam_cal['n_test_cameras']}；"
        f"Val∩Test 的 Camera 数 = {cam_cal['n_cameras_in_both_val_and_test']}；"
        f"达到 ≥30 个 Val 样本的 Camera 数 = {cam_cal['n_cameras_val_support_ge_30']}；"
        f"每 Camera Val 最大样本数 = {cam_cal['max_val_support_per_camera']}"
    )
    lines.append(f"- 结论：{cam_cal['decision']}")
    lines.append("\n## 4. 不执行的分支\n")
    for h in HYPOTHESES:
        if h["status"] in ("not_applicable", "tested_in_P5", "diagnostic_only"):
            lines.append(f"- {h['id']}（{h['status']}）：{h['failure_conclusion']}")
    lines.append("\n## 5. 复现命令\n")
    lines.append(
        "```bash\ncd grid-ice-vision\n.venv/bin/python scripts/run_v33_targeted.py --device cuda:0\n```"
    )
    (REPORT_DIR / "ice_type_v33_p7_targeted_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[P7] done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
