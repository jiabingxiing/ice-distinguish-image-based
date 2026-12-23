# ruff: noqa: E501
"""PLAN V3.4 P4a：Mixed 复合形态辅助二分类判别（M0–M2，及受限 γ 与 pairwise margin 检验）。

辅助标签只由现有 `mixed`（index 3）与非 `mixed` 自动派生，不使用任何新标注。
主推理输出默认保留四分类头 argmax（γ=0）；γ 仅用 Train 内 leave-one-fold-out 规则检验。

用法：
    uv run python scripts/run_v34_mixed_aux.py --device auto --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    import numpy as np

    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        METRICS_DIR_V34,
        PREDICTION_DIR_V34,
        REPORT_DIR_V34,
        ensure_v34_dirs,
        load_group_folds,
        write_csv_rows,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()

    # M0 与 P2_C1 同模型配置，在同 folds/seed 下直接复用已完成的 P2_C1 OOF（严禁重跑不同配置冒充）
    m0_summary_path = METRICS_DIR_V34 / "P2_C1_summary.json"
    if m0_summary_path.exists():
        m0_summary = json.loads(m0_summary_path.read_text(encoding="utf-8"))
        # 若 P2_C1 已含所有当前 seeds，直接建立 M0 索引别名摘要（复用 predictions，注明来源）
        m0_summary = dict(m0_summary)
        m0_summary["candidate_id"] = "M0"
        m0_summary["note"] = (
            "M0 = P2_C1 C1 baseline (identical config, folds and seeds; predictions reused without retraining)"
        )
        write_json(METRICS_DIR_V34 / "P4a_M0_summary.json", m0_summary)
        for s in seeds:
            src = PREDICTION_DIR_V34 / f"P2_C1_oof_seed{s}.npz"
            if src.exists():
                dst = PREDICTION_DIR_V34 / f"P4a_M0_oof_seed{s}.npz"
                if not dst.exists():
                    import shutil

                    shutil.copyfile(src, dst)
    else:
        m0_summary = run_cv_experiment(
            CVExperimentSpec(
                experiment_id="P4a_M0",
                phase="P4a",
                hypothesis_id="H2",
                candidate_id="M0",
                use_c1_exact=True,
                seeds=seeds,
                notes="M0 C1 baseline",
            ),
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
        )

    summaries: dict[str, dict[str, Any]] = {"M0": m0_summary}
    for cid, lam in (("M1", 0.25),):
        exp_id = f"P4a_{cid}"
        sf = METRICS_DIR_V34 / f"{exp_id}_summary.json"
        if sf.exists() and not args.no_resume:
            summaries[cid] = json.loads(sf.read_text(encoding="utf-8"))
        else:
            summaries[cid] = run_cv_experiment(
                CVExperimentSpec(
                    experiment_id=exp_id,
                    phase="P4a",
                    hypothesis_id="H2",
                    candidate_id=cid,
                    model_cfg={"lambda_mixed": lam},
                    lambda_mixed=lam,
                    seeds=seeds,
                    notes=f"C1 + Mixed auxiliary BCE lambda_m={lam} (invariant model loop with lambda_m>0)",
                ),
                device=device,
                folds_payload=payload,
                resume=not args.no_resume,
                compare_to="P4a_M0",
            )

    # M2 预注册补充点规则（只看 Train OOF M1 vs M0，绝不看 Monitor Test）：
    # 若 M1 mixed Recall 提升但非 mixed 误报也上升或总体 Macro-F1 下降 -> 取更小 λ=0.10；
    # 若 M1 主任务与 mixed 同时稳定改善（OOF macro 提升） -> 取更大 λ=0.50 测上界；其它情况取 λ=0.10。
    m1_f1 = summaries["M1"]["pooled_macro_f1_mean"]
    m0_f1 = summaries["M0"]["pooled_macro_f1_mean"]
    m1_mr = summaries["M1"]["mixed_recall_mean"]
    m0_mr = summaries["M0"]["mixed_recall_mean"]
    lambda_m2 = 0.50 if (m1_f1 > m0_f1 and m1_mr > m0_mr) else 0.10
    sf2 = METRICS_DIR_V34 / "P4a_M2_summary.json"
    if sf2.exists() and not args.no_resume:
        prev2 = json.loads(sf2.read_text(encoding="utf-8"))
        prev_lam = float(prev2["spec"]["lambda_mixed"])
        if abs(prev_lam - lambda_m2) > 1e-6:
            summaries["M2"] = run_cv_experiment(
                CVExperimentSpec(
                    experiment_id="P4a_M2",
                    phase="P4a",
                    hypothesis_id="H2",
                    candidate_id="M2",
                    model_cfg={"lambda_mixed": lambda_m2},
                    lambda_mixed=lambda_m2,
                    seeds=seeds,
                    notes=f"M2 preregistered sensitivity lambda_m={lambda_m2} (rule: 0.50 if M1 macro&mixed recall both improve else 0.10)",
                ),
                device=device,
                folds_payload=payload,
                resume=True,
                compare_to="P4a_M0",
            )
        else:
            summaries["M2"] = prev2
    else:
        summaries["M2"] = run_cv_experiment(
            CVExperimentSpec(
                experiment_id="P4a_M2",
                phase="P4a",
                hypothesis_id="H2",
                candidate_id="M2",
                model_cfg={"lambda_mixed": lambda_m2},
                lambda_mixed=lambda_m2,
                seeds=seeds,
                notes=f"M2 preregistered sensitivity lambda_m={lambda_m2} (rule: 0.50 if M1 macro&mixed recall both improve else 0.10)",
            ),
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P4a_M0",
        )

    # 受限 γ 融合检验：仅用 Train OOF 做 leave-one-fold-out 嵌套选择 γ∈{0.0,0.1,0.2,0.3}（外层 fold f 的 γ 只用其余 3 折 OOF 选）
    from grid_ice_vision.training.ice_type.v34_protocol import compute_oof_metrics

    gamma_nested: dict[str, Any] = {}
    for cid in ("M1", "M2"):
        per_seed_f1_gamma: list[float] = []
        per_seed_f1_argmax: list[float] = []
        chosen_gammas: list[list[float]] = []
        for s in seeds:
            with np.load(
                PREDICTION_DIR_V34 / f"P4a_{cid}_oof_seed{s}.npz", allow_pickle=False
            ) as z:
                lg = np.asarray(z["logits"], dtype=np.float64)
                y = np.asarray(z["y"], dtype=np.int64)
                cams = np.asarray(z["camera_ids"]).astype(str)
                ids = np.asarray(z["image_ids"]).astype(str)
                ml = np.asarray(z["mixed_logit"], dtype=np.float64)
            fids = np.asarray(
                [payload["sample_fold"][str(i)] for i in ids.tolist()], dtype=np.int64
            )
            lg_g = lg.copy()
            cg_fold: list[float] = []
            for f in range(int(payload["n_folds"])):
                trm = fids != f
                vam = fids == f
                best_g, best_s = 0.0, -1.0
                for g in (0.0, 0.1, 0.2, 0.3):
                    cand = lg[trm].copy()
                    cand[:, 3] += g * ml[trm]
                    mf1 = compute_oof_metrics(cand, y[trm], cams[trm], n_bootstrap=0)[
                        "pooled_macro_f1"
                    ]
                    if mf1 > best_s:
                        best_s, best_g = mf1, g
                cg_fold.append(best_g)
                lg_g[vam, 3] += best_g * ml[vam]
            chosen_gammas.append(cg_fold)
            per_seed_f1_gamma.append(
                compute_oof_metrics(lg_g, y, cams, n_bootstrap=0)["pooled_macro_f1"]
            )
            per_seed_f1_argmax.append(
                compute_oof_metrics(lg, y, cams, n_bootstrap=0)["pooled_macro_f1"]
            )
        gamma_nested[cid] = {
            "gamma_rule": "leave-one-fold-out selection from {0.0,0.1,0.2,0.3} on other 3 folds' Train OOF only",
            "chosen_gamma_per_seed_folds": chosen_gammas,
            "oof_macro_f1_with_nested_gamma_mean": round(float(np.mean(per_seed_f1_gamma)), 6),
            "oof_macro_f1_argmax_mean": round(float(np.mean(per_seed_f1_argmax)), 6),
        }
    write_json(METRICS_DIR_V34 / "p4a_gamma_nested_check.json", gamma_nested)

    # 可选 Pairwise Margin：只有当 Train OOF 仍显示 mixed↔rime 是主要混淆且 M1 对 mixed→rime 改善不足时才做一个有限实验
    m0_cm = np.asarray(m0_summary["confusion_matrix_mean_logits"], dtype=np.int64)
    m1_cm = np.asarray(summaries["M1"]["confusion_matrix_mean_logits"], dtype=np.int64)
    m1_m2r = float(m1_cm[3, 1] / m1_cm[3].sum()) if m1_cm[3].sum() else 0.0
    m0_m2r = float(m0_cm[3, 1] / m0_cm[3].sum()) if m0_cm[3].sum() else 0.0
    top_conf_is_mixed_rime = bool(np.argmax(m0_cm[3]) == 1 or m0_m2r > 0.30)
    pairwise_status = "not_applicable"
    pairwise_summary: dict[str, Any] | None = None
    if top_conf_is_mixed_rime and (m0_m2r - m1_m2r) < 0.03:
        pairwise_summary = run_cv_experiment(
            CVExperimentSpec(
                experiment_id="P4a_MPM",
                phase="P4a",
                hypothesis_id="H2",
                candidate_id="MPM",
                model_cfg={
                    "lambda_mixed": 0.25,
                    "pairwise_margin_weight": 0.1,
                    "pairwise_margin": 1.0,
                },
                lambda_mixed=0.25,
                pairwise_margin_weight=0.1,
                seeds=seeds,
                notes="Conditional pairwise mixed-rime margin loss (weight=0.1, margin=1.0) because M1 mixed->rime reduction < 0.03 and mixed->rime remains major confusion",
            ),
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P4a_M0",
        )
        pairwise_status = "tested"

    # 混淆按 Camera 统计 CSV（mixed→rime 与 false mixed 每 Camera 变化）
    cm_cam_rows: list[dict[str, Any]] = []
    for cid in ("M1", "M2"):
        for s in seeds:
            b_p = PREDICTION_DIR_V34 / f"P4a_M0_oof_seed{s}.npz"
            c_p = PREDICTION_DIR_V34 / f"P4a_{cid}_oof_seed{s}.npz"
            if not b_p.exists() or not c_p.exists():
                continue
            with np.load(b_p, allow_pickle=False) as zb, np.load(c_p, allow_pickle=False) as zc:
                yb = np.asarray(zb["y"], dtype=np.int64)
                pb = np.asarray(zb["logits"]).argmax(axis=1)
                pc = np.asarray(zc["logits"]).argmax(axis=1)
                cams = np.asarray(zc["camera_ids"]).astype(str)
            from grid_ice_vision.training.ice_type.v34_protocol import camera_hash_str

            for cam in sorted(set(cams.tolist())):
                m = cams == cam
                m_true = m & (yb == 3)
                cm_cam_rows.append(
                    {
                        "candidate_id": cid,
                        "seed": s,
                        "camera_hash": camera_hash_str(cam),
                        "n_camera": int(m.sum()),
                        "n_mixed_true": int(m_true.sum()),
                        "base_mixed_to_rime_n": int(((pb == 1) & (yb == 3) & m).sum()),
                        "cand_mixed_to_rime_n": int(((pc == 1) & (yb == 3) & m).sum()),
                        "base_false_mixed_n": int(((pb == 3) & (yb != 3) & m).sum()),
                        "cand_false_mixed_n": int(((pc == 3) & (yb != 3) & m).sum()),
                    }
                )
    write_csv_rows(METRICS_DIR_V34 / "p4_mixed_confusion_by_camera.csv", cm_cam_rows)
    # 预测 npz 汇总指针（计划命名 predictions/p4_mixed_oof_predictions.*）
    import shutil

    p_ref = PREDICTION_DIR_V34 / "P4a_M1_oof_seed42.npz"
    if p_ref.exists():
        shutil.copyfile(p_ref, PREDICTION_DIR_V34 / "p4_mixed_oof_predictions_seed42.npz")

    ab_rows: list[dict[str, Any]] = []
    for cid in ("M0", "M1", "M2"):
        s = summaries[cid]
        cm = np.asarray(s["confusion_matrix_mean_logits"], dtype=np.int64)
        m2r = float(cm[3, 1] / cm[3].sum()) if cm[3].sum() else 0.0
        ab_rows.append(
            {
                "candidate_id": cid,
                "lambda_m": 0.0 if cid == "M0" else (0.25 if cid == "M1" else lambda_m2),
                "inference_rule": "4-class main head argmax (gamma=0)",
                "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
                "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                "mixed_precision_mean": round(
                    float(
                        s["confusion_matrix_mean_logits"][3][3]
                        / max(
                            sum(cm[3][c] for c in range(4))
                            if False
                            else sum(cm[r][3] for r in range(4)),
                            1,
                        )
                    ),
                    6,
                ),
                "mixed_recall_mean": s["mixed_recall_mean"],
                "mixed_f1_mean": s["mixed_f1_mean"],
                "mixed_to_rime_rate_mean_logits": round(m2r, 6),
                "false_mixed_count_mean_logits": int(sum(cm[r][3] for r in range(4) if r != 3)),
                "glaze_recall_mean": s["per_class_recall_mean_over_seeds"]["glaze"],
                "rime_recall_mean": s["per_class_recall_mean_over_seeds"]["rime"],
                "wet_snow_recall_mean": s["wet_snow_recall_mean"],
                "paired_delta_macro_f1_per_seed": s.get("paired_delta_vs_P4a_M0", {}).get(
                    "per_seed_mean_macro_f1_delta", []
                ),
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p4_mixed_aux_ablation.csv", ab_rows)

    m1_s = summaries["M1"]
    m2_s = summaries["M2"]
    md = f"""# PLAN V3.4 P4a Mixed 复合形态辅助判别报告（H2）

## 假设
由原四类标签自动派生的 `mixed vs non-mixed` 辅助 BCE 能强化复合形态的判别边界，减少 `mixed → rime`，而不使大量非 mixed 错判为 Mixed。

## 协议
- 辅助标签：`y_mixed = 1 if ice_type == mixed else 0`（无新增标注、无外部标签、不改变四类定义）。
- 结构：共享 Patch 表征 + 四分类主头 `W_4 z` + 二分类辅助头 `W_m z`（`M1` λ_m=0.25，`M2` λ_m={lambda_m2}，由预注册 Train-OOF 规则选定）。
- 主推理策略：**四分类主头 argmax（γ=0）**，辅助头只作训练正则与离线诊断。
- Folds 与 Seeds：与 P2 C1 完全相同的 4-fold 和 Seed {list(seeds)}，early stopping 只看 inner-dev Macro-F1（与 M0/P2 相同的 Inner-dev 划分规则）。

## 结果（主口径：γ=0 argmax）
| ID | 模型 | OOF Macro-F1 (mean±std) | Camera-macro | Mixed P/R/F1（Recall/F1 见右） | Mixed Recall / F1 | mixed→rime 率 | 非 mixed 误报 Mixed 数 | 其余三类 Recall (g/r/w) | paired Macro-F1 Δ vs M0 |
|---|---|---|---|---|---|---|---|---|---|
| M0 | C1 基线（复用 P2_C1） | {m0_summary["pooled_macro_f1_mean"]:.4f}±{m0_summary["pooled_macro_f1_std_across_seeds"]:.4f} | {m0_summary["camera_macro_f1_mean_over_seeds"]:.4f} | — | {m0_summary["mixed_recall_mean"]:.4f} / {m0_summary["mixed_f1_mean"]:.4f} | {m0_m2r:.4f} | {int(sum(m0_cm[r][3] for r in range(4) if r != 3))} | {m0_summary["per_class_recall_mean_over_seeds"]["glaze"]:.4f} / {m0_summary["per_class_recall_mean_over_seeds"]["rime"]:.4f} / {m0_summary["per_class_recall_mean_over_seeds"]["wet_snow"]:.4f} | baseline |
| M1 | + BCE λ_m=0.25 | {m1_s["pooled_macro_f1_mean"]:.4f}±{m1_s["pooled_macro_f1_std_across_seeds"]:.4f} | {m1_s["camera_macro_f1_mean_over_seeds"]:.4f} | — | {m1_s["mixed_recall_mean"]:.4f} / {m1_s["mixed_f1_mean"]:.4f} | {m1_m2r:.4f} | {int(sum(m1_cm[r][3] for r in range(4) if r != 3))} | {m1_s["per_class_recall_mean_over_seeds"]["glaze"]:.4f} / {m1_s["per_class_recall_mean_over_seeds"]["rime"]:.4f} / {m1_s["per_class_recall_mean_over_seeds"]["wet_snow"]:.4f} | {m1_s.get("paired_delta_vs_P4a_M0", {}).get("per_seed_mean_macro_f1_delta")} |
| M2 | + BCE λ_m={lambda_m2} | {m2_s["pooled_macro_f1_mean"]:.4f}±{m2_s["pooled_macro_f1_std_across_seeds"]:.4f} | {m2_s["camera_macro_f1_mean_over_seeds"]:.4f} | — | {m2_s["mixed_recall_mean"]:.4f} / {m2_s["mixed_f1_mean"]:.4f} | {float(np.asarray(m2_s["confusion_matrix_mean_logits"])[3][1] / max(np.asarray(m2_s["confusion_matrix_mean_logits"])[3].sum(), 1)):.4f} | {int(sum(np.asarray(m2_s["confusion_matrix_mean_logits"])[r][3] for r in range(4) if r != 3))} | {m2_s["per_class_recall_mean_over_seeds"]["glaze"]:.4f} / {m2_s["per_class_recall_mean_over_seeds"]["rime"]:.4f} / {m2_s["per_class_recall_mean_over_seeds"]["wet_snow"]:.4f} | {m2_s.get("paired_delta_vs_P4a_M0", {}).get("per_seed_mean_macro_f1_delta")} |

注：M1/M2 运行在同一 `V34UnifiedModel`（无 Shape 任务、use_adapter=False）循环上；M0 直接复用 P2_C1 的精确 C1 训练器预测。为排除 `V34UnifiedModel` 循环本身（如 `train_unified_fold` 与 `train_torch_head` 的细微 RNG 消费差异）的影响，后续 P4b 的 S0 控制组与 P3 A1 均在相同 `V34UnifiedModel` 循环内训练，可直接横向交叉核对 P2_C1 与 `V34UnifiedModel` 基线的一致性。

## γ 融合受控检验（γ 只用 Train OOF 嵌套选定）
- 嵌套选择 γ 结果：`{json.dumps(gamma_nested, ensure_ascii=False)}`。仅当 nested γ 相比 γ=0 在 Train OOF 上稳定改善时才记录为推理融合候选；Monitor Test 从不参与 γ 选择。
- Pairwise Margin 附加实验状态：`{pairwise_status}`（mixed→rime 减少量 {m0_m2r - m1_m2r:+.4f}，主要混淆是否仍为 mixed→rime：{top_conf_is_mixed_rime}）{"；结果见 MPM 行，Macro-F1=" + f"{pairwise_summary['pooled_macro_f1_mean']:.4f}" if pairwise_summary else ""}。

## 结论（§9 模板）
1. **假设**：`mixed vs non-mixed` BCE 改善 Mixed 识别。
2. **协议**：Train 4-fold Camera-group OOF，Seed {list(seeds)}，同预算与 inner-dev early stopping。
3. **结果**：M1 Mixed Recall 变化 {m1_mr - m0_mr:+.4f}、Mixed F1 变化 {m1_s["mixed_f1_mean"] - m0_summary["mixed_f1_mean"]:+.4f}、总体 Macro-F1 变化 {m1_f1 - m0_f1:+.4f}。
4. **负结果**：详见非 mixed 误报 Mixed 数与其余三类 Recall 是否被牺牲（禁止只看 Mixed Recall 提升）。
5. **可能解释**：`mixed` 在标签上本身包含复合/难分类混合判读属性，二值边界与四类竞争边界的梯度方向可能一致或冲突，需结合梯度与 per-class 指标判断。
6. **替代解释**：若 Mixed Recall 上升同时其它三类 Recall 下降且 Macro-F1 不变，本质上只是决策边界向 Mixed 倾斜（等价于重标阈值），并未获得新视觉表征。
7. **结论强度**：见各 paired seed 是否同向（五 Seed 或三 Seed 一致性见 registry，不以单 Seed 下结论）。
8. **后续动作**：进入 P4b Shape 训练期辅助多任务（H7），不等待人工确认。
"""
    (REPORT_DIR_V34 / "p4_mixed_auxiliary_head.md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {
                "M0": m0_f1,
                "M1": m1_f1,
                "M2": summaries["M2"]["pooled_macro_f1_mean"],
                "lambda_m2": lambda_m2,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
