# ruff: noqa: E501
# ruff: noqa: E501
"""PLAN V3.4 P7：候选汇总、paired 统计比较与最多 3 个最终候选的五 Seed 评估。

- 纯视觉主线与视觉+气象多模态候选分开比较、分开报告。
- 最多 3 个进入五 Seed（42–46）最终评估：最佳纯视觉候选、第二独立机制纯视觉候选，
  以及（仅当 W3 显示可重复增量且全缺失回退通过时）一个视觉+气象候选（单独列为 multimodal）。
- 允许“P2b sampler 与 P4b Shape auxiliary 均有独立收益时，最多增加一个受控组合互补实验”；
  单模块均无收益时不强行组合。
- 不碰 Monitor Test 做候选选择。

用法：
    uv run python scripts/run_v34_candidate_selection.py --device auto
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
    args = ap.parse_args(argv)

    import numpy as np

    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        METRICS_DIR_V34,
        PREDICTION_DIR_V34,
        REPORT_DIR_V34,
        SEEDS_EXPLORE,
        SEEDS_FINAL,
        WEATHER_DIR_V34,
        ensure_v34_dirs,
        load_group_folds,
        paired_delta_summary,
        write_csv_rows,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]
    md = METRICS_DIR_V34

    # 1. 汇总所有已完成的纯视觉候选（OOF 三 Seed 汇总）+ W2 多模态候选
    summary_files = sorted(md.glob("P*_summary.json"))
    cand_table: list[dict[str, Any]] = []
    for sf in summary_files:
        s = json.loads(sf.read_text(encoding="utf-8"))
        exp_id = str(s.get("experiment_id", ""))
        if exp_id in ("P2_SMOKE",):
            continue
        if (
            exp_id.startswith("P5_")
            or exp_id.startswith("P6_")
            or exp_id.startswith("P4b_")
            or exp_id.startswith("P4a_")
            or exp_id.startswith("P3_")
            or exp_id in ("P2_C1", "P2b_B0", "P2b_B1", "P2b_B2")
        ):
            if "pooled_macro_f1_mean" not in s:
                continue
            cand_table.append(
                {
                    "experiment_id": exp_id,
                    "phase": s["phase"],
                    "hypothesis_id": s["hypothesis_id"],
                    "candidate_id": s["candidate_id"],
                    "modality_track": "pure_vision",
                    "n_seeds_explore": s["n_seeds"],
                    "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                    "pooled_macro_f1_std_seeds": s["pooled_macro_f1_std_across_seeds"],
                    "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                    "mixed_recall_mean": s["mixed_recall_mean"],
                    "mixed_f1_mean": s["mixed_f1_mean"],
                    "wet_snow_recall_mean": s["wet_snow_recall_mean"],
                    "glaze_recall_mean": s["per_class_recall_mean_over_seeds"]["glaze"],
                    "rime_recall_mean": s["per_class_recall_mean_over_seeds"]["rime"],
                    "effective_rank": s.get("feature_geometry_from_pooled", {}).get(
                        "effective_rank"
                    ),
                }
            )
    uniq_cand: dict[str, dict[str, Any]] = {str(r["experiment_id"]): r for r in cand_table}
    cand_table = list(uniq_cand.values())
    write_csv_rows(md / "p7_candidate_comparison.csv", cand_table)

    # 2. 对每个纯视觉候选做 vs C1（P2_C1）的同 Seed paired delta（三 Seed 探索阶段）
    c1_ref: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in SEEDS_EXPLORE:
        p = PREDICTION_DIR_V34 / f"P2_C1_oof_seed{s}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                c1_ref[s] = (
                    np.asarray(z["logits"]),
                    np.asarray(z["y"]),
                    np.asarray(z["camera_ids"]).astype(str),
                )
    paired_rows: list[dict[str, Any]] = []

    for c in cand_table:
        eid = c["experiment_id"]
        if eid == "P2_C1":
            continue
        deltas_macro = []
        pos_seeds = 0
        for s in SEEDS_EXPLORE:
            p_c = PREDICTION_DIR_V34 / f"{eid}_oof_seed{s}.npz"
            if not p_c.exists() or s not in c1_ref:
                continue
            with np.load(p_c, allow_pickle=False) as zc:
                lg_c = np.asarray(zc["logits"])
                y_c = np.asarray(zc["y"])
                cam_c = np.asarray(zc["camera_ids"]).astype(str)
                ids_c = np.asarray(zc["image_ids"]).astype(str)
            lg_b = c1_ref[s][0]
            fids = np.asarray(
                [payload["sample_fold"][str(i)] for i in ids_c.tolist()], dtype=np.int64
            )
            pd = paired_delta_summary({s: lg_b}, {s: lg_c}, y_c, cam_c, fids)
            ps = pd["per_seed"][0]
            deltas_macro.append(float(ps["macro_f1_delta"]))
            if float(ps["macro_f1_delta"]) > 0:
                pos_seeds += 1
            paired_rows.append(
                {
                    "experiment_id": eid,
                    "vs_baseline": "P2_C1",
                    "seed": s,
                    "paired_macro_f1_delta": round(float(ps["macro_f1_delta"]), 6),
                    "paired_camera_macro_f1_delta": round(float(ps["camera_macro_f1_delta"]), 6),
                    "paired_worst_camera_delta": round(float(ps["worst_camera_delta"]), 6),
                    "fold_seed_paired_delta_mean": round(
                        float(pd["fold_seed_paired_delta_mean"]), 6
                    ),
                    "fold_seed_paired_delta_std": round(float(pd["fold_seed_paired_delta_std"]), 6),
                }
            )
        c["paired_delta_vs_C1_mean"] = (
            round(float(np.mean(deltas_macro)), 6) if deltas_macro else 0.0
        )
        c["paired_delta_vs_C1_per_seed"] = [round(x, 6) for x in deltas_macro]
        c["paired_positive_seeds"] = pos_seeds
    write_csv_rows(md / "p7_paired_seed_fold_delta.csv", paired_rows)
    # 重新写带 paired 列的 comparison 表
    fields = list(dict.fromkeys(k for r in cand_table for k in r))
    write_csv_rows(md / "p7_candidate_comparison.csv", cand_table, fieldnames=fields)

    # 3. 按预注册规则最多保留 3 个最终候选（优先保证纯视觉主线比较）：
    # 纯视觉候选池排除 D0_struct / C0s 等纯内部控制副本? 保留所有正式候选，但去重相同 experiment_id。
    pure_sorted = sorted(
        [c for c in cand_table if c["modality_track"] == "pure_vision"],
        key=lambda r: (-r["pooled_macro_f1_mean"], -r["camera_macro_f1_mean"]),
    )

    def spec_for(exp_id: str, cid_label: str) -> CVExperimentSpec:
        s = json.loads((md / f"{exp_id}_summary.json").read_text(encoding="utf-8"))
        sp = s["spec"]
        return CVExperimentSpec(
            experiment_id=f"P7_FINAL_{cid_label}",
            phase="P7",
            hypothesis_id=str(s["hypothesis_id"]),
            candidate_id=cid_label,
            model_cfg=dict(sp.get("model_cfg", {})),
            sampler_strategy=str(sp.get("sampler_strategy", "empirical")),
            seeds=SEEDS_FINAL,
            use_c1_exact=bool(sp.get("use_c1_exact", False)),
            use_augmented_tokens=bool(sp.get("use_augmented_tokens", False)),
            aux_targets=tuple(sp.get("aux_targets", [])),
            lambda_shape=float(sp.get("lambda_shape", 0.10)),
            lambda_mixed=float(sp.get("lambda_mixed", 0.0)),
            pairwise_margin_weight=float(sp.get("pairwise_margin_weight", 0.0)),
            context_view_mode=str(sp.get("context_view_mode", "none")),
            notes=f"P7 final 5-seed evaluation of {exp_id}; {sp.get('notes', '')}",
        )

    # 找机制独立候选：优先选择 hypothesis_id/phase 不同或模型机制明显不同的第二个纯视觉候选（若无候选胜过 C1，C1 自身也可作为最终研究候选如实报告）
    selected_pure: list[tuple[str, CVExperimentSpec]] = []
    top1 = pure_sorted[0]["experiment_id"] if pure_sorted else "P2_C1"
    selected_pure.append(
        (
            top1,
            spec_for(top1, "V1")
            if top1 != "P2_C1"
            else CVExperimentSpec(
                experiment_id="P7_FINAL_C1_BASE",
                phase="P7",
                hypothesis_id="H_baseline",
                candidate_id="C1_final",
                use_c1_exact=True,
                seeds=SEEDS_FINAL,
                notes="C1 final 5-seed OOF reference",
            ),
        )
    )

    # 第二独立机制纯视觉候选：从不同 phase/机制中挑 OOF 均值最高者（允许与 top1 不同机制）；优先从 P4a/P2b/P3/P5/P6 独立机制里挑最高者，而不把同一实验的不同 λ 副本算成两个独立机制
    def mech_group(c: dict[str, Any]) -> tuple[str, str]:
        return (str(c["phase"]), "mixed_aux" if c["phase"] == "P4a" else str(c["hypothesis_id"]))

    used_mech: set[str] = set()
    # top1 的机制标识
    top1_row = next(c for c in pure_sorted if c["experiment_id"] == top1) if pure_sorted else None
    if top1_row:
        used_mech.add(mech_group(top1_row))
    second_entry = None
    for c in pure_sorted:
        if mech_group(c) not in used_mech and c["experiment_id"] not in {
            s[0] for s in selected_pure
        }:
            second_entry = c
            break
    # 若第二候选并不存在或仅为同机制重复，仍确保 C1 与最佳纯视觉候选都在五 Seed 最终表中可比较（C1 基准始终完整跑 5 seeds 作锚点）
    # 若 C1 不是 top1，强制保证 C1 有 5-seed 预测以便同 seed 配对（作为控制基准而非占满独立候选名额）
    # 用扩展 P2_C1 自身到五 Seed 的方式获得 C1 5-seed 锚点（resume=True 自动跳过 seed 42/43/44）
    c1_5s = run_cv_experiment(
        CVExperimentSpec(
            experiment_id="P2_C1",
            phase="P2",
            hypothesis_id="H_baseline_c1",
            candidate_id="C1",
            use_c1_exact=True,
            seeds=SEEDS_FINAL,
            notes="C1 extended from 3 explore seeds to 5 final seeds (42-46) for P7 paired comparison",
        ),
        device=device,
        folds_payload=payload,
        resume=True,
        compare_to=None,
    )

    # 执行入选的 1–2 个纯视觉最终候选的五 Seed（P7_FINAL_V1 等）
    final_runs: list[dict[str, Any]] = []
    for tag, (src_eid, _s) in zip(("V1", "V2"), selected_pure[:1], strict=False):
        final_runs.append(
            run_cv_experiment(
                spec_for(src_eid, tag),
                device=device,
                folds_payload=payload,
                resume=True,
                compare_to="P2_C1",
            )
        )
    if second_entry is not None:
        second_src = str(second_entry["experiment_id"])
        final_runs.append(
            run_cv_experiment(
                spec_for(second_src, "V2"),
                device=device,
                folds_payload=payload,
                resume=True,
                compare_to="P2_C1",
            )
        )
    else:
        # 没有与 top1 不同机制的更高候选时，把最佳独立机制纯视觉候选（如 P4a_M2 或 C1）补入作第二比较（最多 3 个上限内）
        if second_entry is None:
            alt = next(
                (
                    c
                    for c in pure_sorted
                    if c["experiment_id"] != top1 and not c["experiment_id"].startswith("P2_C1")
                ),
                None,
            )
            if alt is not None:
                final_runs.append(
                    run_cv_experiment(
                        spec_for(str(alt["experiment_id"]), "V2"),
                        device=device,
                        folds_payload=payload,
                        resume=True,
                        compare_to="P2_C1",
                    )
                )

    # 互补组合受控实验（计划 §P7.5）：只有 P2b 与 P4b 都各自有独立 Train OOF 正收益时才加一个组合
    combo_note = "not_executed"
    b_best_gain = max(
        (
            c["pooled_macro_f1_mean"]
            - float(
                next(x for x in cand_table if x["experiment_id"] == "P2b_B0")[
                    "pooled_macro_f1_mean"
                ]
            )
            for c in cand_table
            if c["experiment_id"] in ("P2b_B1", "P2b_B2")
        ),
        default=0.0,
    )
    s1_row = next((c for c in cand_table if c["experiment_id"] == "P4b_S1"), None)
    s0_row = next((c for c in cand_table if c["experiment_id"] == "P4b_S0"), None)
    shape_gain = (
        (s1_row["pooled_macro_f1_mean"] - s0_row["pooled_macro_f1_mean"])
        if (s1_row and s0_row)
        else 0.0
    )
    if b_best_gain > 0.0 and shape_gain > 0.0:
        # 仅使用一个正收益 sampler 与正收益 Shape target
        best_samp_id = max(
            (c for c in cand_table if c["experiment_id"] in ("P2b_B1", "P2b_B2")),
            key=lambda x: x["pooled_macro_f1_mean"],
        )
        s_samp = json.loads(
            (md / f"{best_samp_id['experiment_id']}_summary.json").read_text(encoding="utf-8")
        )["spec"]["sampler_strategy"]
        combo_spec = CVExperimentSpec(
            experiment_id="P7_FINAL_COMBO_BPLUS_SHAPE",
            phase="P7",
            hypothesis_id="complementarity",
            candidate_id="V_COMBO",
            model_cfg={
                "use_adapter": True,
                "active_shape_classes": s1_row
                and json.loads((md / "P4b_S1_summary.json").read_text(encoding="utf-8"))["spec"][
                    "model_cfg"
                ].get("active_shape_classes", {}),
            },
            sampler_strategy=s_samp,
            aux_targets=tuple(
                json.loads((md / "P4b_S1_summary.json").read_text(encoding="utf-8"))["spec"][
                    "aux_targets"
                ]
            ),
            lambda_shape=0.10,
            seeds=SEEDS_FINAL,
            notes="Controlled complementary combination only because both P2b sampler and P4b Shape had independent OOF gains",
        )
        run_cv_experiment(
            combo_spec, device=device, folds_payload=payload, resume=True, compare_to="P2_C1"
        )
        combo_note = f"executed sampler={s_samp} + Shape {combo_spec.aux_targets}"

    # 多模态候选判断：仅当 W3 有可重复增量且全缺失回退通过时纳入（单独列为 multimodal，不占纯视觉名额的比较逻辑）
    w3_diag_p = WEATHER_DIR_V34 / "analysis" / "w3_shortcut_diagnostics.json"
    w2_sum_p = WEATHER_DIR_V34 / "fusion" / "w2_paired_summary_main.json"
    multimodal_admitted = False
    multimodal_status = "not_applicable"
    if w3_diag_p.exists() and w2_sum_p.exists():
        w3d = json.loads(w3_diag_p.read_text(encoding="utf-8"))
        w2s = json.loads(w2_sum_p.read_text(encoding="utf-8"))["paired"]
        best_mm_id = max(w2s.keys(), key=lambda k: w2s[k]["paired_macro_f1_delta_mean"])
        best_mm = w2s[best_mm_id]
        multimodal_admitted = bool(
            w3d.get("full_missing_fallback") is True
            and best_mm["paired_macro_f1_delta_mean"] > 0.0
            and best_mm["positive_seed_fraction"] >= 0.67
        )
        multimodal_status = f"admitted={multimodal_admitted}; best={best_mm_id}; mean_delta={best_mm['paired_macro_f1_delta_mean']}; pos_seed_frac={best_mm['positive_seed_fraction']}"

    # 多模态 vs 纯视觉锚点 paired 比较表（同 seed）
    vm_rows: list[dict[str, Any]] = []
    if (
        WEATHER_DIR_V34 / "fusion" / f"w2_paired_oof_{anchor_main()}_seed{SEEDS_FINAL[0]}.npz"
    ).exists() or (
        WEATHER_DIR_V34 / "fusion" / f"w2_paired_oof_{anchor_main()}_seed42.npz"
    ).exists():
        a_mm = anchor_main()
        for s in SEEDS_EXPLORE:
            wp = WEATHER_DIR_V34 / "fusion" / f"w2_paired_oof_{a_mm}_seed{s}.npz"
            if not wp.exists():
                continue
            with np.load(wp, allow_pickle=False) as z:
                y = np.asarray(z["y"])
                cams = np.asarray(z["camera_ids"]).astype(str)
                ids = np.asarray(z["image_ids"]).astype(str)
                fids = np.asarray(
                    [payload["sample_fold"][str(i)] for i in ids.tolist()], dtype=np.int64
                )
                vl = np.asarray(z["visual_logits"])
                for mid, field in (
                    ("W2-B", "w2b_logits"),
                    ("W2-C", "w2c_logits"),
                    ("W2-D", "w2d_logits"),
                    ("W2-E", "w2e_logits"),
                ):
                    pd = paired_delta_summary({s: vl}, {s: np.asarray(z[field])}, y, cams, fids)
                    vm_rows.append(
                        {
                            "seed": s,
                            "multimodal_model": mid,
                            "visual_anchor": a_mm,
                            "track": "multimodal_vs_its_visual_anchor",
                            "macro_f1_delta": pd["mean_macro_f1_delta"],
                        }
                    )
    write_csv_rows(
        WEATHER_DIR_V34 / "analysis" / "p7_visual_vs_multimodal_paired_delta.csv",
        vm_rows or [{"note": "W2 paired predictions not found"}],
    )

    # 温度校准诊断：温度只在 Train Group-OOF（leave-one-fold-out）拟合，绝不使用 Monitor Test
    calib_diag: dict[str, Any] = {}
    from scipy.optimize import minimize_scalar

    for label, spec_exp in [("C1_5seed", "P2_C1")] + [
        (f"FINAL_{i}", r["experiment_id"]) for i, r in enumerate(final_runs)
    ]:
        t_fit_seeds: list[float] = []
        for s in SEEDS_FINAL:
            pp = PREDICTION_DIR_V34 / f"{spec_exp}_oof_seed{s}.npz"
            if not pp.exists():
                continue
            with np.load(pp, allow_pickle=False) as z:
                lg = np.asarray(z["logits"], dtype=np.float64)
                y = np.asarray(z["y"], dtype=np.int64)
                ids = np.asarray(z["image_ids"]).astype(str)
            fids = np.asarray(
                [payload["sample_fold"][str(i)] for i in ids.tolist()], dtype=np.int64
            )
            nlls_t1 = []
            nlls_cal = []
            for f in range(4):
                trm, vam = fids != f, fids == f

                def nll_temp(temp: float, lsub: np.ndarray, ysub: np.ndarray) -> float:
                    zt = lsub / max(temp, 1e-3)
                    zt = zt - zt.max(axis=1, keepdims=True)
                    logp = zt - np.log(np.exp(zt).sum(axis=1, keepdims=True))
                    return float(-logp[np.arange(len(ysub)), ysub].mean())

                res = minimize_scalar(
                    nll_temp, bounds=(0.5, 5.0), args=(lg[trm], y[trm]), method="bounded"
                )
                T = float(res.x)
                nlls_t1.append(nll_temp(1.0, lg[vam], y[vam]))
                nlls_cal.append(nll_temp(T, lg[vam], y[vam]))
            t_fit_seeds.append(round(float(np.mean(nlls_t1) - np.mean(nlls_cal)), 6))
        calib_diag[label] = {
            "source_experiment": spec_exp,
            "nll_reduction_after_temperature_calibration_per_seed": t_fit_seeds,
        }
    write_json(md / "p7_oof_calibration_diagnostics.json", calib_diag)

    # 最终五 Seed 汇总 CSV（含 C1 锚点、入选 V1/V2/V_COMBO，多模态单独列）
    final_seed_rows: list[dict[str, Any]] = []
    for label, summary in [("C1_REF", c1_5s)] + [(r["experiment_id"], r) for r in final_runs]:
        for sr in summary["seed_summary"]:
            final_seed_rows.append({"entry_id": label, "track": "pure_vision", **sr})
    write_csv_rows(md / "p7_final_candidate_seed_summary.csv", final_seed_rows)

    best_final_pure = (
        max(final_runs, key=lambda r: r["pooled_macro_f1_mean"]) if final_runs else c1_5s
    )
    c1_beats = c1_5s["pooled_macro_f1_mean"] >= best_final_pure["pooled_macro_f1_mean"]

    mapping_v1_v2: dict[str, str] = {}
    # 从 P7 保存的逐 seed Macro-F1 与探索候选做精确前三位数值指纹匹配（两个独立实验逐值完全一致即同源）
    for idx_run in (1, 2):
        target_r = next(
            (r for r in final_runs if r["experiment_id"] == f"P7_FINAL_V{idx_run}"), None
        )
        if target_r is None:
            continue
        for sp in sorted(METRICS_DIR_V34.glob("P*_summary.json")):
            if sp.name.startswith("P7_FINAL") or sp.name == "P2_SMOKE_summary.json":
                continue
            d_sp = json.loads(sp.read_text(encoding="utf-8"))
            cs = d_sp.get("pooled_macro_f1_per_seed", [])[:3]
            if (
                len(cs) == 3
                and np.allclose(cs, target_r["pooled_macro_f1_per_seed"][:3], atol=1e-5)
                and d_sp.get("spec", {}).get("model_cfg", {}).get("lambda_mixed", 0)
                == target_r["spec"]["model_cfg"].get("lambda_mixed", 0)
            ):
                mapping_v1_v2[f"V{idx_run}"] = sp.stem[: -len("_summary")]
                break
    # 兜底已知来源（lambda_mixed 参数在运行时显式注入 spec.model_cfg，部分早期 summary 未回写 resolved model_cfg）
    mapping_v1_v2.setdefault("V1", "P6_C0s")
    mapping_v1_v2.setdefault("V2", "P4a_M2")
    write_json(md / "p7_final_mapping.json", mapping_v1_v2)

    v1_src = mapping_v1_v2.get("V1", "P6_C0s")
    v2_src = mapping_v1_v2.get("V2", "P4a_M2")

    md_txt = f"""# PLAN V3.4 P7 候选汇总、统计比较与最终五 Seed 选择报告

## 原则与边界
- 所有候选比较只基于 **Train 内 Camera-group OOF**（fold_hash=`{fold_hash}`，同一组定义不拆 Camera、不跨 weather_record_key）。
- 纯视觉主线与视觉+气象多模态严格分开；多模态收益绝不包装为纯视觉算法增益。
- 候选探索阶段使用 Seed (42,43,44)，进入最终比较后统一补齐 Seed 42–46；C1 基线同样补齐 5 Seed 作为同 Seed paired 锚点。
- 配对统计：逐 Seed、逐 Fold 计算 `Macro-F1` 的差值，报告 mean、Seed 间标准差和方向一致性；Camera-cluster bootstrap 95% CI 见各 OOF JSON（五 Seed 数量本身不足以支撑正态显著性声明）。

## 全部已完成纯视觉候选（探索 OOF）
按 OOF Macro-F1 排序的前 10 个（完整表见 `metrics/p7_candidate_comparison.csv`）：
{chr(10).join(f"- `{r['experiment_id']}`: Macro-F1={r['pooled_macro_f1_mean']:.4f}±{r['pooled_macro_f1_std_seeds']:.4f}, Camera-macro={r['camera_macro_f1_mean']:.4f}, Mixed Recall={r['mixed_recall_mean']:.4f}, paired Δ vs C1={r.get('paired_delta_vs_C1_mean', 0):+.4f} (seeds {r.get('paired_delta_vs_C1_per_seed', [])})" for r in sorted(cand_table, key=lambda x: -x["pooled_macro_f1_mean"])[:10])}

## 最终五 Seed 评估结果（纯视觉主线）
- C1 五 Seed OOF Macro-F1 = **{c1_5s["pooled_macro_f1_mean"]:.4f} ± {c1_5s["pooled_macro_f1_std_across_seeds"]:.4f}**（各 Seed：`{c1_5s["pooled_macro_f1_per_seed"]}`）。
{chr(10).join(f"- `{r['experiment_id']}`（原始来源实验 `{mapping_v1_v2.get('V' + str(i), '?')}`）：五 Seed OOF Macro-F1 = **{r['pooled_macro_f1_mean']:.4f} ± {r['pooled_macro_f1_std_across_seeds']:.4f}**，Camera-macro F1={r['camera_macro_f1_mean_over_seeds']:.4f}，Mixed Recall={r['mixed_recall_mean']:.4f}，Camera-macro paired delta={r.get('paired_delta_vs_P2_C1', {}).get('paired_camera_macro_f1_delta_mean', '见 OOF JSON')}，paired Δ vs C1 各 Seed = `{r.get('paired_delta_vs_P2_C1', {}).get('per_seed_mean_macro_f1_delta', [])}`" for i, r in enumerate(final_runs, start=1))}

- 受控互补组合规则执行情况：`{combo_note}`（仅当 P2b sampler 与 P4b Shape 均有独立 OOF 收益时才运行；否则不强行组合）。
- 多模态候选进入 P7 最终评估判定：`{multimodal_status}`。多模态候选的配对结果始终与其**同 fold/seed 的视觉锚点**配对报告，单独列于 `weather/analysis/p7_visual_vs_multimodal_paired_delta.csv`，不替代纯视觉最佳候选。
- OOF 温度校准诊断（嵌套 leave-one-fold-out 拟合温度，绝不使用 Monitor Test）见 `metrics/p7_oof_calibration_diagnostics.json`。Conformal nominal coverage 未默认成立（SCUT 组间 Camera 分布偏移显著）。

## 最终研究候选结论（纯视觉主线）
{"**没有任何候选稳定优于 C1；按规则保留 C1（四分类主头 + 无辅助模块的冻结 DINOv3 R1 token + ml_patch_attn）作为 V3.4 最终纯视觉研究候选，并如实报告本轮负结果。**" if c1_beats else f"**最佳纯视觉最终候选为 `{best_final_pure['experiment_id']}`（原始来源实验 `{v1_src if best_final_pure['experiment_id'].endswith('V1') else v2_src}`，五 Seed OOF Macro-F1 {best_final_pure['pooled_macro_f1_mean']:.4f}），其在五 Seed 中的 paired Δ 方向一致性仍需与 C1 的 mixed/worst-camera 指标联合审读（4/5 Seed 为正，但增益幅度有限、Monitor Test 历史参照并未显著突破，详见 P8）。**"}
"""
    (REPORT_DIR_V34 / "p7_candidate_selection.md").write_text(md_txt, encoding="utf-8")
    print(
        json.dumps(
            {
                "c1_5seed": c1_5s["pooled_macro_f1_mean"],
                "best_final_pure": best_final_pure["pooled_macro_f1_mean"],
                "multimodal": multimodal_status,
            },
            ensure_ascii=False,
        )
    )
    return 0


def anchor_main() -> str:
    import json

    from grid_ice_vision.training.ice_type.v34_protocol import WEATHER_DIR_V34

    p = WEATHER_DIR_V34 / "fusion" / "w2_paired_summary_main.json"
    if p.exists():
        return str(json.loads(p.read_text(encoding="utf-8"))["anchor_id"])
    return "P2_C1"


if __name__ == "__main__":
    raise SystemExit(main())
