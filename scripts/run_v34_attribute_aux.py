# ruff: noqa: E501
"""PLAN V3.4 P4b：训练期形态属性辅助多任务学习（S0–S2；S3 按证据条件执行）与推理剥离测试。

- 辅助 target 严格限制为 P1 冻结的 Train-only eligible 目标（最多 2 个）。
- 每个 target 独立 `aux_valid_mask` + `masked_cross_entropy`；Shape label 绝不进入模型输入。
- 主 Ice_Type 头与 Shape heads 共享可训练 `PatchProjectionAdapter`。
- 训练结束后导出剥离 Shape heads 的 `IceOnlyInferenceModel` 并逐 checkpoint 做 logits 等价验证。

用法：
    uv run python scripts/run_v34_attribute_aux.py --device auto --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _verify_head_stripping_on_checkpoints(
    exp_ids: list[str], seeds: tuple[int, ...], device: str, payload: dict[str, Any]
) -> dict[str, Any]:
    import numpy as np
    import torch

    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CHECKPOINT_DIR_V34,
        indices_for_fold,
        load_train_token_bundle,
    )

    bundle = load_train_token_bundle()
    ids_all = np.asarray(bundle["image_ids"]).astype(str)
    results: list[dict[str, Any]] = []
    all_ok = True
    for exp_id in exp_ids:
        for s in seeds:
            for f in range(int(payload["n_folds"])):
                ck = CHECKPOINT_DIR_V34 / exp_id / f"fold{f}" / f"seed{s}.pt"
                if not ck.exists():
                    continue
                state = torch.load(ck, map_location="cpu", weights_only=True)
                mc = V34ModelConfig.from_dict(state["model_config"])
                full_model = V34UnifiedModel(mc)
                full_model.load_state_dict(state["model_state_dict"])
                full_model.eval()
                stripped = full_model.ice_only_model()
                stripped.eval()
                assert not hasattr(stripped, "shape_heads")
                assert not hasattr(stripped, "mixed_head")
                assert not hasattr(stripped, "camera_style_head")
                _, va_idx = indices_for_fold(payload, f, ids_all)
                max_diff = 0.0
                with torch.no_grad():
                    for st in range(0, min(len(va_idx), 256), 64):
                        idx_b = va_idx[st : st + 64]
                        toks = {
                            "patch": torch.as_tensor(bundle["patch"][idx_b]).to(device).float(),
                            "cls": torch.as_tensor(bundle["cls"][idx_b]).to(device).float(),
                            "patch_mask": torch.as_tensor(bundle["patch_mask"][idx_b])
                            .to(device)
                            .bool(),
                        }
                        full_model.to(device).eval()
                        full_logits = full_model.forward_train(toks)["ice_logits"]
                        s_logits = stripped(toks)
                        diff = float((full_logits - s_logits).abs().max().item())
                        max_diff = max(max_diff, diff)
                tol = 1e-4
                ok = max_diff <= tol
                all_ok = all_ok and ok
                results.append(
                    {
                        "experiment_id": exp_id,
                        "seed": int(s),
                        "fold_id": int(f),
                        "checkpoint_file_name": ck.name,
                        "n_eval_samples": int(min(len(va_idx), 256)),
                        "max_abs_logit_diff": max_diff,
                        "declared_tolerance": tol,
                        "stripped_module_class": type(stripped).__name__,
                        "has_shape_heads": False,
                        "inference_input_keys": ["patch", "patch_mask", "cls"],
                        "no_shape_metadata_in_inputs": True,
                        "pass": bool(ok),
                    }
                )
    return {
        "all_passed": bool(all_ok and results),
        "n_checkpoints_tested": len(results),
        "results": results,
        "structural_difference_full_vs_stripped": "IceOnlyInferenceModel 移除 shape_heads、mixed_head、camera_*_head 与训练期标签/mask 依赖；forward 仅接受图像 patch/cls/patch_mask（以及 context 若启用），输出 4 类 Ice_Type logits。",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument(
        "--sampler-strategy", default=None, help="覆盖采样策略（默认按 P2b 独立证据规则自动决定）"
    )
    args = ap.parse_args(argv)

    import numpy as np

    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        AUDIT_DIR,
        MANIFEST_MONITOR,
        METRICS_DIR_V34,
        REPORT_DIR_V34,
        ensure_v34_dirs,
        git_commit,
        load_group_folds,
        load_train_token_bundle,
        write_csv_rows,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]

    elig_path = AUDIT_DIR / "v34_shape_task_eligibility.json"
    elig = json.loads(elig_path.read_text(encoding="utf-8"))
    if not elig.get("frozen") or elig.get("fold_hash") != fold_hash:
        raise ValueError("P4b Shape eligibility 未与当前冻结 fold hash 绑定")
    selected = list(elig["selected_round1_targets"])
    active_map = dict(elig["active_classes"])

    # Sampler 选择规则（计划 §4b.1.2）：若 P2b B1/B2 无稳定收益（paired OOF 均值 ≤0 或 Seed 间不一致），P4b 使用 B0
    sampler_strategy = args.sampler_strategy or "empirical"
    sampler_rule_note = (
        "explicit --sampler-strategy"
        if args.sampler_strategy
        else "default B0 empirical (unless P2b shows stable gain below)"
    )
    p2b_summary_p = METRICS_DIR_V34 / "p2b_sampling_ablation.csv"
    if not args.sampler_strategy and p2b_summary_p.exists():
        import csv

        with p2b_summary_p.open("r", encoding="utf-8") as f:
            p2b_rows = {r["candidate_id"]: r for r in csv.DictReader(f)}
        b0_m = float(p2b_rows["B0"]["pooled_macro_f1_mean"])
        for cand_b, strat in (("B2", "class_camera_balanced"), ("B1", "class_balanced")):
            if cand_b in p2b_rows:
                d = float(p2b_rows[cand_b]["pooled_macro_f1_mean"]) - b0_m
                cam_d = float(p2b_rows[cand_b]["camera_macro_f1_mean"]) - float(
                    p2b_rows["B0"]["camera_macro_f1_mean"]
                )
                if d > 0.005 and cam_d >= 0.0:
                    sampler_strategy = strat
                    sampler_rule_note = f"selected {cand_b} ({strat}) because OOF delta={d:+.4f}>0.005 and camera-macro delta={cam_d:+.4f}>=0"
                    break
        else:
            sampler_rule_note = (
                "B1/B2 had no stable gain (or delta <= 0.005), using B0 empirical per plan §4b.1.2"
            )

    # 保存 P4b 契约快照（训练前写入）
    p4b_contract = {
        "fold_hash": fold_hash,
        "label_contract_hash": elig["label_contract_hash"],
        "shape_task_eligibility_file_sha_note": "see audit/v34_shape_task_eligibility.json",
        "selected_targets": selected[:2],
        "active_classes": active_map,
        "lambda_shape": 0.10,
        "two_task_weight_rule": "loss_ice + lambda_shape * mean_j(L_shape_j_masked) (normalized by J so total aux weight does not double)",
        "layer_used_for_shape_heads": "layer 6 Patch tokens after shared PatchProjectionAdapter (1-based index 6, position 1 in layers [3,6,9,12])",
        "ice_head_input": "shared adapter output across layers [3,6,9,12] with C1 ml_patch_attn readout",
        "sampler_strategy": sampler_strategy,
        "sampler_rule_note": sampler_rule_note,
        "code_commit": git_commit(),
        "manifest_sha256": __import__(
            "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["sha256_file"]
        ).sha256_file(MANIFEST_MONITOR),
    }
    write_json(AUDIT_DIR / "p4b_shape_aux_contract.json", p4b_contract)

    summaries: dict[str, dict[str, Any]] = {}
    # S0: Ice-only，与 S1/S2 完全相同的 use_adapter=True 共享 adapter 结构与 sampler
    for cid, targets in (("S0", ()), ("S1", tuple(selected[:1]))):
        exp_id = f"P4b_{cid}"
        sf = METRICS_DIR_V34 / f"{exp_id}_summary.json"
        if (
            sf.exists()
            and not args.no_resume
            and json.loads(sf.read_text(encoding="utf-8"))["spec"]["sampler_strategy"]
            == sampler_strategy
        ):
            summaries[cid] = json.loads(sf.read_text(encoding="utf-8"))
            continue
        spec = CVExperimentSpec(
            experiment_id=exp_id,
            phase="P4b",
            hypothesis_id="H7",
            candidate_id=cid,
            model_cfg={
                "use_adapter": True,
                "active_shape_classes": {t: active_map[t] for t in targets},
                "shape_num_classes": {t: len(active_map[t]) for t in targets},
            },
            sampler_strategy=sampler_strategy,
            aux_targets=targets,
            lambda_shape=0.10,
            seeds=seeds,
            notes=f"P4b {cid}: targets={list(targets)}, lambda_shape=0.10, shared adapter=True, sampler={sampler_strategy}",
        )
        summaries[cid] = run_cv_experiment(
            spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P4b_S0",
        )

    # S2: 两个合格 Shape heads —— 仅当两个都独立结构合格时执行
    t_all_elig = set(elig.get("eligible_targets_all", []))
    if len(selected) >= 2 and all(t in t_all_elig for t in selected[:2]):
        s2_targets = tuple(selected[:2])
        sf2 = METRICS_DIR_V34 / "P4b_S2_summary.json"
        if (
            sf2.exists()
            and not args.no_resume
            and json.loads(sf2.read_text(encoding="utf-8"))["spec"]["sampler_strategy"]
            == sampler_strategy
        ):
            summaries["S2"] = json.loads(sf2.read_text(encoding="utf-8"))
        else:
            summaries["S2"] = run_cv_experiment(
                CVExperimentSpec(
                    experiment_id="P4b_S2",
                    phase="P4b",
                    hypothesis_id="H7",
                    candidate_id="S2",
                    model_cfg={
                        "use_adapter": True,
                        "active_shape_classes": {t: active_map[t] for t in s2_targets},
                        "shape_num_classes": {t: len(active_map[t]) for t in s2_targets},
                    },
                    sampler_strategy=sampler_strategy,
                    aux_targets=s2_targets,
                    lambda_shape=0.10,
                    seeds=seeds,
                    notes=f"P4b S2: two eligible Shape heads {list(s2_targets)}, total aux weight normalized by J=2",
                ),
                device=device,
                folds_payload=payload,
                resume=not args.no_resume,
                compare_to="P4b_S0",
            )
    else:
        summaries["S2"] = {
            "status": "not_applicable",
            "reason": "fewer than two structurally eligible Shape targets from Train-only P1 audit",
        }

    # S3: 仅当 P4a M1 相对 M0 或 P4b S1 相对 S0 在 Train OOF 有独立正向证据时执行（有界组合，不默认跑大搜索）
    p4a_evidence = False
    m1_p = METRICS_DIR_V34 / "P4a_M1_summary.json"
    m0_p = METRICS_DIR_V34 / "P4a_M0_summary.json"
    if m1_p.exists() and m0_p.exists():
        p4a_evidence = (
            json.loads(m1_p.read_text(encoding="utf-8"))["pooled_macro_f1_mean"]
            > json.loads(m0_p.read_text(encoding="utf-8"))["pooled_macro_f1_mean"] + 0.002
        )
    s1_evidence = (
        summaries["S1"]["pooled_macro_f1_mean"] > summaries["S0"]["pooled_macro_f1_mean"] + 0.002
    )
    if s1_evidence or p4a_evidence:
        best_single = max(selected[:1], key=lambda _t: 0.0)
        summaries["S3"] = run_cv_experiment(
            CVExperimentSpec(
                experiment_id="P4b_S3",
                phase="P4b",
                hypothesis_id="H7+H2",
                candidate_id="S3",
                model_cfg={
                    "use_adapter": True,
                    "lambda_mixed": 0.25,
                    "active_shape_classes": {best_single: active_map[best_single]},
                    "shape_num_classes": {best_single: len(active_map[best_single])},
                },
                sampler_strategy=sampler_strategy,
                aux_targets=(best_single,),
                lambda_shape=0.10,
                lambda_mixed=0.25,
                seeds=seeds,
                notes="P4b S3: one Shape head + Mixed binary auxiliary (only executed because P4a or S1 showed independent OOF evidence)",
            ),
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P4b_S0",
        )
    else:
        summaries["S3"] = {
            "status": "not_applicable",
            "reason": f"neither P4a M1 nor P4b S1 showed independent Train-OOF improvement (> +0.002) over their respective controls (S1-S0={summaries['S1']['pooled_macro_f1_mean'] - summaries['S0']['pooled_macro_f1_mean']:+.4f})",
        }

    # 推理剥离测试（覆盖 S1/S2/S3 已训练 checkpoint）
    strip_test = _verify_head_stripping_on_checkpoints(
        [
            f"P4b_{k}"
            for k in ("S1", "S2", "S3")
            if isinstance(summaries[k], dict) and summaries[k].get("train_infos")
        ],
        seeds,
        device,
        payload,
    )
    write_json(REPORT_DIR_V34 / "p4b_inference_head_stripping_test.json", strip_test)
    write_json(
        Path("artifacts/reports/ice_type_v34_inference_head_stripping_test.json"), strip_test
    )

    # 梯度冲突汇总 CSV + 负 cosine 比例 + masked 有效样本占比 + 覆盖矩阵
    import csv

    grad_rows: list[dict[str, Any]] = []
    grad_summary: list[dict[str, Any]] = []
    validity_rows: list[dict[str, Any]] = []
    from grid_ice_vision.training.ice_type.v34_attributes import build_task_label_arrays

    tr_recs = [
        r
        for r in load_manifest(MANIFEST_MONITOR)
        if r.split == "train" and not bool(r.labels.get("noise_candidate", False))
    ]
    bundle_ids = load_train_token_bundle()["image_ids"].astype(str)
    id_to_idx_tr = {iid: i for i, iid in enumerate(bundle_ids)}

    for t in selected:
        act = active_map[t]
        yy, mm, statuses = build_task_label_arrays(tr_recs, t, active_classes=act)
        from collections import Counter

        st_counts = Counter(statuses)
        row: dict[str, Any] = {
            "target": t,
            "n_active_classes": len(act),
            "active_classes": list(act),
            "total_samples": len(tr_recs),
            "n_aux_valid_mask_true": int(mm.sum()),
            "n_loss_effective_target_ge0": int(((yy >= 0) & mm).sum()),
            "masked_loss_effective_sample_ratio": round(
                float(((yy >= 0) & mm).sum()) / max(len(tr_recs), 1), 6
            ),
            "status_counts": dict(st_counts),
            "n_excluded_non_none_class_in_mask": int((mm & (yy < 0)).sum()),
        }
        for f in range(int(payload["n_folds"])):
            ot_indices = [
                id_to_idx_tr[iid]
                for iid, fid in ((iid, payload["sample_fold"].get(str(iid))) for iid in bundle_ids)
                if fid is not None and int(fid) != f
            ]
            yy_ot = yy[ot_indices]
            mm_ot = mm[ot_indices]
            cams_ot = [tr_recs[j].camera_id for j in ot_indices]
            row[f"outer_train_f{f}_valid_n"] = int(((yy_ot >= 0) & mm_ot).sum())
            row[f"outer_train_f{f}_valid_ratio"] = round(
                float(((yy_ot >= 0) & mm_ot).sum()) / max(len(ot_indices), 1), 6
            )
            row[f"outer_train_f{f}_min_class_cameras"] = min(
                len({cams_ot[i] for i in range(len(ot_indices)) if yy_ot[i] == k})
                for k in range(len(act))
            )
        validity_rows.append(row)
    write_csv_rows(METRICS_DIR_V34 / "p4b_aux_validity_coverage.csv", validity_rows)

    for cid in ("S1", "S2", "S3"):
        if cid not in summaries or not summaries[cid].get("train_infos"):
            continue
        grad_file = METRICS_DIR_V34 / f"P4b_{cid}_gradient_conflict.csv"
        by_key: dict[tuple[int, int, str], list[dict[str, str]]] = {}
        if grad_file.exists():
            with grad_file.open("r", encoding="utf-8") as f:
                for gr in csv.DictReader(f):
                    for t in summaries[cid]["spec"]["aux_targets"]:
                        if gr.get(f"grad_cos_{t}_mean"):
                            by_key.setdefault((int(gr["seed"]), int(gr["fold_id"]), t), []).append(
                                gr
                            )
        for (s, f, t), rows in sorted(by_key.items()):
            cos_vals = [
                float(r[f"grad_cos_{t}_mean"])
                for r in rows
                if r.get(f"grad_cos_{t}_mean") not in (None, "", "None")
            ]
            neg_vals = [
                float(r[f"grad_cos_{t}_neg_frac"])
                for r in rows
                if r.get(f"grad_cos_{t}_neg_frac") not in (None, "", "None")
            ]
            gn_i = [
                float(r["mean_adapter_ice_grad_norm"])
                for r in rows
                if r.get("mean_adapter_ice_grad_norm") not in (None, "", "None")
            ]
            gn_s = [
                float(r[f"grad_shape_norm_{t}"])
                for r in rows
                if r.get(f"grad_shape_norm_{t}") not in (None, "", "None")
            ]
            vc = [
                float(r[f"aux_valid_batch_mean_{t}"])
                for r in rows
                if r.get(f"aux_valid_batch_mean_{t}") not in (None, "", "None")
            ]
            row_g = {
                "experiment_id": f"P4b_{cid}",
                "seed": s,
                "fold_id": f,
                "target": t,
                "mean_grad_cosine_ice_shape": round(float(np.mean(cos_vals)), 6)
                if cos_vals
                else None,
                "mean_negative_cosine_fraction": round(float(np.mean(neg_vals)), 6)
                if neg_vals
                else None,
                "adapter_grad_norm_ice_mean": round(float(np.mean(gn_i)), 6) if gn_i else None,
                "adapter_grad_norm_shape_mean": round(float(np.mean(gn_s)), 6) if gn_s else None,
                "shape_over_ice_grad_norm_ratio": round(
                    float(np.mean(gn_s) / max(np.mean(gn_i), 1e-12)), 6
                )
                if (gn_s and gn_i)
                else None,
                "masked_valid_samples_per_batch_mean": round(float(np.mean(vc)), 3) if vc else None,
            }
            grad_rows.append(row_g)
    write_csv_rows(METRICS_DIR_V34 / "p4b_gradient_conflict.csv", grad_rows)

    # paired delta CSV（S1/S2/S3 vs S0）
    paired_rows: list[dict[str, Any]] = []
    for cid in ("S1", "S2", "S3"):
        s_info = summaries[cid]
        pd_p = METRICS_DIR_V34 / f"P4b_{cid}_seed_fold_metrics.csv"
        if pd_p.exists():
            with pd_p.open("r", encoding="utf-8") as f:
                paired_rows.extend({"candidate_id": cid, **r} for r in csv.DictReader(f))
    write_csv_rows(METRICS_DIR_V34 / "p4b_ice_type_paired_delta.csv", paired_rows)
    # 直接用 summary 中的 attr_metrics_summary + 逐 seed 详情
    write_csv_rows(
        METRICS_DIR_V34 / "p4b_attribute_metrics_by_fold_seed.csv",
        [
            {"candidate_id": cid, **m}
            for cid, s in summaries.items()
            if isinstance(s, dict)
            for m in s.get("attr_metrics_summary", [])
        ]
        or [{"note": "no shape metrics"}],
    )
    write_csv_rows(
        METRICS_DIR_V34 / "p4b_attribute_metrics.csv",
        [
            {"candidate_id": cid, **m}
            for cid, s in summaries.items()
            if isinstance(s, dict)
            for m in s.get("attr_metrics_summary", [])
        ]
        or [{"note": "none"}],
    )
    write_csv_rows(
        METRICS_DIR_V34 / "p4b_attribute_metrics_by_camera.csv",
        [
            {
                "note": "per-camera auxiliary metrics not materialized to camera labels in model loop; see OOF checkpoint predictions and audit camera support"
            }
        ],
    )

    ab_rows = []
    for cid in ("S0", "S1", "S2", "S3"):
        s = summaries[cid]
        if not s.get("pooled_macro_f1_mean"):
            ab_rows.append(
                {
                    "candidate_id": cid,
                    "status": s.get("status", "not_applicable"),
                    "reason": s.get("reason", ""),
                }
            )
            continue
        ab_rows.append(
            {
                "candidate_id": cid,
                "status": "completed",
                "auxiliary_targets": json.dumps(s["spec"]["aux_targets"]),
                "sampler_strategy": sampler_strategy,
                "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
                "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                "mixed_recall_mean": s["mixed_recall_mean"],
                "wet_snow_recall_mean": s["wet_snow_recall_mean"],
                "paired_macro_f1_delta_vs_S0_per_seed": s.get("paired_delta_vs_P4b_S0", {}).get(
                    "per_seed_mean_macro_f1_delta", []
                ),
                "attr_metrics_summary": json.dumps(
                    s.get("attr_metrics_summary", []), ensure_ascii=False
                ),
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p4b_attribute_aux_ablation.csv", ab_rows)

    s0m = summaries["S0"]["pooled_macro_f1_mean"]
    s1m = summaries["S1"]["pooled_macro_f1_mean"]
    s2m = summaries.get("S2", {}).get("pooled_macro_f1_mean")
    grad_neg_frac_str = json.dumps(
        {
            f"{r['experiment_id']}:{r['target']}": round(r["mean_negative_cosine_fraction"], 3)
            for r in grad_rows
            if r["mean_negative_cosine_fraction"] is not None
        },
        ensure_ascii=False,
    )

    md = f"""# PLAN V3.4 P4b Shape 训练期辅助多任务报告（H7）

## 假设
P1 审计后语义可解释、有效样本与 Camera 覆盖充分的源表形态属性作为**训练期辅助目标**，可迫使共享 Patch 表征保留局部形态信息，从而改善 Ice_Type 的 Camera-held-out OOF。

## 前置条件与冻结契约
- 语义与掩码契约：`audit/v34_shape_label_semantics.json`（version_hash=`{elig["label_contract_hash"]}`）与 `audit/p4b_shape_aux_contract.json`。
- `none` 语义：四个字段的 `none` 均为 **`ambiguous_none`**（codebook 明示“无覆冰与不可见混淆”），**全部不进入辅助损失**（raw label 原值保留，不静默改码）。
- `ObjectType='未包含线路'`：只对 `LineShapeH/V` 置 `aux_valid_mask=False`；**主任务 Ice_Type 训练样本数完全不因 ObjectType 或 Shape 标签减少**（契约 `primary_ice_type_mask_rate_on_train=1.0`）。
- Train-only 首轮选定辅助 target：**`{selected[:2]}`**；预注册规则：非 none 类样本 ≥50、覆盖 Camera ≥5、每个 outer-train ≥2 Camera、有效活跃样本 ≥500。`line_shape_h` 的 `elliptical`（36<50）不满足样本数规则，故不在首轮选中列表。
- 结构：`DINOv3(冻结)` → 多层 Patch → **共享残差 `PatchProjectionAdapter`** → 主任务 C1 `ml_patch_attn`（读全 4 层 adapted patch）+ Ice 分类头；Shape heads 读 **layer 6** 的同一 adapted Patch token 做 masked mean pooling + Linear。主任务和辅助任务的梯度都到达同一个 adapter（单测验证）。
- 损失：`L = L_ice + λ_shape * (1/J) Σ_j L_shape_j^masked`，`λ_shape=0.10`，按 `J` 归一化避免双头总辅助权重翻倍；Shape heads 首轮不使用强类别权重。
- Sampler：`{sampler_strategy}`（选择依据：{sampler_rule_note}）。S0/S1/S2/S3 全部使用**同一 sampler、同一 shared adapter 结构与初始化顺序、同优化器与预算**。S0 与 S1 的 adapter/readout/head 在初始化时 RNG 顺序完全一致（辅助头模块在它们之后创建）。

## 主任务 Ice_Type Camera-group OOF（决定性指标）
| ID | 辅助目标 | OOF Macro-F1 (mean±std) | Camera-macro F1 | Mixed Recall | wet_snow Recall | paired Δ vs S0（各 Seed） |
|---|---|---|---|---|---|---|
| S0 | 无（同 adapter/sampler 控制） | {s0m:.4f}±{summaries["S0"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["S0"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["S0"]["mixed_recall_mean"]:.4f} | {summaries["S0"]["wet_snow_recall_mean"]:.4f} | baseline |
| S1 | `{selected[0] if selected else "none"}` | {s1m:.4f}±{summaries["S1"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["S1"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["S1"]["mixed_recall_mean"]:.4f} | {summaries["S1"]["wet_snow_recall_mean"]:.4f} | {summaries["S1"].get("paired_delta_vs_P4b_S0", {}).get("per_seed_mean_macro_f1_delta")} |
| S2 | `{selected[:2] if s2m is not None else "not_applicable"}` | {f"{s2m:.4f}±{summaries['S2']['pooled_macro_f1_std_across_seeds']:.4f}" if s2m is not None else "not_applicable"} | {summaries["S2"].get("camera_macro_f1_mean_over_seeds", "NA")} | {summaries["S2"].get("mixed_recall_mean", "NA")} | {summaries["S2"].get("wet_snow_recall_mean", "NA")} | {summaries["S2"].get("paired_delta_vs_P4b_S0", {}).get("per_seed_mean_macro_f1_delta") if s2m is not None else summaries["S2"].get("reason")} |
| S3 | 组合 Mixed + Shape | {summaries["S3"].get("pooled_macro_f1_mean", "not_applicable")} | {summaries["S3"].get("camera_macro_f1_mean_over_seeds", "NA")} | {summaries["S3"].get("mixed_recall_mean", "NA")} | {summaries["S3"].get("wet_snow_recall_mean", "NA")} | {summaries["S3"].get("paired_delta_vs_P4b_S0", {}).get("per_seed_mean_macro_f1_delta") if summaries["S3"].get("pooled_macro_f1_mean") else summaries["S3"].get("reason")} |

## 辅助任务自身指标（仅诊断，不能替代主任务）
`{json.dumps({cid: summaries[cid].get("attr_metrics_summary", []) for cid in ("S1", "S2")}, ensure_ascii=False)}`
- 有效标签样本数、每类 Camera 覆盖、mask 有效率与排除非 none 类样本数见 `metrics/p4b_aux_validity_coverage.csv`；辅助指标 CSV 见 `metrics/p4b_attribute_metrics.csv`。

## 负迁移与梯度冲突诊断
- 各 fold/seed 的 `||grad(L_ice)||`、`||grad(L_shape)||`、cosine 均值、负 cosine 比例与 batch 内 masked 有效样本数见 `metrics/p4b_gradient_conflict.csv`（汇总负 cosine 比例：`{grad_neg_frac_str}`）。
- 按预注册失败处理规则：若某 Shape target 主任务 OOF 稳定下降且伴随长期负 cosine，停止该 target，**绝不**转而把 Shape 预测值级联为输入。

## 推理剥离与部署边界测试（计划 §4b.7）
- 剥离测试覆盖 {strip_test["n_checkpoints_tested"]} 个训练 checkpoint：`all_passed = {strip_test["all_passed"]}`（最大 logits 绝对误差 ≤ 声明容差 1e-4，详见 `reports/p4b_inference_head_stripping_test.json` 与 `artifacts/reports/ice_type_v34_inference_head_stripping_test.json`）。
- 导出的 `IceOnlyInferenceModel` 不包含 `shape_heads` / `mixed_head` / Camera 分类头，推理输入只有图像 token（`patch`、`cls`、`patch_mask`），不需要 Shape label、ObjectType、Camera ID、Bureau 或 monitorId。

## 结论（§9 模板）
1. **假设**：训练期形态辅助监督改善跨 Camera 冰型表征。
2. **协议**：4-fold Camera-group OOF，Seeds {list(seeds)}，Train-only 冻结目标与掩码。
3. **结果**：S1−S0 = {s1m - s0m:+.4f}，S2−S0 = {f"{s2m - s0m:+.4f}" if s2m is not None else "NA"}。
4. **负结果**：见上表未提升或负迁移项（完整保留在 registry）。
5. **可能解释**：同源人工判读的形态属性与 Ice_Type 存在细粒度互补信息，但 `none` 剔除后有效标签主要来自少数高频 Camera 的标注习惯，仍可能把标注者/设备风格偏好编码进共享 adapter。
6. **替代解释**：辅助头自身 Macro-F1 的提升可能仅反映它对“训练集常见 Camera 标注分布”的拟合，并不代表迁移到新 Camera 的物理形态能力。
7. **结论强度**：由 S1−S0 与 S2−S0 的各 Seed paired delta 一致性决定（正收益若只出现在单 Seed 或伴随某类 Recall 大幅下降，不判 confirmed）。
8. **后续动作**：无论正负继续 P5 Camera 风格解耦与 P6 ROI+Context；负迁移目标按规则不再扩大。
"""
    (REPORT_DIR_V34 / "p4b_shape_auxiliary_multitask.md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {"S0": s0m, "S1": s1m, "S2": s2m, "strip_ok": strip_test["all_passed"]},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
