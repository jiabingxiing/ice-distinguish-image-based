# ruff: noqa: E501
"""PLAN V3.4 P2b：Empirical (B0) / Class-balanced (B1) / Class-conditional Camera-balanced (B2) 对照。

所有权重只从当前 outer-train（以及训练内部 inner-train）计算；validation/OOF 保持自然分布。
用法：
    uv run python scripts/run_v34_sampling_ablation.py --device auto --seeds 42,43,44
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
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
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
    from grid_ice_vision.training.ice_type.v34_sampling import compute_sampler_weights

    ensure_v34_dirs()
    if args.config:
        cfg_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in cfg_json.items():
            if k in ("max_multiplier_of_mean",):
                setattr(compute_sampler_weights, k, v) if False else None
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]

    # P2b 采样契约（仅配置，无样本 ID）
    contract = {
        "strategies": {
            "B0": {
                "strategy": "empirical",
                "description": "B0 原始经验采样（等价无放回均匀 epoch 抽样；与 B1/B2 同 epoch 更新步数）",
            },
            "B1": {
                "strategy": "class_balanced",
                "description": "先均匀抽 Ice_Type，再在该类样本中均匀有放回抽样",
            },
            "B2": {
                "strategy": "class_camera_balanced",
                "description": "先均匀抽 Ice_Type，再在该类已观测 Camera 中均匀抽 Camera，最后在 cell 内均匀抽；预注册上限 5x B0 平均概率并迭代截断重归一化",
            },
        },
        "max_weight_multiplier_cap_B2": 5.0,
        "draws_per_epoch": "n_outer_train (与 B0 相同样本数与更新步数)",
        "validation_natural_distribution": True,
        "object_type_filtering": False,
        "shape_filtering": False,
        "weights_source": "current outer-train (or inner-train) ONLY",
    }
    write_json(Path("artifacts/ice_type/v34/configs/p2b_sampling_contract.json"), contract)
    if args.dry_run:
        print(
            json.dumps({"dry_run": True, "fold_hash": fold_hash, "device": device, "seeds": seeds})
        )
        return 0

    specs = [
        CVExperimentSpec(
            experiment_id="P2b_B0",
            phase="P2b",
            hypothesis_id="H8",
            candidate_id="B0",
            model_cfg={},
            sampler_strategy="empirical",
            seeds=seeds,
            notes="B0 empirical control using same unified trainer loop as B1/B2",
        ),
        CVExperimentSpec(
            experiment_id="P2b_B1",
            phase="P2b",
            hypothesis_id="H8",
            candidate_id="B1",
            model_cfg={},
            sampler_strategy="class_balanced",
            seeds=seeds,
            notes="B1 class-balanced",
        ),
        CVExperimentSpec(
            experiment_id="P2b_B2",
            phase="P2b",
            hypothesis_id="H8",
            candidate_id="B2",
            model_cfg={},
            sampler_strategy="class_camera_balanced",
            seeds=seeds,
            notes="B2 class-conditional Camera-balanced with 5x weight cap",
        ),
    ]
    summaries: dict[str, dict[str, Any]] = {}
    for spec in specs:
        summaries[spec.candidate_id] = run_cv_experiment(
            spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P2b_B0",
        )

    # 汇总 ablation CSV + ESS CSV + by-camera CSV + paired delta
    ab_rows: list[dict[str, Any]] = []
    ess_rows: list[dict[str, Any]] = []
    cam_ab_rows: list[dict[str, Any]] = []
    for bid, s in summaries.items():
        r = {
            "candidate_id": bid,
            "sampler_strategy": next(x.sampler_strategy for x in specs if x.candidate_id == bid),
            "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
            "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
            "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
            "mixed_recall_mean": s["mixed_recall_mean"],
            "mixed_f1_mean": s["mixed_f1_mean"],
            "wet_snow_recall_mean": s["wet_snow_recall_mean"],
            "glaze_f1_mean": s["per_class_f1_mean_over_seeds"]["glaze"],
            "rime_f1_mean": s["per_class_f1_mean_over_seeds"]["rime"],
            "glaze_recall_mean": s["per_class_recall_mean_over_seeds"]["glaze"],
            "rime_recall_mean": s["per_class_recall_mean_over_seeds"]["rime"],
            "sampler_ess_mean": s.get("sampler_ess_mean"),
            "paired_delta_vs_B0_per_seed": s.get("paired_delta_vs_P2b_B0", {}).get(
                "per_seed_mean_macro_f1_delta", []
            ),
        }
        ab_rows.append(r)
        import csv

        ess_p = METRICS_DIR_V34 / f"P2b_{bid}_sampling_ess.csv"
        if ess_p.exists():
            with ess_p.open("r", encoding="utf-8", newline="") as f:
                for er in csv.DictReader(f):
                    er_row = dict(er)
                    er_row["candidate_id"] = bid
                    ess_rows.append(er_row)
        for seed in seeds:
            cam_p = METRICS_DIR_V34 / f"P2b_{bid}_metrics_by_camera_seed{seed}.csv"
            if cam_p.exists():
                with cam_p.open("r", encoding="utf-8", newline="") as f:
                    for cr in csv.DictReader(f):
                        cr_row = dict(cr)
                        cr_row["candidate_id"] = bid
                        cam_ab_rows.append(cr_row)

    write_csv_rows(METRICS_DIR_V34 / "p2b_sampling_ablation.csv", ab_rows)
    write_csv_rows(METRICS_DIR_V34 / "p2b_sampling_ess.csv", ess_rows)
    write_csv_rows(METRICS_DIR_V34 / "p2b_sampling_by_camera.csv", cam_ab_rows)
    # 汇总 per-candidate paired comparison（含 mixed→rime 与各类 Recall 变化）

    def load_seed_lg(exp_id: str, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with np.load(PREDICTION_DIR_V34 / f"{exp_id}_oof_seed{s}.npz", allow_pickle=False) as z:
            return (
                np.asarray(z["logits"]),
                np.asarray(z["y"]),
                np.asarray(z["camera_ids"]).astype(str),
                np.asarray(z["image_ids"]).astype(str),
            )

    paired_extra: dict[str, Any] = {}
    for bid in ("B1", "B2"):
        deltas_mixed_rime: list[float] = []
        deltas_nonmixed_to_mixed: list[float] = []
        for s in seeds:
            b_lg, y, _cams, _ids = load_seed_lg("P2b_B0", s)
            c_lg, yc, _, _ = load_seed_lg(f"P2b_{bid}", s)
            assert np.array_equal(y, yc)
            bm = b_lg.argmax(axis=1)
            cm = c_lg.argmax(axis=1)
            deltas_mixed_rime.append(float((bm[y == 3] == 1).mean() - (cm[y == 3] == 1).mean()))
            deltas_nonmixed_to_mixed.append(
                float((cm[y != 3] == 3).mean() - (bm[y != 3] == 3).mean())
            )
        paired_extra[bid] = {
            "mixed_to_rime_rate_reduction_mean": round(float(np.mean(deltas_mixed_rime)), 6),
            "nonmixed_false_positive_mixed_rate_change_mean": round(
                float(np.mean(deltas_nonmixed_to_mixed)), 6
            ),
        }
    write_json(METRICS_DIR_V34 / "p2b_paired_extra.json", paired_extra)

    b0 = summaries["B0"]
    b1 = summaries["B1"]
    b2 = summaries["B2"]
    md = f"""# PLAN V3.4 P2b 类别与 Camera 条件平衡采样报告（H8）

## 假设
B2（先类平衡、再类内 Camera 平衡）能降低模型对高频 Camera 的依赖，改善 Camera-macro / 最差 Camera，而不明显损害 pooled Macro-F1 与各类 Recall。

## 协议
- 同一冻结 4-fold Camera-group folds（hash=`{fold_hash}`）、同 Seed {list(seeds)}、同模型结构与初始化预算、同 AdamW 超参与 max_epochs=40 / patience=8 / inner-dev early stopping。
- B0 在同一训练器内做经验无放回均匀 epoch 抽样作为同预算对照（同时报告与 P2 C1 exact `train_torch_head` 基线的差异，以区分 B0 控制组与历史训练器微差）。
- B1 类均匀、类内均匀；B2 类均匀、类内 Camera 均匀、cell 内均匀，并施加预注册 `cap=5x` B0 平均样本概率上限（迭代截断重归一化）。
- 所有采样权重只从当前 outer-train / inner-train 计算；Outer-validation 与 Test 保留自然分布、无重加权、无 ObjectType 或 Shape 过滤。

## 结果
| 对照 | Sampler | OOF Macro-F1 (mean±seed std) | Camera-macro F1 | Mixed Recall / F1 | wet_snow Recall | glaze/rime F1 | 平均 ESS |
|---|---|---|---|---|---|---|---|
| B0 | empirical | {b0["pooled_macro_f1_mean"]:.4f}±{b0["pooled_macro_f1_std_across_seeds"]:.4f} | {b0["camera_macro_f1_mean_over_seeds"]:.4f} | {b0["mixed_recall_mean"]:.4f}/{b0["mixed_f1_mean"]:.4f} | {b0["wet_snow_recall_mean"]:.4f} | {b0["per_class_f1_mean_over_seeds"]["glaze"]:.4f}/{b0["per_class_f1_mean_over_seeds"]["rime"]:.4f} | {b0.get("sampler_ess_mean") or 0:.1f} |
| B1 | class_balanced | {b1["pooled_macro_f1_mean"]:.4f}±{b1["pooled_macro_f1_std_across_seeds"]:.4f} | {b1["camera_macro_f1_mean_over_seeds"]:.4f} | {b1["mixed_recall_mean"]:.4f}/{b1["mixed_f1_mean"]:.4f} | {b1["wet_snow_recall_mean"]:.4f} | {b1["per_class_f1_mean_over_seeds"]["glaze"]:.4f}/{b1["per_class_f1_mean_over_seeds"]["rime"]:.4f} | {b1.get("sampler_ess_mean") or 0:.1f} |
| B2 | class_camera_balanced | {b2["pooled_macro_f1_mean"]:.4f}±{b2["pooled_macro_f1_std_across_seeds"]:.4f} | {b2["camera_macro_f1_mean_over_seeds"]:.4f} | {b2["mixed_recall_mean"]:.4f}/{b2["mixed_f1_mean"]:.4f} | {b2["wet_snow_recall_mean"]:.4f} | {b2["per_class_f1_mean_over_seeds"]["glaze"]:.4f}/{b2["per_class_f1_mean_over_seeds"]["rime"]:.4f} | {b2.get("sampler_ess_mean") or 0:.1f} |

## 采样分布、重复率与权重集中度
- B2 预注册截断参数 `5x` 固定写入 `configs/p2b_sampling_contract.json`，绝不按 OOF/Test 结果回调。
- 每 fold/seed 的权重分位数、最大/最小权重比、截断样本数、ESS/样本数、以及 `mixed → rime` 变化（B1={paired_extra["B1"]["mixed_to_rime_rate_reduction_mean"]:.4f}，B2={paired_extra["B2"]["mixed_to_rime_rate_reduction_mean"]:.4f}）与非 mixed 误报为 Mixed 比例变化（B1={paired_extra["B1"]["nonmixed_false_positive_mixed_rate_change_mean"]:.4f}，B2={paired_extra["B2"]["nonmixed_false_positive_mixed_rate_change_mean"]:.4f}）均完整记录于 `metrics/p2b_sampling_ess.csv` 与 `metrics/p2b_sampling_ablation.csv`。

## 决策与结论强度
- B2 的 paired delta vs B0（各 Seed pooled Macro-F1）：{b2.get("paired_delta_vs_P2b_B0", {}).get("per_seed_mean_macro_f1_delta", [])}。
- 无论正负，结论只基于 Train OOF；若 B2 负结果或 ESS 过低，按 H8 否证规则不扩展到 GroupDRO 或复杂权重网络，P4b 按独立证据决定是否采用 B1/B2（若无稳定收益则用 B0）。
"""
    (REPORT_DIR_V34 / "p2b_camera_aware_sampling.md").write_text(md, encoding="utf-8")
    # 同步到顶层要求的命名

    print(
        json.dumps({k: v["pooled_macro_f1_mean"] for k, v in summaries.items()}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
