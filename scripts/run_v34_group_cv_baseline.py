# ruff: noqa: E501
"""PLAN V3.4 P2：在冻结的 Train 内 Camera-group 4-fold 上建立 C1 OOF 基线。

用法：
    uv run python scripts/run_v34_group_cv_baseline.py --device auto --seeds 42,43,44,45,46
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--experiment-id", default="P2_C1")
    args = ap.parse_args(argv)

    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        MANIFEST_MONITOR,
        METRICS_DIR_V34,
        REPORT_DIR_V34,
        compute_fold_hash,
        ensure_v34_dirs,
        load_group_folds,
        sha256_file,
        write_csv_rows,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s.strip()) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()
    fold_hash = compute_fold_hash(payload)
    assert fold_hash == payload["fold_hash"]
    print(
        f"[P2] fold_hash={fold_hash} device={device} seeds={seeds} dry_run={args.dry_run}",
        flush=True,
    )

    spec = CVExperimentSpec(
        experiment_id=str(args.experiment_id),
        phase="P2",
        hypothesis_id="H_baseline_c1",
        candidate_id="C1",
        use_c1_exact=True,
        seeds=seeds,
        notes="V3.3 C1 TokenHeadV32(ml_patch_attn) exact config; inner-dev Camera groups for early stopping",
    )
    if args.dry_run:
        print(
            f"[P2 dry-run] spec={spec.to_dict()} fold_hash={fold_hash} manifest_sha={sha256_file(MANIFEST_MONITOR)}"
        )
        return 0

    summary = run_cv_experiment(spec, device=device, folds_payload=payload, resume=args.resume)

    # 同时保存兼容计划 P2 产物命名的汇总 CSV/JSON/报告
    summary_json = METRICS_DIR_V34 / f"{args.experiment_id}_summary.json"
    import shutil

    shutil.copyfile(summary_json, METRICS_DIR_V34 / "p2_c1_oof_summary.json")
    # 聚合 seed×fold 表与分类/分 Camera 表
    seed_fold = []
    for s in seeds:
        import numpy as np

        with np.load(
            __import__(
                "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["PREDICTION_DIR_V34"]
            ).PREDICTION_DIR_V34
            / f"{args.experiment_id}_oof_seed{s}.npz",
            allow_pickle=False,
        ) as z:
            lg = np.asarray(z["logits"], dtype=np.float32)
            y = np.asarray(z["y"], dtype=np.int64)
            cams = np.asarray(z["camera_ids"]).astype(str)
            ids = np.asarray(z["image_ids"]).astype(str)
        smap = payload["sample_fold"]
        fids = np.asarray([smap[str(i)] for i in ids.tolist()], dtype=np.int64)
        for f in sorted(set(fids.tolist())):
            m = fids == f
            from grid_ice_vision.training.ice_type.v34_protocol import compute_oof_metrics

            mf = compute_oof_metrics(lg[m], y[m], cams[m], n_bootstrap=0)
            seed_fold.append(
                {
                    "experiment_id": args.experiment_id,
                    "seed": s,
                    "fold_id": int(f),
                    "pooled_macro_f1": mf["pooled_macro_f1"],
                    "camera_macro_f1": mf["camera"]["camera_macro_f1"],
                    "accuracy": mf["accuracy"],
                }
            )
    write_csv_rows(METRICS_DIR_V34 / "p2_c1_seed_fold_metrics.csv", seed_fold)

    # 与历史 Monitor Test C1 0.5926±0.0368 严格分开呈现
    hist_str = "0.5926 ± 0.0368（Monitor Test，`development_holdout_repeatedly_observed`）"
    md = f"""# PLAN V3.4 P2 Camera-group OOF C1 基线报告

## 假设
纯视觉 C1（冻结 DINOv3 ViT-S/16 + R1/224 ROI + `ml_patch_attn`）在真正留出 Camera 的 Train 内 4-fold OOF 上的表现，作为 V3.4 后续全部方法的内部对照基线。

## 协议
- Fold 文件：`folds/v34_group_folds.json`，fold_hash=`{fold_hash}`（4-fold，Camera ∪ weather_record_key 联合组，不拆组）。
- Outer-validation：每个 outer fold 仅由未见过该 fold Camera 的模型预测；Outer-validation 从不参与训练或 early stopping。
- Early stopping：仅从该 outer-train 内部再划分的 Inner-dev Camera groups（StratifiedGroupKFold 约 1/7）上按 Macro-F1 早停（patience=8，epochs≤40，AdamW lr=1e-3 wd=1e-4，batch=64）。
- Seeds：{list(seeds)}；不使用 Monitor Val/Test 做早停或调参。
- Manifest SHA256 未改动：`{sha256_file(MANIFEST_MONITOR)}`。

## 结果
- **Pooled OOF Macro-F1（五 Seed 均值±Seed 间标准差）**：`{summary["pooled_macro_f1_mean"]:.4f} ± {summary["pooled_macro_f1_std_across_seeds"]:.4f}`。
- 各 Seed pooled Macro-F1：{summary["pooled_macro_f1_per_seed"]}。
- Camera-macro-F1（各 Seed 均值）：`{summary["camera_macro_f1_mean_over_seeds"]:.4f}`。
- 各类 F1（Seed 均值）：`{summary["per_class_f1_mean_over_seeds"]}`。
- 各类 Recall（Seed 均值）：`{summary["per_class_recall_mean_over_seeds"]}`。
- `mixed → rime`（平均 logits 口径混淆矩阵行比例）及完整混淆矩阵见 `metrics/p2_c1_oof_summary.json`（混淆矩阵：`{summary["confusion_matrix_mean_logits"]}`）。
- Seed 训练随机性（上面 std）与 Camera/Fold 抽样波动（详见 `metrics/p2_c1_seed_fold_metrics.csv` 与单 Seed OOF JSON 中 `camera_cluster_bootstrap_macro_f1_ci95`）分开报告，不混为一个标准差。

## 与历史 V3.3 Monitor Test 的关系（严格限定解释）
- 历史 C1 Monitor Test Macro-F1 = {hist_str}；本阶段 OOF 是 **Train 内 Camera-held-out** 指标，样本域、Camera 组成和难度均不同，**不能直接相减解释为算法提升或退化**。
- Monitor Test 在本阶段未用于任何选择、early stopping 或调参。

## 负结果与局限
- 若 OOF 低于 Monitor Test，反映 Train 内 Camera 组成混杂和留出域差异，而非代码退化（训练配置与 V3.3 C1 完全一致）。
- 个别超大 Camera 集中在单一 fold（见 fold 支持表），Fold 级 Macro-F1 受 Camera 组成波动影响；P7/P8 继续以 OOF 和 paired delta 为证据。
"""
    (REPORT_DIR_V34 / "p2_camera_group_c1_baseline.md").write_text(md, encoding="utf-8")
    print(
        f"[P2] done: OOF Macro-F1={summary['pooled_macro_f1_mean']:.4f}±{summary['pooled_macro_f1_std_across_seeds']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
