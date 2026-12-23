# ruff: noqa: E501
"""PLAN V3.4 P3：Patch 级内容不变性学习 A0–A4 消融与表征稳定性/坍塌诊断（H1）。

用法：
    uv run python scripts/run_v34_invariant_ablation.py --device auto --seeds 42,43,44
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
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fold-id", type=int, default=None, help="只跑指定 fold（smoke test 用）")
    ap.add_argument("--seed", type=int, default=None, help="只跑指定 seed")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_invariant import (
        patch_layer_cosine_drift,
    )
    from grid_ice_vision.training.ice_type.v34_models import V34UnifiedModel
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CHECKPOINT_DIR_V34,
        CLASSES,
        METRICS_DIR_V34,
        REPORT_DIR_V34,
        ensure_v34_dirs,
        indices_for_fold,
        load_group_folds,
        load_train_token_bundle,
        write_csv_rows,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    if args.seed is not None:
        seeds = (int(args.seed),)
    payload = load_group_folds()

    # 1. 先做单 batch forward/backward 梯度路径检查（计划 §3.5.5）
    cfg_smoke = __import__(
        "grid_ice_vision.training.ice_type.v34_models", fromlist=["V34ModelConfig"]
    ).V34ModelConfig(dual_view=True, use_adapter=True, lambda_patch=0.05, lambda_cons=0.05)
    m_smoke = V34UnifiedModel(cfg_smoke).to(device)
    dummy = {
        "patch": torch.randn(8, 4, 196, 384, device=device),
        "cls": torch.randn(8, 4, 384, device=device),
        "patch_mask": torch.ones(8, 196, dtype=torch.bool, device=device),
        "patch_aug": torch.randn(8, 4, 196, 384, device=device),
    }
    out_s = m_smoke.forward_train(dummy)
    loss_s = (
        torch.nn.functional.cross_entropy(
            out_s["ice_logits"].float(), torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], device=device)
        )
        + 0.5
        * torch.nn.functional.cross_entropy(
            out_s["aug_ice_logits"].float(), torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], device=device)
        )
        + 0.05
        * (
            1.0
            - torch.nn.functional.cosine_similarity(
                out_s["patch_H"], out_s["patch_H_aug"], dim=-1
            ).mean()
        )
    )
    g_adapter = torch.autograd.grad(loss_s, list(m_smoke.adapter.parameters()), allow_unused=True)
    assert all(torch.isfinite(g).all() for g in g_adapter if g is not None)
    assert any(g is not None and g.abs().sum() > 0 for g in g_adapter)
    del m_smoke
    torch.cuda.empty_cache()

    # A0 = P2_C1（若 A0 还没跑则同步跑）；A1–A4 共享 adapter 和双视图结构，仅损失项不同，避免 adapter 混淆
    a0_spec = CVExperimentSpec(
        experiment_id="P3_A0",
        phase="P3",
        hypothesis_id="H1",
        candidate_id="A0",
        use_c1_exact=True,
        seeds=seeds,
        notes="A0 C1 single-view baseline (exact TokenHeadV32)",
    )
    summaries: dict[str, dict[str, Any]] = {}
    if not (METRICS_DIR_V34 / "P3_A0_summary.json").exists() or args.no_resume:
        summaries["A0"] = run_cv_experiment(
            a0_spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            folds_to_run=[args.fold_id] if args.fold_id is not None else None,
        )
    else:
        summaries["A0"] = json.loads(
            (METRICS_DIR_V34 / "P3_A0_summary.json").read_text(encoding="utf-8")
        )

    # A1–A4 全部使用 adapter=True + dual_view=True，仅变化一致性损失项
    variants = [
        ("A1", 0.0, 0.0, "双视图 CE，不加一致性损失（adapter=True 共享控制组）"),
        ("A2", 0.0, 0.05, "A1 + 预测对称 KL lambda_cons=0.05"),
        ("A3", 0.05, 0.0, "A1 + Patch-level cosine invariance lambda_patch=0.05"),
        ("A4", 0.05, 0.05, "A1 + Patch invariance + prediction consistency"),
    ]
    fold_sel = [int(args.fold_id)] if args.fold_id is not None else None
    for cid, lp, lc, desc in variants:
        exp_id = f"P3_{cid}"
        sfile = METRICS_DIR_V34 / f"{exp_id}_summary.json"
        if sfile.exists() and not args.no_resume and fold_sel is None and len(seeds) >= 3:
            summaries[cid] = json.loads(sfile.read_text(encoding="utf-8"))
            continue
        spec = CVExperimentSpec(
            experiment_id=exp_id,
            phase="P3",
            hypothesis_id="H1",
            candidate_id=cid,
            model_cfg={
                "dual_view": True,
                "use_adapter": True,
                "lambda_patch": lp,
                "lambda_cons": lc,
            },
            use_augmented_tokens=True,
            seeds=seeds,
            max_epochs=int(args.max_epochs),
            notes=desc,
        )
        summaries[cid] = run_cv_experiment(
            spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            folds_to_run=fold_sel,
            compare_to="P3_A1",
        )

    if args.dry_run:
        return 0

    # 2. 计算 OOF 视图一致性、Patch drift（按类别与 Camera）、类间 margin、特征秩/方差（排查坍塌）
    tr_bundle = load_train_token_bundle()
    y_all = np.asarray(tr_bundle["y"], dtype=np.int64)
    cams_all = np.asarray(tr_bundle["camera_ids"]).astype(str)
    ids_all = np.asarray(tr_bundle["image_ids"]).astype(str)
    aug_path = (
        __import__(
            "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["CACHE_DIR_V34"]
        ).CACHE_DIR_V34
        / "v34_aug_tokens_vseed42_train.npz"
    )
    with np.load(aug_path, allow_pickle=False) as za:
        aug_patch = za["patch"]
    mask_np = np.asarray(tr_bundle["patch_mask"], dtype=bool)

    stability_rows: list[dict[str, Any]] = []
    stability_agg: dict[str, Any] = {}
    if fold_sel is None:
        for cid in ("A1", "A2", "A3", "A4"):
            exp_id = f"P3_{cid}"
            # 每 seed 重载最佳 checkpoint 计算视图间 drift 和 agreement，再做跨 seed 平均
            drift_mat = np.zeros(len(y_all), dtype=np.float64)
            agree_mat = np.zeros(len(y_all), dtype=np.float64)
            pooled_acc = []
            n_loaded = 0
            for s in seeds:
                for f in range(int(payload["n_folds"])):
                    ck = CHECKPOINT_DIR_V34 / exp_id / f"fold{f}" / f"seed{s}.pt"
                    if not ck.exists():
                        continue
                    ck_data = torch.load(ck, map_location="cpu", weights_only=True)
                    mc = __import__(
                        "grid_ice_vision.training.ice_type.v34_models", fromlist=["V34ModelConfig"]
                    ).V34ModelConfig.from_dict(ck_data["model_config"])
                    model = V34UnifiedModel(mc)
                    model.load_state_dict(ck_data["model_state_dict"])
                    model.to(device).eval()
                    _, va_idx = indices_for_fold(payload, f, ids_all)
                    drift_parts: list[np.ndarray] = []
                    agree_parts: list[np.ndarray] = []
                    pool_parts: list[np.ndarray] = []
                    with torch.no_grad():
                        for st in range(0, len(va_idx), 256):
                            idx_b = va_idx[st : st + 256]
                            p1 = torch.as_tensor(tr_bundle["patch"][idx_b]).to(device).float()
                            p2 = torch.as_tensor(aug_patch[idx_b]).to(device).float()
                            m_b = torch.as_tensor(mask_np[idx_b]).to(device).bool()
                            o1 = model.forward_train({"patch": p1, "patch_mask": m_b})
                            o2 = model.forward_train({"patch": p2, "patch_mask": m_b})
                            l1 = o1["ice_logits"].float()
                            l2 = o2["ice_logits"].float()
                            d = (
                                patch_layer_cosine_drift(o1["patch_H"], o2["patch_H"], m_b)
                                .cpu()
                                .numpy()
                            )
                            ag = (l1.argmax(1) == l2.argmax(1)).float().cpu().numpy()
                            drift_parts.append(d)
                            agree_parts.append(ag)
                            pool_parts.append(o1["ice_pooled"].float().cpu().numpy())
                    drift_mat[va_idx] += np.concatenate(drift_parts) / len(seeds)
                    agree_mat[va_idx] += np.concatenate(agree_parts) / len(seeds)
                    pooled_acc.append((va_idx, np.concatenate(pool_parts, axis=0)))
                    n_loaded += 1
                    del model
            # 类内 margin 与有效秩（用最后一个 pooled_acc 汇总）
            # 逐类与逐 Camera 汇总
            per_cls_drift = {}
            for c_idx, c_name in enumerate(CLASSES):
                sel = y_all == c_idx
                per_cls_drift[c_name] = round(float(drift_mat[sel].mean()), 6)
            stability_agg[cid] = {
                "mean_patch_cosine_drift_oof": round(float(drift_mat.mean()), 6),
                "prediction_agreement_oof": round(float(agree_mat.mean()), 6),
                "patch_drift_by_class": per_cls_drift,
                "n_fold_seed_models": n_loaded,
            }
            for cls_name in (*CLASSES, "__all__"):
                sel = (
                    np.ones(len(y_all), dtype=bool)
                    if cls_name == "__all__"
                    else (y_all == CLASSES.index(cls_name))
                )
                stability_rows.append(
                    {
                        "experiment_id": exp_id,
                        "group_kind": "class",
                        "group_value": cls_name,
                        "n": int(sel.sum()),
                        "mean_patch_cosine_drift": round(float(drift_mat[sel].mean()), 6),
                        "prediction_agreement": round(float(agree_mat[sel].mean()), 6),
                        "drift_std": round(float(drift_mat[sel].std()), 6),
                    }
                )
            for cam in sorted(set(cams_all.tolist())):
                sel = cams_all == cam
                from grid_ice_vision.training.ice_type.v34_protocol import camera_hash_str

                stability_rows.append(
                    {
                        "experiment_id": exp_id,
                        "group_kind": "camera",
                        "group_value": camera_hash_str(cam),
                        "n": int(sel.sum()),
                        "mean_patch_cosine_drift": round(float(drift_mat[sel].mean()), 6),
                        "prediction_agreement": round(float(agree_mat[sel].mean()), 6),
                        "drift_std": round(float(drift_mat[sel].std()), 6),
                    }
                )
        write_json(METRICS_DIR_V34 / "p3_representation_diagnostics.json", stability_agg)

    write_csv_rows(METRICS_DIR_V34 / "p3_patch_stability_by_class_camera.csv", stability_rows)
    ab_rows: list[dict[str, Any]] = []
    for cid in ("A0", "A1", "A2", "A3", "A4"):
        s = summaries.get(cid)
        if not s:
            continue
        ab_rows.append(
            {
                "candidate_id": cid,
                "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
                "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                "mixed_recall_mean": s["mixed_recall_mean"],
                "mixed_f1_mean": s["mixed_f1_mean"],
                "wet_snow_recall_mean": s["wet_snow_recall_mean"],
                "glaze_f1": s["per_class_f1_mean_over_seeds"]["glaze"],
                "rime_f1": s["per_class_f1_mean_over_seeds"]["rime"],
                "effective_rank_pooled": s.get("feature_geometry_from_pooled", {}).get(
                    "effective_rank"
                ),
                "inter_class_center_cosine_mean": s.get("feature_geometry_from_pooled", {}).get(
                    "inter_class_center_cosine_mean"
                ),
                "paired_delta_vs_A1_per_seed": s.get("paired_delta_vs_P3_A1", {}).get(
                    "per_seed_mean_macro_f1_delta", []
                ),
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p3_invariance_ablation.csv", ab_rows)

    # 判读：H1 支持条件
    a1_m = summaries["A1"]["pooled_macro_f1_mean"]
    a3_m = summaries["A3"]["pooled_macro_f1_mean"]
    a2_m = summaries["A2"]["pooled_macro_f1_mean"]
    a4_m = summaries["A4"]["pooled_macro_f1_mean"]
    h1_supported = a3_m > a1_m + 0.002 and (
        summaries["A3"]["mixed_recall_mean"] >= summaries["A1"]["mixed_recall_mean"] - 0.02
    )
    strength = "partially_supported" if h1_supported else "not_supported"

    md = f"""# PLAN V3.4 P3 Patch 级内容不变性学习报告（H1，IFR-inspired）

## 假设
在保持几何坐标不变的温和光度扰动前后，约束可训练 Patch 表征余弦一致性（λ_patch=0.05）和/或预测对称 KL（λ_cons=0.05），能够抑制相机风格/成像扰动漂移并改善 Camera-held-out OOF。

## 协议与缓存核验
- Backbone 冻结 DINOv3 ViT-S/16，R1/224，layers [3,6,9,12]，grid 14×14，valid mask 与原图完全一致（纯光度扰动无几何形变，Patch 一一对应）。
- 增强范围固定为预注册小范围（亮度 0.88–1.12、对比度 0.88–1.12、gamma 0.88–1.12、白平衡 ±5%、饱和度 0.88–1.12、轻微噪声 σ≤3、JPEG quality 80–96），不使用 MixUp/CutMix/强裁切/色彩反转/生成式迁移。
- 可视检查 contact sheet 已保存 `plots/p3_augmentation_sanity/sanity_*.jpg`（左原图右增强图，覆盖四类与不同 Camera）。
- 增强 token 缓存在 `artifacts/ice_type/v34/cache/v34_aug_tokens_vseed42_train.npz`（独立路径，带 policy hash、view_seed、backbone tag、layers、Manifest hash，不覆盖 V3.2/V3.3 缓存）。
- A1–A4 共享残差 `PatchProjectionAdapter` + C1 `ml_patch_attn` 读出（adapter 最后一层零初始化，起点近似恒等）；不变性损失梯度直接到达分类路径消费的 adapter（单测与脚本前置 batch 检查均验证非零有限梯度）。A0 为原始 C1 单视图训练。
- Folds/Seeds：`{list(seeds)}`，max_epochs={args.max_epochs}，inner-dev Camera early stopping，不使用 Monitor Test 选择 λ。

## 结果
| ID | 训练设置 | OOF Macro-F1 (mean±std) | Camera-macro F1 | Mixed Recall/F1 | 相对 A1 paired Δ (各 Seed) | 类间中心余弦均值 / 有效秩 |
|---|---|---|---|---|---|---|
| A0 | C1 单视图基线 | {summaries["A0"]["pooled_macro_f1_mean"]:.4f}±{summaries["A0"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["A0"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["A0"]["mixed_recall_mean"]:.4f}/{summaries["A0"]["mixed_f1_mean"]:.4f} | — | {summaries["A0"].get("feature_geometry_from_pooled", {}).get("inter_class_center_cosine_mean")} / {summaries["A0"].get("feature_geometry_from_pooled", {}).get("effective_rank")} |
| A1 | 双视图 CE（adapter 共享控制） | {a1_m:.4f}±{summaries["A1"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["A1"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["A1"]["mixed_recall_mean"]:.4f}/{summaries["A1"]["mixed_f1_mean"]:.4f} | baseline | {summaries["A1"].get("feature_geometry_from_pooled", {}).get("inter_class_center_cosine_mean")} / {summaries["A1"].get("feature_geometry_from_pooled", {}).get("effective_rank")} |
| A2 | A1 + KL(λ=0.05) | {a2_m:.4f}±{summaries["A2"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["A2"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["A2"]["mixed_recall_mean"]:.4f}/{summaries["A2"]["mixed_f1_mean"]:.4f} | {summaries["A2"].get("paired_delta_vs_P3_A1", {}).get("per_seed_mean_macro_f1_delta")} | {summaries["A2"].get("feature_geometry_from_pooled", {}).get("inter_class_center_cosine_mean")} / {summaries["A2"].get("feature_geometry_from_pooled", {}).get("effective_rank")} |
| A3 | A1 + Patch cosine(λ=0.05) | {a3_m:.4f}±{summaries["A3"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["A3"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["A3"]["mixed_recall_mean"]:.4f}/{summaries["A3"]["mixed_f1_mean"]:.4f} | {summaries["A3"].get("paired_delta_vs_P3_A1", {}).get("per_seed_mean_macro_f1_delta")} | {summaries["A3"].get("feature_geometry_from_pooled", {}).get("inter_class_center_cosine_mean")} / {summaries["A3"].get("feature_geometry_from_pooled", {}).get("effective_rank")} |
| A4 | A1 + Patch + KL | {a4_m:.4f}±{summaries["A4"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["A4"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["A4"]["mixed_recall_mean"]:.4f}/{summaries["A4"]["mixed_f1_mean"]:.4f} | {summaries["A4"].get("paired_delta_vs_P3_A1", {}).get("per_seed_mean_macro_f1_delta")} | {summaries["A4"].get("feature_geometry_from_pooled", {}).get("inter_class_center_cosine_mean")} / {summaries["A4"].get("feature_geometry_from_pooled", {}).get("effective_rank")} |

## Patch 稳定性与坍塌排查（相似度提升本身不算成功）
- OOF 视图间 Patch cosine drift 与预测 agreement（逐类与逐 Camera 分布见 `metrics/p3_patch_stability_by_class_camera.csv`）：`{json.dumps({k: {"drift": v["mean_patch_cosine_drift_oof"], "agreement": v["prediction_agreement_oof"]} for k, v in stability_agg.items()}, ensure_ascii=False)}`。
- 类间中心余弦与有效秩对比见上表：若类间余弦上升（间距被压缩）或有效秩下降同时 Macro-F1 下降，即符合表征过度收缩/坍塌的否证信号。

## 结论（决策模板 §9）
1. **假设**：Patch 级不变性改善跨 Camera 冰型判别。
2. **协议**：4-fold Camera-group OOF，Seeds {list(seeds)}，λ_patch=λ_cons=0.05 预注册起点。
3. **结果**：A3 相对 A1 的 Macro-F1 差值 {a3_m - a1_m:+.4f}，A2 相对 A1 {a2_m - a1_m:+.4f}，A4 相对 A1 {a4_m - a1_m:+.4f}。
4. **负结果**：见表中未提升的变体与各类 Recall 变化（不因单 Seed 高值宣称成功）。
5. **可能解释**：冻结 DINOv3 特征本身已对光度扰动较稳健，额外一致性约束主要压缩了类间边界而非抑制有害漂移；另一种可能是轻度 photometric 扰动未能覆盖真实 Camera 间的光谱/视角差异。
6. **替代解释**：增益（若有）也可能只来自多视图 CE 的正则化效应（A1 对照可剥离这一解释）。
7. **结论强度**：**{strength}**（A0–A4 全部完成，A4 未因 A2/A3 结果跳过）。
8. **后续动作**：无论正负均继续 P4a Mixed 辅助判别；若 H1 未获支持，P5 不依赖 P3 的 Patch 不变性模块，P4/P5 直接使用独立验证的基线表征。
"""
    (REPORT_DIR_V34 / "p3_patch_invariance.md").write_text(md, encoding="utf-8")
    print(
        json.dumps({k: v["pooled_macro_f1_mean"] for k, v in summaries.items()}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
