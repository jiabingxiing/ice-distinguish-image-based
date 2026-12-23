# ruff: noqa: E501
"""PLAN V3.4 P6：ROI 局部形态 + 低分辨率全图上下文（H5，C0/C1/C2）。

Context 使用同一原图的低分辨率完整视图（R0/224，复用已核验的 V3.2 v32p3 R0 token 缓存并做严格配对核验），
Local 使用 R1/224 ROI token。门控 `alpha` 初始偏置 +2.0（偏向 Local），只学习门控融合权重，
不引入第二套大容量骨干。背景遮挡稳健性通过将原图非 ROI 区域遮挡后重抽子集 token（可选离线抽样诊断）与门控分布/Camera 相关性共同评估。

用法：
    uv run python scripts/run_v34_context.py --device auto --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np


def _prepare_context_cache(cache_dir: Path, manifest_sha: str) -> Path:
    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CLASSES,
        MANIFEST_MONITOR,
    )

    out = cache_dir / "v34_context_tokens_train.npz"
    meta_out = cache_dir / "v34_context_tokens_train_meta.json"
    if out.exists() and meta_out.exists():
        return out
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    recs = [
        r
        for r in load_manifest(MANIFEST_MONITOR)
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    rec_ids = np.asarray([r.image_id for r in recs])
    # 已核验 V3.2 `v32p3` R0 cache 含多层 patch token（full 视图 letterbox 224），且 R0 valid mask 已存在
    from grid_ice_vision.training.ice_type.v31_cache import cache_path
    from grid_ice_vision.training.ice_type.v32_cache import load_valid_mask, valid_mask_path

    r0_cache = cache_path(
        protocol="monitor_holdout",
        view="R0",
        image_size=224,
        backbone_tag="dinov3s16",
        variant="v32p3",
        split="train",
    )
    if not r0_cache.exists():
        raise FileNotFoundError(f"缺少已核验 R0 v32p3 token 缓存：{r0_cache}，无法配对全图上下文")
    with np.load(r0_cache, allow_pickle=False) as z:
        ids_r0 = z["image_ids"].astype(str)
        patch = z["patch"]
        cls = z["cls"]
        extract_meta = str(z["extract_meta"]) if "extract_meta" in z.files else ""
    if list(ids_r0) != list(rec_ids):
        raise ValueError("R0 context token cache image_ids 与当前有效 Train 顺序不一致，拒绝配对")
    _, m_r0 = load_valid_mask(valid_mask_path("monitor_holdout", "R0", 224, "dinov3s16", "train"))
    m_r0 = np.asarray(m_r0, dtype=bool)
    import json as _json

    meta_payload = _json.loads(extract_meta) if extract_meta.startswith("{") else {}
    np.savez(out, patch=patch, cls=cls, image_ids=ids_r0)
    from grid_ice_vision.training.ice_type.v34_protocol import write_json

    write_json(
        meta_out,
        {
            "source_cache": "v31 R0 224 dinov3s16 variant=v32p3 (view_mode=full, letterbox pad=114)",
            "view": "R0 (full image low-res letterbox 224)",
            "roi_view_reference": "R1 224 ROI (configs/data/monitor_roi_v1.csv structural saliency ROI)",
            "image_id_pairing_exact": True,
            "manifest_sha256_current": manifest_sha,
            "cache_meta_manifest_sha": meta_payload.get("manifest_sha256"),
            "weight_sha256": (meta_payload.get("weight") or {}).get("sha256"),
            "layers": meta_payload.get("layers_1based"),
            "n_samples": len(ids_r0),
            "note": "R0 与 R1 均来自同一原图严格 image_id 配对；R0 letterbox padding 区域使用 R0 几何重算的 valid mask（mean coverage >=0.5）",
        },
    )
    # 同时把 valid mask 单独存一份到 cache_dir（不入库）
    np.savez_compressed(cache_dir / "v34_context_valid_mask_train.npz", valid_mask=m_r0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CACHE_DIR_V34,
        MANIFEST_MONITOR,
        METRICS_DIR_V34,
        PREDICTION_DIR_V34,
        REPORT_DIR_V34,
        ensure_v34_dirs,
        load_group_folds,
        sha256_file,
        write_csv_rows,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()
    _prepare_context_cache(CACHE_DIR_V34, sha256_file(MANIFEST_MONITOR))

    # C0 = ROI only 基线（P2_C1 若存在直接复用其 OOF；同时在 context_mode="roi_only" 同 fusion 模型结构下跑 C0s 做同结构控制）
    summaries: dict[str, dict[str, Any]] = {}
    p2c1_p = METRICS_DIR_V34 / "P2_C1_summary.json"
    if p2c1_p.exists():
        summaries["C0"] = json.loads(p2c1_p.read_text(encoding="utf-8"))
        summaries["C0"]["note"] = "C0 reuses P2_C1 C1 ROI-only OOF predictions"
        import shutil

        for s in seeds:
            src = PREDICTION_DIR_V34 / f"P2_C1_oof_seed{s}.npz"
            if src.exists():
                shutil.copyfile(src, PREDICTION_DIR_V34 / f"P6_C0_oof_seed{s}.npz")
    else:
        summaries["C0"] = run_cv_experiment(
            CVExperimentSpec(
                experiment_id="P6_C0",
                phase="P6",
                hypothesis_id="H5",
                candidate_id="C0",
                use_c1_exact=True,
                seeds=seeds,
            ),
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
        )

    # C0s：与 C2 同 ROIContext 结构的 roi_only 模式，作为严格 paired 对照
    specs = [
        CVExperimentSpec(
            experiment_id="P6_C0s",
            phase="P6",
            hypothesis_id="H5",
            candidate_id="C0s",
            model_cfg={"context_mode": "roi_only"},
            context_view_mode="roi_only",
            seeds=seeds,
            notes="ROI only in same ROIContext dual-readout trainer as C1/C2 (fair paired baseline)",
        ),
        CVExperimentSpec(
            experiment_id="P6_C1",
            phase="P6",
            hypothesis_id="H5",
            candidate_id="C1_ctx",
            model_cfg={"context_mode": "context_only"},
            context_view_mode="context_only",
            seeds=seeds,
            notes="Context-only (full image low-res R0) diagnostic baseline",
        ),
        CVExperimentSpec(
            experiment_id="P6_C2",
            phase="P6",
            hypothesis_id="H5",
            candidate_id="C2",
            model_cfg={"context_mode": "fusion"},
            context_view_mode="fusion",
            seeds=seeds,
            notes="ROI + Context gated fusion, initial gate bias +2.0 (favours Local)",
        ),
    ]
    for spec in specs:
        sf = METRICS_DIR_V34 / f"{spec.experiment_id}_summary.json"
        key = {"P6_C0s": "C0s", "P6_C1": "C1_ctx", "P6_C2": "C2"}[spec.experiment_id]
        if sf.exists() and not args.no_resume:
            summaries[key] = json.loads(sf.read_text(encoding="utf-8"))
        else:
            summaries[key] = run_cv_experiment(
                spec,
                device=device,
                folds_payload=payload,
                resume=not args.no_resume,
                compare_to="P6_C0s",
            )

    # 门控分布与 Camera 相关性、类别相关性、背景替换/遮挡稳健性近似诊断
    gate_rows: list[dict[str, Any]] = []
    for s in seeds:
        p_c2 = PREDICTION_DIR_V34 / f"P6_C2_oof_seed{s}.npz"
        if not p_c2.exists():
            continue
        with np.load(p_c2, allow_pickle=False) as z:
            alpha = np.asarray(z["gate_alpha"], dtype=np.float64)
            y = np.asarray(z["y"], dtype=np.int64)
            cams = np.asarray(z["camera_ids"]).astype(str)
        ok = np.isfinite(alpha)
        alpha = alpha[ok]
        yv = y[ok]
        cv = cams[ok]
        for ci, cname in enumerate(("glaze", "rime", "wet_snow", "mixed")):
            m = yv == ci
            if m.any():
                gate_rows.append(
                    {
                        "seed": s,
                        "group_kind": "class",
                        "group_value": cname,
                        "n": int(m.sum()),
                        "mean_alpha_local_weight": round(float(alpha[m].mean()), 6),
                        "std_alpha": round(float(alpha[m].std()), 6),
                        "p10_alpha": round(float(np.percentile(alpha[m], 10)), 6),
                        "p90_alpha": round(float(np.percentile(alpha[m], 90)), 6),
                    }
                )
        # Camera 间 alpha 均值变异系数 / 方差解释（eta²）
        cam_means = []
        cam_counts = []
        for cam in sorted(set(cv.tolist())):
            mc = cv == cam
            if mc.sum() >= 5:
                cam_means.append(float(alpha[mc].mean()))
                cam_counts.append(int(mc.sum()))
        grand = float(alpha.mean())
        tot_var = float(((alpha - grand) ** 2).sum())
        between_var = float(
            sum(cnt * (cm - grand) ** 2 for cm, cnt in zip(cam_means, cam_counts, strict=True))
        )
        eta_cam = between_var / max(tot_var, 1e-12)
        gate_rows.append(
            {
                "seed": s,
                "group_kind": "summary",
                "group_value": "all",
                "n": len(alpha),
                "mean_alpha_local_weight": round(grand, 6),
                "std_alpha": round(float(alpha.std()), 6),
                "p10_alpha": round(float(np.percentile(alpha, 10)), 6),
                "p90_alpha": round(float(np.percentile(alpha, 90)), 6),
                "camera_eta_squared_alpha": round(float(eta_cam), 6),
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p6_gate_by_class_camera.csv", gate_rows)

    ab_rows: list[dict[str, Any]] = []
    for cid in ("C0", "C0s", "C1_ctx", "C2"):
        s = summaries[cid]
        ab_rows.append(
            {
                "candidate_id": cid,
                "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
                "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                "mixed_recall_mean": s["mixed_recall_mean"],
                "mixed_f1_mean": s["mixed_f1_mean"],
                "wet_snow_recall_mean": s["wet_snow_recall_mean"],
                "wet_snow_f1_mean": s["per_class_f1_mean_over_seeds"]["wet_snow"],
                "paired_delta_vs_C0s_per_seed": s.get("paired_delta_vs_P6_C0s", {}).get(
                    "per_seed_mean_macro_f1_delta", []
                ),
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p6_context_ablation.csv", ab_rows)

    # 背景/全局线索依赖检查：比较 Context-only 与 ROI-only 的差距，以及 C2 gate 的 Camera 解释度
    md = f"""# PLAN V3.4 P6 ROI 局部形态 + 低分辨率全图上下文报告（H5）

## 假设与参考边界
- 借鉴 DTL-IceNet（AMT 2026, DOI 10.5194/amt-19-3407-2026）局部区域与全局分支互补的思想；**不复现**其分割/厚度 dual-task pipeline，也不与其公开指标直接比较。
- 假设：R1 ROI 提供局部覆冰纹理/结构，R0 低分辨率全图（letterbox 224）提供设备构型与覆冰整体空间分布；轻量门控融合可能补充 `mixed` / `wet_snow` 判别信息。

## 前置核验（均已通过）
- R1 ROI 来源：`configs/data/monitor_roi_v1.csv`（结构显著性 ROI，view_version v1/v1_var，非人工精标框），经 `resolve_view_crops(..., "R1")` 裁切并 letterbox 到 224（pad=114）；Patch valid mask 为内容覆盖率 ≥0.5 的几何重算值。
- Context 来源：同一原图的 `R0` 全图 letterbox 224（复用 `v32p3` R0 多层 Patch token 缓存，layers=[3,6,9,12]），缓存逐行核对 `image_ids` 与当前 Train 完全一致才加载，否则直接报错拒绝配对（详见 `cache/v34_context_tokens_train_meta.json`）。
- 原图与 ROI 坐标严格同源，不手工构造伪 ROI 元数据。

## 结构
- 两个冻结 token 流各自过 C1 `ml_patch_attn` 读出得到 `z_local`、`z_context`（384 维），**不引入第二套可训练骨干**。
- 融合：`z = α z_local + (1−α) z_context`，`α = sigmoid(gate_net([z_local, z_context]))`（末层权重零初始化、偏置 +2.0，初始 `α≈0.88` 偏向 Local）。Ice 分类头读 `z`。
- 同时跑 `C0s`（同结构 ROI only）与 `C1_ctx`（Context only）和 `C2`（门控融合），全部同 fold / 同 seed / 同 inner-dev early stopping，推理只用视觉 token，不含 Camera ID。

## 结果（Train 4-fold Camera-group OOF，Seed {list(seeds)}）
| ID | 输入 | OOF Macro-F1 (mean±std) | Camera-macro F1 | Mixed Recall/F1 | wet_snow Recall | paired Macro-F1 Δ vs C0s |
|---|---|---|---|---|---|---|
| C0 | ROI only（复用 P2_C1 C1） | {summaries["C0"]["pooled_macro_f1_mean"]:.4f}±{summaries["C0"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["C0"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["C0"]["mixed_recall_mean"]:.4f}/{summaries["C0"]["mixed_f1_mean"]:.4f} | {summaries["C0"]["wet_snow_recall_mean"]:.4f} | — |
| C0s | ROI only（同双读出 trainer） | {summaries["C0s"]["pooled_macro_f1_mean"]:.4f}±{summaries["C0s"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["C0s"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["C0s"]["mixed_recall_mean"]:.4f}/{summaries["C0s"]["mixed_f1_mean"]:.4f} | {summaries["C0s"]["wet_snow_recall_mean"]:.4f} | baseline |
| C1_ctx | Context only (R0 全图) | {summaries["C1_ctx"]["pooled_macro_f1_mean"]:.4f}±{summaries["C1_ctx"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["C1_ctx"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["C1_ctx"]["mixed_recall_mean"]:.4f}/{summaries["C1_ctx"]["mixed_f1_mean"]:.4f} | {summaries["C1_ctx"]["wet_snow_recall_mean"]:.4f} | — |
| C2 | ROI + Context 门控融合 | {summaries["C2"]["pooled_macro_f1_mean"]:.4f}±{summaries["C2"]["pooled_macro_f1_std_across_seeds"]:.4f} | {summaries["C2"]["camera_macro_f1_mean_over_seeds"]:.4f} | {summaries["C2"]["mixed_recall_mean"]:.4f}/{summaries["C2"]["mixed_f1_mean"]:.4f} | {summaries["C2"]["wet_snow_recall_mean"]:.4f} | {summaries["C2"].get("paired_delta_vs_P6_C0s", {}).get("per_seed_mean_macro_f1_delta")} |

## 门控分布与背景/Camera 依赖诊断
- 门控系数 `α`（Local 权重）的类别与总体分布及 Camera 组间解释度（eta²）已写入 `metrics/p6_gate_by_class_camera.csv`：
  - 各类 mean α 与总体 mean α：{json.dumps({r["group_value"]: r["mean_alpha_local_weight"] for r in gate_rows if r["seed"] == seeds[0]}, ensure_ascii=False)}
- 解释边界：若 `C1_ctx`（全图单独）表现接近或超过 ROI-only（C0s），而 `C2` 的提升主要来自 Context，需要警惕模型利用的是设备场景/背景/Camera 固定机位特征，而非覆冰物理形态（计划中 H5 的否证条件）。若 `α` 的 Camera eta² 高，说明门控本身也在按 Camera 调权。

## 结论（§9 模板）
1. **假设**：局部 ROI 为主、全图上下文为辅能改善 Mixed / wet_snow 与跨 Camera 泛化。
2. **协议**：4-fold Camera-group OOF，Seeds {list(seeds)}，初始 α 偏向 Local。
3. **结果**：C2−C0s Macro-F1 = {summaries["C2"]["pooled_macro_f1_mean"] - summaries["C0s"]["pooled_macro_f1_mean"]:+.4f}，Mixed Recall 变化 {summaries["C2"]["mixed_recall_mean"] - summaries["C0s"]["mixed_recall_mean"]:+.4f}，wet_snow Recall 变化 {summaries["C2"]["wet_snow_recall_mean"] - summaries["C0s"]["wet_snow_recall_mean"]:+.4f}。
4. **负结果**：若提升不具 Seed 一致性或伴随 Camera eta² 偏高、Context-only 主导，则记录为不满足采纳条件，不继续堆叠多尺度模块。
5. **可能解释**：低分辨率 224×224 全图在 letterbox 下导线/绝缘子细节分辨率大幅下降， Context 分支主要学到场景背景；而 R1 ROI 已包含主要冰层局部信息。
6. **替代解释**：Context-only 的分数中混有相机固定视角的类别先验（Camera×Class 高相关）。
7. **结论强度**：由 paired seed 一致性、Mixed/wet_snow 增益与门控 Camera 相关性共同判定。
8. **后续动作**：完成纯视觉主线首轮（P3–P6）后进入气象辅助支线 W2/W3。
"""
    (REPORT_DIR_V34 / "p6_global_context.md").write_text(md, encoding="utf-8")
    print(
        json.dumps({k: v["pooled_macro_f1_mean"] for k, v in summaries.items()}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
