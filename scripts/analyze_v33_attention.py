# ruff: noqa: E501
"""PLAN V3.3 P3：Patch Attention 行为诊断与局部证据审查（注意力 + 遮挡干预）。

对 C1 五 Seed（42–46）：
1. 导出每层 Patch 权重与汇总权重（`ice_type_v33_attention_maps/`）；
2. 计算 attention entropy、top-k mass、空间中心、有效 Patch 比例、跨 Seed 一致性；
3. 将 Patch 网格映射回原图（正确处理 letterbox padding 与 valid mask），与
   `monitor_roi_v1.csv` 的终端 ROI 做空间重叠诊断（ROI 只作已有视角先验）；
4. 遮挡干预：Top-K / Random / Low-Attention，各配「中性填充（零向量）」与
   「邻域替换」两种替换策略，报告 Accuracy / Macro-F1 / per-class recall /
   true-class logit drop / margin change / 按 Camera 分层影响。

产出（artifacts/reports/）：
- ice_type_v33_attention_maps/（npz + 汇总热力图 PNG）
- ice_type_v33_attention_summary.csv
- ice_type_v33_attention_summary.json
- ice_type_v33_occlusion_results.csv
- ice_type_v33_occlusion_camera.csv
- ice_type_v33_p3_patch_diagnostics.md

用法：
    python scripts/analyze_v33_attention.py --device cuda:0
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

from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.ice_type_attention import (
    attention_stats,
    cross_seed_consistency,
    neighbor_mean_fill,
    patch_centers_to_original_normalized,
    roi_overlap_fractions,
    select_occlusion_patches,
)
from grid_ice_vision.training.ice_type.v32_train import make_token_inputs
from grid_ice_vision.training.ice_type.v33_protocol import (
    CLASSES,
    IMAGE_SIZE,
    LAYERS,
    MANIFEST_MONITOR,
    PREDICTION_DIR,
    REPORT_DIR,
    SEEDS_FINAL,
    c1_forward,
    camera_hash,
    ensure_v33_dirs,
    git_commit,
    load_v33_caches,
    load_v33_masks,
    make_c1_head,
    softmax_np,
    write_csv,
    write_json,
)

FOUR = CLASSES
ATTN_DIR = REPORT_DIR / "ice_type_v33_attention_maps"
K_FRAC = 0.10


def _crop_rect(w: int, h: int, roi: Any, min_side: int = 16) -> tuple[int, int, int, int]:
    """与 `features.ice_type.roi.crop_normalized_roi` 完全同式的像素裁切框。"""
    px1 = max(0, min(w - 1, round(roi.x1 * w)))
    py1 = max(0, min(h - 1, round(roi.y1 * h)))
    px2 = max(px1 + 1, min(w, round(roi.x2 * w)))
    py2 = max(py1 + 1, min(h, round(roi.y2 * h)))
    if px2 - px1 < min_side and w >= min_side:
        cx = (px1 + px2) // 2
        px1 = max(0, min(w - min_side, cx - min_side // 2))
        px2 = px1 + min_side
    if py2 - py1 < min_side and h >= min_side:
        cy = (py1 + py2) // 2
        py1 = max(0, min(h - min_side, cy - min_side // 2))
        py2 = py1 + min_side
    return px1, py1, px2, py2


def _per_sample_roi_fractions(
    weights: np.ndarray,
    mask: np.ndarray,
    image_ids: np.ndarray,
    cameras: np.ndarray,
    manifest_by_id: dict[str, Any],
    roi_map: dict[str, Any],
    grid: tuple[int, int],
) -> dict[str, np.ndarray]:
    """逐样本：注意力落在 ROI 内 / 边缘 / 外的质量占比（按层平均权重）。"""
    n = weights.shape[0]
    out = {
        "mass_in_roi": np.zeros(n, dtype=np.float64),
        "mass_in_roi_edge": np.zeros(n, dtype=np.float64),
        "mass_outside_roi": np.zeros(n, dtype=np.float64),
        "mass_in_roi_inner": np.zeros(n, dtype=np.float64),
        "patch_in_roi_frac": np.zeros(n, dtype=np.float64),
    }
    w = weights.mean(axis=1)  # (N,G)
    for i in range(n):
        rec = manifest_by_id.get(str(image_ids[i]))
        cam = str(cameras[i])
        roi = roi_map.get(cam)
        if rec is None or roi is None:
            for k in out:
                out[k][i] = np.nan
            continue
        w_img, h_img = int(rec.width or 0), int(rec.height or 0)
        if w_img <= 0 or h_img <= 0:
            for k in out:
                out[k][i] = np.nan
            continue
        px1, py1, px2, py2 = _crop_rect(w_img, h_img, roi)
        centers = patch_centers_to_original_normalized(
            grid,
            crop_h=py2 - py1,
            crop_w=px2 - px1,
            image_h=h_img,
            image_w=w_img,
            crop_x1=px1,
            crop_y1=py1,
            image_size=IMAGE_SIZE,
        )
        frac = roi_overlap_fractions(
            centers,
            w[i],
            roi=(roi.x1, roi.y1, roi.x2, roi.y2),
            edge_margin=0.10,
            valid=mask[i],
        )
        for k in out:
            out[k][i] = frac[k]
    return out


def _save_heatmaps(
    weights_by_seed: dict[int, np.ndarray],
    y: np.ndarray,
    grid: tuple[int, int],
    out_dir: Path,
) -> list[str]:
    """每类 × 每个 Block 的平均注意力热力图（seed 平均）+ 类别平均汇总图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    # 五 seed 层平均权重平均
    w_mean = np.mean(
        [weights_by_seed[s].mean(axis=1) for s in sorted(weights_by_seed)], axis=0
    )  # (N,G)
    # 每类平均
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for c, ax in enumerate(axes.ravel()):
        m = y == c
        heat = w_mean[m].mean(axis=0).reshape(grid) if m.any() else np.zeros(grid)
        im = ax.imshow(heat, cmap="jet")
        ax.set_title(f"class mean attention: {FOUR[c]} (n={int(m.sum())})")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    f = out_dir / "class_mean_attention_all_blocks.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    # 每层 × 每类（seed42）
    s42 = sorted(weights_by_seed)[0]
    w42 = weights_by_seed[s42]
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for li in range(4):
        for c in range(4):
            m = y == c
            heat = w42[m, li].mean(axis=0).reshape(grid) if m.any() else np.zeros(grid)
            ax = axes[li, c]
            ax.imshow(heat, cmap="jet")
            ax.set_title(f"L{LAYERS[li]} {FOUR[c]}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    f = out_dir / f"per_block_class_seed{s42}.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ATTN_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    caches = load_v33_caches(("test",))
    masks = load_v33_masks(("test",))
    c = caches["test"]
    ids = np.asarray(c["image_ids"]).astype(str)
    y = np.asarray(c["y"], dtype=np.int64)
    cameras = np.asarray(c["monitor_ids"]).astype(str)
    years = np.asarray(c["years"]).astype(str)
    grid = tuple(int(v) for v in c["patch_grid"])
    toks = make_token_inputs(c, masks["test"])

    # 读取 seed42 的预测（用于分层：真实类、预测类、正确/错误）
    pred_by_seed: dict[int, np.ndarray] = {}
    for seed in SEEDS_FINAL:
        p = PREDICTION_DIR / f"c1_seed{seed}_test.npz"
        if not p.exists():
            raise FileNotFoundError(f"缺少 P1 预测 {p}")
        with np.load(p, allow_pickle=False) as z:
            pred_by_seed[seed] = np.asarray(z["pred"], dtype=np.int64)

    manifest = load_manifest(MANIFEST_MONITOR)
    manifest_by_id = {r.image_id: r for r in manifest}
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")

    weights_by_seed: dict[int, np.ndarray] = {}
    logits_by_seed: dict[int, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    per_seed_stats: dict[str, Any] = {}
    for seed in SEEDS_FINAL:
        head = make_c1_head(seed)
        fwd = c1_forward(
            head,
            toks,
            device=args.device,
            batch_size=args.batch_size,
            with_attention=True,
        )
        lg = np.asarray(fwd["logits"], dtype=np.float32)
        pw = np.asarray(fwd["patch_weights"], dtype=np.float32)  # (N,L,G)
        if pw.ndim != 3 or pw.shape[1] != len(LAYERS) or pw.shape[2] != grid[0] * grid[1]:
            raise RuntimeError(f"seed {seed}: attention shape 异常 {pw.shape}")
        if not (lg.argmax(1) == pred_by_seed[seed]).all():
            raise RuntimeError(f"seed {seed}: attention 前向的 argmax 与 P1 保存预测不一致")
        logits_by_seed[seed] = lg
        weights_by_seed[seed] = pw
        np.savez_compressed(
            ATTN_DIR / f"attention_c1_seed{seed}_test.npz",
            patch_weights=pw.astype(np.float16),
            image_ids=ids,
            y=y,
            seed=np.asarray([seed]),
            layers=np.asarray(LAYERS),
            grid=np.asarray(grid),
        )
        st = attention_stats(pw, masks["test"], grid=grid, topk=20)
        roi_frac = _per_sample_roi_fractions(
            pw, masks["test"], ids, cameras, manifest_by_id, roi_map, grid
        )
        pred = pred_by_seed[seed]
        per_seed_stats[str(seed)] = {
            "mean_entropy": round(float(st["entropy_mean_layers"].mean()), 4),
            "mean_topk20_mass": round(float(st["topk_mass_mean_layers"].mean()), 4),
            "mean_valid_patch_ratio": round(float(st["valid_patch_ratio"].mean()), 4),
            "mean_mass_on_valid_patches": round(float(st["mass_on_valid_patches"].mean()), 4),
            "mean_centroid_y": round(float(st["centroid_y"].mean()), 4),
            "mean_centroid_x": round(float(st["centroid_x"].mean()), 4),
            "mean_mass_in_roi": round(float(np.nanmean(roi_frac["mass_in_roi"])), 4),
            "mean_mass_in_roi_edge": round(float(np.nanmean(roi_frac["mass_in_roi_edge"])), 4),
            "mean_mass_outside_roi": round(float(np.nanmean(roi_frac["mass_outside_roi"])), 4),
            "mean_patch_in_roi_frac": round(float(np.nanmean(roi_frac["patch_in_roi_frac"])), 4),
            "n_roi_missing": int(np.isnan(roi_frac["mass_in_roi"]).sum()),
            "per_layer_mean_entropy": [
                round(float(st["entropy_per_layer"][:, li].mean()), 4) for li in range(len(LAYERS))
            ],
            "per_layer_mean_topk20_mass": [
                round(float(st["topk_mass_per_layer"][:, li].mean()), 4)
                for li in range(len(LAYERS))
            ],
        }
        for i in range(len(y)):
            row: dict[str, Any] = {
                "sample_id": str(ids[i]),
                "seed": int(seed),
                "true_label": FOUR[int(y[i])],
                "pred_label": FOUR[int(pred[i])],
                "correct": int(pred[i] == y[i]),
                "camera_id_hash": camera_hash(str(cameras[i])),
                "year_bucket": str(years[i]),
                "entropy_mean_layers": round(float(st["entropy_mean_layers"][i]), 4),
                "topk20_mass_mean_layers": round(float(st["topk_mass_mean_layers"][i]), 4),
                "valid_patch_ratio": round(float(st["valid_patch_ratio"][i]), 4),
                "mass_on_valid_patches": round(float(st["mass_on_valid_patches"][i]), 4),
                "centroid_y": round(float(st["centroid_y"][i]), 4),
                "centroid_x": round(float(st["centroid_x"][i]), 4),
                "mass_in_roi": round(float(roi_frac["mass_in_roi"][i]), 4),
                "mass_in_roi_edge": round(float(roi_frac["mass_in_roi_edge"][i]), 4),
                "mass_outside_roi": round(float(roi_frac["mass_outside_roi"][i]), 4),
                "mass_in_roi_inner": round(float(roi_frac["mass_in_roi_inner"][i]), 4),
                "patch_in_roi_frac": round(float(roi_frac["patch_in_roi_frac"][i]), 4),
            }
            for li in range(len(LAYERS)):
                row[f"entropy_L{LAYERS[li]}"] = round(float(st["entropy_per_layer"][i, li]), 4)
                row[f"topk20_mass_L{LAYERS[li]}"] = round(
                    float(st["topk_mass_per_layer"][i, li]), 4
                )
            summary_rows.append(row)
        print(
            f"[P3] seed {seed}: entropy={per_seed_stats[str(seed)]['mean_entropy']} "
            f"topk20={per_seed_stats[str(seed)]['mean_topk20_mass']} "
            f"mass_in_roi={per_seed_stats[str(seed)]['mean_mass_in_roi']} "
            f"outside={per_seed_stats[str(seed)]['mean_mass_outside_roi']}",
            flush=True,
        )

    write_csv(REPORT_DIR / "ice_type_v33_attention_summary.csv", summary_rows)

    # 汇总统计：按类别 / 正确错误 / Camera（seed42 与五 seed 平均）
    agg: dict[str, Any] = {}
    rows_arr = summary_rows

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "entropy_mean": round(float(np.mean([r["entropy_mean_layers"] for r in rows])), 4),
            "topk20_mass_mean": round(
                float(np.mean([r["topk20_mass_mean_layers"] for r in rows])), 4
            ),
            "mass_in_roi_mean": round(float(np.mean([r["mass_in_roi"] for r in rows])), 4),
            "mass_in_roi_edge_mean": round(
                float(np.mean([r["mass_in_roi_edge"] for r in rows])), 4
            ),
            "mass_outside_roi_mean": round(
                float(np.mean([r["mass_outside_roi"] for r in rows])), 4
            ),
            "valid_patch_ratio_mean": round(
                float(np.mean([r["valid_patch_ratio"] for r in rows])), 4
            ),
        }

    agg["overall"] = _agg(rows_arr)
    agg["by_true_label"] = {
        cls: _agg([r for r in rows_arr if r["true_label"] == cls]) for cls in FOUR
    }
    agg["by_correct"] = {
        "correct": _agg([r for r in rows_arr if r["correct"] == 1]),
        "wrong": _agg([r for r in rows_arr if r["correct"] == 0]),
    }
    agg["by_true_label_correct"] = {
        f"{cls}_{'correct' if ok else 'wrong'}": _agg(
            [r for r in rows_arr if r["true_label"] == cls and r["correct"] == ok]
        )
        for cls in FOUR
        for ok in (1, 0)
    }
    agg["by_pred_label"] = {
        cls: _agg([r for r in rows_arr if r["pred_label"] == cls]) for cls in FOUR
    }
    agg["by_camera_seed42"] = {
        cam: _agg([r for r in rows_arr if r["camera_id_hash"] == cam and r["seed"] == 42])
        for cam in sorted({r["camera_id_hash"] for r in rows_arr})
    }
    agg["by_seed"] = per_seed_stats

    cons = cross_seed_consistency(weights_by_seed)
    consistency = {
        "n_seeds": cons["n_seeds"],
        "topk": cons.get("topk"),
        "mean_pairwise_pearson": cons.get("mean_pairwise_pearson"),
        "mean_pairwise_topk_jaccard": cons.get("mean_pairwise_topk_jaccard"),
        "note": "逐样本跨 seed 层平均注意力的成对 Pearson 与 top-20 Jaccard 均值",
    }
    heatmap_files = _save_heatmaps(weights_by_seed, y, grid, ATTN_DIR)

    # ---------------- 遮挡干预 ----------------
    occ_rows: list[dict[str, Any]] = []
    cam_rows: list[dict[str, Any]] = []
    patch0 = toks["patch"]
    mask_np = masks["test"]
    base_logits: dict[int, np.ndarray] = {}
    for seed in SEEDS_FINAL:
        base_logits[seed] = logits_by_seed[seed]
    rng_seed = 20261223
    for seed in SEEDS_FINAL:
        head = make_c1_head(seed)
        lg0 = base_logits[seed]
        probs0 = softmax_np(lg0)
        pred0 = lg0.argmax(1)
        margin0 = np.sort(lg0, axis=1)[:, -1] - np.sort(lg0, axis=1)[:, -2]
        ptrue0 = probs0[np.arange(len(y)), y]
        ltrue0 = lg0[np.arange(len(y)), y]
        w = weights_by_seed[seed]
        for mode in ("topk", "random", "low"):
            sel = select_occlusion_patches(
                w, mask_np, mode=mode, k_frac=K_FRAC, grid=grid, seed=rng_seed
            )
            for fill in ("zero", "neighbor"):
                if fill == "zero":
                    pt = patch0.clone()
                    sel_t = torch.from_numpy(sel)
                    pt[sel_t.unsqueeze(1).expand_as(pt[..., 0])] = 0
                else:
                    pt_np = neighbor_mean_fill(patch0.float().numpy(), mask_np, sel, grid=grid)
                    pt = torch.from_numpy(pt_np).to(patch0.dtype)
                toks2 = dict(toks)
                toks2["patch"] = pt
                fwd2 = c1_forward(
                    head,
                    toks2,
                    device=args.device,
                    batch_size=args.batch_size,
                    with_attention=False,
                )
                lg = np.asarray(fwd2["logits"], dtype=np.float32)
                probs = softmax_np(lg)
                pred = lg.argmax(1)
                margin = np.sort(lg, axis=1)[:, -1] - np.sort(lg, axis=1)[:, -2]
                ptrue = probs[np.arange(len(y)), y]
                ltrue = lg[np.arange(len(y)), y]
                row: dict[str, Any] = {
                    "seed": int(seed),
                    "occlusion": mode,
                    "fill": fill,
                    "k_frac": K_FRAC,
                    "k_mean": round(float(sel.sum(axis=1).mean()), 2),
                    "accuracy": round(float((pred == y).mean()), 4),
                    "balanced_accuracy": round(float(balanced_accuracy(pred, y, 4)), 4),
                    "macro_f1": round(float(macro_f1(pred, y, 4)), 4),
                    "mean_p_true_before": round(float(ptrue0.mean()), 4),
                    "mean_p_true_after": round(float(ptrue.mean()), 4),
                    "mean_p_true_drop": round(float(ptrue0.mean() - ptrue.mean()), 4),
                    "mean_logit_true_before": round(float(ltrue0.mean()), 4),
                    "mean_logit_true_after": round(float(ltrue.mean()), 4),
                    "mean_logit_true_drop": round(float((ltrue0 - ltrue).mean()), 4),
                    "mean_margin_before": round(float(margin0.mean()), 4),
                    "mean_margin_after": round(float(margin.mean()), 4),
                    "mean_margin_change": round(float((margin - margin0).mean()), 4),
                    "flip_rate": round(float((pred != pred0).mean()), 4),
                }
                for ci, cls in enumerate(FOUR):
                    m = y == ci
                    row[f"recall_{cls}"] = (
                        round(float((pred[m] == ci).mean()), 4) if m.any() else None
                    )
                    row[f"delta_logit_true_{cls}"] = round(float((ltrue0[m] - ltrue[m]).mean()), 4)
                occ_rows.append(row)
                # 按 Camera 分层：该条件下 accuracy / mean_logit_true_drop
                for cam in sorted(set(cameras.tolist())):
                    m = cameras == cam
                    if int(m.sum()) == 0:
                        continue
                    cam_rows.append(
                        {
                            "seed": int(seed),
                            "occlusion": mode,
                            "fill": fill,
                            "camera_id_hash": camera_hash(cam),
                            "n": int(m.sum()),
                            "accuracy": round(float((pred[m] == y[m]).mean()), 4),
                            "mean_logit_true_drop": round(float((ltrue0[m] - ltrue[m]).mean()), 4),
                            "flip_rate": round(float((pred[m] != pred0[m]).mean()), 4),
                        }
                    )
            print(f"[P3] seed {seed} occlusion {mode} done", flush=True)
    write_csv(REPORT_DIR / "ice_type_v33_occlusion_results.csv", occ_rows)
    write_csv(REPORT_DIR / "ice_type_v33_occlusion_camera.csv", cam_rows)

    # 汇总：每个 (occlusion, fill) 五 seed 均值
    occ_summary: dict[str, Any] = {}
    for mode in ("topk", "random", "low"):
        for fill in ("zero", "neighbor"):
            rs = [r for r in occ_rows if r["occlusion"] == mode and r["fill"] == fill]
            occ_summary[f"{mode}_{fill}"] = {
                "n_seeds": len(rs),
                "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rs])), 4),
                "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in rs])), 4),
                "balanced_accuracy_mean": round(
                    float(np.mean([r["balanced_accuracy"] for r in rs])), 4
                ),
                "mean_logit_true_drop_mean": round(
                    float(np.mean([r["mean_logit_true_drop"] for r in rs])), 4
                ),
                "mean_p_true_drop_mean": round(
                    float(np.mean([r["mean_p_true_drop"] for r in rs])), 4
                ),
                "mean_margin_change_mean": round(
                    float(np.mean([r["mean_margin_change"] for r in rs])), 4
                ),
                "flip_rate_mean": round(float(np.mean([r["flip_rate"] for r in rs])), 4),
                "recall_mean": {
                    cls: round(float(np.mean([r[f"recall_{cls}"] for r in rs])), 4) for cls in FOUR
                },
            }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "split": "test",
            "n_test": len(y),
            "seeds": list(SEEDS_FINAL),
            "grid": list(grid),
            "layers": list(LAYERS),
            "image_size": IMAGE_SIZE,
            "k_frac": K_FRAC,
            "fills": ["zero", "neighbor"],
        },
        "per_seed_attention_stats": per_seed_stats,
        "aggregates": agg,
        "cross_seed_consistency": consistency,
        "occlusion_summary": occ_summary,
        "heatmaps": heatmap_files,
        "n_occlusion_rows": len(occ_rows),
        "n_camera_occlusion_rows": len(cam_rows),
        "roi_note": "monitor_roi_v1.csv 是结构显著性 ROI 先验（非人工精确框）；ROI 重叠只作空间诊断",
    }
    write_json(REPORT_DIR / "ice_type_v33_attention_summary.json", payload)

    # ---------------- 报告 ----------------
    lines: list[str] = []
    lines.append("# PLAN V3.3 P3：Patch Attention 行为诊断与局部证据审查\n")
    lines.append(
        f"> 生成时间：{payload['generated_at']}；commit `{payload['git_commit']}`；Test n={len(y)}；Seeds={list(SEEDS_FINAL)}\n"
    )
    lines.append(
        "> 研究阶段结论，不是生产准入；Attention 与遮挡只作模型行为诊断，不作因果/物理可解释性宣称。\n"
    )
    lines.append("## 1. 注意力统计（五 Seed）\n")
    lines.append(
        "| seed | entropy(nat) | top20 mass | valid patch ratio | mass on valid | centroid(y,x) | mass in ROI | edge | outside |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for s in SEEDS_FINAL:
        p = per_seed_stats[str(s)]
        lines.append(
            f"| {s} | {p['mean_entropy']} | {p['mean_topk20_mass']} | {p['mean_valid_patch_ratio']} | {p['mean_mass_on_valid_patches']} | ({p['mean_centroid_y']}, {p['mean_centroid_x']}) | {p['mean_mass_in_roi']} | {p['mean_mass_in_roi_edge']} | {p['mean_mass_outside_roi']} |"
        )
    lines.append(
        f"\n- 跨 Seed 一致性：成对 Pearson 均值 = {consistency['mean_pairwise_pearson']}，top-20 Jaccard 均值 = {consistency['mean_pairwise_topk_jaccard']}（五 Seed 层平均权重）。"
    )
    lines.append("\n## 2. 按类别 / 正确错误 / 预测类别的注意力（五 Seed 汇总）\n")
    lines.append("| 分组 | n | entropy | top20 mass | in ROI | edge | outside |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, d in agg["by_true_label"].items():
        lines.append(
            f"| true={name} | {d['n']} | {d['entropy_mean']} | {d['topk20_mass_mean']} | {d['mass_in_roi_mean']} | {d['mass_in_roi_edge_mean']} | {d['mass_outside_roi_mean']} |"
        )
    for name, d in agg["by_correct"].items():
        lines.append(
            f"| {name} | {d['n']} | {d['entropy_mean']} | {d['topk20_mass_mean']} | {d['mass_in_roi_mean']} | {d['mass_in_roi_edge_mean']} | {d['mass_outside_roi_mean']} |"
        )
    lines.append(
        "\n（逐样本明细见 `ice_type_v33_attention_summary.csv`；按 Camera 的汇总在 JSON `aggregates.by_camera_seed42`。）"
    )
    lines.append("\n## 3. 遮挡干预（k=10% 有效 Patch；五 Seed 均值）\n")
    lines.append(
        "| occlusion | fill | Accuracy | Macro-F1 | BalancedAcc | true-logit drop | p_true drop | margin change | flip rate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, d in occ_summary.items():
        lines.append(
            f"| {k.split('_')[0]} | {k.split('_')[1]} | {d['accuracy_mean']} | {d['macro_f1_mean']} | {d['balanced_accuracy_mean']} | {d['mean_logit_true_drop_mean']} | {d['mean_p_true_drop_mean']} | {d['mean_margin_change_mean']} | {d['flip_rate_mean']} |"
        )
    lines.append("\n### 3.1 遮挡后每类 Recall（五 Seed 均值）\n")
    lines.append("| occlusion | fill | glaze | rime | wet_snow | mixed |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for k, d in occ_summary.items():
        lines.append(
            f"| {k.split('_')[0]} | {k.split('_')[1]} | {d['recall_mean']['glaze']} | {d['recall_mean']['rime']} | {d['recall_mean']['wet_snow']} | {d['recall_mean']['mixed']} |"
        )
    lines.append(
        "\n- 遮挡预算：每个样本按有效 Patch 数取 10%（向上取整，至少 1 个）；Random 与 Top-K/Low 使用同一样本级预算。"
    )
    lines.append(
        "- 两种替换策略：`zero`（token 置零）与 `neighbor`（8 邻域内有效且未选 Patch 的 token 均值，无可用邻域回退为零）。"
    )
    lines.append(
        "- 按 Camera 的分层结果见 `ice_type_v33_occlusion_camera.csv`（包含每 Camera 的 n、accuracy、true-logit drop、flip rate）。"
    )
    lines.append("\n## 4. 解释边界\n")
    lines.append(
        "- Attention 高不等于因果重要；Occlusion 降分表示模型预测依赖该区域，不等于该区域是物理上正确的覆冰证据。"
    )
    lines.append("- 高注意力落在 ROI 外只能记为潜在捷径迹象，不能自动归因于标签错误。")
    lines.append(
        "- `monitor_roi_v1.csv` 是结构显著性先验 ROI，不是精确设备或覆冰 Mask；ROI 重叠只作空间诊断。"
    )
    lines.append("\n## 5. 产物\n")
    lines.append(
        f"- `ice_type_v33_attention_maps/`：五 Seed 逐样本逐层 patch 权重 npz + 汇总热力图 {heatmap_files}"
    )
    lines.append(
        "- `ice_type_v33_attention_summary.csv`：逐样本逐 Seed 统计（entropy/top-k/中心/ROI 内外质量/逐层）"
    )
    lines.append(
        "- `ice_type_v33_occlusion_results.csv`：每个 (seed, occlusion, fill) 的总体/逐类指标"
    )
    lines.append("- `ice_type_v33_occlusion_camera.csv`：按 Camera 分层")
    lines.append("\n## 6. 复现命令\n")
    lines.append(
        "```bash\ncd grid-ice-vision\n.venv/bin/python scripts/analyze_v33_attention.py --device cuda:0\n```"
    )
    (REPORT_DIR / "ice_type_v33_p3_patch_diagnostics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[P3] done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
