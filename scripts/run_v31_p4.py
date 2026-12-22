"""PLAN V3.1 P4：视觉—纹理双路特征融合（F0–F7）。

固定 P1 最佳固定读出（视觉，R1 224）与 P3 的 BiTex GLCM 基线纹理（21 维），
在 SCUT Monitor-Holdout 上比较 concat / hadamard / bilinear / gated / 多视角。

产物：
- v3_1_p4_fusion_ablation.csv
- v3_1_p4_fusion_statistics.md
- v3_1_p4_raw.json
- artifacts/ice_type/v31/P4_*.pt（checkpoint）
- artifacts/reports/v3_1_p4_model_card_draft.md

用法：
    python scripts/run_v31_p4.py --device cuda:3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.training.ice_type.v31_eval import (
    align_texture_rows,
    evaluate_logits,
    load_view,
    mean_std,
    standardize_by_train,
    train_fixed_head,
)
from grid_ice_vision.training.ice_type.v31_train import (
    FusedHead,
    TrainConfig,
    fixed_readout_matrix,
    predict_torch_head,
    train_torch_head,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p4_raw.json"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v31"

FUSION_METHODS = ["concat", "hadamard", "bilinear", "gated"]


def _pick_visual_readout() -> str:
    p = REPORT_DIR / "v3_1_p1_raw.json"
    fixed = (
        "cls_final",
        "patch_mean_final",
        "cls_patch_mean_final",
        "ml_cls_concat",
        "ml_patch_mean_concat",
        "mid_patch_final_cls",
    )
    if not p.exists():
        return "cls_patch_mean_final"
    raw = json.loads(p.read_text(encoding="utf-8"))
    cands = [
        (v["mean_macro_f1"], v["readout"])
        for v in raw.get("readout", {}).values()
        if v.get("readout") in fixed
    ]
    cands.sort(reverse=True)
    return str(cands[0][1]) if cands else "cls_patch_mean_final"


def _mix(v: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    import torch

    return {
        "visual": torch.from_numpy(v.astype(np.float32)),
        "texture": torch.from_numpy(t.astype(np.float32)),
    }


def _run_fused(
    z_vis: dict[str, np.ndarray],
    z_tex: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    cache_test: dict[str, Any],
    *,
    fusion: str,
    seed: int,
    device: str,
    epochs: int = 40,
    hidden: int = 512,
    proj_dim: int = 256,
    dropout: float = 0.2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """在已标准化特征上训练一个 FusedHead（is_fused=True），返回 (ev, head 状态)。"""
    import torch

    d_vis = int(z_vis["train"].shape[1])
    d_tex = int(z_tex["train"].shape[1])
    if fusion == "concat_linear":
        head: torch.nn.Module = FusedHead(
            visual_dim=d_vis,
            texture_dim=d_tex,
            fusion="concat",
            hidden=0,
            proj_dim=proj_dim,
            dropout=dropout,
        )
        base_fusion = "concat"
    else:
        head = FusedHead(
            visual_dim=d_vis,
            texture_dim=d_tex,
            fusion=fusion,
            hidden=hidden,
            proj_dim=proj_dim,
            dropout=dropout,
            use_quality=False,
        )
        base_fusion = fusion
    tr_in = _mix(z_vis["train"], z_tex["train"])
    va_in = _mix(z_vis["val"], z_tex["val"])
    te_in = _mix(z_vis["test"], z_tex["test"])
    torch.cuda.reset_peak_memory_stats() if device.startswith("cuda") else None
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=dropout,
        hidden=hidden,
        patience=8,
        seed=seed,
        device=device,
    )
    head, info = train_torch_head(head, tr_in, y["train"], va_in, y["val"], cfg=cfg, is_fused=True)
    t0 = time.perf_counter()
    logits = predict_torch_head(head, te_in, device="cpu", is_fused=True)
    infer_s = round(time.perf_counter() - t0, 4)
    ev = evaluate_logits(logits, cache_test, boot=1000, seed=seed)
    ev.update(
        {
            "seed": seed,
            "fusion": fusion,
            "base_fusion": base_fusion,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "infer_seconds": infer_s,
            "n_params": int(sum(p.numel() for p in head.parameters())),
        }
    )
    if device.startswith("cuda"):
        ev["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    ev["_logits"] = logits
    ev["_state"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    return ev, {"head": head}


def _gate_stats(head: Any, z_vis: np.ndarray, z_tex: np.ndarray) -> dict[str, Any]:
    """前向一遍测试集，收集 GatedFusion 的 alpha 分布。"""
    import torch

    core = getattr(head, "core", None)
    fusion = getattr(core, "fusion", None) if core is not None else None
    if fusion is None or not hasattr(fusion, "last_alpha"):
        return {}
    alphas: list[np.ndarray] = []
    head.eval()
    with torch.no_grad():
        for i in range(0, len(z_vis), 256):
            v = torch.from_numpy(z_vis[i : i + 256])
            t = torch.from_numpy(z_tex[i : i + 256])
            head(v, t, None)
            a = fusion.last_alpha
            if a is not None:
                alphas.append(a.detach().float().cpu().numpy().ravel())
    a = np.concatenate(alphas) if alphas else np.asarray([])
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "p05": round(float(np.quantile(a, 0.05)), 4),
        "p50": round(float(np.quantile(a, 0.50)), 4),
        "p95": round(float(np.quantile(a, 0.95)), 4),
        "frac_lt_0.1": round(float((a < 0.1).mean()), 4),
        "frac_gt_0.9": round(float((a > 0.9).mean()), 4),
    }


def _cc_stats(vis: np.ndarray, tex: np.ndarray) -> dict[str, Any]:
    """视觉/纹理特征的典型相关（在 train 上，最多 5 个维度）。"""
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(42)
    n = min(len(vis), 3000)
    idx = rng.choice(len(vis), size=n, replace=False)
    v = PCA(n_components=min(64, vis.shape[1])).fit_transform(vis[idx])
    t = PCA(n_components=min(12, tex.shape[1])).fit_transform(tex[idx])
    cca = CCA(n_components=5, max_iter=2000)
    cca.fit(v, t)
    xc, yc = cca.transform(v, t)
    cors = [float(np.corrcoef(xc[:, i], yc[:, i])[0, 1]) for i in range(xc.shape[1])]
    return {"canonical_correlations": [round(c, 4) for c in cors], "n_train_samples": int(n)}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _row(ev: dict[str, Any]) -> dict[str, Any]:
    ci = ev.get("macro_f1_ci") or {}
    return {
        "experiment_id": f"P4_{ev.get('fusion')}_s{ev['seed']}",
        "fusion": ev.get("fusion"),
        "seed": ev["seed"],
        "n_test": ev.get("n_test", ""),
        "macro_f1": ev.get("macro_f1", ""),
        "balanced_accuracy": ev.get("balanced_accuracy", ""),
        "accuracy": ev.get("accuracy", ""),
        "macro_f1_ci_low": ci.get("ci_low", ""),
        "macro_f1_ci_high": ci.get("ci_high", ""),
        "worst_k_camera": (ev.get("worst_group") or {}).get("worst_k_mean_macro_f1", ""),
        "val_macro_f1": ev.get("best_val_macro_f1", ""),
        "best_epoch": ev.get("best_epoch", ""),
        "n_params": ev.get("n_params", ""),
        "train_seconds": ev.get("train_seconds", ""),
        "peak_gpu_mb": ev.get("peak_gpu_mb", ""),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=40)
    argv = argv if argv is not None else sys.argv[1:]
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = (
        json.loads(RAW_JSON.read_text(encoding="utf-8")) if RAW_JSON.exists() else {}
    )
    raw.setdefault("experiments", {})
    raw.setdefault("stats", {})

    vis_readout = raw.get("visual_readout") or _pick_visual_readout()
    raw["visual_readout"] = vis_readout
    raw.setdefault("texture_config", "glcm_bitex")
    print(f"[P4] visual readout={vis_readout}, texture=glcm_bitex", flush=True)

    v_caches = load_view("monitor_holdout", "R1", 224)
    t_caches = load_view("monitor_holdout", "R1", 224, variant="tex_glcm_bitex")
    r0_caches = load_view("monitor_holdout", "R0", 224)

    vv = {
        s: fixed_readout_matrix(v_caches[s], vis_readout).astype(np.float32)
        for s in ("train", "val", "test")
    }
    vv_r0 = {
        s: fixed_readout_matrix(r0_caches[s], vis_readout).astype(np.float32)
        for s in ("train", "val", "test")
    }
    _tex_recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    tt = {
        s: align_texture_rows(t_caches[s], [r for r in _tex_recs if r.split == s])
        for s in ("train", "val", "test")
    }
    yy = {s: np.asarray(v_caches[s]["y"], dtype=np.int64) for s in ("train", "val", "test")}
    cache_test = v_caches["test"]

    # 标准化（train 统计）
    zv = {}
    a, b, c = standardize_by_train(vv["train"], vv["val"], vv["test"])
    zv["train"], zv["val"], zv["test"] = a, b, c
    tz = {}
    a, b, c = standardize_by_train(tt["train"], tt["val"], tt["test"])
    tz["train"], tz["val"], tz["test"] = a, b, c

    # ---- 视觉/纹理统计（一次）
    if "cc" not in raw["stats"]:
        raw["stats"]["cc"] = _cc_stats(zv["train"], tz["train"])
    # 简单冗余：纹理主成分对视觉 PCA 的解释度 / 平均绝对相关
    if "mean_abs_corr" not in raw["stats"]:
        from sklearn.decomposition import PCA

        pv = PCA(n_components=8, random_state=42).fit_transform(zv["train"])
        cs = []
        for i in range(tt["train"].shape[1]):
            for j in range(pv.shape[1]):
                cs.append(abs(float(np.corrcoef(tt["train"][:, i], pv[:, j])[0, 1])))
        raw["stats"]["mean_abs_corr"] = round(float(np.mean(cs)), 4)
        raw["stats"]["max_abs_corr"] = round(float(np.max(cs)), 4)

    # ---- 各融合方法
    preds_path = REPORT_DIR / "v3_1_p4_preds.npz"
    preds_all: dict[str, Any] = {}
    if preds_path.exists():
        with np.load(preds_path) as z:
            preds_all = {k: z[k] for k in z.files}
    for fusion in ["concat", "concat_linear", "hadamard", "bilinear", "gated"]:
        key = fusion
        if key in raw["experiments"] and len(raw["experiments"][key].get("seeds", [])) == len(
            seeds
        ):
            continue
        print(f"[P4] {fusion} ...", flush=True)
        per_seed = []
        for i, seed in enumerate(seeds):
            ev, aux = _run_fused(
                zv,
                tz,
                yy,
                cache_test,
                fusion=fusion,
                seed=seed,
                device=args.device,
                epochs=args.epochs,
            )
            preds_all[f"{fusion}_{i}"] = ev.pop("_logits")
            state = ev.pop("_state")
            if fusion == "gated":
                gs = _gate_stats(aux["head"], zv["test"], tz["test"])
                ev["gate_stats"] = gs
            save_path = CKPT_DIR / f"P4_{fusion}_s{seed}.pt"
            import torch

            torch.save(
                {
                    "state_dict": state,
                    "fusion": fusion,
                    "seed": seed,
                    "visual_readout": vis_readout,
                    "texture": "glcm_bitex",
                    "visual_dim": int(zv["train"].shape[1]),
                    "texture_dim": int(tz["train"].shape[1]),
                },
                save_path,
            )
            ev["ckpt"] = str(save_path.relative_to(PROJ))
            per_seed.append(ev)
            print(f"  {fusion} seed {seed}: {ev['macro_f1']}", flush=True)
        f1s = [s["macro_f1"] for s in per_seed]
        raw["experiments"][key] = {
            "fusion": fusion,
            "seeds": per_seed,
            "mean_macro_f1": mean_std(f1s)[0],
            "std_macro_f1": mean_std(f1s)[1],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez(preds_path, **preds_all)

    # ---- F0 visual only / F1 texture only / F7 full+roi+texture
    for name in ("F0_visual_only", "F1_texture_only"):
        if name in raw["experiments"]:
            continue
        print(f"[P4] {name} ...", flush=True)
        per_seed = []
        for i, seed in enumerate(seeds):
            if name == "F0_visual_only":
                ev = train_fixed_head(
                    vv["train"],
                    yy["train"],
                    vv["val"],
                    yy["val"],
                    vv["test"],
                    cache_test,
                    seed=seed,
                    epochs=args.epochs,
                    hidden=512,
                    dropout=0.2,
                    device=args.device,
                    boot=1000,
                    return_logits=True,
                )
            else:
                ev = train_fixed_head(
                    tt["train"],
                    yy["train"],
                    tt["val"],
                    yy["val"],
                    tt["test"],
                    cache_test,
                    seed=seed,
                    epochs=args.epochs,
                    hidden=512,
                    dropout=0.2,
                    device=args.device,
                    boot=1000,
                    return_logits=True,
                )
            preds_all[f"{name}_{i}"] = ev.pop("logits")
            per_seed.append(ev)
        f1s = [s["macro_f1"] for s in per_seed]
        raw["experiments"][name] = {
            "fusion": name,
            "seeds": per_seed,
            "mean_macro_f1": mean_std(f1s)[0],
            "std_macro_f1": mean_std(f1s)[1],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez(preds_path, **preds_all)

    # F7: full + roi visual concat + texture concat（多视角视觉）
    if "F7_full_roi_texture" not in raw["experiments"]:
        print("[P4] F7_full_roi_texture ...", flush=True)
        vv_multi = {
            s: np.concatenate(
                [
                    zv[s],
                    standardize_by_train(vv_r0["train"], vv_r0["val"], vv_r0["test"])[
                        0 if s == "train" else 1 if s == "val" else 2
                    ],
                ],
                axis=1,
            )
            for s in ("train", "val", "test")
        }
        per_seed = []
        for i, seed in enumerate(seeds):
            ev, aux = _run_fused(
                vv_multi,
                tz,
                yy,
                cache_test,
                fusion="concat",
                seed=seed,
                device=args.device,
                epochs=args.epochs,
            )
            preds_all[f"F7_full_roi_texture_{i}"] = ev.pop("_logits")
            ev.pop("_state", None)
            per_seed.append(ev)
        f1s = [s["macro_f1"] for s in per_seed]
        raw["experiments"]["F7_full_roi_texture"] = {
            "fusion": "full_roi_texture_concat",
            "seeds": per_seed,
            "mean_macro_f1": mean_std(f1s)[0],
            "std_macro_f1": mean_std(f1s)[1],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez(preds_path, **preds_all)

    # ---- CSV
    rows: list[dict[str, Any]] = []
    for name, item in raw["experiments"].items():
        for s in item["seeds"]:
            r = _row(s)
            r["experiment_id"] = f"P4_{name}_s{s['seed']}"
            r["fusion"] = name
            rows.append(r)
    _write_csv(REPORT_DIR / "v3_1_p4_fusion_ablation.csv", rows)

    _write_stats_report(raw, vis_readout)
    _write_model_card(raw, vis_readout)
    print("[P4] done", flush=True)
    return 0


def _write_stats_report(raw: dict[str, Any], vis_readout: str) -> None:
    lines = ["# PLAN V3.1 P4：视觉—纹理融合统计报告\n"]
    lines.append(
        f"- 视觉：DINOv3 ViT-S/16，R1 ROI 224，读出 `{vis_readout}`；"
        "纹理：`glcm_bitex` 21 维（BiTex 参照）。"
    )
    lines.append("- 所有结果 3 seeds（42/43/44）；标准化只用 train 统计；test 仅最终报告。\n")
    lines.append("| 融合方式 | mean Macro-F1 | std | 参数量 |")
    lines.append("|---|---:|---:|---:|")
    for name, item in raw["experiments"].items():
        npar = item["seeds"][0].get("n_params", "")
        lines.append(f"| {name} | {item['mean_macro_f1']} | {item['std_macro_f1']} | {npar} |")
    st = raw.get("stats", {})
    lines.append("\n## 特征相关性与冗余\n")
    lines.append(
        f"- 视觉 PCA(64) × 纹理 PCA(12) 的 5 个典型相关："
        f"{st.get('cc', {}).get('canonical_correlations')}"
    )
    lines.append(
        f"- 纹理特征 vs 视觉前 8 PCA：mean|r|={st.get('mean_abs_corr')}, "
        f"max|r|={st.get('max_abs_corr')}"
    )
    gate = raw["experiments"].get("gated", {}).get("seeds", [{}])[0].get("gate_stats")
    if gate:
        lines.append(f"\n## GatedFusion 门控权重（seed 42 test）：{gate}")
    lines.append("\n## 各类指标/混淆矩阵见 `v3_1_p4_raw.json` 的 per_class/confusion 字段。")
    lines.append(
        "## 边界：F6 轻量 Cross-Attention 未执行（需视觉 token 序列，列为后续实验）；"
        "F7 只做 Full+ROI 视觉拼接 + 纹理 concat 一种。"
    )
    (REPORT_DIR / "v3_1_p4_fusion_statistics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_model_card(raw: dict[str, Any], vis_readout: str) -> None:
    lines = [
        "# V3.1 视觉—纹理融合模型卡草案（研究阶段）\n",
        "- 名称：SCUT 冰型四分类 视觉—纹理融合研究候选（V3.1 P4）。",
        "- 任务：SCUT 四类冰型（glaze/rime/wet_snow/mixed），Monitor-Holdout 协议。",
        f"- 视觉：DINOv3 ViT-S/16 冻结特征，R1 ROI 224，读出 `{vis_readout}`。",
        "- 纹理：BiTex 参照 GLCM（128 级 7×7 0/45/90 七统计量，21 维）。",
        "- 融合：见 v3_1_p4_fusion_ablation.csv。",
        "- 状态：研究实验，未达到生产准入，不得用于生产（pipeline 仍 none_rule/shadow）。",
        "- 局限：单数据集 SCUT、类别—camera 混杂、无独立现场 Set-D 验证。",
    ]
    (REPORT_DIR / "v3_1_p4_model_card_draft.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
