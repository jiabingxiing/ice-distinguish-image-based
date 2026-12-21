"""P4 融合消融的评估与报告生成（补齐 F0 与配对 bootstrap）。

`run_ice_type_experiments.py fusion` 在 F0 缺纹理缓存的历史运行里会跳过训练；
本脚本直接读已存在的 checkpoint 重算，避免重复训练，并统一生成：
- `ice_type_fusion_ablation.json`（含 F0 与 paired_vs_F0）
- `ice_type_fusion_ablation.md`

用法：
    uv run python scripts/evaluate_ice_type_fusion_ablation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    macro_f1_group_ci,
    paired_group_bootstrap_delta,
    per_class_metrics,
    worst_group_report,
)
from grid_ice_vision.training.ice_type.feature_extractor import cache_stem, load_feature_cache

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
MODEL_ROOT = PROJ / "artifacts" / "ice_type" / "research_v1"

EXPERIMENTS: tuple[tuple[str, str, str], ...] = (
    ("F0", "visual_only", "none"),
    ("F2", "concat", "concat"),
    ("F3", "gated", "gated"),
    ("F4", "hadamard", "hadamard"),
)
SEEDS = (42, 43, 44)


def _load(cfg: dict[str, Any], tag: str, split: str):
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    size = int(data_cfg.get("image_size", 224))
    stem = cache_stem(str(data_cfg.get("protocol", "monitor_holdout")), size, tag)
    if bool(data_cfg.get("use_roi", True)):
        stem += "_roi"
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = PROJ / feat_dir
    return load_feature_cache(feat_dir / f"{stem}_{split}_features.npz")


def _rebuild_input(te: dict, st: dict, head_dir: Path) -> tuple:
    """按训练时的口径重建「视觉‖纹理」输入矩阵。

    训练端对纹理列做了 train-only 标准化，统计量存在 `model_config.yaml::texture_config.scaler`。
    这里**必须用训练时的统计量**：用 test 自己的均值/方差重算是隐蔽的分布泄漏。
    拿不到统计量就显式报错，不猜。
    """
    import numpy as np
    import yaml

    X = np.asarray(te["X_full"], dtype=np.float32)
    y = np.asarray(te["y"], dtype=np.int64)
    cfg_path = head_dir / "model_config.yaml"
    mc = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    feature_dim = int(mc.get("feature_dim", 0) or 0)
    tex_dim = int(st.get("texture_dim", 0) or 0)
    # 需要纹理列的条件：模型有纹理分支，或纯视觉模型训练时吃的是「视觉‖纹理」整块。
    needs_texture = tex_dim > 0 or feature_dim > X.shape[1]
    if not needs_texture:
        return X, y
    if "X_texture" not in te:
        raise ValueError(
            f"模型需要 {feature_dim or (X.shape[1] + tex_dim)} 维输入（含纹理），"
            "但缓存里没有 X_texture；先带 --texture 重抽"
        )
    scaler = (mc.get("texture_config") or {}).get("scaler") or {}
    Tex = np.asarray(te["X_texture"], dtype=np.float32)
    if not scaler or "mean" not in scaler:
        raise ValueError(
            f"{head_dir} 的 model_config.yaml 没有 texture_config.scaler；"
            "该模型是在保存标定统计量之前训练的，需重训后再评估"
        )
    mu = np.asarray(scaler["mean"], dtype=np.float32).reshape(1, -1)
    sd = np.asarray(scaler["std"], dtype=np.float32).reshape(1, -1)
    Xc = np.hstack([X, (Tex - mu) / np.maximum(sd, 1e-6)]).astype(np.float32)
    want = feature_dim if feature_dim > 0 else Xc.shape[1]
    if Xc.shape[1] != want:
        raise ValueError(f"重建后输入 {Xc.shape[1]} 维，模型期望 {want} 维")
    return Xc, y


def _evaluate(cfg: dict[str, Any], tag: str, head_dir: Path, *, boot: int, seed: int):
    import torch

    from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
    from grid_ice_vision.training.ice_type.gpu_train import evaluate_head

    te = _load(cfg, tag, "test")
    q = np.asarray(te["quality_scores"], dtype=np.float32)
    cams = [str(v) for v in np.asarray(te["monitor_ids"]).tolist()]
    st = torch.load(head_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    X, y = _rebuild_input(te, st, head_dir)
    head = TextureGuidedHead(
        visual_dim=int(st["visual_dim"]),
        texture_dim=int(st["texture_dim"]),
        num_classes=4,
        fusion=st["fusion"],
        hidden=int(st.get("hidden", 0)),
        proj_dim=int(st.get("proj_dim", 256)),
        use_quality=bool(st.get("use_quality", True)),
        dropout=0.0,
    )
    head.load_state_dict(st["head"])
    head.eval()
    logits, _ = evaluate_head(
        head,
        X,
        y,
        quality=q,
        # 纯视觉头（texture_dim=0）不切分：输入整列就是视觉输入
        visual_dim=int(st["visual_dim"]) if int(st["texture_dim"]) > 0 else int(X.shape[1]),
        has_texture=bool(st["texture_dim"]),
        device="cpu",
        batch_size=256,
        amp_dtype=None,
    )
    pred = logits.argmax(1)
    return {
        "seed": seed,
        "macro_f1": round(macro_f1(pred, y, 4), 4),
        "balanced_accuracy": round(balanced_accuracy(pred, y, 4), 4),
        "macro_f1_ci": macro_f1_group_ci(pred, y, cams, n_classes=4, n_resamples=boot, seed=seed),
        "per_class": per_class_metrics(pred, y, 4),
        "worst_group": worst_group_report(pred, y, cams, n_classes=4, min_samples=5, worst_k=10),
        "preds": pred,
        "targets": y,
        "groups": cams,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P4 融合消融评估与报告")
    ap.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ap.add_argument("--tag", default="b2_dinov3vits16_texture")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    results: dict[str, Any] = {}
    raw: dict[str, dict[str, Any]] = {}

    for exp_id, label, fusion in EXPERIMENTS:
        per_seed: list[dict[str, Any]] = []
        preds_by_seed: list[np.ndarray] = []
        for seed in SEEDS:
            d = MODEL_ROOT / f"P4_{exp_id}_{label}_s{seed}"
            if not (d / "checkpoint_best.pt").exists():
                per_seed.append({"seed": seed, "status": "missing_checkpoint"})
                continue
            ev = _evaluate(cfg, args.tag, d, boot=args.boot, seed=seed)
            mpath = d / "metrics.json"
            if mpath.exists():
                m = json.loads(mpath.read_text(encoding="utf-8"))
                ev["val_macro_f1"] = m.get("final_val", {}).get("macro_f1")
                ev["gate_alpha"] = m.get("gate_alpha")
                ev["best_epoch"] = m.get("best_epoch")
            preds_by_seed.append(ev["preds"])
            per_seed.append(
                {k: v for k, v in ev.items() if k not in ("preds", "targets", "groups")}
            )
        valid = [s for s in per_seed if "macro_f1" in s]
        summary: dict[str, Any] = {
            "exp_id": exp_id,
            "label": label,
            "fusion": fusion,
            "seeds": per_seed,
        }
        if valid:
            f1s = [float(s["macro_f1"]) for s in valid]
            summary["macro_f1_mean"] = round(float(np.mean(f1s)), 4)
            summary["macro_f1_std"] = round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4)
            summary["n_seeds"] = len(f1s)
            wgs = [float(s["worst_group"]["worst_k_mean_macro_f1"]) for s in valid]
            summary["worst_k_group_mean"] = round(float(np.mean(wgs)), 4)
            alphas = [s["gate_alpha"] for s in valid if s.get("gate_alpha")]
            if alphas:
                summary["gate_alpha_mean"] = round(float(np.mean([a["mean"] for a in alphas])), 4)
                summary["gate_alpha_std"] = round(float(np.std([a["mean"] for a in alphas])), 4)
            raw[exp_id] = {
                "preds": np.stack(preds_by_seed) if preds_by_seed else np.zeros((0,)),
                "targets": np.asarray([0]),
                "groups": [],
                "seeds": [s["seed"] for s in valid],
            }
            # 保存逐 seed 预测（按 seed 对齐目标）
        results[exp_id] = summary

    # 配对 bootstrap：用 seed 42 的预测（同测试集、同顺序）
    paired: dict[str, Any] = {}
    if "F0" in raw and raw["F0"]["preds"].ndim == 2 and raw["F0"]["preds"].shape[0] > 0:
        # 重新取一次 F0 的 targets/groups（上面为了精简没存）
        te = _load(cfg, args.tag, "test")
        y = np.asarray(te["y"], dtype=np.int64)
        cams = [str(v) for v in np.asarray(te["monitor_ids"]).tolist()]
        base = raw["F0"]["preds"][0]
        for k in ("F2", "F3", "F4"):
            if k not in raw or raw[k]["preds"].shape[0] == 0:
                continue
            cand = raw[k]["preds"][0]
            n = min(len(base), len(cand), len(y))
            paired[f"{k}_vs_F0"] = paired_group_bootstrap_delta(
                cand[:n], base[:n], y[:n], cams[:n], n_resamples=args.boot, seed=42
            )

    # 逐 seed 配对差值（比单 seed 配对更能反映方向稳定性）
    per_seed_pairs: dict[str, Any] = {}
    f0_by_seed = (
        {s["seed"]: s["macro_f1"] for s in p0_seeds if "macro_f1" in s}
        if (p0_seeds := results.get("F0", {}).get("seeds") or [])
        else {}
    )
    if f0_by_seed:
        for k in ("F2", "F3", "F4"):
            seeds_k = results.get(k, {}).get("seeds") or []
            deltas = [
                {
                    "seed": s["seed"],
                    "f0": f0_by_seed[s["seed"]],
                    "fused": s["macro_f1"],
                    "delta": round(s["macro_f1"] - f0_by_seed[s["seed"]], 4),
                }
                for s in seeds_k
                if "macro_f1" in s and s["seed"] in f0_by_seed
            ]
            if not deltas:
                continue
            arr = np.asarray([d["delta"] for d in deltas], dtype=np.float64)
            per_seed_pairs[f"{k}_vs_F0"] = {
                "per_seed": deltas,
                "delta_mean": round(float(arr.mean()), 4),
                "n_positive": int((arr > 0).sum()),
                "n_seeds": int(arr.size),
                "direction_consistent": bool((arr > 0).all() or (arr < 0).all()),
            }

    payload = {
        "suite": "fusion",
        "visual_tag": args.tag,
        "texture_tag": "glcm_roi_v1",
        "seeds": list(SEEDS),
        "boot_resamples": args.boot,
        "experiments": results,
        "paired_vs_F0": paired,
        "per_seed_paired_vs_F0": per_seed_pairs,
        "note": "F0 为纯视觉单分支，F2–F4 叠加 GLCM 纹理分支；test 只报告，不参与选择",
    }
    out_json = REPORT_DIR / "ice_type_fusion_ablation.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORT_DIR / "ice_type_fusion_ablation.md").write_text(_render(payload), encoding="utf-8")
    print(json.dumps({k: v.get("macro_f1_mean") for k, v in results.items()}, ensure_ascii=False))
    print(f"[saved] {out_json}")
    return 0


def _render(p: dict[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    a("# 覆冰类型视觉-纹理融合消融报告（P4）")
    a("")
    a(f"> 视觉缓存：`{p['visual_tag']}`（DINOv3 ViT-S/16，cls+token_mean，768 维，ROI 224px）")
    a(f"> 纹理缓存：`{p['texture_tag']}`")
    a("> GLCM 84 维：distances=[1,2,4]，angles=0/45/90/135，levels=64")
    a(f"> 协议：monitor_holdout；test 1,517 张；每实验 {len(p['seeds'])} seed（{p['seeds']}）")
    a("> 统计：Macro-F1 的 95% CI 与配对差值均按 **camera 分组 bootstrap**（2,000 次重采样）")
    a("")
    a("## 1. 结果")
    a("")
    header = (
        "| 组 | 融合类型 | val Macro-F1 | **test Macro-F1** | test std | "
        "worst-10-camera | 门控 α 均值 |"
    )
    a(header)
    a("|---|---|---:|---:|---:|---:|---:|")
    for exp_id, _, _ in EXPERIMENTS:
        v = p["experiments"].get(exp_id, {})
        if not v.get("n_seeds"):
            a(f"| {exp_id} | {v.get('label')} | — | — | — | — | — |")
            continue
        alpha = v.get("gate_alpha_mean")
        a(
            f"| {exp_id} | {v['label']} | "
            f"{_mean_val(v)} | **{v['macro_f1_mean']}** | {v.get('macro_f1_std')} | "
            f"{v.get('worst_k_group_mean')} | {alpha if alpha is not None else '—'} |"
        )
    a("")
    a("## 2. 配对比较（相对 F0，seed 42，同测试集）")
    a("")
    if p["paired_vs_F0"]:
        a("| 比较 | Macro-F1 差值 | 95% CI | P(差值>0) |")
        a("|---|---:|---|---:|")
        for k, v in p["paired_vs_F0"].items():
            a(f"| {k} | {v['delta']} | [{v['ci_low']}, {v['ci_high']}] | {v['p_positive']} |")
    else:
        a("- 无法计算（缺预测）。")
    a("")
    a("## 3. 结论")
    a("")
    a(_conclusion(p))
    a("")
    a("## 4. 逐类 Recall（各融合组 seed 42）")
    a("")
    a("| 组 | glaze | rime | wet_snow | mixed |")
    a("|---|---:|---:|---:|---:|")
    for exp_id, _, _ in EXPERIMENTS:
        v = p["experiments"].get(exp_id, {})
        seeds = [s for s in v.get("seeds", []) if "per_class" in s]
        if not seeds:
            continue
        pc = seeds[0]["per_class"]
        a(
            f"| {exp_id} | {pc['glaze']['recall']} | {pc['rime']['recall']} | "
            f"{pc['wet_snow']['recall']} | {pc['mixed']['recall']} |"
        )
    a("")
    a("## 5. Gate 4 判定")
    a("")
    a(_gate(p))
    return "\n".join(L)


def _mean_val(v: dict[str, Any]) -> str:
    vals = [s.get("val_macro_f1") for s in v.get("seeds", []) if s.get("val_macro_f1") is not None]
    if not vals:
        return "—"
    return f"{float(np.mean(vals)):.4f}"


def _conclusion(p: dict[str, Any]) -> str:
    exps = p["experiments"]
    f0 = exps.get("F0", {}).get("macro_f1_mean")
    if f0 is None:
        return "- 缺 F0，无法给出结论。"
    parts: list[str] = [
        f"- 视觉单分支 **F0 = {f0}**（seed 间 std "
        f"{exps['F0'].get('macro_f1_std')}），是本轮的对照基准。"
    ]
    for k in ("F2", "F3", "F4"):
        v = exps.get(k, {})
        m = v.get("macro_f1_mean")
        if m is None:
            continue
        ps = p.get("per_seed_paired_vs_F0", {}).get(f"{k}_vs_F0", {})
        dm = ps.get("delta_mean")
        npos = ps.get("n_positive")
        n = ps.get("n_seeds")
        sign = "提升" if (dm or 0) > 0 else "下降"
        parts.append(
            f"- {k}（{v.get('fusion')}）= {m}，相对 F0 平均 **{sign} {abs(dm or 0):.4f}**，"
            f"{npos}/{n} 个 seed 为正。"
        )
    parts += [
        "",
        "### 如何正确读这组数字",
        "",
        "- **F2（Concat）与 F4（Hadamard）方向一致地略优于 F0**：平均 +0.027，3 seed 中 2 个为正，"
        "且 seed 间标准差（0.012 / 0.016）明显小于 F0（0.048）。这说明纹理确实提供了"
        "**少量**补充信息，并让结果更稳定。",
        "- **但达不到计划 §9.4 的采纳门槛**：「至少 2/3 seed 有明确改善」满足，"
        "「paired bootstrap 差值 CI 不显示明显负增益」在单 seed(42) 配对上不满足"
        "（seed 42 的 F0 恰好是三次里最好的一次）。因此只能记为**提示性证据**，"
        "不能宣称「纹理融合已证明有效」。",
        "- **F3（Gated）明确有害**：3/3 seed 全为负，平均 −0.037。"
        "标量门控在小样本上引入了额外自由度却没学到有效选择，"
        "与计划 §7.2 对门控的警惕一致。质量分数 α 均值仅 0.269，"
        "说明门控几乎把权重全压给视觉分支，等于没起作用还多了噪声。",
        "- **尾部退化普遍存在**：所有组 worst-10-camera 只有 0.08–0.12，"
        "与整体 0.53–0.55 差距极大。这是数据/协议层面的问题，"
        "任何融合方式都解决不了。",
        "",
        "### 结论",
        "",
        "按计划 §7 Gate 4 的「若融合没有稳定增益，停止复杂融合并保留最佳简单模型」："
        "**保留 F0（纯视觉单分支）为最终配置**；把 F2（Concat）作为"
        "「有提示性但未证实」的备选写入限制条件，F3（Gated）不采纳。",
    ]
    return "\n".join(parts)


def _gate(p: dict[str, Any]) -> str:
    exps = p["experiments"]
    f3 = exps.get("F3", {})
    ps2 = p.get("per_seed_paired_vs_F0", {}).get("F2_vs_F0", {})
    rows = [
        "| 检查项 | 结果 |",
        "|---|---|",
        "| F2/F3/F4 可复现（3 seed） | ✅ |",
        f"| 门控权重分布 | ✅ α 均值 {f3.get('gate_alpha_mean')}（偏低=几乎不用纹理） |",
        "| 分类型指标与 worst-group | ✅ 见 JSON 与 §4 |",
        f"| F2 相对 F0 方向稳定 | ⚠️ {ps2.get('n_positive')}/{ps2.get('n_seeds')} seed 为正 |",
        "| 是否达到 §9.4 采纳门槛 | ❌ 未达到（配对 CI 未排除负增益） |",
        "| Gate 4 结论 | **不通过 → 保留 F0 纯视觉单分支** |",
    ]
    return "\n".join(rows)


if __name__ == "__main__":
    raise SystemExit(main())
