"""覆冰类型骨干对比与融合消融的实验驱动（PLAN_ICE_TYPE_RESEARCH_V1 P3/P4）。

固定口径（计划 §9.1）：所有实验共享同一 manifest、split、标签映射、去噪规则与评价代码。

每个实验做四件事：
1. 抽取（或复用）该骨干的冻结特征缓存（`--feature-tag` 隔离）；
2. 在 train 上训练头，用 val 选最优 epoch（早停），**test 只在最后评估一次**；
3. 输出 Macro-F1 的 group bootstrap 置信区间、逐类指标、worst-group；
4. 把指标与配置哈希写入 `artifacts/reports/ice_type_research_<exp>.json`。

用法：
    # 骨干对比（B0–B4），每骨干 3 seed
    uv run python scripts/run_ice_type_experiments.py backbones

    # 融合消融（F0–F4）
    uv run python scripts/run_ice_type_experiments.py fusion --tag glcm_roi_v1

    # 只跑指定实验
    uv run python scripts/run_ice_type_experiments.py backbones --only E04,E05
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    class_support,
    macro_f1_group_ci,
    paired_group_bootstrap_delta,
    per_class_metrics,
    worst_group_report,
)
from grid_ice_vision.training.ice_type.feature_extractor import cache_stem, load_feature_cache

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
MODEL_ROOT = PROJ / "artifacts" / "ice_type" / "research_v1"
LOG_DIR = PROJ / "artifacts" / "logs" / "research_v1"


@dataclass(frozen=True)
class BackboneSpec:
    """一个候选骨干的完整定义（计划 §6.1 的 B0–B5 表）。"""

    exp_id: str
    label: str
    backbone: str
    pool: str
    size: int = 224
    note: str = ""
    # DINOv3 ConvNeXt / ConvNeXtV2 没有 patch token，pool 只能是 gap
    expected_dim: int | None = None


BACKBONES: tuple[BackboneSpec, ...] = (
    BackboneSpec(
        "B0",
        "现有覆冰类型骨干",
        "mobilenetv3_small_100",
        "gap",
        224,
        "现状基线（576 维）",
        576,
    ),
    BackboneSpec(
        "B1",
        "DINOv2 ViT-B/14-Reg",
        "vit_base_patch14_dinov2.lvd142m",
        "cls+token_mean",
        224,
        "自监督对照（768×2）",
        1536,
    ),
    BackboneSpec(
        "B2",
        "DINOv3 ViT-S/16 LVD-1689M",
        "vit_small_patch16_dinov3.lvd1689m",
        "cls+token_mean",
        224,
        "主研究骨干（384×2）",
        768,
    ),
    BackboneSpec(
        "B3",
        "DINOv3 ConvNeXt-Tiny",
        "convnext_tiny.dinov3_lvd1689m",
        "gap",
        224,
        "自监督 CNN 对照",
        None,
    ),
    BackboneSpec(
        "B4",
        "ConvNeXtV2-Tiny",
        "convnextv2_tiny.fcmae_ft_in22k_in1k",
        "gap",
        224,
        "现代 CNN 对照",
        None,
    ),
)

SEEDS: tuple[int, ...] = (42, 43, 44)


def _tag_for(spec: BackboneSpec) -> str:
    short = spec.backbone.split(".")[0].replace("_", "")[:22]
    return f"p3_{spec.exp_id.lower()}_{short}_{spec.pool.replace('+', '')}_{spec.size}"


def _run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": f"{Path.home()}/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": str(PROJ / "artifacts" / "hf-cache"),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_SYMLINKS": "1",
        "TORCH_HOME": str(PROJ / "artifacts" / "torch-cache"),
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(PROJ))


def _load_split(cfg: dict[str, Any], tag: str, split: str, *, use_roi: bool, size: int):
    tr_cfg = cfg.get("training", {}) or {}
    proto = str((cfg.get("data", {}) or {}).get("protocol", "monitor_holdout"))
    stem = cache_stem(proto, size, tag)
    if use_roi:
        stem += "_roi"
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = PROJ / feat_dir
    return load_feature_cache(feat_dir / f"{stem}_{split}_features.npz")


def _evaluate(
    cfg: dict[str, Any],
    tag: str,
    *,
    use_roi: bool,
    size: int,
    n_resamples: int,
    seed: int,
    head_dir: Path,
) -> dict[str, Any]:
    """加载缓存与训练好的头，在 test 上评估一次（含 group bootstrap CI）。"""
    import torch

    from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
    from grid_ice_vision.training.ice_type.gpu_extractor import DeviceConfig
    from grid_ice_vision.training.ice_type.gpu_train import evaluate_head

    te = _load_split(cfg, tag, "test", use_roi=use_roi, size=size)
    X = np.asarray(te["X_full"], dtype=np.float32)
    y = np.asarray(te["y"], dtype=np.int64)
    q = np.asarray(te["quality_scores"], dtype=np.float32)
    cams = [str(v) for v in np.asarray(te["monitor_ids"]).tolist()]
    text_tag = bool((te.get("meta") or {}).get("texture_enabled"))
    if text_tag and "X_texture" in te:
        Tex = np.asarray(te["X_texture"], dtype=np.float32)
        mu = np.asarray(
            (te.get("meta") or {}).get("texture_scaler_mean", np.zeros(Tex.shape[1])),
            dtype=np.float32,
        )
        sd = np.asarray(
            (te.get("meta") or {}).get("texture_scaler_std", np.ones(Tex.shape[1])),
            dtype=np.float32,
        )
        X = np.hstack([X, (Tex - mu) / np.maximum(sd, 1e-6)]).astype(np.float32)

    state = torch.load(head_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    head = TextureGuidedHead(
        visual_dim=int(state["visual_dim"]),
        texture_dim=int(state["texture_dim"]),
        num_classes=len(ICE_TYPE_FOUR_CLASSES),
        fusion=state["fusion"],
        hidden=int(state.get("hidden", 0)),
        proj_dim=int(state.get("proj_dim", 256)),
        use_quality=bool(state.get("use_quality", True)),
        dropout=0.0,
    )
    head.load_state_dict(state["head"])
    head.eval()

    dcfg = DeviceConfig(device="cpu", precision="off", batch_size=256)
    vdim = int(state["visual_dim"])
    texdim = int(state["texture_dim"])
    logits, _ = evaluate_head(
        head,
        X,
        y,
        quality=q,
        visual_dim=vdim,
        has_texture=bool(texdim),
        device="cpu",
        batch_size=256,
        amp_dtype=None,
    )
    del dcfg
    preds = logits.argmax(axis=1)
    nc = len(ICE_TYPE_FOUR_CLASSES)

    # 逐站点的服装/亮度差异会影响特征分布：按 camera 分组算 worst-group
    gi = macro_f1_group_ci(preds, y, cams, n_classes=nc, n_resamples=n_resamples, seed=seed)
    wg = worst_group_report(preds, y, cams, n_classes=nc, min_samples=5, worst_k=10)
    return {
        "n_test": len(y),
        "macro_f1": round(macro_f1(preds, y, nc), 4),
        "balanced_accuracy": round(balanced_accuracy(preds, y, nc), 4),
        "macro_f1_ci": gi,
        "support": class_support(y),
        "per_class": per_class_metrics(preds, y, nc),
        "worst_group": wg,
        "preds": preds,
        "targets": y,
        "groups": cams,
    }


def cmd_backbones(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    only = {v.strip() for v in (args.only or "").split(",") if v.strip()}
    specs = [s for s in BACKBONES if not only or s.exp_id in only]
    results: dict[str, Any] = {}
    t_all = time.perf_counter()

    for spec in specs:
        tag = _tag_for(spec)
        exp_key = f"{spec.exp_id}_{spec.backbone.split('.')[0]}"
        log = LOG_DIR / f"{exp_key}.log"
        print(
            f"\n=== {spec.exp_id} {spec.label} ({spec.backbone}, pool={spec.pool}) ===", flush=True
        )
        needs_extract = True
        try:
            _load_split(cfg, tag, "test", use_roi=True, size=spec.size)
        except (FileNotFoundError, KeyError):
            needs_extract = True
        else:
            needs_extract = False

        if needs_extract or args.force_extract:
            # B0 是 CNN(gap)，其余 ViT 需要 token 池化：骨干与池化必须显式传给抽取器，
            # 否则会用配置里的默认骨干，缓存写错目录还查不出来。
            cmd = [
                sys.executable,
                "scripts/run_ice_type_research.py",
                "extract",
                "--config",
                args.config,
                "--feature-tag",
                tag,
                "--device",
                args.device,
                "--batch-size",
                str(args.extract_batch),
                "--image-size",
                str(spec.size),
                "--backbone",
                spec.backbone,
                "--pool",
                spec.pool,
            ]
            if _run(cmd, log) != 0:
                print(f"[{spec.exp_id}] 抽取失败，见 {log}", file=sys.stderr)
                results[spec.exp_id] = {"status": "extract_failed", "log": str(log)}
                continue

        # 抽取完必须能读回，且 meta 里的骨干与预期一致；不满足就跳过该骨干而不是继续训练
        try:
            probe = _load_split(cfg, tag, "val", use_roi=True, size=spec.size)
        except (FileNotFoundError, KeyError) as exc:
            print(f"[{spec.exp_id}] 抽取后仍读不到缓存: {exc}", file=sys.stderr)
            results[spec.exp_id] = {"status": "cache_missing", "tag": tag}
            continue
        got_bb = str((probe.get("meta") or {}).get("backbone", ""))
        if got_bb != spec.backbone:
            print(
                f"[{spec.exp_id}] 缓存骨干 {got_bb!r} != 预期 {spec.backbone!r}，拒绝训练",
                file=sys.stderr,
            )
            results[spec.exp_id] = {"status": "backbone_mismatch", "got": got_bb, "tag": tag}
            continue

        per_seed: list[dict[str, Any]] = []
        for seed in SEEDS:
            exp_id = f"P3_{spec.exp_id}_s{seed}"
            out_dir = MODEL_ROOT / exp_id
            cmd = [
                sys.executable,
                "scripts/run_ice_type_research.py",
                "train",
                "--config",
                args.config,
                "--feature-tag",
                tag,
                "--exp-id",
                exp_id,
                "--fusion",
                "none",
                "--device",
                args.device,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
            ]
            if _run(cmd, log) != 0:
                per_seed.append({"seed": seed, "status": "train_failed", "log": str(log)})
                continue
            metrics_path = out_dir / "metrics.json"
            if not metrics_path.exists():
                per_seed.append({"seed": seed, "status": "metrics_missing"})
                continue
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            ev = _evaluate(
                cfg,
                tag,
                use_roi=True,
                size=spec.size,
                n_resamples=args.boot,
                seed=seed,
                head_dir=out_dir,
            )
            ev["seed"] = seed
            ev["val_macro_f1"] = m.get("final_val", {}).get("macro_f1")
            ev["best_epoch"] = m.get("best_epoch")
            per_seed.append(ev)
            print(
                f"  seed {seed}: val={ev['val_macro_f1']} test={ev['macro_f1']} "
                f"CI=[{ev['macro_f1_ci']['ci_low']},{ev['macro_f1_ci']['ci_high']}]",
                flush=True,
            )

        valid = [r for r in per_seed if "macro_f1" in r]
        summary: dict[str, Any] = {
            "exp_id": spec.exp_id,
            "label": spec.label,
            "backbone": spec.backbone,
            "pool": spec.pool,
            "image_size": spec.size,
            "feature_tag": tag,
            "note": spec.note,
            "seeds": per_seed,
        }
        if valid:
            f1s = [float(r["macro_f1"]) for r in valid]
            summary["macro_f1_mean"] = round(float(np.mean(f1s)), 4)
            summary["macro_f1_std"] = round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4)
            summary["macro_f1_min"] = round(min(f1s), 4)
            summary["macro_f1_max"] = round(max(f1s), 4)
            summary["n_seeds"] = len(f1s)
            # 跨 seed 的 worst-group 均值（鲁棒性视角）
            wgs = [
                float(r["worst_group"]["worst_k_mean_macro_f1"])
                for r in valid
                if r["worst_group"].get("n_groups")
            ]
            if wgs:
                summary["worst_k_group_mean"] = round(float(np.mean(wgs)), 4)
        results[spec.exp_id] = summary
        # 落盘逐 seed 预测，供后续配对 bootstrap 使用
        npz = REPORT_DIR / f"ice_type_research_{spec.exp_id}_preds.npz"
        if valid:
            np.savez_compressed(
                npz,
                preds=np.stack([r["preds"] for r in valid]),
                targets=valid[0]["targets"],
                groups=np.asarray(valid[0]["groups"]),
                seeds=np.asarray([r["seed"] for r in valid]),
            )
            summary["preds_npz"] = str(npz)
            # 写一份「实验 → 预测文件」索引，供泛化分析按实验名精确取用
            idx_path = REPORT_DIR / "ice_type_preds_index.json"
            try:
                idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}
            except json.JSONDecodeError:
                idx = {}
            idx[spec.exp_id] = str(npz)
            idx_path.write_text(
                json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    payload = {
        "suite": "backbones",
        "protocol": str((cfg.get("data", {}) or {}).get("protocol", "monitor_holdout")),
        "seeds": list(SEEDS),
        "boot_resamples": args.boot,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "experiments": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("seeds",) or kk == "seeds"}
            for k, v in results.items()
        },
    }
    for v in payload["experiments"].values():
        if isinstance(v, dict) and "seeds" in v:
            v["seeds"] = [
                {kk: vv for kk, vv in s.items() if kk not in ("preds", "targets", "groups")}
                for s in v["seeds"]
            ]
    out = REPORT_DIR / "ice_type_backbone_comparison.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0


def cmd_fusion(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """F0–F4 融合消融（全部基于同一视觉骨干 + 同一纹理缓存）。"""
    tag_visual = args.tag_visual
    tag_texture = args.tag
    results: dict[str, Any] = {}
    prev_preds: dict[str, Any] = {}

    # F1（纹理单分支）不走本脚本：它的可比基线已由 `analyze_ice_type_texture.py`
    # 在同一纹理缓存上给出（SVM/LogReg/XGBoost），此处只保留「视觉」与三种融合，
    # 避免用两套不同的头做不公平比较。
    fusions = [
        ("F0", "visual_only", "none"),
        ("F2", "concat", "concat"),
        ("F3", "gated", "gated"),
        ("F4", "hadamard", "hadamard"),
    ]
    for exp_id, label, fusion in fusions:
        if args.only and exp_id not in {v.strip() for v in args.only.split(",")}:
            continue
        log = LOG_DIR / f"P4_{exp_id}.log"
        per_seed: list[dict[str, Any]] = []
        for seed in SEEDS:
            full_id = f"P4_{exp_id}_{label}_s{seed}"
            out_dir = MODEL_ROOT / full_id
            cmd = [
                sys.executable,
                "scripts/run_ice_type_research.py",
                "train",
                "--config",
                args.config,
                "--feature-tag",
                tag_visual,
                "--exp-id",
                full_id,
                "--fusion",
                fusion,
                "--device",
                args.device,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
            ]
            if fusion in ("concat", "gated", "hadamard"):
                cmd.append("--texture")
            if fusion == "gated" and args.no_quality:
                cmd.append("--no-quality")
            rc = _run(cmd, log)
            metrics_path = out_dir / "metrics.json"
            if rc != 0 or not metrics_path.exists():
                # 训练进程可能因「已存在同 exp-id 目录」被拒或中途异常；把真实原因留在报告里
                per_seed.append(
                    {
                        "seed": seed,
                        "status": "train_failed",
                        "returncode": rc,
                        "metrics_exists": metrics_path.exists(),
                        "log": str(log),
                    }
                )
                continue
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            ev = _evaluate(
                cfg,
                tag_visual,
                use_roi=True,
                size=int((cfg.get("data", {}) or {}).get("image_size", 224)),
                n_resamples=args.boot,
                seed=seed,
                head_dir=out_dir,
            )
            ev["seed"] = seed
            ev["val_macro_f1"] = m.get("final_val", {}).get("macro_f1")
            ev["gate_alpha"] = m.get("gate_alpha")
            per_seed.append(ev)
            print(
                f"  {exp_id} seed {seed}: val={ev['val_macro_f1']} test={ev['macro_f1']}",
                flush=True,
            )
        valid = [r for r in per_seed if "macro_f1" in r]
        summary: dict[str, Any] = {
            "exp_id": exp_id,
            "label": label,
            "fusion": fusion,
            "seeds": [
                {k: v for k, v in s.items() if k not in ("preds", "targets", "groups")}
                for s in per_seed
            ],
        }
        if valid:
            f1s = [float(r["macro_f1"]) for r in valid]
            summary["macro_f1_mean"] = round(float(np.mean(f1s)), 4)
            summary["macro_f1_std"] = round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4)
            summary["n_seeds"] = len(f1s)
            alphas = [r["gate_alpha"] for r in valid if r.get("gate_alpha")]
            if alphas:
                summary["gate_alpha_mean"] = round(float(np.mean([a["mean"] for a in alphas])), 4)
            if valid[0]["groups"]:
                prev_preds[exp_id] = {
                    "preds": np.stack([r["preds"] for r in valid]),
                    "targets": valid[0]["targets"],
                    "groups": valid[0]["groups"],
                }
        results[exp_id] = summary

    # F2–F4 相对 F0 的配对 bootstrap
    paired: dict[str, Any] = {}
    if "F0" in prev_preds:
        base = prev_preds["F0"]
        for k in ("F2", "F3", "F4"):
            if k not in prev_preds:
                continue
            cand = prev_preds[k]
            n = min(base["preds"].shape[1], cand["preds"].shape[1])
            a = cand["preds"][0, :n]
            b = base["preds"][0, :n]
            y = base["targets"][:n]
            g = list(base["groups"][:n])
            paired[f"{k}_vs_F0"] = paired_group_bootstrap_delta(
                a, b, y, g, n_resamples=args.boot, seed=SEEDS[0]
            )
    payload = {
        "suite": "fusion",
        "visual_tag": tag_visual,
        "texture_tag": tag_texture,
        "seeds": list(SEEDS),
        "boot_resamples": args.boot,
        "experiments": results,
        "paired_vs_F0": paired,
    }
    out = REPORT_DIR / "ice_type_fusion_ablation.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="覆冰类型骨干对比 / 融合消融驱动")
    ap.add_argument("suite", choices=["backbones", "fusion"])
    ap.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--extract-batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force-extract", action="store_true")
    ap.add_argument("--tag", default="glcm_roi_v1", help="纹理特征缓存标签（fusion 用）")
    ap.add_argument(
        "--tag-visual", default="b2_dinov3vits16_clstoken", help="视觉缓存标签（fusion 用）"
    )
    ap.add_argument("--no-quality", action="store_true", help="gated 去掉 q_image 的对照")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.suite == "backbones":
        return cmd_backbones(args, cfg)
    return cmd_fusion(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
