"""覆冰类型数据增强消融（PLAN_ICE_TYPE_RESEARCH_V1 P5 / §8）。

A0–A4 五组，每组在**同一骨干、同一 split、同一 seed** 下重抽 train 特征并训练头。
关键红线：

- 增强只作用于 train；val/test 永远确定性。
- 增强视图复用原图 `image_id`，**不计入独立样本数**（脚本显式报告「独立样本数不变」）。
- 每组的 test 指标只报告，不参与选择；选择只看 val。

用法：
    uv run python scripts/run_ice_type_aug_ablation.py --device cuda:3
    uv run python scripts/run_ice_type_aug_ablation.py --groups A0,A2 --views 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    macro_f1_group_ci,
    per_class_metrics,
    worst_group_report,
)
from grid_ice_vision.training.ice_type.feature_extractor import cache_stem, load_feature_cache

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
MODEL_ROOT = PROJ / "artifacts" / "ice_type" / "research_v1"
LOG_DIR = PROJ / "artifacts" / "logs" / "research_v1"

VISUAL_TAG = "p3_b2_vitsmallpatch16dinov3_clstoken_mean_224"
GROUPS: tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4")


def _run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": f"{Path.home()}/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": str(PROJ / "artifacts" / "hf-cache"),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_SYMLINKS": "1",
    }
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(PROJ))


def _tag(group: str, views: int, backbone_tag: str) -> str:
    return f"p5_aug{group.lower()}_v{views}_{backbone_tag}"[:120]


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


def _eval_exp(
    cfg: dict[str, Any], tag: str, head_dir: Path, *, boot: int, seed: int
) -> dict[str, Any]:
    import torch

    from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
    from grid_ice_vision.training.ice_type.gpu_train import evaluate_head

    te = _load(cfg, tag, "test")
    X = np.asarray(te["X_full"], dtype=np.float32)
    y = np.asarray(te["y"], dtype=np.int64)
    q = np.asarray(te["quality_scores"], dtype=np.float32)
    cams = [str(v) for v in np.asarray(te["monitor_ids"]).tolist()]
    st = torch.load(head_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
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
        "n_test": len(y),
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
    ap = argparse.ArgumentParser(description="覆冰类型增强消融（A0–A4）")
    ap.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--views", type=int, default=2, help="每张训练图额外增强视图数")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--visual-tag", default=VISUAL_TAG)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    for group in groups:
        views = 0 if group == "A0" else int(args.views)
        tag = _tag(group, views, args.visual_tag) if group != "A0" else args.visual_tag
        log = LOG_DIR / f"P5_{group}.log"
        print(f"\n=== {group} (views={views}, tag={tag}) ===", flush=True)

        # A0 直接复用已有 B2 缓存；其余需要重抽 train（val/test 与 A0 相同）
        if group != "A0":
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
                "--augment",
                group,
                "--augment-views",
                str(views),
                "--backbone",
                "vit_small_patch16_dinov3.lvd1689m",
                "--pool",
                "cls+token_mean",
                "--image-size",
                "224",
            ]
            if _run(cmd, log) != 0:
                results[group] = {"status": "extract_failed"}
                continue

        exp_id = f"P5_{group}_s{args.seed}"
        head_dir = MODEL_ROOT / exp_id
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
            str(args.seed),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
        ]
        if _run(cmd, log) != 0:
            results[group] = {"status": "train_failed"}
            continue

        m = json.loads((head_dir / "metrics.json").read_text(encoding="utf-8"))
        ev = _eval_exp(cfg, tag, head_dir, boot=args.boot, seed=args.seed)
        ev["val_macro_f1"] = m.get("final_val", {}).get("macro_f1")
        ev["best_epoch"] = m.get("best_epoch")
        ev["n_train_rows"] = m.get("n_train")
        ev["feature_tag"] = tag
        ev["augment_group"] = group
        ev["augment_views"] = views
        results[group] = ev
        print(
            f"  {group}: val={ev['val_macro_f1']} test={ev['macro_f1']} "
            f"worst_k={ev['worst_group'].get('worst_k_mean_macro_f1')}",
            flush=True,
        )

    # 相对 A0 的差值（同 seed、同测试集）
    deltas: dict[str, Any] = {}
    if "A0" in results and "macro_f1" in results["A0"]:
        base = results["A0"]
        for g in groups:
            if g == "A0" or g not in results or "macro_f1" not in results[g]:
                continue
            deltas[g] = {
                "test_delta_vs_A0": round(results[g]["macro_f1"] - base["macro_f1"], 4),
                "val_delta_vs_A0": round(
                    (results[g].get("val_macro_f1") or 0.0) - (base.get("val_macro_f1") or 0.0), 4
                ),
            }

    payload = {
        "suite": "augmentation",
        "backbone_tag": args.visual_tag,
        "seed": args.seed,
        "views_per_train_image": args.views,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "class_support_test": {
            k: v for k, v in (results.get("A0", {}).get("per_class", {}) or {}).items()
        },
        "results": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("preds", "targets", "groups")}
            for k, v in results.items()
        },
        "deltas": deltas,
        "note": (
            "增强视图复用原图 image_id，独立样本数不变；val/test 未增强；test 仅报告，选择只看 val"
        ),
    }
    out = REPORT_DIR / "ice_type_augmentation_ablation.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
