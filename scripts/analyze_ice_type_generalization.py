"""覆冰类型泛化与切片分析（PLAN_ICE_TYPE_RESEARCH_V1 P6 / §10.1）。

读取已有实验的逐 seed 预测，按 camera / year / resolution / 质量分桶等维度切片，
输出 worst-group、组间离散度与「平均值涨但最差组跌」的风险标记。

不改训练、不选模型：只做诊断，供采纳决策参考。

用法：
    uv run python scripts/analyze_ice_type_generalization.py --exp P3_B2_s42
    uv run python scripts/analyze_ice_type_generalization.py --all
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
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    class_support,
    macro_f1_group_ci,
    per_class_metrics,
    per_group_macro_f1,
    worst_group_report,
)
from grid_ice_vision.training.ice_type.feature_extractor import cache_stem, load_feature_cache

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
MODEL_ROOT = PROJ / "artifacts" / "ice_type" / "research_v1"


def _load_test_meta(cfg: dict[str, Any], tag: str) -> dict[str, np.ndarray]:
    """读 test 缓存的元数据列（camera/year/resolution/quality），与预测按行对齐。"""
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    size = int(data_cfg.get("image_size", 224))
    stem = cache_stem(str(data_cfg.get("protocol", "monitor_holdout")), size, tag)
    if bool(data_cfg.get("use_roi", True)):
        stem += "_roi"
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = PROJ / feat_dir
    c = load_feature_cache(feat_dir / f"{stem}_test_features.npz")
    return {
        "image_ids": np.asarray([str(v) for v in np.asarray(c["image_ids"]).tolist()]),
        "monitor_ids": np.asarray([str(v) for v in np.asarray(c["monitor_ids"]).tolist()]),
        "years": np.asarray([str(v) for v in np.asarray(c["years"]).tolist()]),
        "resolutions": np.asarray([str(v) for v in np.asarray(c["resolutions"]).tolist()]),
        "quality": np.asarray(c["quality_scores"], dtype=np.float32),
        "y": np.asarray(c["y"], dtype=np.int64),
    }


def _quality_bucket(q: np.ndarray, n: int = 3) -> np.ndarray:
    """按质量分位数分成 n 桶（低/中/高），用于「质量切片」退化检查。"""
    edges = np.quantile(q, np.linspace(0, 1, n + 1)[1:-1])
    return np.digitize(q, edges).astype(np.int64)


def _slice_metrics(
    preds: np.ndarray, y: np.ndarray, groups: np.ndarray, *, name: str, n_classes: int
) -> dict[str, Any]:
    per = per_group_macro_f1(preds, y, [str(g) for g in groups], n_classes=n_classes, min_samples=5)
    vals = np.asarray(list(per.values()), dtype=np.float64) if per else np.asarray([])
    return {
        "slice": name,
        "n_groups": len(per),
        "group_mean": round(float(vals.mean()), 4) if vals.size else None,
        "group_std": round(float(vals.std(ddof=1)), 4) if vals.size > 1 else 0.0,
        "group_min": round(float(vals.min()), 4) if vals.size else None,
        "group_max": round(float(vals.max()), 4) if vals.size else None,
        "per_group": per,
    }


def _predict_from_checkpoint(
    cfg: dict[str, Any], exp: str, tag: str, *, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, np.ndarray]]:
    """直接从实验目录的 checkpoint 重新推理，返回 (preds, y, cams, meta)。

    比依赖中间 `*_preds.npz` 更可靠：只要实验目录在，就能复算。
    """
    import torch

    from grid_ice_vision.features.ice_type.fusion_head import TextureGuidedHead
    from grid_ice_vision.training.ice_type.gpu_train import evaluate_head

    d = MODEL_ROOT / exp
    st = torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    meta = _load_test_meta(cfg, tag)
    X = np.asarray(_raw_x(cfg, tag), dtype=np.float32)
    y = np.asarray(meta["y"], dtype=np.int64)
    q = np.asarray(meta["quality"], dtype=np.float32)
    tex_dim = int(st.get("texture_dim", 0) or 0)
    import yaml

    mc = yaml.safe_load((d / "model_config.yaml").read_text(encoding="utf-8"))
    feature_dim = int(mc.get("feature_dim", 0) or 0)
    if tex_dim > 0 or feature_dim > X.shape[1]:
        Tex = np.asarray(_raw_texture(cfg, tag), dtype=np.float32)
        scaler = (mc.get("texture_config") or {}).get("scaler") or {}
        if scaler and "mean" in scaler:
            mu = np.asarray(scaler["mean"], dtype=np.float32).reshape(1, -1)
            sd = np.asarray(scaler["std"], dtype=np.float32).reshape(1, -1)
            Tex = (Tex - mu) / np.maximum(sd, 1e-6)
        X = np.hstack([X, Tex]).astype(np.float32)

    head = TextureGuidedHead(
        visual_dim=int(st["visual_dim"]) if tex_dim > 0 else int(X.shape[1]),
        texture_dim=tex_dim,
        num_classes=len(ICE_TYPE_FOUR_CLASSES),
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
        visual_dim=int(st["visual_dim"]) if tex_dim > 0 else int(X.shape[1]),
        has_texture=bool(tex_dim),
        device=device,
        batch_size=256,
        amp_dtype=None,
    )
    pred = logits.argmax(1)
    cams = [str(v) for v in meta["monitor_ids"].tolist()]
    return pred, y, cams, meta


def _raw_x(cfg: dict[str, Any], tag: str) -> np.ndarray:
    return np.asarray(_load_cache(cfg, tag)["X_full"], dtype=np.float32)


def _raw_texture(cfg: dict[str, Any], tag: str) -> np.ndarray:
    return np.asarray(_load_cache(cfg, tag)["X_texture"], dtype=np.float32)


def _load_cache(cfg: dict[str, Any], tag: str) -> dict[str, Any]:
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    size = int(data_cfg.get("image_size", 224))
    stem = cache_stem(str(data_cfg.get("protocol", "monitor_holdout")), size, tag)
    if bool(data_cfg.get("use_roi", True)):
        stem += "_roi"
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = PROJ / feat_dir
    return load_feature_cache(feat_dir / f"{stem}_test_features.npz")


def analyze_experiment(cfg: dict[str, Any], exp: str, *, boot: int, seed: int) -> dict[str, Any]:
    """分析单个实验目录：整体 + 多维度切片 + 风险标记。"""
    d = MODEL_ROOT / exp
    if not d.exists():
        raise FileNotFoundError(f"实验目录不存在: {d}")
    mcfg_path = d / "model_config.yaml"
    import yaml

    mcfg = yaml.safe_load(mcfg_path.read_text(encoding="utf-8")) if mcfg_path.exists() else {}
    tag = str(mcfg.get("feature_tag", ""))
    if not tag:
        raise ValueError(f"{d} 的 model_config.yaml 缺少 feature_tag，无法对齐测试缓存")

    pred, y, cams, meta = _predict_from_checkpoint(cfg, exp, tag)
    n = min(len(pred), len(y))
    pred, y = pred[:n], y[:n]
    nc = len(ICE_TYPE_FOUR_CLASSES)

    res: dict[str, Any] = {
        "experiment": exp,
        "feature_tag": tag,
        "fusion": mcfg.get("fusion"),
        "n_test": int(n),
        "overall": {
            "macro_f1": round(macro_f1(pred, y, nc), 4),
            "balanced_accuracy": round(balanced_accuracy(pred, y, nc), 4),
            "macro_f1_ci": macro_f1_group_ci(
                pred, y, cams[:n], n_classes=nc, n_resamples=boot, seed=seed
            ),
        },
        "support": class_support(y, nc),
        "per_class": per_class_metrics(pred, y, nc),
        "slices": {},
    }

    slices = {
        "camera": np.asarray(cams[:n]),
        "year": meta["years"][:n],
        "resolution": meta["resolutions"][:n],
        "quality_bucket": np.asarray([f"q{i}" for i in _quality_bucket(meta["quality"][:n])]),
    }
    for name, g in slices.items():
        res["slices"][name] = _slice_metrics(pred, y, g, name=name, n_classes=nc)

    wg = worst_group_report(pred, y, np.asarray(cams[:n]), n_classes=nc, min_samples=5, worst_k=10)
    res["worst_group_camera"] = wg

    mean_all = res["overall"]["macro_f1"]
    worst_k = wg.get("worst_k_mean_macro_f1")
    res["risk"] = []
    if isinstance(worst_k, float) and mean_all - worst_k > 0.15:
        res["risk"].append(
            f"整体 {mean_all} 与最差 10 组均值 {worst_k} 相差 "
            f"{round(mean_all - worst_k, 4)}：存在明显的尾部终端退化，不能只报平均值"
        )
    per_q = (res["slices"].get("quality_bucket") or {}).get("per_group") or {}
    if len(per_q) >= 2:
        vals = list(per_q.values())
        if max(vals) - min(vals) > 0.15:
            res["risk"].append(
                "质量分桶间 Macro-F1 极差 "
                f"{round(max(vals) - min(vals), 4)}：低质量图上的退化需单独报告"
            )
    per_y = (res["slices"].get("year") or {}).get("per_group") or {}
    if len(per_y) >= 2 and max(per_y.values()) - min(per_y.values()) > 0.2:
        res["risk"].append("跨年份切片差异超过 0.2：跨年泛化不稳")
    return res


def _find_preds(exp: str) -> Path | None:
    """按 `ice_type_preds_index.json` 精确取预测文件；缺失时回退到 Bx 命名匹配。

    索引由 `run_ice_type_experiments.py` 在每次骨干实验结束时写入，避免靠文件名
    猜测导致「分析的不是这个实验」的静默错误。
    """
    idx_path = REPORT_DIR / "ice_type_preds_index.json"
    if idx_path.exists():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            idx = {}
        key = exp.split("_")[1] if "_" in exp else exp
        cand = idx.get(key) or idx.get(exp)
        if cand and Path(cand).exists():
            return Path(cand)
    for f in sorted(REPORT_DIR.glob("ice_type_research_*_preds.npz")):
        with np.load(f, allow_pickle=False) as z:
            if "preds" not in z:
                continue
            if exp.split("_")[1] in f.name:
                return f
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="覆冰类型泛化与切片分析")
    ap.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ap.add_argument("--exp", default=None, help="实验目录名，如 P3_B2_s42")
    ap.add_argument("--all", action="store_true", help="分析 research_v1 下全部实验")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if args.all:
        exps = sorted(p.name for p in MODEL_ROOT.iterdir() if p.is_dir())
    elif args.exp:
        exps = [args.exp]
    else:
        print("需要 --exp 或 --all", file=sys.stderr)
        return 2

    out: dict[str, Any] = {
        "experiments": {},
        "note": "组名按 camera_id 原样输出（已匿名，不含站点名）",
    }
    for exp in exps:
        try:
            out["experiments"][exp] = analyze_experiment(cfg, exp, boot=args.boot, seed=args.seed)
            print(f"[gen] {exp}: {out['experiments'][exp]['overall']['macro_f1']}", flush=True)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[gen] 跳过 {exp}: {exc}", file=sys.stderr)

    path = REPORT_DIR / "ice_type_generalization.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[gen] saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
