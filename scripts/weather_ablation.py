"""隔离 residual 融合中「气象信息」与「类别先验」各自的贡献。

residual 结构：logits = visual_head(视觉) + met_head(气象编码)。
零掩码时 met_head(0) = met_head.bias，即一个恒定的类别先验。因此有 4 种口径：

- visual_raw        : visual_head(视觉)，无任何先验
- visual_prior      : visual_head(视觉) + val 拟合的类别偏置（现役部署口径）
- fusion_no_weather : visual_head(视觉) + met_head.bias（融合在无气象时的输出）
- fusion_full       : visual_head(视觉) + met_head(气象)（融合完整输出）

`fusion_full - fusion_no_weather` 是**纯粹的气象贡献**，与类别先验完全解耦。
这是判断「微气象到底有没有用」的唯一干净口径。

只读 logits.npz，不写任何模型产物。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

CLASSES = ("glaze", "rime", "wet_snow", "mixed")
LABELS = list(range(len(CLASSES)))


def _mf1(targets: np.ndarray, preds: np.ndarray) -> float:
    return float(f1_score(targets, preds, labels=LABELS, average="macro", zero_division=0))


def _block(targets: np.ndarray, preds: np.ndarray) -> dict[str, object]:
    return {
        "n": int(targets.size),
        "macro_f1": round(_mf1(targets, preds), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(targets, preds)), 6),
        "accuracy": round(float(accuracy_score(targets, preds)), 6),
        "confusion": confusion_matrix(targets, preds, labels=LABELS).tolist(),
    }


def _paired_bootstrap(
    targets: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    clusters: np.ndarray,
    *,
    rounds: int,
    seed: int,
) -> dict[str, float]:
    """聚簇 bootstrap 的 Macro-F1 差值置信区间。"""
    buckets: dict[str, list[int]] = {}
    for index, key in enumerate(clusters.tolist()):
        buckets.setdefault(key, []).append(index)
    groups = [np.asarray(value, dtype=np.int64) for value in buckets.values()]
    rng = np.random.default_rng(seed)
    deltas = np.empty(rounds, dtype=np.float64)
    for round_index in range(rounds):
        picked = rng.integers(0, len(groups), size=len(groups))
        sample = np.concatenate([groups[position] for position in picked])
        truth = targets[sample]
        deltas[round_index] = _mf1(truth, candidate[sample]) - _mf1(truth, reference[sample])
    return {
        "delta_mean": float(deltas.mean()),
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "positive_fraction": float((deltas > 0).mean()),
        "rounds": rounds,
        "n_clusters": len(groups),
    }


def _analyze(npz_path: Path, visual_biases: np.ndarray, split: str) -> dict[str, object]:
    with np.load(npz_path) as handle:
        data = {key: handle[key] for key in handle.files}
    targets = data["targets"]
    visual = data["visual_logits"]
    fusion = data["fusion_logits"]
    fusion_zero = data["fusion_zero_logits"]
    clusters = data["camera_ids"]

    preds = {
        "visual_raw": np.argmax(visual, axis=1),
        "visual_prior": np.argmax(visual + visual_biases, axis=1),
        "fusion_no_weather": np.argmax(fusion_zero, axis=1),
        "fusion_full": np.argmax(fusion, axis=1),
    }
    blocks = {name: _block(targets, array) for name, array in preds.items()}

    weather_stats = {}
    for name, candidate, reference in (
        ("weather_effect_vs_no_weather", preds["fusion_full"], preds["fusion_no_weather"]),
        ("fusion_vs_deployed_visual", preds["fusion_full"], preds["visual_prior"]),
    ):
        weather_stats[name] = _paired_bootstrap(
            targets, candidate, reference, clusters, rounds=2000, seed=42
        )

    valid_counts = data["weather_valid"]
    strata = {}
    for label, low, high in (
        ("weather_missing", 0, 0),
        ("weather_partial", 1, 26),
        ("weather_full", 27, 27),
    ):
        mask = (valid_counts >= low) & (valid_counts <= high)
        if not mask.any():
            continue
        stratum = {"n": int(mask.sum())}
        for name, array in preds.items():
            stratum[name] = round(_mf1(targets[mask], array[mask]), 6)
        strata[label] = stratum

    flips = {
        "weather_fixes": int(
            ((preds["fusion_no_weather"] != targets) & (preds["fusion_full"] == targets)).sum()
        ),
        "weather_breaks": int(
            ((preds["fusion_no_weather"] == targets) & (preds["fusion_full"] != targets)).sum()
        ),
    }

    return {
        "split": split,
        "variants": blocks,
        "paired": weather_stats,
        "strata": strata,
        "weather_flips": flips,
        "note": (
            "fusion_full - fusion_no_weather 是纯气象贡献；"
            "fusion_no_weather 与 visual_raw 的差是 met_head.bias 形成的类别先验"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolate weather contribution in residual fusion")
    parser.add_argument(
        "--test-logits", default="data/interim/setd_shadow_eval_20261214/logits.npz"
    )
    parser.add_argument(
        "--val-logits", default="data/interim/setd_shadow_eval_20261214/val/logits.npz"
    )
    parser.add_argument(
        "--visual-biases",
        default="artifacts/ice_type/gpu/original_ice_type_vits384_s42/class_biases.json",
    )
    parser.add_argument(
        "--out", default="data/interim/setd_shadow_eval_20261214/weather_ablation.json"
    )
    args = parser.parse_args()

    payload = json.loads(Path(args.visual_biases).read_text(encoding="utf-8"))
    visual_biases = np.asarray(payload["biases"], dtype=np.float64)

    results = {
        "val": _analyze(Path(args.val_logits), visual_biases, "val"),
        "test": _analyze(Path(args.test_logits), visual_biases, "test"),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    for split in ("val", "test"):
        block = results[split]
        print(f"=== {split} ===")
        for name, metrics in block["variants"].items():
            print(f"  {name:20s} MF1={metrics['macro_f1']:.6f} acc={metrics['accuracy']:.6f}")
        for name, stats in block["paired"].items():
            print(
                f"  {name:28s} delta={stats['delta_mean']:+.6f} "
                f"CI95=[{stats['ci95_low']:+.6f},{stats['ci95_high']:+.6f}] "
                f"P(>0)={stats['positive_fraction']:.3f}"
            )
        print(f"  flips {block['weather_flips']}")
        for label, stratum in block["strata"].items():
            print(f"  {label}: {stratum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
