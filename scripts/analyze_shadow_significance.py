"""影子评估的统计显著性分析：bootstrap 置信区间 + McNemar 检验。

读 `predictions.csv`，回答两个问题：
1. 视觉-only 与 residual 融合的 Macro-F1 差值，是否只是抽样噪声？
2. 两者在逐图判决上的翻转（改善 58 / 恶化 54），是否显著？

做法：
- 图像按终端（camera_id）聚簇，做聚簇 bootstrap（与 Monitor-Holdout 整终端互斥口径一致），
  同时给出朴素的逐图 bootstrap 作对照；
- McNemar 精确二项检验（改善 vs 恶化）。

本脚本只读，不写任何模型产物。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

CLASSES = ("glaze", "rime", "wet_snow", "mixed")
LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}


def _load(path: Path) -> dict[str, np.ndarray]:
    """读取预测 CSV；`*_pred` 列存的是类别名，这里转成索引。"""
    truth: list[int] = []
    visual: list[int] = []
    fusion: list[int] = []
    clusters: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            truth.append(LABEL_TO_INDEX[row["true_label"]])
            visual.append(LABEL_TO_INDEX[row["visual_pred"]])
            fusion.append(LABEL_TO_INDEX[row["fusion_pred"]])
            clusters.append(row["camera_id"])
    return {
        "truth": np.asarray(truth, dtype=np.int64),
        "visual": np.asarray(visual, dtype=np.int64),
        "fusion": np.asarray(fusion, dtype=np.int64),
        "clusters": np.asarray(clusters),
    }


def _macro_f1(truth: np.ndarray, pred: np.ndarray) -> float:
    return float(
        f1_score(truth, pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0)
    )


def _bootstrap(
    truth: np.ndarray,
    visual: np.ndarray,
    fusion: np.ndarray,
    *,
    indices: np.ndarray,
    rounds: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    deltas: list[float] = []
    fusions: list[float] = []
    for _ in range(rounds):
        sample = rng.choice(indices, size=indices.size, replace=True)
        t = truth[sample]
        v = _macro_f1(t, visual[sample])
        f = _macro_f1(t, fusion[sample])
        deltas.append(f - v)
        fusions.append(f)
    delta_array = np.asarray(deltas)
    fusion_array = np.asarray(fusions)
    return (
        float(np.quantile(delta_array, 0.025)),
        float(np.quantile(delta_array, 0.975)),
        float(np.quantile(fusion_array, 0.025)),
        float(np.quantile(fusion_array, 0.975)),
    )


def _cluster_indices(clusters: np.ndarray) -> list[np.ndarray]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(clusters.tolist()):
        buckets[key].append(index)
    return [np.asarray(value, dtype=np.int64) for value in buckets.values()]


def _mcnemar(improved: int, degraded: int) -> float:
    """精确二项检验的双侧 p 值。"""
    total = improved + degraded
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(0, min(improved, degraded) + 1))
    return float(min(1.0, 2.0 * tail / (2**total)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow eval significance analysis")
    parser.add_argument(
        "--predictions",
        default="data/interim/setd_shadow_eval_20261214/predictions.csv",
    )
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/interim/setd_shadow_eval_20261214/significance.json")
    args = parser.parse_args()

    data = _load(Path(args.predictions))
    truth, visual, fusion, clusters = (
        data["truth"],
        data["visual"],
        data["fusion"],
        data["clusters"],
    )
    rng = np.random.default_rng(args.seed)

    visual_f1 = _macro_f1(truth, visual)
    fusion_f1 = _macro_f1(truth, fusion)
    delta = fusion_f1 - visual_f1

    image_indices = np.arange(truth.size)
    image_ci = _bootstrap(
        truth,
        visual,
        fusion,
        indices=image_indices,
        rounds=args.rounds,
        rng=rng,
    )

    cluster_sets = _cluster_indices(clusters)
    cluster_deltas: list[float] = []
    for _ in range(args.rounds):
        picked = rng.integers(0, len(cluster_sets), size=len(cluster_sets))
        sample = np.concatenate([cluster_sets[index] for index in picked])
        cluster_deltas.append(
            _macro_f1(truth[sample], fusion[sample]) - _macro_f1(truth[sample], visual[sample])
        )
    cluster_array = np.asarray(cluster_deltas)

    improved = int(((visual != truth) & (fusion == truth)).sum())
    degraded = int(((visual == truth) & (fusion != truth)).sum())
    both_correct = int(((visual == truth) & (fusion == truth)).sum())
    both_wrong = int(((visual != truth) & (fusion != truth)).sum())
    p_value = _mcnemar(improved, degraded)

    payload = {
        "n": int(truth.size),
        "n_clusters": len(cluster_sets),
        "macro_f1": {"visual": visual_f1, "fusion": fusion_f1, "delta": delta},
        "bootstrap_image_level": {
            "rounds": args.rounds,
            "delta_ci95": [image_ci[0], image_ci[1]],
            "fusion_ci95": [image_ci[2], image_ci[3]],
        },
        "bootstrap_cluster_level": {
            "rounds": args.rounds,
            "delta_ci95": [
                float(np.quantile(cluster_array, 0.025)),
                float(np.quantile(cluster_array, 0.975)),
            ],
            "delta_mean": float(cluster_array.mean()),
        },
        "mcnemar": {
            "improved": improved,
            "degraded": degraded,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "p_value_two_sided": p_value,
        },
        "verdict": {
            "delta_positive_fraction": float((cluster_array > 0).mean()),
            "note": "聚簇 bootstrap 大于 0 的比例；低于 0.95 视为不显著",
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
