"""诊断：27 个日统计微气象特征为何对覆冰类型判别贡献有限。

回答三个具体问题，全部基于仓库内真实数据，不猜：

1. **泄漏核验**：严格因果配置下 Today 的 9 列是否真的被屏蔽？
2. **可分性**：18 个因果特征对 4 类各自的单变量判别力（eta²，即组间方差占比；
   0 表示四类完全重叠，1 表示完全可分）。
3. **互补性**：气象在「视觉判错的样本」上是否更有用（即是否能纠正视觉错误）。

只读清单与 logits，不训练、不写模型产物。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEATURES = tuple(
    f"{day}_{agg}_{var}"
    for agg in ("avg", "max", "min")
    for day in ("day_before", "yesterday", "today")
    for var in ("temperature", "humidity", "windspeed")
)
TODAY_IDX = tuple(i for i, name in enumerate(FEATURES) if name.startswith("today_"))
CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def _eta_squared(values: np.ndarray, labels: np.ndarray) -> float:
    """单变量 eta²：组间平方和 / 总平方和。缺失值逐特征剔除。"""
    ok = np.isfinite(values)
    x = values[ok]
    y = labels[ok]
    if x.size < 2:
        return float("nan")
    grand = x.mean()
    ss_total = float(((x - grand) ** 2).sum())
    if ss_total <= 0.0:
        return float("nan")
    ss_between = 0.0
    for cls in np.unique(y):
        group = x[y == cls]
        ss_between += group.size * float((group.mean() - grand) ** 2)
    return ss_between / ss_total


def _overlap(a: np.ndarray, b: np.ndarray, bins: int = 40) -> float:
    """两个样本用共同分箱后的直方图重叠系数（0 无重叠，1 完全重合）。"""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 5 or b.size < 5:
        return float("nan")
    low = min(a.min(), b.min())
    high = max(a.max(), b.max())
    if high <= low:
        return 1.0
    edges = np.linspace(low, high, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=False)
    hb, _ = np.histogram(b, bins=edges, density=False)
    ha = ha / max(ha.sum(), 1)
    hb = hb / max(hb.sum(), 1)
    return float(np.minimum(ha, hb).sum())


def _load_manifest(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values: list[list[float]] = []
    labels: list[int] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            label = str(record.get("labels", {}).get("ice_type", ""))
            if label not in CLASSES:
                continue
            if bool(record.get("labels", {}).get("noise_candidate", False)):
                continue
            raw = record.get("labels", {}).get("weather_values")
            if raw is None or len(raw) != len(FEATURES):
                continue
            mask = record.get("labels", {}).get("weather_mask")
            row = []
            for position, value in enumerate(raw):
                if value is None or (mask is not None and not mask[position]):
                    row.append(float("nan"))
                else:
                    row.append(float(value))
            values.append(row)
            labels.append(CLASSES.index(label))
    return np.asarray(values, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Why daily weather features discriminate weakly")
    parser.add_argument("--manifest", default="data/manifests/scut_ice_type_met_v1.jsonl")
    parser.add_argument("--logits", default="data/interim/setd_shadow_eval_20261214/logits.npz")
    parser.add_argument("--out", default="data/interim/setd_shadow_eval_20261214/weather_why.json")
    args = parser.parse_args()

    values, labels = _load_manifest(Path(args.manifest))
    today_valid = int(np.isfinite(values[:, list(TODAY_IDX)]).sum())
    print(f"rows={values.shape[0]} cols={values.shape[1]} today_valid_cells={today_valid}")

    coverage = {
        "today_non_null_cells": today_valid,
        "today_columns": len(TODAY_IDX),
        "leak_free": today_valid == 0,
    }
    print(f"Today masked entirely: {coverage['leak_free']}")

    per_feature = {}
    for index, name in enumerate(FEATURES):
        column = values[:, index]
        eta = _eta_squared(column, labels)
        per_feature[name] = {
            "eta_squared": None if not np.isfinite(eta) else round(eta, 6),
            "coverage": round(float(np.isfinite(column).mean()), 4),
        }

    causal = [name for name in FEATURES if not name.startswith("today_")]
    ranked = sorted(
        (per_feature[name]["eta_squared"], name)
        for name in causal
        if per_feature[name]["eta_squared"] is not None
    )
    print("\n=== 18 causal features: eta^2 ranking (top 8) ===")
    for eta, name in reversed(ranked[-8:]):
        print(f"  {name:42s} eta2={eta:.4f}")

    key_pairs = (
        ("rime", "wet_snow"),
        ("rime", "mixed"),
        ("wet_snow", "mixed"),
        ("glaze", "rime"),
    )
    overlaps = {}
    for a, b in key_pairs:
        ia, ib = CLASSES.index(a), CLASSES.index(b)
        for feature in (
            "yesterday_avg_temperature",
            "yesterday_avg_humidity",
            "yesterday_avg_windspeed",
        ):
            index = FEATURES.index(feature)
            score = _overlap(values[labels == ia, index], values[labels == ib, index])
            overlaps[f"{a}_vs_{b}:{feature}"] = round(score, 4)
    print("\n=== histogram overlap (1 = identical distributions) ===")
    for key, score in overlaps.items():
        print(f"  {key:52s} {score:.3f}")

    complement = {}
    logits_path = Path(args.logits)
    if logits_path.exists():
        with np.load(logits_path) as handle:
            data = {key: handle[key] for key in handle.files}
        targets = data["targets"]
        visual = np.argmax(data["visual_logits"], axis=1)
        no_weather = np.argmax(data["fusion_zero_logits"], axis=1)
        full = np.argmax(data["fusion_logits"], axis=1)
        visual_wrong = visual != targets
        complement = {
            "n": int(targets.size),
            "visual_wrong": int(visual_wrong.sum()),
            "weather_fixes_where_visual_wrong": int(
                (visual_wrong & (full == targets) & (no_weather != targets)).sum()
            ),
            "weather_breaks_where_visual_right": int(
                ((~visual_wrong) & (full != targets) & (no_weather == targets)).sum()
            ),
            "net_correction_on_visual_errors": int(
                (visual_wrong & (full == targets)).sum() - (visual_wrong & (full != targets)).sum()
            ),
        }
        print("\n=== complementarity on test ===")
        print(json.dumps(complement, ensure_ascii=False, indent=2))

    payload = {
        "n_rows": int(values.shape[0]),
        "leak_check": coverage,
        "per_feature": per_feature,
        "eta2_top_causal": [
            {"feature": name, "eta_squared": eta} for eta, name in reversed(ranked[-10:])
        ],
        "eta2_max_causal": ranked[-1][0] if ranked else None,
        "overlap": overlaps,
        "complementarity": complement,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
