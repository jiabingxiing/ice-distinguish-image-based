"""证明「日统计特征信息量不足」而非「模型没调好」的三组对照。

直接从源 CSV 读取 27 列（清单里的 Today 已被置为 NaN，做泄漏对照须读原始值）。
三组都用同一个强模型（XGBoost）、同一 train/val/test 划分：

1. **causal**：只用 18 个因果列（前日+昨日）+ 18 mask。这是合规上限。
2. **ceiling_with_today**：再加上 9 个 Today 列（含拍摄后整日统计，属于泄漏设置）。
   若连泄漏都上不去，说明日统计特征本身没有判别信息。
3. **prior_only**：不用任何气象，只按 train 类别频率预测。这是下限。

判读：
- ceiling 明显高于 causal → 当日有信息，但因果约束不允许用；
- ceiling ≈ causal ≈ 很低 → 日统计特征整体弱，换模型无用。

只读 CSV 与清单，不写模型产物。
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from xgboost import XGBClassifier

CLASSES = ("glaze", "rime", "wet_snow", "mixed")
N_FEATURES = 27
_LAYOUT = [
    (agg, day, var)
    for agg in ("avg", "max", "min")
    for day in ("day_before", "yesterday", "today")
    for var in ("temperature", "humidity", "windspeed")
]
TODAY_IDX = tuple(i for i, (_, day, _) in enumerate(_LAYOUT) if day == "today")
CAUSAL_IDX = tuple(i for i in range(N_FEATURES) if i not in TODAY_IDX)
_CSV_COLUMNS = [
    f"{day}_{agg}_{var}"
    for agg in ("Avg", "Max", "Min")
    for day in ("Beforday", "Yesterday", "Today")
    for var in ("Temperature", "Humidity", "Windspeed")
]
_TEMP = [i for i, (_, _, v) in enumerate(_LAYOUT) if v == "temperature"]
_HUM = [i for i, (_, _, v) in enumerate(_LAYOUT) if v == "humidity"]
_WIND = [i for i, (_, _, v) in enumerate(_LAYOUT) if v == "windspeed"]


def _parse_float(text: str) -> float:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def _parse_time(text: str) -> str:
    raw = str(text).strip().replace("/", "-")
    try:
        return datetime.fromisoformat(raw).isoformat(sep=" ")
    except ValueError:
        return raw


def _clean(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """物理越界置缺失；9 个风速原始值全 0 视为冻杯。"""
    mask = np.isfinite(raw).astype(np.float64)
    hum = raw[:, _HUM]
    mask[:, _HUM] *= ((hum > 0.0) & (hum <= 100.0)).astype(np.float64)
    wind = raw[:, _WIND]
    mask[:, _WIND] *= ((wind >= 0.0) & (wind <= 50.0)).astype(np.float64)
    temp = raw[:, _TEMP]
    mask[:, _TEMP] *= ((temp >= -50.0) & (temp <= 50.0)).astype(np.float64)
    frozen = np.all(raw[:, _WIND] == 0.0, axis=1)
    if frozen.any():
        mask[np.ix_(np.flatnonzero(frozen), _WIND)] = 0.0
    values = np.where(mask > 0, raw, np.nan)
    return values, mask


def _load_csv(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """返回 key=(Year/Image_Name) → (27 值, 27 mask)。"""
    table: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = f"{int(float(row['Year']))}/{str(row['Image_Name']).strip()}"
            raw = np.asarray([_parse_float(row[c]) for c in _CSV_COLUMNS], dtype=np.float64)
            table[key] = _clean(raw[None, :])
    return table


def _manifest_keys(manifest: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys: list[str] = []
    labels: list[int] = []
    splits: list[str] = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            lab = str(record.get("labels", {}).get("ice_type", ""))
            if lab not in CLASSES:
                continue
            if bool(record.get("labels", {}).get("noise_candidate", False)):
                continue
            path = str(record["path"]).replace("\\", "/").removeprefix("./")
            keys.append(path.removesuffix(".jpg"))
            labels.append(CLASSES.index(lab))
            splits.append(str(record.get("split", "")))
    return keys, np.asarray(labels, dtype=np.int64), np.asarray(splits)


def _metrics(targets: np.ndarray, preds: np.ndarray) -> dict[str, object]:
    per_class = f1_score(
        targets, preds, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    return {
        "n": int(targets.size),
        "macro_f1": round(
            float(
                f1_score(
                    targets,
                    preds,
                    labels=list(range(len(CLASSES))),
                    average="macro",
                    zero_division=0,
                )
            ),
            6,
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(targets, preds)), 6),
        "accuracy": round(float(accuracy_score(targets, preds)), 6),
        "per_class_f1": [round(float(v), 4) for v in per_class],
    }


def _build(values: dict[str, np.ndarray], mask: dict[str, np.ndarray], split: str) -> np.ndarray:
    train_values, train_mask = values["train"], mask["train"]
    medians = np.zeros(train_values.shape[1], dtype=np.float64)
    for column in range(train_values.shape[1]):
        observed = train_values[:, column][train_mask[:, column] > 0]
        medians[column] = float(np.median(observed)) if observed.size else 0.0
    filled = np.where(mask[split] > 0, values[split], medians[None, :])
    return np.hstack([filled, mask[split]]).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Weather ceiling vs causal vs prior")
    parser.add_argument("--manifest", default="data/manifests/scut_ice_type_met_v1.jsonl")
    parser.add_argument(
        "--csv",
        default=(
            "../NW_data/华南理工 整理覆冰图像库-from梁苇和陈思睿/2014_2018_icetype_weather_data.csv"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default="data/interim/setd_shadow_eval_20261214/weather_ceiling.json"
    )
    args = parser.parse_args()

    keys, labels, splits = _manifest_keys(Path(args.manifest))
    table = _load_csv(Path(args.csv))
    print(f"manifest rows={len(keys)} csv rows={len(table)}")

    matched = [i for i, key in enumerate(keys) if key in table]
    print(f"matched={len(matched)} of {len(keys)}")
    if len(matched) < len(keys) * 0.95:
        raise RuntimeError("CSV 与清单匹配率过低，拒绝继续")

    vals = np.stack([table[keys[i]][0][0] for i in matched])
    msks = np.stack([table[keys[i]][1][0] for i in matched])
    lab = labels[matched]
    spl = splits[matched]

    results: dict[str, object] = {
        "matched_rows": len(matched),
        "csv_sha_note": "raw CSV read for leakage ceiling comparison",
    }
    for name, columns in (("causal", CAUSAL_IDX), ("ceiling_with_today", tuple(range(N_FEATURES)))):
        values = {s: vals[spl == s][:, columns] for s in ("train", "val", "test")}
        mask = {s: msks[spl == s][:, columns] for s in ("train", "val", "test")}
        target = {s: lab[spl == s] for s in ("train", "val", "test")}
        x = {s: _build(values, mask, s) for s in ("train", "val", "test")}
        model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASSES),
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=args.seed,
            eval_metric="mlogloss",
        )
        model.fit(x["train"], target["train"], eval_set=[(x["val"], target["val"])], verbose=False)
        entry = {
            "n_features": int(x["train"].shape[1]),
            "val": _metrics(target["val"], model.predict(x["val"])),
            "test": _metrics(target["test"], model.predict(x["test"])),
        }
        # 置换对照：打乱 test 的气象值列（保留 mask），指标应回落。
        rng = np.random.default_rng(args.seed)
        shuffled = x["test"].copy()
        width = int(entry["n_features"]) // 2
        order = rng.permutation(shuffled.shape[0])
        shuffled[:, :width] = shuffled[order, :width]
        entry["test_permuted"] = _metrics(target["test"], model.predict(shuffled))
        results[name] = entry
        print(f"{name}: test MF1={entry['test']['macro_f1']}")

    counts = np.bincount(lab[spl == "train"], minlength=len(CLASSES)).astype(float)
    prior = counts / counts.sum()
    prior_pred = np.full(int((spl == "test").sum()), int(np.argmax(prior)))
    results["prior_only"] = {"test": _metrics(lab[spl == "test"], prior_pred)}
    results["train_prior"] = [round(float(v), 4) for v in prior]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
