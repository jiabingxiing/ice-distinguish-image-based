"""汇总 NW_data 三目标分类预测，输出逐图 CSV、分组指标与混淆矩阵。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.data.transforms.common import _imread_unicode
from grid_ice_vision.evaluation.ice_type.visualization import render_confusion_heatmap


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _metrics(rows: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    y = np.asarray([r["true_label"] for r in rows], dtype=np.int64)
    pred = np.asarray([r["pred_label"] for r in rows], dtype=np.int64)
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    return {
        "n_samples": len(rows),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class": {
            c: {
                "precision": float(cm[i, i] / max(cm[:, i].sum(), 1)),
                "recall": float(cm[i, i] / max(cm[i, :].sum(), 1)),
                "f1": float(2 * cm[i, i] / max(cm[i, :].sum() + cm[:, i].sum(), 1)),
                "support": int(cm[i, :].sum()),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="汇总 NW_data 覆冰分类预测")
    ap.add_argument("--prediction-dir", default="data/interim/ice_classifier_predictions_20261213")
    ap.add_argument("--selected", default="artifacts/reports/ice_classifier_selected_20261212.json")
    args = ap.parse_args(argv)

    out_dir = Path(args.prediction_dir)
    if not out_dir.is_absolute():
        out_dir = paths.PROJ / out_dir
    selected_path = Path(args.selected)
    if not selected_path.is_absolute():
        selected_path = paths.PROJ / selected_path
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    targets = ("line_icing", "insulator_icing", "ice_type")
    predictions = {t: _load_jsonl(out_dir / f"predictions_{t}.jsonl") for t in targets}
    indexed = {t: {r["rel_path"]: r for r in rows} for t, rows in predictions.items()}
    base_keys = set(indexed["ice_type"])
    for target in targets:
        if set(indexed[target]) != base_keys:
            raise RuntimeError(f"{target} 预测路径与其他目标不一致")
        if len(indexed[target]) != len(predictions[target]):
            raise RuntimeError(f"{target} 存在重复路径")

    source_root = paths.scut_root()
    source_files = {p.relative_to(source_root).as_posix() for p in source_root.rglob("*.jpg")}
    unmatched = sorted(source_files - base_keys)
    corrupt: list[dict[str, Any]] = []
    for rel in unmatched:
        image = _imread_unicode(source_root / rel, cv2.IMREAD_COLOR)
        if image is None:
            corrupt.append({"rel_path": rel, "status": "error", "error": "无法读取图片"})
    source_audit = {
        "source_root": str(source_root),
        "n_source_files": len(source_files),
        "n_predicted": len(base_keys),
        "n_unmatched": len(unmatched),
        "n_unmatched_unreadable": len(corrupt),
        "unmatched": unmatched,
    }
    _atomic_json(out_dir / "source_audit.json", source_audit)
    with (out_dir / "unmatched_images.jsonl").open("w", encoding="utf-8") as handle:
        for row in corrupt:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    combined_path = out_dir / "predictions_all_targets.jsonl"
    with combined_path.open("w", encoding="utf-8") as handle:
        for rel in sorted(base_keys):
            rows = {t: indexed[t][rel] for t in targets}
            handle.write(json.dumps({"rel_path": rel, **rows}, ensure_ascii=False) + "\n")

    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "rel_path",
                "image_id",
                "split",
                "camera_id",
                "noise_candidate",
                "line_true",
                "line_pred",
                "line_prob_yes",
                "line_applicable",
                "insulator_true",
                "insulator_pred",
                "insulator_prob_yes",
                "insulator_applicable",
                "ice_type_true",
                "ice_type_pred",
                "ice_type_confidence",
            ]
        )
        for rel in sorted(base_keys):
            line = indexed["line_icing"][rel]
            insulator = indexed["insulator_icing"][rel]
            ice = indexed["ice_type"][rel]
            writer.writerow(
                [
                    rel,
                    ice["image_id"],
                    ice["split"],
                    ice["camera_id"],
                    ice["noise_candidate"],
                    line["true_label_name"],
                    line["pred_label_name"],
                    line["probabilities"][1],
                    line["applicable"],
                    insulator["true_label_name"],
                    insulator["pred_label_name"],
                    insulator["probabilities"][1],
                    insulator["applicable"],
                    ice["true_label_name"],
                    ice["pred_label_name"],
                    max(ice["probabilities"]),
                ]
            )

    metrics: dict[str, Any] = {
        "source_audit": source_audit,
        "targets": {},
        "reproduction_check": {},
    }
    for target in targets:
        rows = predictions[target]
        classes = list(selected["models"][target].get("classes", []))
        if not classes:
            meta = json.loads(
                (out_dir / f"predictions_{target}.meta.json").read_text(encoding="utf-8")
            )
            classes = meta["classes"]
        eligible = [r for r in rows if r["eligible"]]
        entry: dict[str, Any] = {
            "classes": classes,
            "n_total": len(rows),
            "n_eligible": len(eligible),
            "n_not_applicable": sum(not r["applicable"] for r in rows),
            "n_noise_candidate": sum(r["noise_candidate"] for r in rows),
            "model_dir": selected["models"][target]["model_dir"],
            "by_split": {},
        }
        for split in ("all", "train", "val", "test"):
            subset = eligible if split == "all" else [r for r in eligible if r["split"] == split]
            entry["by_split"][split] = _metrics(subset, classes)
            if split in {"all", "test"}:
                split_mf1 = entry["by_split"][split]["macro_f1"]
                render_confusion_heatmap(
                    np.asarray(entry["by_split"][split]["confusion_matrix"]),
                    classes,
                    out_dir / f"confusion_{target}_{split}.png",
                    title=f"{target} | {split} (Macro-F1={split_mf1:.3f})",
                )
        expected = selected["models"][target]["monitor_test"]
        actual = entry["by_split"]["test"]
        metrics["reproduction_check"][target] = {
            "expected_macro_f1": expected["macro_f1"],
            "actual_macro_f1": actual["macro_f1"],
            "delta": actual["macro_f1"] - expected["macro_f1"],
            "expected_n": expected["n_samples"],
            "actual_n": actual["n_samples"],
            "passed": abs(actual["macro_f1"] - expected["macro_f1"]) <= 0.0002
            and actual["n_samples"] == expected["n_samples"],
        }
        metrics["targets"][target] = entry

    metrics["notes"] = [
        "all includes train/val/test and is not a generalization estimate.",
        "Eligible excludes noise_candidate and not-applicable targets.",
        "52 source files are absent from the canonical manifest and unreadable.",
    ]
    _atomic_json(out_dir / "metrics.json", metrics)
    _atomic_json(out_dir / "summary.json", metrics)
    for target, entry in metrics["targets"].items():
        test = entry["by_split"]["test"]
        print(
            f"[summary] {target} test n={test['n_samples']} Macro-F1={test['macro_f1']:.4f} "
            f"BAcc={test['balanced_accuracy']:.4f} Acc={test['accuracy']:.4f}"
        )
    print(f"[summary] outputs -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
