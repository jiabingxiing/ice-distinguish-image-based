"""在 val 上为视觉与融合各自拟合同类后处理，再在 test 上公平对比。

影子评估里视觉基线用了 val 拟合的 `class_biases.json`，融合模型没有后处理，
这会让「视觉 vs 融合」偏袒视觉。本脚本从 `logits.npz`（val 与 test 各一份）出发：

1. 在 val logits 上为每个模型独立拟合类别加性偏置（坐标下降，目标 Macro-F1）；
2. 在 test logits 上比较 4 种口径：原始 argmax、视觉带偏置旧口径、各自拟合偏置；
3. 报告 Macro-F1、Balanced Accuracy、Accuracy 与配对差异。

只读 logits 与 manifest，不改任何模型产物，不写 checkpoint。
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
LABEL_INDEX = list(range(len(CLASSES)))


def _macro_f1(targets: np.ndarray, preds: np.ndarray) -> float:
    return float(f1_score(targets, preds, labels=LABEL_INDEX, average="macro", zero_division=0))


def _fit_biases(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    rounds: int = 3,
    grid: tuple[float, ...] = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),
) -> np.ndarray:
    """坐标下降：逐类搜索加性偏置，目标是 Macro-F1 最大。"""
    biases = np.zeros(logits.shape[1], dtype=np.float64)
    best = _macro_f1(targets, np.argmax(logits + biases, axis=1))
    for _ in range(rounds):
        improved = False
        for column in range(logits.shape[1]):
            original = biases[column]
            for delta in grid:
                biases[column] = original + delta
                score = _macro_f1(targets, np.argmax(logits + biases, axis=1))
                if score > best + 1e-12:
                    best = score
                    original = biases[column]
                    improved = True
            biases[column] = original
        if not improved:
            break
    return biases


def _block(targets: np.ndarray, preds: np.ndarray) -> dict[str, object]:
    return {
        "macro_f1": round(_macro_f1(targets, preds), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(targets, preds)), 6),
        "accuracy": round(float(accuracy_score(targets, preds)), 6),
        "confusion": confusion_matrix(targets, preds, labels=LABEL_INDEX).tolist(),
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fair post-processing comparison")
    parser.add_argument(
        "--val-logits", default="data/interim/setd_shadow_eval_20261214/val/logits.npz"
    )
    parser.add_argument(
        "--test-logits", default="data/interim/setd_shadow_eval_20261214/logits.npz"
    )
    parser.add_argument(
        "--visual-biases",
        default="artifacts/ice_type/gpu/original_ice_type_vits384_s42/class_biases.json",
    )
    parser.add_argument(
        "--out", default="data/interim/setd_shadow_eval_20261214/fair_postprocess.json"
    )
    args = parser.parse_args()

    val = _load_npz(Path(args.val_logits))
    test = _load_npz(Path(args.test_logits))
    visual_biases = np.asarray(
        json.loads(Path(args.visual_biases).read_text(encoding="utf-8"))["biases"], dtype=np.float64
    )

    val_targets = val["targets"]
    test_targets = test["targets"]
    if val_targets.size == 0 or test_targets.size == 0:
        raise ValueError("empty val or test logits")

    fitted_visual = _fit_biases(val["visual_logits"], val_targets)
    fitted_fusion = _fit_biases(val["fusion_logits"], val_targets)
    fused_val_biases = _fit_biases(val["fusion_logits"], val_targets)

    variants: dict[str, dict[str, object]] = {}
    variants["visual_raw"] = _block(test_targets, np.argmax(test["visual_logits"], axis=1))
    variants["visual_deployed_bias"] = _block(
        test_targets, np.argmax(test["visual_logits"] + visual_biases, axis=1)
    )
    variants["visual_fitted_bias"] = _block(
        test_targets, np.argmax(test["visual_logits"] + fitted_visual, axis=1)
    )
    variants["fusion_raw"] = _block(test_targets, np.argmax(test["fusion_logits"], axis=1))
    variants["fusion_fitted_bias"] = _block(
        test_targets, np.argmax(test["fusion_logits"] + fitted_fusion, axis=1)
    )
    # 等价性检查：融合在零气象时应当等于视觉 backbone+head 的原始 logits。
    zero_gap = float(np.abs(test["fusion_zero_logits"] - test["visual_logits"]).max())

    paired = {
        "visual_fitted_vs_fusion_fitted": round(
            float(variants["fusion_fitted_bias"]["macro_f1"])
            - float(variants["visual_fitted_bias"]["macro_f1"]),
            6,
        ),
        "visual_deployed_vs_fusion_raw": round(
            float(variants["fusion_raw"]["macro_f1"])
            - float(variants["visual_deployed_bias"]["macro_f1"]),
            6,
        ),
    }

    payload = {
        "n_val": int(val_targets.size),
        "n_test": int(test_targets.size),
        "classes": list(CLASSES),
        "val_fitted_biases": {
            "visual": [round(float(value), 6) for value in fitted_visual],
            "fusion": [round(float(value), 6) for value in fitted_fusion],
            "deployed_visual": [round(float(value), 6) for value in visual_biases],
            "fusion_repeat_check": [round(float(value), 6) for value in fused_val_biases],
        },
        "test_variants": variants,
        "paired_deltas": paired,
        "fusion_zero_vs_visual_max_abs_gap": zero_gap,
        "note": (
            "val 上各自拟合偏置后，视觉与融合的差距才是同口径比较；"
            "零气象融合 logits 与视觉 logits 的差值应为 0（同一骨干与 head）"
        ),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
