"""标注一致性（v2.2 T14）：读回收的复核结果，算原始标注与复核标注的 κ 与噪声率。

输入 CSV 至少要有 `image_id`、`reviewed_label` 两列
（`scripts/import_review_results.py` 的产出格式）。
`reviewed_label` 填类别名；专家拿不准填 `uncertain`。
`original_label` 列缺省时按 `image_id` 从清单补。
有 `reviewer` 列且同一张图被两位专家标过时，另算专家间 κ。

统计口径见 `grid_ice_vision/evaluation/label_agreement.py`：噪声率 = 被专家改动的比例，
是标签噪声率的估计上界。
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.data.shape_targets import SHAPE_TARGETS, shape_target_label
from grid_ice_vision.evaluation.label_agreement import (
    NONE_LABEL,
    UNCERTAIN,
    agreement_report,
    cohen_kappa,
)

UNCERTAIN_WORDS: frozenset[str] = frozenset(
    {"uncertain", "unsure", "not_in_frame", "not_applicable", "na", "n/a"}
)
"""不计入 κ 的答案：专家拿不准，或部件不在画面里。"""
NONE_WORDS: frozenset[str] = frozenset({"none"})


def read_review_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"复核结果为空：{path}")
    for col in ("image_id", "reviewed_label"):
        if col not in rows[0]:
            raise ValueError(f"复核结果缺列 {col!r}：{path}")
    return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in rows]


def encode_labels(values: list[str], class_names: tuple[str, ...]) -> np.ndarray:
    """类别名 → 下标。

    类别名优先：偏冰分布里的 `none` 是一个正常类别。其余情况下 `none` 记为 `NONE_LABEL`
    （专家说看不到覆冰），拿不准或部件不在画面里的写法记为 `UNCERTAIN`。空白或其它类别名直接报错。
    """
    out: list[int] = []
    for value in values:
        key = value.strip().lower()
        if key in class_names:
            out.append(class_names.index(key))
        elif key in UNCERTAIN_WORDS:
            out.append(UNCERTAIN)
        elif key in NONE_WORDS:
            out.append(NONE_LABEL)
        else:
            raise ValueError(
                f"未知类别名 {value!r}（可选 {class_names} 或 uncertain），空白表示还没标"
            )
    return np.asarray(out, dtype=np.int64)


def _ratio(numerator: np.ndarray) -> float:
    return round(float(numerator.mean()), 4) if numerator.size else 0.0


def between_reviewers(
    image_ids: list[str], reviewers: list[str], reviewed: np.ndarray
) -> dict[str, Any]:
    """两位专家都标过的图：一致率与无权重 κ（两人都拿不准的图不计入）。"""
    by_image: dict[str, dict[str, int]] = defaultdict(dict)
    for image_id, reviewer, label in zip(image_ids, reviewers, reviewed.tolist(), strict=True):
        by_image[image_id][reviewer] = label
    pairs = sorted(
        {
            pair
            for labels in by_image.values()
            if len(labels) >= 2
            for pair in itertools.combinations(sorted(labels), 2)
        }
    )
    out: dict[str, Any] = {}
    for a, b in pairs:
        both = [
            (labels[a], labels[b]) for labels in by_image.values() if a in labels and b in labels
        ]
        left = np.asarray([x for x, _ in both], dtype=np.int64)
        right = np.asarray([y for _, y in both], dtype=np.int64)
        certain = (
            (left != UNCERTAIN)
            & (right != UNCERTAIN)
            & (left != NONE_LABEL)
            & (right != NONE_LABEL)
        )
        out[f"{a}|{b}"] = {
            "n_common": len(both),
            "n_compared": int(certain.sum()),
            "agreement": _ratio(left[certain] == right[certain]),
            "cohen_kappa": (
                round(cohen_kappa(left[certain], right[certain]), 4) if certain.any() else None
            ),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="原始标注与复核标注的 κ、噪声率、逐类改动率")
    ap.add_argument("--review", required=True, help="回收得到的复核结果 CSV")
    ap.add_argument("--target", default="ice_type", choices=list(SHAPE_TARGETS))
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument(
        "--protocol", default="monitor_holdout", choices=["monitor_holdout", "temporal_holdout"]
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    review_path = Path(args.review)
    if not review_path.is_absolute():
        review_path = paths.PROJ / review_path
    rows = read_review_rows(review_path)
    classes = SHAPE_TARGETS[args.target]
    reviewed = encode_labels([row["reviewed_label"] for row in rows], classes)
    image_ids = [row["image_id"] for row in rows]

    original_source: str
    with_original = [i for i, row in enumerate(rows) if row.get("original_label")]
    if with_original and len(with_original) < len(rows):
        print(
            f"[agree] 答案表里有 {len(rows) - len(with_original)} 张图没有原始标签"
            f"（部件不在画面里），不计入 {args.target}"
        )
        rows = [rows[i] for i in with_original]
        reviewed = reviewed[with_original]
        image_ids = [image_ids[i] for i in with_original]
    if rows and rows[0].get("original_label"):
        original = encode_labels([row["original_label"] for row in rows], classes)
        original_source = "csv:original_label"
    else:
        cfg = load_config(args.config)
        data_cfg = cfg.get("data", {}) or {}
        manifest_key = "temporal_manifest" if args.protocol == "temporal_holdout" else "manifest"
        manifest_path = Path(
            str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl"))
        )
        if not manifest_path.is_absolute():
            manifest_path = paths.PROJ / manifest_path
        by_id = {r.image_id: r for r in load_manifest(manifest_path)}
        missing = [i for i in image_ids if i not in by_id]
        if missing:
            print(f"[agree] 有 {len(missing)} 个 image_id 不在清单里")
            return 1
        original = np.asarray(
            [shape_target_label(by_id[i], args.target) for i in image_ids], dtype=np.int64
        )
        has_label = original >= 0
        if not has_label.all():
            print(f"[agree] 清单里有 {int((~has_label).sum())} 张图没有 {args.target} 标签，不计入")
            rows = [row for row, keep in zip(rows, has_label, strict=True) if keep]
            reviewed = reviewed[has_label]
            image_ids = [i for i, keep in zip(image_ids, has_label, strict=True) if keep]
            original = original[has_label]
        original_source = f"manifest:{paths.rel_posix(manifest_path)}"
    if not rows:
        print(f"[agree] {args.target} 没有可比较的图")
        return 1

    # 有 reviewer 列时按专家分开统计：同一位专家对每张图只能有一行，避免重复计数
    sections: dict[str, Any] = {}
    if rows[0].get("reviewer"):
        rows_by_reviewer: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(rows):
            rows_by_reviewer[row["reviewer"]].append(idx)
        for name, idxs in sorted(rows_by_reviewer.items()):
            ids = [image_ids[i] for i in idxs]
            if len(set(ids)) != len(ids):
                print(f"[agree] 专家 {name} 对同一张图标了多次，先去重再统计")
                return 1
            sections[name] = agreement_report(original[idxs], reviewed[idxs], classes)
    else:
        sections["all"] = agreement_report(original, reviewed, classes)

    report: dict[str, Any] = {
        "target": args.target,
        "review_file": paths.rel_posix(review_path),
        "original_source": original_source,
        "by_reviewer": sections,
    }
    if len(sections) >= 2:
        report["between_reviewers"] = between_reviewers(
            image_ids, [row["reviewer"] for row in rows], reviewed
        )

    out_path = (
        Path(args.out)
        if args.out
        else paths.PROJ / "artifacts" / "reports" / f"label_agreement_{args.target}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, block in sections.items():
        print(
            f"[agree] {args.target} / {name}: 共 {block['n_total']} 张，"
            f"可比 {block['n_compared']} 张，拿不准 {block['n_uncertain']} 张，"
            f"看不到覆冰 {block['n_none']} 张 | "
            f"一致率 {block['agreement']:.2%} 噪声率 {block['noise_rate']:.2%} | "
            f"κ={block['cohen_kappa']:.4f} 二次加权 κ={block['quadratic_kappa']:.4f}"
        )
        for cls_name, per in block["per_class"].items():
            if per["n"]:
                print(
                    f"[agree]   {cls_name:9s} n={per['n']} 被改动 {per['changed_rate']:.2%} "
                    f"最多改成 {per['most_changed_to']}"
                )
    for pair, block in report.get("between_reviewers", {}).items():
        if block["n_compared"]:
            print(
                f"[agree]   专家间 {pair}: 共同标注 {block['n_common']} 张，"
                f"可比 {block['n_compared']} 张，一致率 {block['agreement']:.2%} "
                f"κ={block['cohen_kappa']}"
            )
        else:
            print(
                f"[agree]   专家间 {pair}: 共同标注 {block['n_common']} 张，"
                "没有两人都确定的图，算不了 κ"
            )
    print(f"[agree] 写出 {paths.rel_posix(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
