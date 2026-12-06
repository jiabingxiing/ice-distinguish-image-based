"""回收人工复核结果（v2.2 T32）：读 Label Studio 导出的 JSON，整理成 CSV 与复核后的 COCO。

    uv run python scripts/import_review_results.py --task relabel --in <导出文件.json>
    uv run python scripts/import_review_results.py --task prelabel_review --in <导出文件.json>

产物与导出文件放在同一目录。

relabel：
    reviewed.csv          每个标注一行：image_id、reviewer、5 个字段、difficulty、note
    reviewed_<字段>.csv    给 scripts/label_agreement.py 用：
                          image_id、reviewer、reviewed_label、original_label

prelabel_review：
    review_summary.csv               每张已复核的图一行
    annotations_reviewed_only.json   只含已复核的图与框（reviewed=true），用来算 mAP
    annotations_merged.json          全量：已复核的图换成复核框，其余保留预标注框

`--task relabel --in` 也可以给 CSV：至少要有 `image_id` 与 5 个字段列。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import ManifestRecord, load_manifest, sha256_file
from grid_ice_vision.data.review_package import (
    RELABEL_FIELDS,
    apply_reviewed_boxes,
    is_complete_review,
    parse_label_studio_export,
)

RELABEL_COLUMNS = ("image_id", "reviewer", *RELABEL_FIELDS, "difficulty", "note")
_TARGET_COLUMNS = ("image_id", "reviewer", "reviewed_label", "original_label")


def _load_rows(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = [
                {k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)
            ]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):  # 有些导出格式把任务列表包在 task 字段里
            payload = payload.get("tasks", payload.get("annotations", []))
        rows = parse_label_studio_export(payload)
    if not rows:
        raise ValueError(f"导出文件里没有标注记录：{path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def import_relabel(path: Path, rows: list[dict[str, str]], answer_key: Path | None) -> int:
    bad: list[str] = []
    for row in rows:
        for field, allowed in RELABEL_FIELDS.items():
            value = row.get(field, "")
            if value and value not in allowed:
                bad.append(field)
    if bad:
        fields = ", ".join(sorted(set(bad)))
        print(f"[import] 有 {len(bad)} 个答案不在可选范围内，涉及字段：{fields}。请先改正再回收")
        return 1
    unfinished = sum(1 for row in rows if not all(row.get(f) for f in RELABEL_FIELDS))
    if unfinished:
        print(f"[import] 有 {unfinished} 条标注没填全 5 个字段，先补齐再回收")
        return 1

    original: dict[str, dict[str, str]] = {}
    source = answer_key if answer_key and answer_key.exists() else None
    if source:
        with source.open("r", encoding="utf-8-sig", newline="") as f:
            original = {r["image_id"]: r for r in csv.DictReader(f)}
        unknown = {r["image_id"] for r in rows if r["image_id"] not in original}
        if unknown:
            print(
                f"[import] 有 {len(unknown)} 条标注的 image_id 不在答案表中，"
                "请核对是否混入了其他任务包"
            )
            return 1

    _write_csv(path.parent / "reviewed.csv", rows, RELABEL_COLUMNS)
    for field in RELABEL_FIELDS:
        per_target = []
        for row in rows:
            label = original.get(row["image_id"], {}).get(field, "")
            if source and not label:
                continue  # 清单里这个目标不适用（例如画面里没有导线），不进统计
            per_target.append(
                {
                    "image_id": row["image_id"],
                    "reviewer": row.get("reviewer", ""),
                    "reviewed_label": row.get(field, ""),
                    "original_label": label,
                }
            )
        _write_csv(path.parent / f"reviewed_{field}.csv", per_target, _TARGET_COLUMNS)

    reviewers = Counter(row.get("reviewer", "") for row in rows)
    print(f"[import] relabel：{len(rows)} 条标注，{len({r['image_id'] for r in rows})} 张图")
    answer_note = f"已关联 {paths.rel_posix(source)}" if source else "未找到，original_label 留空"
    print(f"[import]   答案表：{answer_note}")
    print(f"[import]   每位专家的条数：{dict(reviewers)}")
    for field in RELABEL_FIELDS:
        counts = Counter(row.get(field, "") for row in rows)
        print(f"[import]   {field}: {dict(counts)}")
    next_csv = paths.rel_posix(path.parent / "reviewed_ice_type.csv")
    print(f"[import] 下一步：label_agreement.py --target ice_type --review {next_csv}")
    return 0


def _prelabel_pair_matches(
    detect: ManifestRecord, seg: ManifestRecord
) -> bool:
    return (
        detect.path == seg.path
        and detect.camera_id == seg.camera_id
        and detect.site_id == seg.site_id
        and detect.weather_event_id == seg.weather_event_id
        and detect.split == seg.split
    )


def import_prelabel(path: Path, rows: list[dict[str, str]], index_path: Path | None) -> int:
    if not index_path or not index_path.exists():
        print(f"[import] 找不到任务包的 index.json（{index_path}），不知道对应的预标注文件")
        return 1
    index = json.loads(index_path.read_text(encoding="utf-8"))
    coco_path = paths.PROJ / str(index["coco"])
    manifest_path = paths.PROJ / str(index["detect_manifest"])
    records = load_manifest(manifest_path)[: int(index["n_selected"])]
    expected_manifest_sha = str(index.get("detect_manifest_sha256", ""))
    if expected_manifest_sha and sha256_file(manifest_path) != expected_manifest_sha:
        print("[import] 检测清单哈希与任务包记录不一致，请核对任务包是否完整")
        return 1
    seg_manifest_raw = index.get("seg_manifest")
    expected_seg_sha = str(index.get("seg_manifest_sha256", ""))
    if not seg_manifest_raw or not expected_seg_sha:
        print("[import] 任务包缺少分割清单或分割清单哈希，无法校验叠加图来源")
        return 1
    seg_manifest_path = paths.PROJ / str(seg_manifest_raw)
    if sha256_file(seg_manifest_path) != expected_seg_sha:
        print("[import] 分割清单哈希与任务包记录不一致，请核对任务包是否完整")
        return 1
    seg_by_id: dict[str, ManifestRecord] = {}
    for rec in load_manifest(seg_manifest_path):
        previous = seg_by_id.get(rec.image_id)
        if previous is not None and previous != rec:
            print("[import] 分割清单存在同图不同记录，请核对任务包")
            return 1
        seg_by_id[rec.image_id] = rec
    for seq, rec in enumerate(records, start=1):
        seg = seg_by_id.get(rec.image_id)
        if seg is None or not _prelabel_pair_matches(rec, seg):
            print(f"[import] 检测与分割清单第 {seq} 条不对应，请核对任务包")
            return 1
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    expected_sha = str(index.get("coco_sha256", ""))
    if expected_sha and sha256_file(coco_path) != expected_sha:
        print("[import] COCO 文件哈希与任务包记录不一致，请核对任务包是否完整")
        return 1
    # 任务包只导出前 n_selected 张图；merged 仍保留完整 COCO
    images = coco.get("images", [])[: int(index["n_selected"])]
    if len(images) != len(records):
        print(
            f"[import] 预标注文件有 {len(images)} 张图，清单有 {len(records)} 条记录，无法逐条对应"
        )
        return 1
    image_id_to_coco = {
        rec.image_id: int(im["id"]) for im, rec in zip(images, records, strict=True)
    }
    if any(
        Path(rec.path).name != str(im.get("file_name"))
        for im, rec in zip(images, records, strict=True)
    ):
        print("[import] COCO 与清单的图像顺序或文件名不一致，无法逐条对应")
        return 1
    known_ids = {rec.image_id for rec in records}
    unknown = {row["image_id"] for row in rows if row["image_id"] not in known_ids}
    if unknown:
        print(
            f"[import] 有 {len(unknown)} 条标注的 image_id 不在任务包中，"
            "请核对是否混入了其他任务包"
        )
        return 1

    only, merged, summary = apply_reviewed_boxes(coco, rows, image_id_to_coco)
    unfinished = sum(1 for row in rows if not is_complete_review(row))
    if unfinished:
        print(f"[import] 有 {unfinished} 条标注未填写两个核对结论，按未复核处理")
    out = path.parent
    (out / "annotations_reviewed_only.json").write_text(
        json.dumps(only, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "annotations_merged.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = (
        "image_id",
        "reviewer",
        "n_boxes_prelabel",
        "n_boxes_reviewed",
        "box_verdict",
        "mask_verdict",
    )
    _write_csv(out / "review_summary.csv", summary, columns)

    n_pre = sum(int(s["n_boxes_prelabel"]) for s in summary)
    n_rev = sum(int(s["n_boxes_reviewed"]) for s in summary)
    print(f"[import] prelabel_review：已复核 {len(summary)} / {len(records)} 张图")
    print(f"[import]   框数：预标注 {n_pre}，复核后 {n_rev}")
    print(f"[import]   框核对结论：{dict(Counter(s['box_verdict'] for s in summary))}")
    print(f"[import]   掩码核对结论：{dict(Counter(s['mask_verdict'] for s in summary))}")
    print(
        f"[import] 写出 {paths.rel_posix(out / 'annotations_reviewed_only.json')}（只含已复核的图）"
    )
    if len(summary) < len(records):
        print(f"[import] 还有 {len(records) - len(summary)} 张图没有标注记录，按未复核处理")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="回收 Label Studio 的人工复核结果")
    ap.add_argument("--task", required=True, choices=["relabel", "prelabel_review"])
    ap.add_argument(
        "--in", dest="src", required=True, help="Label Studio 导出的 JSON，或 relabel 用的 CSV"
    )
    ap.add_argument("--answer-key", default=None, help="relabel：任务包里的 answer_key.csv")
    ap.add_argument("--index", default=None, help="prelabel_review：任务包里的 index.json")
    args = ap.parse_args(argv)

    path = Path(args.src)
    if not path.is_absolute():
        path = paths.PROJ / path
    try:
        rows = _load_rows(path)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"[import] 读取失败：{exc}")
        return 1
    if args.task == "relabel":
        key = Path(args.answer_key) if args.answer_key else path.parent / "answer_key.csv"
        return import_relabel(path, rows, key if key.is_absolute() else paths.PROJ / key)
    index = Path(args.index) if args.index else path.parent / "index.json"
    return import_prelabel(path, rows, index if index.is_absolute() else paths.PROJ / index)


if __name__ == "__main__":
    raise SystemExit(main())
