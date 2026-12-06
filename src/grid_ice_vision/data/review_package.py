"""人工复核任务包（v2.2 T32）：生成 Label Studio 任务、回收标注结果。只做数据整理，不读写文件。

两类任务：

- `relabel`：专家在**看不到原标签**的情况下重标冰型、覆冰有无与偏冰分布。原标签另存答案表，
  回收后用 `scripts/label_agreement.py` 算 κ 与噪声率。
- `prelabel_review`：复核 YOLO 加 SAM 2 的预标注。检测框转成矩形预测，专家改框；
  掩码只给叠加图看、记核对结论，不做像素级修改。
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.shape_targets import SHAPE_TARGETS, shape_target_label

UNCERTAIN = "uncertain"
NOT_IN_FRAME = "not_in_frame"
NONE_ICING = "none"

RELABEL_FIELDS: dict[str, tuple[str, ...]] = {
    "ice_type": (*SHAPE_TARGETS["ice_type"], NONE_ICING, UNCERTAIN),
    "line_icing": (*SHAPE_TARGETS["line_icing"], NOT_IN_FRAME),
    "insulator_icing": (*SHAPE_TARGETS["insulator_icing"], NOT_IN_FRAME),
    "insulator_dist_v": (*SHAPE_TARGETS["insulator_dist_v"], UNCERTAIN),
    "insulator_dist_h": (*SHAPE_TARGETS["insulator_dist_h"], UNCERTAIN),
}
"""重标任务问的 5 个字段与可选答案。前三个字段的取值顺序与分类目标一致。"""

RELABEL_TITLES = (
    ("ice_type", "覆冰类型"),
    ("line_icing", "导线覆冰"),
    ("insulator_icing", "绝缘子覆冰"),
    ("insulator_dist_v", "绝缘子纵向分布"),
    ("insulator_dist_h", "绝缘子横向分布"),
)

ASSET_LABELS = ("conductor", "insulator_string", "tower", "reference_fitting")


def _choices_xml(name: str, values: Sequence[str], title: str) -> str:
    choices = "".join(f'<Choice value="{v}"/>' for v in values)
    return (
        f'<Header value="{title}"/>\n'
        f'<Choices name="{name}" toName="photo" choice="single" required="true">'
        f"{choices}</Choices>\n"
    )


def relabel_config_xml() -> str:
    body = "".join(
        _choices_xml(name, RELABEL_FIELDS[name], title) for name, title in RELABEL_TITLES
    )
    return (
        '<View>\n<Image name="photo" value="$image" maxWidth="900"/>\n'
        f"{body}"
        '<Header value="这张图好不好判"/>\n'
        '<Choices name="difficulty" toName="photo" choice="single">'
        '<Choice value="easy"/><Choice value="hard"/></Choices>\n'
        '<Textarea name="note" toName="photo" maxHeight="60" placeholder="备注（可选）"/>\n'
        "</View>\n"
    )


def prelabel_config_xml() -> str:
    labels = "".join(f'<Label value="{v}"/>' for v in ASSET_LABELS)
    return (
        '<View>\n<Image name="photo" value="$image" maxWidth="900"/>\n'
        '<RectangleLabels name="box" toName="photo">'
        f"{labels}</RectangleLabels>\n"
        '<Header value="预标注的覆冰掩码叠加图（只供查看）"/>\n'
        '<Image name="overlay" value="$overlay" maxWidth="900"/>\n'
        '<Header value="检测框核对结论"/>\n'
        '<Choices name="box_verdict" toName="photo" choice="single" required="true">'
        '<Choice value="ok"/><Choice value="fixed"/></Choices>\n'
        '<Header value="掩码核对结论"/>\n'
        '<Choices name="mask_verdict" toName="photo" choice="single" required="true">'
        '<Choice value="ok"/><Choice value="needs_fix"/></Choices>\n'
        "</View>\n"
    )


def local_files_url(root: str, relative: str) -> str:
    """图片地址：`root` 加包内相对路径。

    Label Studio 本地文件服务的写法是 `/data/local-files/?prefix=<相对路径>`，
    此时 `root` 带查询串，直接拼接。`root` 是目录时用 `/` 连接；`root` 为空时返回相对路径。
    """
    normalized = relative.replace("\\", "/").lstrip("/")
    base = root.rstrip("/")
    if not base:
        return quote(normalized)
    if "?" in base:
        return f"{base}{quote(normalized)}"
    return f"{base}/{quote(normalized)}"


def build_relabel_tasks(
    records: list[ManifestRecord],
    *,
    image_url: Callable[[ManifestRecord], str],
    second_pass_ids: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """返回 (任务列表, 答案表行)。任务数据里只有图与编号，不带任何原标签，保证盲标。"""
    tasks: list[dict[str, Any]] = []
    answer_key: list[dict[str, str]] = []
    for seq, r in enumerate(records, start=1):
        tasks.append(
            {
                "data": {
                    "image_id": r.image_id,
                    "image": image_url(r),
                    "second_pass": r.image_id in second_pass_ids,
                }
            }
        )
        row = {
            "image_id": r.image_id,
            "seq": f"{seq:04d}",
            "camera_id": r.camera_id,
            "second_pass": str(r.image_id in second_pass_ids).lower(),
        }
        for target in RELABEL_FIELDS:
            idx = shape_target_label(r, target)
            row[target] = "" if idx < 0 else SHAPE_TARGETS[target][idx]
        answer_key.append(row)
    return tasks, answer_key


def pick_second_pass(records: Sequence[ManifestRecord], n: int, seed: int) -> frozenset[str]:
    """抽 `n` 张给第 2 位专家重标，用来算专家间 κ。"""
    k = min(max(n, 0), len(records))
    if k == 0:
        return frozenset()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(records), size=k, replace=False)
    return frozenset(records[int(i)].image_id for i in chosen)


def coco_box_to_ls_result(
    bbox: Sequence[float],
    width: int,
    height: int,
    cls_name: str,
    result_id: str,
    score: float | None,
) -> dict[str, Any]:
    """COCO 的 `[x, y, w, h]` 像素框 → Label Studio 矩形结果（百分比坐标）。"""
    x, y, w, h = (float(v) for v in bbox)

    def pct(value: float, total: float) -> float:
        return round(100.0 * min(max(value, 0.0), total) / total, 3)

    result: dict[str, Any] = {
        "id": result_id,
        "from_name": "box",
        "to_name": "photo",
        "type": "rectanglelabels",
        "original_width": int(width),
        "original_height": int(height),
        "image_rotation": 0,
        "value": {
            "x": pct(x, width),
            "y": pct(y, height),
            "width": pct(w, width),
            "height": pct(h, height),
            "rotation": 0,
            "rectanglelabels": [cls_name],
        },
    }
    if score is not None:
        result["score"] = round(float(score), 4)
    return result


def ls_box_to_coco(box: dict[str, Any], width: int, height: int) -> list[float]:
    """Label Studio 矩形（百分比）→ COCO `[x, y, w, h]` 像素框，裁到图内并保证至少 1 像素。"""
    x = float(box.get("x", 0.0)) / 100.0 * width
    y = float(box.get("y", 0.0)) / 100.0 * height
    x2 = min(width, x + float(box.get("width", 0.0)) / 100.0 * width)
    y2 = min(height, y + float(box.get("height", 0.0)) / 100.0 * height)
    x, y = max(0.0, x), max(0.0, y)
    return [round(x, 1), round(y, 1), round(max(x2 - x, 1.0), 1), round(max(y2 - y, 1.0), 1)]


def build_prelabel_tasks(
    coco: dict[str, Any],
    records: list[ManifestRecord],
    *,
    image_url: Callable[[ManifestRecord], str],
    overlay_url: Callable[[ManifestRecord], str],
    model_version: str = "yolo_sam2_prelabel",
) -> list[dict[str, Any]]:
    """把 COCO 预标注转成带矩形预测的任务。COCO 的 `images` 必须与清单记录同序。"""
    images = coco.get("images", [])
    if len(images) != len(records):
        raise ValueError(f"COCO 有 {len(images)} 张图，清单有 {len(records)} 条记录，无法逐条对应")
    cat_names = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_image[int(a["image_id"])].append(a)

    tasks: list[dict[str, Any]] = []
    for index, (im, rec) in enumerate(zip(images, records, strict=True), start=1):
        if Path(rec.path).name != str(im.get("file_name")):
            raise ValueError(f"COCO 与清单顺序不一致：第 {index} 条记录")
        width, height = int(im["width"]), int(im["height"])
        results = [
            coco_box_to_ls_result(
                a["bbox"],
                width,
                height,
                cat_names[int(a["category_id"])],
                f"box_{a['id']}",
                a.get("score"),
            )
            for a in anns_by_image.get(int(im["id"]), [])
        ]
        tasks.append(
            {
                "data": {
                    "image_id": rec.image_id,
                    "image": image_url(rec),
                    "overlay": overlay_url(rec),
                },
                "predictions": [{"model_version": model_version, "result": results}],
            }
        )
    return tasks


def _reviewer_name(completed_by: Any) -> str:
    if isinstance(completed_by, dict):
        name = f"{completed_by.get('first_name', '')} {completed_by.get('last_name', '')}".strip()
        return str(completed_by.get("email") or name or completed_by.get("id") or "")
    return "" if completed_by is None else str(completed_by)


def is_complete_review(row: dict[str, str]) -> bool:
    """两个核对结论与框列表都存在才算完成；空列表由 ``fixed`` 明确确认。"""
    if row.get("box_verdict") not in ("ok", "fixed") or row.get("mask_verdict") not in (
        "ok",
        "needs_fix",
    ):
        return False
    raw_boxes = str(row.get("boxes", "")).strip()
    if not raw_boxes:
        return False
    try:
        boxes = json.loads(raw_boxes)
    except json.JSONDecodeError:
        return False
    return isinstance(boxes, list) and (bool(boxes) or row.get("box_verdict") == "fixed")


def parse_label_studio_export(tasks: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Label Studio 的 JSON 导出 → 每个标注一行。

    列：`image_id`、`reviewer`、各选择字段的取值、`note`，以及 `boxes`（复核后的矩形，JSON 串）。
    被跳过（`was_cancelled`）的标注和草稿不计。
    """
    rows: list[dict[str, str]] = []
    for task in tasks:
        image_id = str((task.get("data") or {}).get("image_id", ""))
        for ann in task.get("annotations") or []:
            if ann.get("was_cancelled"):
                continue
            row: dict[str, str] = {
                "image_id": image_id,
                "reviewer": _reviewer_name(ann.get("completed_by")),
            }
            boxes: list[dict[str, Any]] = []
            for res in ann.get("result") or []:
                value = res.get("value") or {}
                kind = res.get("type")
                if kind == "choices" and value.get("choices"):
                    row[str(res.get("from_name"))] = str(value["choices"][0])
                elif kind == "textarea":
                    row[str(res.get("from_name"))] = " ".join(str(t) for t in value.get("text", []))
                elif kind == "rectanglelabels":
                    boxes.append(
                        {
                            "x": value.get("x", 0.0),
                            "y": value.get("y", 0.0),
                            "width": value.get("width", 0.0),
                            "height": value.get("height", 0.0),
                            "labels": list(value.get("rectanglelabels") or []),
                        }
                    )
            row["boxes"] = json.dumps(boxes, ensure_ascii=False)
            rows.append(row)
    return rows


def apply_reviewed_boxes(
    coco: dict[str, Any],
    rows: list[dict[str, str]],
    image_id_to_coco: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """把复核后的矩形写回 COCO。

    返回 (`reviewed_only`, `merged`, `summary`)：
    - `reviewed_only` 只含已复核的图与复核框，全部 `reviewed=true`，可直接用来算 mAP；
    - `merged` 是全量：已复核的图换成复核框，其余图保留预标注框（`reviewed=false`）；
    - `summary` 每张已复核的图一行。
    同一张图有多条标注时取最后一条。
    """
    latest: dict[str, dict[str, str]] = {}
    for item in rows:
        latest[item["image_id"]] = item
    completed = {image_id for image_id, row in latest.items() if is_complete_review(row)}

    name_to_cat = {str(c["name"]): int(c["id"]) for c in coco.get("categories", [])}
    images = coco.get("images", [])
    reviewed_boxes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    summary: list[dict[str, Any]] = []
    prelabel_count: dict[int, int] = defaultdict(int)
    for a in coco.get("annotations", []):
        prelabel_count[int(a["image_id"])] += 1

    row_by_coco = {image_id_to_coco[i]: r for i, r in latest.items() if i in image_id_to_coco}
    next_id = 1 + max((int(a["id"]) for a in coco.get("annotations", [])), default=0)
    for im in images:
        coco_id = int(im["id"])
        row = row_by_coco.get(coco_id)
        if row is None or row["image_id"] not in completed:
            continue
        width, height = int(im["width"]), int(im["height"])
        kept: list[dict[str, Any]] = []
        for box in json.loads(row["boxes"]):
            labels = [str(v) for v in box.get("labels", [])]
            if not labels or labels[0] not in name_to_cat:
                continue  # 没有类别名的框不入库
            x, y, w, h = ls_box_to_coco(box, width, height)
            kept.append(
                {
                    "id": next_id,
                    "image_id": coco_id,
                    "category_id": name_to_cat[labels[0]],
                    "bbox": [x, y, w, h],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                    "reviewed": True,
                    "reviewer": row.get("reviewer", ""),
                }
            )
            next_id += 1
        reviewed_boxes[coco_id] = kept
        summary.append(
            {
                "image_id": row["image_id"],
                "reviewer": row.get("reviewer", ""),
                "n_boxes_prelabel": prelabel_count.get(coco_id, 0),
                "n_boxes_reviewed": len(kept),
                "box_verdict": row.get("box_verdict", ""),
                "mask_verdict": row.get("mask_verdict", ""),
            }
        )

    reviewed_ids = set(reviewed_boxes)
    merged_annotations = [
        a for a in coco.get("annotations", []) if int(a["image_id"]) not in reviewed_ids
    ]
    merged_annotations += [a for cid in sorted(reviewed_ids) for a in reviewed_boxes[cid]]
    reviewed_images = [im for im in images if int(im["id"]) in reviewed_ids]
    reviewed_annotations = [a for cid in sorted(reviewed_ids) for a in reviewed_boxes[cid]]

    info = dict(coco.get("info") or {})
    merged = {**coco, "annotations": merged_annotations, "info": {**info, "reviewed": "mixed"}}
    only = {
        **coco,
        "images": reviewed_images,
        "annotations": reviewed_annotations,
        "info": {
            **info,
            "description": "SCUT prelabel after human review (reviewed=true only)",
            "reviewed": True,
        },
    }
    return only, merged, summary
