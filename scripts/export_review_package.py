"""导出人工复核任务包（v2.2 T32）：Label Studio 任务、标注界面、图像副本、答案表。

    uv run python scripts/export_review_package.py --task relabel --n 300
    uv run python scripts/export_review_package.py --task prelabel_review --n 300

产物在 `artifacts/review_package/<task>/`，不入库，只在本机使用：

| 文件 | 用途 |
|---|---|
| `tasks.json` | 导入 Label Studio |
| `label_studio_config.xml` | 标注界面配置 |
| `images/`、`overlays/` | 图像副本（原图 / 掩码叠加图） |
| `answer_key.csv` | 仅 relabel：原标签。只给统计用，**不要**导入 Label Studio |
| `index.json` | 抽样参数、分层计数、第二专家名单、清单哈希 |
| `README.md` | 操作步骤 |

图像含客户线路信息。任务包留在本机内网，不上传到任何外部服务。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.application.evidence import overlay_mask
from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import ManifestRecord, load_manifest, sha256_file
from grid_ice_vision.data.review_package import (
    RELABEL_FIELDS,
    build_prelabel_tasks,
    build_relabel_tasks,
    local_files_url,
    pick_second_pass,
    prelabel_config_xml,
    relabel_config_xml,
)
from grid_ice_vision.data.sampling import stratified_select_test
from grid_ice_vision.data.transforms.common import _imread_unicode, imwrite_unicode


def _prelabel_pair_matches(detect: ManifestRecord, seg: ManifestRecord) -> bool:
    return (
        detect.path == seg.path
        and detect.camera_id == seg.camera_id
        and detect.site_id == seg.site_id
        and detect.weather_event_id == seg.weather_event_id
        and detect.split == seg.split
    )


TASKS = ("relabel", "prelabel_review")
README = """# 人工复核任务包：{task}

生成命令：`{command}`

## 操作步骤

1. 在本机安装并启动 Label Studio（Apache-2.0）。启动时把 `LOCAL_FILES_DOCUMENT_ROOT`
   指向本目录，任务里的图片地址才能解析：

   ```bash
   LOCAL_FILES_DOCUMENT_ROOT={out_dir} label-studio start
   ```

2. 新建项目，在标注界面设置里粘贴 `label_studio_config.xml` 的内容。
3. 在项目设置里允许访问本地文件。菜单名称随版本变化，以所用版本的文档为准。
4. 导入 `tasks.json`。
5. 分配标注。{assign}
6. 全部标完后导出为 JSON，交给回收脚本：

   ```bash
   uv run python scripts/import_review_results.py --task {task} --in <导出文件.json>
   ```

## 注意

- {note}
- 图像含客户线路信息。本目录只留在本机内网，不要上传到外部服务。
{extra}
"""

RELABEL_NOTES = {
    "assign": "`second_pass` 为 true 的任务要有第 2 位专家再标一遍，用来算专家间 κ。",
    "note": "任务是盲标：界面上不显示原标签。原标签在 `answer_key.csv`，只用于事后统计。",
    "extra": "## 填写口径\n\n"
    "- 拿不准就选 `uncertain`，不要猜。`uncertain` 不计入 κ，单独统计。\n"
    "- 画面里没有导线（或绝缘子）时选 `not_in_frame`，不要选 `no`。\n"
    "- 冰型选 `none` 表示「画面里看不到覆冰」。\n"
    "- 偏冰分布只在对应部件有覆冰时填写；部件不在画面里选 `uncertain`。\n"
    "- 难判的图把「这张图好不好判」选成 `hard`。\n",
}
PRELABEL_NOTES = {
    "assign": "每位标注员先看叠加图，再逐个核对矩形框：对的保留，错的手动改正，漏的补上。",
    "note": "掩码只给叠加图查看，不做像素级修改。掩码有问题时把结论选成 `needs_fix`，另行处理。",
    "extra": "## 填写口径\n\n"
    "- 框核对完选 `ok`（没改）或 `fixed`（改过）。把预标注的框全删掉也算一种修改。\n"
    "- 没有标注记录的图按未复核处理，不会进 mAP 评估。\n",
}


def _under_proj(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else paths.PROJ / path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_readme(out_dir: Path, task: str, argv: list[str]) -> None:
    notes = RELABEL_NOTES if task == "relabel" else PRELABEL_NOTES
    body = README.format(
        task=task,
        command="uv run python " + " ".join([_script_path(argv[0]), *argv[1:]]),
        out_dir=out_dir.as_posix(),
        **notes,
    )
    (out_dir / "README.md").write_text(body, encoding="utf-8")


def _script_path(argv0: str) -> str:
    """脚本路径统一写成 `scripts/<文件名>`。

    只用 `Path(argv0).name` 会丢掉 `scripts/` 前缀，复制出来的命令在仓根目录下跑不起来。
    写成 `docs/annotation_guide.md` §9.3 的形式：先出 `scripts/`，再跟文件名。
    """
    return f"scripts/{Path(argv0).name}"


def _copy_images(records: list[ManifestRecord], out_dir: Path, copy: bool) -> dict[str, str]:
    """给每张图定一个纯数字文件名，返回 image_id → 包内相对路径。"""
    names: dict[str, str] = {}
    for seq, r in enumerate(records, start=1):
        rel = f"images/{seq:04d}{Path(r.path).suffix.lower() or '.jpg'}"
        names[r.image_id] = rel
        if copy:
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(paths.scut_root() / r.path, out_dir / rel)
    return names


def _finish(
    out_dir: Path, task: str, tasks: list[dict[str, Any]], index: dict[str, Any], argv: list[str]
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "tasks.json", tasks)
    config = relabel_config_xml() if task == "relabel" else prelabel_config_xml()
    (out_dir / "label_studio_config.xml").write_text(config, encoding="utf-8")
    _write_json(out_dir / "index.json", {**index, "n_tasks": len(tasks)})
    _write_readme(out_dir, task, argv)
    print(f"[package] {task}：{len(tasks)} 个任务，写出 {paths.rel_posix(out_dir)}")
    for key, value in index.items():
        if key not in (
            "second_pass_ids",
            "manifest_sha256",
            "detect_manifest_sha256",
            "seg_manifest_sha256",
        ):
            print(f"[package]   {key}: {json.dumps(value, ensure_ascii=False)}")
    return 0


def export_relabel(args: argparse.Namespace) -> int:
    splits = _under_proj(args.splits)
    records = load_manifest(splits)
    selected = stratified_select_test(records, n_target=args.n, seed=args.seed)
    if not selected:
        print("[package] 清单的 test 划分里没有可用的图")
        return 1
    second = pick_second_pass(selected, args.second_pass_n, args.seed)
    out_dir = _under_proj(args.out) / "relabel"
    out_dir.mkdir(parents=True, exist_ok=True)

    names = _copy_images(selected, out_dir, not args.no_copy_images)
    tasks, answer_key = build_relabel_tasks(
        selected,
        image_url=lambda r: local_files_url(args.url_prefix, names[r.image_id]),
        second_pass_ids=second,
    )
    _write_csv(out_dir / "answer_key.csv", answer_key)

    pool = [r for r in records if r.split == "test" and not r.labels.get("noise_candidate")]
    strata = {
        str(cls): {
            "pool": int(sum(1 for r in pool if r.labels.get("ice_type") == cls)),
            "selected": int(sum(1 for r in selected if r.labels.get("ice_type") == cls)),
        }
        for cls in sorted({str(r.labels.get("ice_type")) for r in pool})
    }
    index = {
        "task": "relabel",
        "seed": args.seed,
        "n_requested": args.n,
        "n_selected": len(selected),
        "n_monitors": len({r.camera_id for r in selected}),
        "strata_by_ice_type": strata,
        "second_pass_n": len(second),
        "second_pass_ids": sorted(second),
        "fields": {k: list(v) for k, v in RELABEL_FIELDS.items()},
        "splits_file": paths.rel_posix(splits),
        "manifest_sha256": sha256_file(splits),
        "url_prefix": args.url_prefix,
        "images_copied": not args.no_copy_images,
    }
    return _finish(out_dir, "relabel", tasks, index, sys.argv[1:])


def _subset_coco(coco: dict[str, Any], n: int) -> dict[str, Any]:
    images = coco.get("images", [])[:n]
    keep = {int(im["id"]) for im in images}
    anns = [a for a in coco.get("annotations", []) if int(a["image_id"]) in keep]
    return {**coco, "images": images, "annotations": anns}


def export_prelabel(args: argparse.Namespace) -> int:
    records = load_manifest(_under_proj(args.detect_manifest))[: args.n]
    seg_records = load_manifest(_under_proj(args.seg_manifest))
    seg_by_id: dict[str, ManifestRecord] = {}
    for rec in seg_records:
        previous = seg_by_id.get(rec.image_id)
        if previous is not None and previous != rec:
            print("[package] 分割清单存在同图不同记录，拒绝生成叠加图")
            return 1
        seg_by_id[rec.image_id] = rec
    if not records:
        print("[package] 预标注清单为空，先跑 scripts/prelabel_scut.py")
        return 1
    for seq, rec in enumerate(records, start=1):
        seg = seg_by_id.get(rec.image_id)
        if (
            seg is None
            or not _prelabel_pair_matches(rec, seg)
        ):
            print(f"[package] 检测与分割清单第 {seq} 条不对应，拒绝生成任务包")
            return 1
    coco = _subset_coco(
        json.loads(_under_proj(args.coco).read_text(encoding="utf-8")), len(records)
    )
    out_dir = _under_proj(args.out) / "prelabel_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    names = _copy_images(records, out_dir, not args.no_copy_images)
    overlays = {r.image_id: f"overlays/{seq:04d}.jpg" for seq, r in enumerate(records, start=1)}
    if not args.no_copy_images:
        for r in records:
            mask_path = _under_proj(str(seg_by_id[r.image_id].labels.get("mask_path", "")))
            image = _read_image(r.path)
            full_frame = (0, 0, image.shape[1], image.shape[0])
            overlay = overlay_mask(image, _read_mask(mask_path), full_frame)
            imwrite_unicode(out_dir / overlays[r.image_id], overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    tasks = build_prelabel_tasks(
        coco,
        records,
        image_url=lambda r: local_files_url(args.url_prefix, names[r.image_id]),
        overlay_url=lambda r: local_files_url(args.url_prefix, overlays[r.image_id]),
    )
    index = {
        "task": "prelabel_review",
        "n_selected": len(records),
        "n_prelabel_boxes": len(coco.get("annotations", [])),
        "detect_manifest": paths.rel_posix(_under_proj(args.detect_manifest)),
        "detect_manifest_sha256": sha256_file(_under_proj(args.detect_manifest)),
        "seg_manifest": paths.rel_posix(_under_proj(args.seg_manifest)),
        "seg_manifest_sha256": sha256_file(_under_proj(args.seg_manifest)),
        "coco": paths.rel_posix(_under_proj(args.coco)),
        "coco_sha256": sha256_file(_under_proj(args.coco)),
        "url_prefix": args.url_prefix,
        "images_copied": not args.no_copy_images,
        "asset_labels": sorted({str(c["name"]) for c in coco.get("categories", [])}),
    }
    return _finish(out_dir, "prelabel_review", tasks, index, sys.argv[1:])


def _read_image(rel_path: str) -> np.ndarray:
    image = _imread_unicode(paths.scut_root() / rel_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"读不到图像：{rel_path}")
    return image


def _read_mask(mask_path: Path) -> np.ndarray:
    mask = _imread_unicode(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"预标注掩码不存在：{mask_path}")
    return mask[:, :, 0] if mask.ndim == 3 else mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="导出 Label Studio 人工复核任务包")
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--n", type=int, default=300, help="任务数上限")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--second-pass-n", type=int, default=30, help="relabel：由第 2 位专家重标的张数"
    )
    ap.add_argument("--out", default="artifacts/review_package")
    ap.add_argument(
        "--splits", default="data/splits/scut_monitor_v2.jsonl", help="relabel：抽样用的清单"
    )
    ap.add_argument("--detect-manifest", default="data/manifests/detect_scut_v2.jsonl")
    ap.add_argument("--seg-manifest", default="data/manifests/seg_scut_v2.jsonl")
    ap.add_argument("--coco", default="data/interim/scut_prelabel/annotations_prelabel.json")
    ap.add_argument(
        "--url-prefix",
        default="/data/local-files/?prefix=",
        help="任务里图片地址的前缀。缺省是 Label Studio 本地文件服务的写法",
    )
    ap.add_argument(
        "--no-copy-images",
        action="store_true",
        help="不复制图像。此时地址仍指向包内路径，适合自己挂文件服务的场景",
    )
    args = ap.parse_args(argv)
    if args.n < 1:
        ap.error("--n 必须大于 0")
    return export_relabel(args) if args.task == "relabel" else export_prelabel(args)


if __name__ == "__main__":
    raise SystemExit(main())
