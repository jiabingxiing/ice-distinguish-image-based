"""Ultralytics YOLO 检测/分割寻优训练与同口径评估脚本（v2.1 Stage 1/2）。

功能：
1. 将项目 `manifest + COCO`（检测）或 `manifest + 4类掩码`（分割）无泄漏导出为 YOLO 格式；
2. 全程归口 `artifacts/yolo/`（禁止在仓库根生成 `runs/` 噪音目录）；
3. 训练后自动在 `val/test` 集上使用项目统一指标器（`evaluation/detection.py` /
   `evaluation/segmentation.py`）评估，确保与 `GFLHead` / `UNetLite(+CASP)` 100% 同口径对比。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import get, load_config
from grid_ice_vision.common.constants import ASSET_CLASSES, SEG_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord, assert_no_leakage, load_manifest
from grid_ice_vision.data.transforms.common import load_image, load_mask
from grid_ice_vision.evaluation.detection import DEFAULT_IOU_THRESHOLDS, evaluate_detections
from grid_ice_vision.evaluation.segmentation import boundary_f1, dice_binary, iou_binary


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_yolo_detect_dataset(
    records: list[ManifestRecord],
    root: Path,
    coco_file: Path,
    out_dir: Path,
) -> Path:
    """导出 YOLO Detect 数据集（保持原始 split，含零泄漏校验）。"""
    assert_no_leakage(records)
    coco = json.loads(coco_file.read_text("utf-8"))
    id2name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    img2id = {im["file_name"]: im["id"] for im in coco.get("images", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in coco.get("annotations", []):
        cname = id2name.get(a["category_id"], "")
        if cname in ASSET_CLASSES:
            a["_cls"] = ASSET_CLASSES.index(cname)
            anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    splits_present: set[str] = set()
    for r in records:
        src_img = root / r.path
        if not src_img.exists():
            continue
        splits_present.add(r.split)
        dst_img = out_dir / "images" / r.split / f"{r.image_id}{src_img.suffix.lower()}"
        _link_or_copy(src_img, dst_img)

        w, h = r.width, r.height
        if not w or not h:
            from PIL import Image

            with Image.open(src_img) as pil_im:
                w, h = pil_im.size

        img_id = img2id.get(Path(r.path).name)
        lines: list[str] = []
        if img_id is not None:
            for a in anns_by_img.get(int(img_id), []):
                x, y, bw, bh = [float(v) for v in a["bbox"]]
                if bw <= 1.0 or bh <= 1.0:
                    continue
                xc = min(max((x + bw * 0.5) / w, 0.0), 1.0)
                yc = min(max((y + bh * 0.5) / h, 0.0), 1.0)
                wn = min(max(bw / w, 0.0), 1.0)
                hn = min(max(bh / h, 0.0), 1.0)
                lines.append(f"{a['_cls']} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        lbl_path = out_dir / "labels" / r.split / f"{r.image_id}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if "val" in splits_present else "images/train",
        "names": dict(enumerate(ASSET_CLASSES)),
    }
    if "test" in splits_present:
        data_yaml["test"] = "images/test"

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def export_yolo_seg_dataset(
    records: list[ManifestRecord],
    root: Path,
    out_dir: Path,
) -> Path:
    """将 4 类语义掩码导出为 YOLO-Seg 多边形数据集（cls 0/1/2 对应前景 1/2/3）。"""
    assert_no_leakage(records)
    fg_names = list(SEG_CLASSES[1:])  # exposed_asset, ice_accretion, icicle_bridge
    splits_present: set[str] = set()

    for r in records:
        src_img = root / r.path
        mask_rel = r.labels.get("mask_path")
        if not src_img.exists() or not mask_rel:
            continue
        src_mask = root / str(mask_rel)
        if not src_mask.exists():
            continue
        splits_present.add(r.split)
        dst_img = out_dir / "images" / r.split / f"{r.image_id}{src_img.suffix.lower()}"
        _link_or_copy(src_img, dst_img)

        mask = load_mask(src_mask)
        h, w = mask.shape[:2]
        lines: list[str] = []
        for cls_val in (1, 2, 3):
            binary = (mask == cls_val).astype(np.uint8)
            if int(binary.sum()) < 4:
                continue
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            yolo_cid = cls_val - 1
            for cnt in contours:
                if cnt.shape[0] < 3 or cv2.contourArea(cnt) < 4.0:
                    continue
                pts = cnt.reshape(-1, 2)
                coords = " ".join(
                    f"{min(max(x / w, 0.0), 1.0):.6f} {min(max(y / h, 0.0), 1.0):.6f}"
                    for x, y in pts
                )
                lines.append(f"{yolo_cid} {coords}")

        lbl_path = out_dir / "labels" / r.split / f"{r.image_id}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if "val" in splits_present else "images/train",
        "names": dict(enumerate(fg_names)),
    }
    if "test" in splits_present:
        data_yaml["test"] = "images/test"

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def evaluate_yolo_detect(
    weights: Path,
    records: list[ManifestRecord],
    root: Path,
    coco_file: Path,
    *,
    imgsz: int = 640,
    score_thr: float = 0.05,
    nms_thr: float = 0.50,
    device: str = "cpu",
) -> dict[str, Any]:
    """用与 GFLHead 完全一致的 letterbox/原图口径及 `evaluate_detections` 计算 mAP。"""
    from ultralytics import YOLO

    from grid_ice_vision.features.detection.yolo_backend import (
        YoloDetectorBackend,
        YoloDetectorConfig,
    )

    coco = json.loads(coco_file.read_text("utf-8"))
    id2name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    img2id = {im["file_name"]: im["id"] for im in coco.get("images", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in coco.get("annotations", []):
        cname = id2name.get(a["category_id"], "")
        if cname in ASSET_CLASSES:
            a["_cls"] = ASSET_CLASSES.index(cname)
            anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    backend = YoloDetectorBackend(
        YOLO(str(weights)),
        cfg=YoloDetectorConfig(score_thr=score_thr, nms_thr=nms_thr, imgsz=imgsz, device=device),
        model_label=f"yolo:{weights.name}",
    )
    preds: list[dict[str, np.ndarray]] = []
    gts: list[dict[str, np.ndarray]] = []
    latencies: list[float] = []
    for r in records:
        img = load_image(root / r.path)
        t0 = time.perf_counter()
        boxes, scores, labels = backend.predict_boxes(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds.append(
            {
                "boxes": boxes.numpy().astype(np.float32).reshape(-1, 4),
                "scores": scores.numpy().astype(np.float32).reshape(-1),
                "labels": labels.numpy().astype(np.int64).reshape(-1),
            }
        )
        gt_b: list[list[float]] = []
        gt_l: list[int] = []
        iid = img2id.get(Path(r.path).name)
        if iid is not None:
            for a in anns_by_img.get(int(iid), []):
                x, y, bw, bh = [float(v) for v in a["bbox"]]
                gt_b.append([x, y, x + bw, y + bh])
                gt_l.append(int(a["_cls"]))
        gts.append(
            {
                "boxes": np.asarray(gt_b, dtype=np.float32).reshape(-1, 4),
                "labels": np.asarray(gt_l, dtype=np.int64).reshape(-1),
            }
        )

    metrics = evaluate_detections(
        preds,
        gts,
        n_classes=len(ASSET_CLASSES),
        iou_thresholds=DEFAULT_IOU_THRESHOLDS,
        class_names=ASSET_CLASSES,
    )
    arr = np.asarray(latencies) if latencies else np.zeros(1)
    return {
        "n_images": len(records),
        "metrics": metrics,
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "mean": round(float(arr.mean()), 2),
        },
    }


def evaluate_yolo_seg(
    weights: Path,
    records: list[ManifestRecord],
    root: Path,
    *,
    imgsz: int = 512,
    conf_thr: float = 0.25,
    device: str = "cpu",
    ignore_index: int | None = 255,
) -> dict[str, Any]:
    """用与 `UNetLite(+CASP)` 完全一致的 4 类掩码指标评估 YOLO-Seg。"""
    from ultralytics import YOLO

    from grid_ice_vision.features.ice.yolo_seg_backend import YoloSegBackend, YoloSegConfig

    backend = YoloSegBackend(
        YOLO(str(weights)),
        cfg=YoloSegConfig(input_size=imgsz, conf_thr=conf_thr, device=device),
        model_label=f"yolo_seg:{weights.name}",
    )
    dices: dict[str, list[float]] = {c: [] for c in SEG_CLASSES}
    ious: dict[str, list[float]] = {c: [] for c in SEG_CLASSES}
    bf1s: list[float] = []
    latencies: list[float] = []

    for r in records:
        mask_rel = r.labels.get("mask_path")
        if not mask_rel:
            continue
        img = load_image(root / r.path)
        gt = load_mask(root / str(mask_rel))
        t0 = time.perf_counter()
        pred = backend.predict(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pm = pred.mask
        if pm.shape != gt.shape:
            pm = cv2.resize(pm, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid = (gt != ignore_index) if ignore_index is not None else np.ones_like(gt, dtype=bool)

        for cid, cname in enumerate(SEG_CLASSES):
            gt_c = (gt == cid) & valid
            pr_c = (pm == cid) & valid
            if not gt_c.any() and not pr_c.any():
                continue
            dices[cname].append(dice_binary(pr_c, gt_c))
            ious[cname].append(iou_binary(pr_c, gt_c))

        gt_ice = ((gt == 2) | (gt == 3)) & valid
        pr_ice = ((pm == 2) | (pm == 3)) & valid
        bf1s.append(boundary_f1(pr_ice, gt_ice, tolerance_px=2.0))

    mean_dice = {k: round(float(np.mean(v)), 4) for k, v in dices.items() if v}
    mean_iou = {k: round(float(np.mean(v)), 4) for k, v in ious.items() if v}
    arr = np.asarray(latencies) if latencies else np.zeros(1)
    fg_cls = ("exposed_asset", "ice_accretion", "icicle_bridge")
    fg_scores = [mean_dice[c] for c in fg_cls if c in mean_dice]
    return {
        "n_images": len(bf1s),
        "dice_by_class": mean_dice,
        "iou_by_class": mean_iou,
        "dice_fg_mean": round(float(np.mean(fg_scores)), 4) if fg_scores else 0.0,
        "miou": round(float(np.mean(list(mean_iou.values()))), 4) if mean_iou else 0.0,
        "boundary_f1_ice": round(float(np.mean(bf1s)), 4) if bf1s else 0.0,
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "mean": round(float(arr.mean()), 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ultralytics YOLO 检测/分割寻优训练与同口径评估")
    ap.add_argument("--data", "--config", dest="config", default="configs/train/yolo_detect.yaml")
    ap.add_argument("--task", default=None, choices=["yolo_detect", "yolo_seg"])
    ap.add_argument("--model", default=None, help="预训练权重或模型名（如 yolo11n.pt）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    task = args.task or str(get(cfg, "task", "yolo_detect"))
    model_name = args.model or str(get(cfg, "model", "yolo11n.pt"))
    root = paths.PROJ / str(get(cfg, "data.root", "data/raw/ttpla"))
    manifest_p = paths.PROJ / str(get(cfg, "data.manifest"))
    dataset_dir = paths.PROJ / str(get(cfg, "data.dataset_dir", "data/interim/yolo_ds"))
    out_dir = paths.PROJ / str(get(cfg, "train.out_dir", "artifacts/yolo"))
    run_name = args.name or str(get(cfg, "train.name", "yolo_exp"))
    epochs = args.epochs if args.epochs is not None else int(get(cfg, "train.epochs", 5))
    imgsz = args.imgsz if args.imgsz is not None else int(get(cfg, "train.imgsz", 640))
    batch = args.batch if args.batch is not None else int(get(cfg, "train.batch", 8))
    device = args.device or str(get(cfg, "train.device", "cpu"))
    workers = int(get(cfg, "train.workers", 0))
    lr0 = float(get(cfg, "train.lr0", 0.01))
    warmup_epochs = float(get(cfg, "train.warmup_epochs", 1.0))
    cos_lr = bool(get(cfg, "train.cos_lr", True))
    close_mosaic = int(get(cfg, "train.close_mosaic", 2))
    cache_opt: Any = get(cfg, "train.cache", False)
    save_period = int(get(cfg, "train.save_period", 1))

    records = load_manifest(manifest_p)
    assert_no_leakage(records)

    from ultralytics import YOLO, settings

    pretrained_dir = out_dir / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    settings.update(
        {
            "runs_dir": str(out_dir.resolve()),
            "weights_dir": str(pretrained_dir.resolve()),
        }
    )
    resolved_model = Path(model_name)
    if not resolved_model.exists() and "/" not in model_name and "\\" not in model_name:
        resolved_model = pretrained_dir / model_name
    model_arg = str(resolved_model)

    if task == "yolo_detect":
        coco_p = paths.PROJ / str(get(cfg, "data.coco"))
        data_yaml = export_yolo_detect_dataset(records, root, coco_p, dataset_dir)
    else:
        data_yaml = export_yolo_seg_dataset(records, root, dataset_dir)

    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_pt = Path(args.weights) if args.weights else (run_dir / "weights" / "best.pt")

    if not args.eval_only:
        yolo = YOLO(model_arg)
        yolo.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(out_dir.resolve()),
            name=run_name,
            exist_ok=True,
            workers=workers,
            lr0=lr0,
            warmup_epochs=warmup_epochs,
            cos_lr=cos_lr,
            close_mosaic=close_mosaic,
            cache=cache_opt,
            save_period=save_period,
            plots=False,
            verbose=True,
        )
        if not best_pt.exists():
            best_pt = run_dir / "weights" / "last.pt"

    eval_records = [r for r in records if r.split == args.eval_split]
    if not eval_records:
        eval_records = [r for r in records if r.split == "val"]

    if task == "yolo_detect":
        coco_p = paths.PROJ / str(get(cfg, "data.coco"))
        eval_res = evaluate_yolo_detect(
            best_pt, eval_records, root, coco_p, imgsz=imgsz, device=device
        )
    else:
        eval_res = evaluate_yolo_seg(best_pt, eval_records, root, imgsz=imgsz, device=device)

    report = {
        "task": task,
        "model": model_name,
        "weights": paths.rel_posix(best_pt) if best_pt.is_relative_to(paths.PROJ) else str(best_pt),
        "split": args.eval_split,
        **eval_res,
    }
    report_path = run_dir / "eval_metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
