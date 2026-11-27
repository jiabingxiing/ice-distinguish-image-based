"""SCUT 留出测试集 YOLO + SAM2 联合预标注流水线（v2.1 Stage 1 T06）。

严格遵循项目契约与诚实边界：
1. 仅从 `data/splits/scut_monitor_v2.jsonl` 的 `test` split 分层抽取至少 300 张独立终端图像，
   保持原始 `site_id / camera_id / weather_event_id` 分组与零跨 split 泄漏；
2. 组合 Ultralytics YOLO 框检测（导线/杆塔）+ `configs/data/monitor_roi_v1.csv` 绝缘子 ROI
   先验框，驱动 SAM2 提取精细设备轮廓掩码，并在轮廓内部基于局部高光/低饱和/垂向结构分离
   `exposed_asset (1)` / `ice_accretion (2)` / `icicle_bridge (3)`；
3. 按计划 §6.2 对前景与冰层边界的 `3×3` 膨胀-腐蚀差集模糊边带自动标注 `255`（`ignore_border`）；
4. 所有输出严格标注 `"reviewed": false`、`annotator: "yolo_sam2_prelabel"`，等待人工复核，
   绝不伪造已复核标签。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))

from grid_ice_vision.common import paths  # noqa: E402
from grid_ice_vision.common.constants import ASSET_CLASSES  # noqa: E402
from grid_ice_vision.data.manifest import (  # noqa: E402
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    write_manifest,
)
from grid_ice_vision.data.transforms.common import (  # noqa: E402
    _imread_unicode,
    imwrite_unicode,
)
from grid_ice_vision.features.detection.yolo_backend import (  # noqa: E402
    YoloDetectorBackend,
    YoloDetectorConfig,
)


def _load_monitor_rois(csv_path: Path) -> dict[str, tuple[float, float, float, float, str]]:
    if not csv_path.exists():
        return {}
    out: dict[str, tuple[float, float, float, float, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["monitor_id"]] = (
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
                str(row.get("asset_type", "insulator")),
            )
    return out


def stratified_select_test(
    records: list[ManifestRecord], n_target: int = 300, seed: int = 42
) -> list[ManifestRecord]:
    """按 ice_type × camera_id 对 Monitor-Holdout test 分层抽样（去重噪图后优先覆盖更多终端）。"""
    pool = [r for r in records if r.split == "test" and not r.labels.get("noise_candidate")]
    if len(pool) <= n_target:
        return pool

    by_type: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in pool:
        by_type[str(r.labels.get("ice_type", "unknown"))].append(r)

    rng = np.random.default_rng(seed)
    selected: list[ManifestRecord] = []
    # 按各冰种真实占比分配配额，并轮询不同 monitor_id 确保终端多样性
    for _itype, items in sorted(by_type.items()):
        quota = max(1, round(n_target * len(items) / len(pool)))
        by_mon: dict[str, list[ManifestRecord]] = defaultdict(list)
        for item in items:
            by_mon[item.camera_id].append(item)
        mon_keys = list(by_mon.keys())
        rng.shuffle(mon_keys)
        for mk in mon_keys:
            rng.shuffle(by_mon[mk])
        picked = 0
        idx = 0
        while picked < quota and any(by_mon.values()):
            mk = mon_keys[idx % len(mon_keys)]
            idx += 1
            if by_mon[mk]:
                selected.append(by_mon[mk].pop())
                picked += 1

    if len(selected) > n_target:
        selected = selected[:n_target]
    elif len(selected) < n_target:
        chosen_ids = {r.image_id for r in selected}
        rem = [r for r in pool if r.image_id not in chosen_ids]
        selected.extend(rem[: n_target - len(selected)])
    return sorted(selected, key=lambda r: (r.camera_id, r.image_id))


def _grabcut_silhouette(img_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(img_bgr, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = np.zeros((h, w), dtype=bool)
    if int(fg.sum()) < 16:
        fg[y1:y2, x1:x2] = True
    return fg


def _refine_four_class_with_ignore_ring(
    img_bgr: np.ndarray,
    fg_mask: np.ndarray,
) -> np.ndarray:
    """从前景设备掩码拆出 4 类语义 + 3×3 膨胀腐蚀差集 `255` 模糊边界环。"""
    h, w = img_bgr.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    if not np.any(fg_mask):
        return out

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    sat = hsv[:, :, 1].astype(np.float32) / 255.0

    # 在设备内部按亮色低饱和先验拆分裸露设备(1)与附着冰(2)
    fg_vals = val[fg_mask]
    thr_v = float(np.percentile(fg_vals, 55)) if fg_vals.size else 0.55
    ice = fg_mask & (val >= max(thr_v, 0.42)) & (sat <= 0.48)
    exposed = fg_mask & (~ice)

    out[exposed] = 1
    out[ice] = 2

    # 细长垂向冰凌/桥接候选：冰层中细高连通结构归为 icicle_bridge(3)
    if int(ice.sum()) > 12:
        k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
        eroded = cv2.erode(ice.astype(np.uint8), k_vert, iterations=1)
        bridge = (eroded > 0) & (gray > 130)
        if int(bridge.sum()) >= 6:
            out[bridge] = 3

    # §6.2 规范：对掩码 3×3 膨胀-腐蚀差集中的低梯度/模糊边界像素标记 255 (ignore_border)
    k3 = np.ones((3, 3), dtype=np.uint8)
    fg_u8 = fg_mask.astype(np.uint8)
    ring = (cv2.dilate(fg_u8, k3, iterations=1) - cv2.erode(fg_u8, k3, iterations=1)) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_thr = float(np.percentile(grad[fg_mask], 65)) if fg_mask.any() else 20.0
    uncertain = ring & (grad <= max(grad_thr, 12.0))
    out[uncertain] = 255
    return out


def run_prelabel(
    *,
    splits_manifest: Path,
    yolo_weights: str,
    sam_weights: str,
    roi_csv: Path,
    out_dir: Path,
    detect_manifest_out: Path,
    seg_manifest_out: Path,
    preview_out: Path,
    n_target: int = 300,
    allow_grabcut_fallback: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    from ultralytics import SAM, YOLO, settings

    pretrained_dir = paths.PROJ / "artifacts" / "yolo" / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    settings.update(
        {
            "runs_dir": str((paths.PROJ / "artifacts" / "yolo").resolve()),
            "weights_dir": str(pretrained_dir.resolve()),
        }
    )
    if not Path(sam_weights).exists() and "/" not in sam_weights and "\\" not in sam_weights:
        sam_weights = str(pretrained_dir / sam_weights)

    records = load_manifest(splits_manifest)
    selected = stratified_select_test(records, n_target=n_target)
    scut_root = paths.scut_root(must_exist=True)
    rois = _load_monitor_rois(roi_csv)

    det_backend = YoloDetectorBackend(
        YOLO(yolo_weights),
        cfg=YoloDetectorConfig(score_thr=0.15, nms_thr=0.5, imgsz=640, device=device),
        model_label=f"yolo:{Path(yolo_weights).name}",
    )

    sam_model: Any | None = None
    sam_source = sam_weights
    try:
        sam_model = SAM(sam_weights)
    except Exception as exc:
        if not allow_grabcut_fallback:
            raise RuntimeError(f"SAM2 加载失败 ({sam_weights}): {exc}") from exc
        sam_source = f"grabcut_fallback({type(exc).__name__})"

    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    det_records: list[ManifestRecord] = []
    seg_records: list[ManifestRecord] = []
    preview_tiles: list[np.ndarray] = []

    ann_id = 1
    mask_sources: Counter[str] = Counter()
    box_counts: Counter[str] = Counter()
    ignore_pixel_ratios: list[float] = []

    for img_idx, r in enumerate(selected, start=1):
        img_path = scut_root / r.path
        img = _imread_unicode(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]

        # 1. YOLO 框提案 + 终端级绝缘子先验框补充
        assets = det_backend.predict(img)
        proposals: list[tuple[str, tuple[int, int, int, int], float]] = []
        for a in assets:
            x1, y1, x2, y2 = (round(v) for v in a.bbox)
            proposals.append((a.cls.value, (x1, y1, x2, y2), float(a.score)))

        roi = rois.get(r.camera_id)
        has_insulator = any(c == "insulator_string" for c, _, _ in proposals)
        if roi is not None and not has_insulator:
            rx1, ry1, rx2, ry2, _atype = roi
            proposals.append(
                (
                    "insulator_string",
                    (round(rx1 * w), round(ry1 * h), round(rx2 * w), round(ry2 * h)),
                    0.50,
                )
            )
        elif not proposals:
            proposals.append(
                (
                    "insulator_string",
                    (round(0.18 * w), round(0.12 * h), round(0.82 * w), round(0.88 * h)),
                    0.40,
                )
            )

        # 2. SAM2 提示分割（若离线不可用则明确回退至 GrabCut 并登记 provenance）
        fg_mask = np.zeros((h, w), dtype=bool)
        used_source = "sam2"
        sam_boxes = [[b[0], b[1], b[2], b[3]] for _c, b, _s in proposals]
        if sam_model is not None and sam_boxes:
            try:
                sam_res = sam_model.predict(img, bboxes=sam_boxes, device=device, verbose=False)
                if sam_res and getattr(sam_res[0], "masks", None) is not None:
                    m_arr = sam_res[0].masks.data.detach().cpu().numpy()
                    for m_i in m_arr:
                        if m_i.shape != (h, w):
                            m_i = cv2.resize(
                                m_i.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
                            )
                        fg_mask |= m_i > 0.5
            except Exception:
                used_source = "grabcut_fallback"

        if not np.any(fg_mask):
            used_source = "grabcut_fallback" if sam_model is not None else sam_source
            for _cls, box, _score in proposals:
                fg_mask |= _grabcut_silhouette(img, box)

        mask_sources[used_source] += 1
        sem_mask = _refine_four_class_with_ignore_ring(img, fg_mask)
        ignore_pixel_ratios.append(float((sem_mask == 255).mean()))

        mask_file = masks_dir / f"{r.image_id}_mask.png"
        imwrite_unicode(mask_file, sem_mask)

        # 3. 写入检测 COCO 与双清单（全部显式标 reviewed=false）
        coco_images.append({"id": img_idx, "file_name": Path(r.path).name, "width": w, "height": h})
        for cls_name, (bx1, by1, bx2, by2), sc in proposals:
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            box_counts[cls_name] += 1
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": ASSET_CLASSES.index(cls_name) + 1,
                    "bbox": [bx1, by1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "score": round(sc, 4),
                    "reviewed": False,
                }
            )
            ann_id += 1

        mask_rel = paths.rel_posix(mask_file)
        common_labels = {
            **r.labels,
            "source": "scut_monitor_v2",
            "reviewed": False,
            "prelabel_source": f"{det_backend.model_name}+{used_source}",
            "boxes_count": len(proposals),
        }
        if img_idx % 25 == 0 or img_idx == len(selected):
            print(
                f"[prelabel_scut] {img_idx}/{len(selected)} sources={dict(mask_sources)}",
                flush=True,
            )
        det_records.append(
            r.model_copy(
                update={
                    "annotator": "yolo_sam2_prelabel",
                    "reviewer": None,
                    "label_version": "scut_detect_v2_prelabel",
                    "labels": common_labels,
                }
            )
        )
        seg_records.append(
            r.model_copy(
                update={
                    "annotator": "yolo_sam2_prelabel",
                    "reviewer": None,
                    "label_version": "scut_seg_v2_prelabel",
                    "labels": {**common_labels, "mask_path": mask_rel},
                }
            )
        )

        if len(preview_tiles) < 24:
            vis = img.copy()
            overlay = np.zeros_like(vis)
            overlay[sem_mask == 1] = (40, 200, 40)
            overlay[sem_mask == 2] = (230, 180, 40)
            overlay[sem_mask == 3] = (40, 60, 230)
            overlay[sem_mask == 255] = (180, 180, 180)
            vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)
            for cls_name, (bx1, by1, bx2, by2), _sc in proposals:
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                cv2.putText(
                    vis,
                    cls_name[:4],
                    (bx1, max(12, by1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 255),
                    1,
                )
            preview_tiles.append(cv2.resize(vis, (240, 180), interpolation=cv2.INTER_AREA))

    assert_no_leakage(det_records)
    assert_no_leakage(seg_records)
    write_manifest(det_records, detect_manifest_out)
    write_manifest(seg_records, seg_manifest_out)

    coco_out = out_dir / "annotations_prelabel.json"
    coco_out.write_text(
        json.dumps(
            {
                "info": {"description": "SCUT prelabel draft (reviewed=false)", "reviewed": False},
                "images": coco_images,
                "annotations": coco_anns,
                "categories": [{"id": i + 1, "name": n} for i, n in enumerate(ASSET_CLASSES)],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if preview_tiles:
        cols = 6
        rows = (len(preview_tiles) + cols - 1) // cols
        blank = np.zeros_like(preview_tiles[0])
        while len(preview_tiles) < rows * cols:
            preview_tiles.append(blank)
        grid = np.vstack([np.hstack(preview_tiles[i * cols : (i + 1) * cols]) for i in range(rows)])
        imwrite_unicode(preview_out, grid)

    return {
        "n_images": len(det_records),
        "n_monitors": len({r.camera_id for r in det_records}),
        "reviewed": False,
        "sam_model": sam_source,
        "mask_sources": dict(mask_sources),
        "box_counts": dict(box_counts),
        "mean_ignore_border_ratio": round(float(np.mean(ignore_pixel_ratios)), 5)
        if ignore_pixel_ratios
        else 0.0,
        "detect_manifest": paths.rel_posix(detect_manifest_out),
        "seg_manifest": paths.rel_posix(seg_manifest_out),
        "coco_file": paths.rel_posix(coco_out),
        "preview": paths.rel_posix(preview_out),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SCUT 留出测试集 YOLO + SAM2 联合预标注")
    ap.add_argument("--splits", default="data/splits/scut_monitor_v2.jsonl")
    ap.add_argument("--yolo-weights", default="artifacts/yolo/ttpla_yolo11n_det/weights/best.pt")
    ap.add_argument("--sam-weights", default="sam2.1_t.pt")
    ap.add_argument("--roi-csv", default="configs/data/monitor_roi_v1.csv")
    ap.add_argument("--out-dir", default="data/interim/scut_prelabel")
    ap.add_argument("--detect-out", default="data/manifests/detect_scut_v2.jsonl")
    ap.add_argument("--seg-out", default="data/manifests/seg_scut_v2.jsonl")
    ap.add_argument("--preview", default="artifacts/reports/scut_prelabel_preview.png")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    summary = run_prelabel(
        splits_manifest=paths.PROJ / args.splits,
        yolo_weights=args.yolo_weights,
        sam_weights=args.sam_weights,
        roi_csv=paths.PROJ / args.roi_csv,
        out_dir=paths.PROJ / args.out_dir,
        detect_manifest_out=paths.PROJ / args.detect_out,
        seg_manifest_out=paths.PROJ / args.seg_out,
        preview_out=paths.PROJ / args.preview,
        n_target=args.n,
        device=args.device,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
