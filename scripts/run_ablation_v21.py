"""Stage 2 受控消融与多架构同口径基准评测脚本（v2.1 T07）。

同数据、同划分、同增强、同损失、同评估口径下完成两组受控对比：
1. 检测架构对标：
   - EXP-D1: `DetectionNet` (timm `mobilenetv4_conv_small` + FPN + `GFLHead`)
   - EXP-D2: `Ultralytics YOLO11n-Detect`
2. 分割架构消融与级联：
   - EXP-S1: `UNetLite` (`use_casp=False`)
   - EXP-S2: `UNetLite+CASP` (`CoordAtt + StripPooling`)
   - EXP-S_DL: `DeepLabV3PlusCASP` (DTL-IceNet 单跳连对照)
   - EXP-S3: `Ultralytics YOLO11n-Seg`
   - EXP-Cascade: `YOLO11n-Detect ROI -> UNetLite+CASP`

统一输出结构化报告 `artifacts/reports/perf_ablation_v21.json` 与
`docs/perf_ablation_v21_report.md`。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# HF 国内镜像证书过期时回退官方源，优先命中本地 artifacts/hf-cache
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from grid_ice_vision.common import paths  # noqa: E402
from grid_ice_vision.common.config import (  # noqa: E402
    configure_hf_mirror,
    configure_torch_cache,
)
from grid_ice_vision.common.constants import ASSET_CLASSES, SEG_CLASSES  # noqa: E402
from grid_ice_vision.data.datasets.segmentation import SegmentationDataset, collate  # noqa: E402
from grid_ice_vision.data.manifest import (  # noqa: E402
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    write_manifest,
)
from grid_ice_vision.data.transforms.common import _imread_unicode, load_image, load_mask  # noqa: E402
from grid_ice_vision.deployment.benchmark import latency_stats  # noqa: E402
from grid_ice_vision.evaluation.detection import (  # noqa: E402
    DEFAULT_IOU_THRESHOLDS,
    evaluate_detections,
)
from grid_ice_vision.evaluation.segmentation import boundary_f1, dice_binary, iou_binary  # noqa: E402
from grid_ice_vision.features.detection.infer import DetectorInferConfig, DetectorInferencer  # noqa: E402
from grid_ice_vision.features.detection.model import DetectionNet  # noqa: E402
from grid_ice_vision.features.detection.yolo_backend import (  # noqa: E402
    YoloDetectorBackend,
    YoloDetectorConfig,
)
from grid_ice_vision.features.ice.infer import IceSegInferencer, SegInferConfig  # noqa: E402
from grid_ice_vision.features.ice.model import DeepLabV3PlusCASP, UNetLite  # noqa: E402
from grid_ice_vision.features.ice.yolo_seg_backend import YoloSegBackend, YoloSegConfig  # noqa: E402
from grid_ice_vision.training.checkpoint import load_into  # noqa: E402
from grid_ice_vision.training.engine import TrainConfig, fit  # noqa: E402
from grid_ice_vision.training.steps import make_seg_step  # noqa: E402
from train_yolo import export_yolo_seg_dataset  # noqa: E402


def _resolve_img_mask_paths(r: ManifestRecord, default_root: Path) -> tuple[Path, Path | None]:
    img_p = default_root / r.path
    src_str = f"{r.labels.get('source', '')} {r.label_version or ''}".lower()
    if not img_p.exists() and "scut" in src_str:
        scut_p = paths.scut_root(must_exist=False) / r.path
        if scut_p.exists():
            img_p = scut_p
    m_rel = r.labels.get("mask_path")
    if not m_rel:
        return img_p, None
    m_p = default_root / str(m_rel)
    if not m_p.exists():
        m_p = paths.PROJ / str(m_rel)
    return img_p, m_p


def _evaluate_seg_slice(
    records: list[ManifestRecord],
    root: Path,
    predict_mask_fn: Callable[[np.ndarray], np.ndarray],
    *,
    ignore_index: int | None = 255,
    max_samples: int | None = None,
) -> dict[str, Any]:
    dices: dict[str, list[float]] = {c: [] for c in SEG_CLASSES}
    ious: dict[str, list[float]] = {c: [] for c in SEG_CLASSES}
    bf1_ice: list[float] = []
    bf1_all_fg: list[float] = []
    latencies: list[float] = []

    subset = records[:max_samples] if max_samples else records
    for r in subset:
        img_p, m_p = _resolve_img_mask_paths(r, root)
        if m_p is None or not img_p.exists() or not m_p.exists():
            continue
        img = _imread_unicode(img_p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        gt = load_mask(m_p)

        t0 = time.perf_counter()
        pm = predict_mask_fn(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)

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
        if gt_ice.any() or pr_ice.any():
            bf1_ice.append(boundary_f1(pr_ice, gt_ice, tolerance_px=2.0))

        gt_fg = (gt >= 1) & valid
        pr_fg = (pm >= 1) & valid
        if gt_fg.any() or pr_fg.any():
            bf1_all_fg.append(boundary_f1(pr_fg, gt_fg, tolerance_px=2.0))

    mean_dice = {k: round(float(np.mean(v)), 4) for k, v in dices.items() if v}
    mean_iou = {k: round(float(np.mean(v)), 4) for k, v in ious.items() if v}
    fg_cls = ("exposed_asset", "ice_accretion", "icicle_bridge")
    fg_dices = [mean_dice[c] for c in fg_cls if c in mean_dice]
    lat_arr = np.asarray(latencies) if latencies else np.zeros(1)
    return {
        "n_images": len(latencies),
        "dice_by_class": mean_dice,
        "iou_by_class": mean_iou,
        "dice_fg_mean": round(float(np.mean(fg_dices)), 4) if fg_dices else 0.0,
        "miou": round(float(np.mean(list(mean_iou.values()))), 4) if mean_iou else 0.0,
        "boundary_f1_ice": round(float(np.mean(bf1_ice)), 4) if bf1_ice else None,
        "boundary_f1_fg": round(float(np.mean(bf1_all_fg)), 4) if bf1_all_fg else None,
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "mean": round(float(lat_arr.mean()), 2),
        },
    }


def _evaluate_detectors(
    gfl_weights: Path,
    yolo_det_weights: Path,
    *,
    ttpla_manifest: Path,
    ttpla_raw: Path,
    ttpla_coco: Path,
    det_eval_limit: int | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    records = [r for r in load_manifest(ttpla_manifest) if r.split == "test"]
    if det_eval_limit:
        records = records[:det_eval_limit]

    coco = json.loads(ttpla_coco.read_text("utf-8"))
    id2name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    img2id = {im["file_name"]: im["id"] for im in coco.get("images", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in coco.get("annotations", []):
        cname = id2name.get(a["category_id"], "")
        if cname in ASSET_CLASSES:
            a["_cls"] = ASSET_CLASSES.index(cname)
            anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    gts: list[dict[str, np.ndarray]] = []
    imgs: list[np.ndarray] = []
    for r in records:
        imgs.append(load_image(ttpla_raw / r.path))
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

    probe_640x480 = np.full((480, 640, 3), 128, dtype=np.uint8)
    out: dict[str, Any] = {"n_test_images": len(records), "variants": {}}

    # EXP-D1: GFLHead（同口径逆 letterbox 原图评估，避免 3840x2160 切片越尺失真）
    if gfl_weights.exists():
        from grid_ice_vision.data.transforms.common import letterbox

        gfl_net = DetectionNet(backbone_name="mobilenetv4_conv_small", pretrained=False)
        load_into(gfl_net, gfl_weights, strict=False, device="cpu")
        gfl_net.eval()
        gfl_inf = DetectorInferencer(
            gfl_net,
            DetectorInferConfig(score_thr=0.05, nms_thr=0.50, tile=640, overlap=0.2),
            device="cpu",
        )
        preds_d1: list[dict[str, np.ndarray]] = []
        lat_d1: list[float] = []
        for im in imgs:
            ih, iw = im.shape[:2]
            sc_lb = 640.0 / max(ih, iw)
            nh_lb, nw_lb = round(ih * sc_lb), round(iw * sc_lb)
            pad_top, pad_left = (640 - nh_lb) // 2, (640 - nw_lb) // 2
            t0 = time.perf_counter()
            im_lb = letterbox(im, 640)
            bx, sc, lb = gfl_inf.predict_boxes(im_lb)
            lat_d1.append((time.perf_counter() - t0) * 1000.0)
            bx_np = bx.numpy().astype(np.float32).reshape(-1, 4)
            if bx_np.size:
                bx_np[:, [0, 2]] = (bx_np[:, [0, 2]] - pad_left) / sc_lb
                bx_np[:, [1, 3]] = (bx_np[:, [1, 3]] - pad_top) / sc_lb
            preds_d1.append(
                {
                    "boxes": bx_np,
                    "scores": sc.numpy().astype(np.float32).reshape(-1),
                    "labels": lb.numpy().astype(np.int64).reshape(-1),
                }
            )
        metrics_d1 = evaluate_detections(
            preds_d1,
            gts,
            n_classes=len(ASSET_CLASSES),
            iou_thresholds=DEFAULT_IOU_THRESHOLDS,
            class_names=ASSET_CLASSES,
        )
        bench_d1_480p = latency_stats(lambda: gfl_inf.predict_boxes(probe_640x480), 2, 15)
        smoke_ref_p = paths.PROJ / "artifacts" / "reports" / "detector_smoke_eval.json"
        smoke_ref = (
            json.loads(smoke_ref_p.read_text("utf-8"))["metrics"] if smoke_ref_p.exists() else {}
        )
        out["variants"]["EXP-D1_GFLHead"] = {
            "weights": paths.rel_posix(gfl_weights),
            "params_m": round(sum(p.numel() for p in gfl_net.parameters()) / 1e6, 3),
            "raw_eval_metrics": {k: round(float(v), 4) for k, v in metrics_d1.items()},
            "letterbox640_smoke_ref": {k: round(float(v), 4) for k, v in smoke_ref.items()},
            "raw_latency_ms": {
                "p50": round(float(np.percentile(lat_d1, 50)), 2),
                "p95": round(float(np.percentile(lat_d1, 95)), 2),
            },
            "latency_640x480_ms": bench_d1_480p,
        }

    # EXP-D2: Ultralytics YOLO11n-Detect
    if yolo_det_weights.exists():
        y_model = YOLO(str(yolo_det_weights))
        y_backend = YoloDetectorBackend(
            y_model,
            cfg=YoloDetectorConfig(score_thr=0.05, nms_thr=0.50, imgsz=512, device="cpu"),
            model_label=f"yolo:{yolo_det_weights.name}",
        )
        preds_d2: list[dict[str, np.ndarray]] = []
        lat_d2: list[float] = []
        for im in imgs:
            t0 = time.perf_counter()
            bx, sc, lb = y_backend.predict_boxes(im)
            lat_d2.append((time.perf_counter() - t0) * 1000.0)
            preds_d2.append(
                {
                    "boxes": bx.numpy().astype(np.float32).reshape(-1, 4),
                    "scores": sc.numpy().astype(np.float32).reshape(-1),
                    "labels": lb.numpy().astype(np.int64).reshape(-1),
                }
            )
        metrics_d2 = evaluate_detections(
            preds_d2,
            gts,
            n_classes=len(ASSET_CLASSES),
            iou_thresholds=DEFAULT_IOU_THRESHOLDS,
            class_names=ASSET_CLASSES,
        )
        bench_d2_480p = latency_stats(lambda: y_backend.predict_boxes(probe_640x480), 2, 15)
        n_params = round(sum(p.numel() for p in y_model.model.parameters()) / 1e6, 3)
        out["variants"]["EXP-D2_YOLO11n_Detect"] = {
            "weights": paths.rel_posix(yolo_det_weights),
            "params_m": n_params,
            "raw_eval_metrics": {k: round(float(v), 4) for k, v in metrics_d2.items()},
            "raw_latency_ms": {
                "p50": round(float(np.percentile(lat_d2, 50)), 2),
                "p95": round(float(np.percentile(lat_d2, 95)), 2),
            },
            "latency_640x480_ms": bench_d2_480p,
        }
    return out


def _select_balanced_records(
    all_records: list[ManifestRecord],
    *,
    max_ttpla_train: int,
    max_ttpla_val: int,
    max_ttpla_test: int | None,
) -> tuple[list[ManifestRecord], list[ManifestRecord], dict[str, list[ManifestRecord]]]:
    ttpla_tr = [r for r in all_records if r.split == "train" and not r.is_synthetic][
        :max_ttpla_train
    ]
    synth_tr = [r for r in all_records if r.split == "train" and r.is_synthetic]
    ttpla_va = [r for r in all_records if r.split == "val" and not r.is_synthetic][:max_ttpla_val]
    synth_va = [r for r in all_records if r.split == "val" and r.is_synthetic]
    ttpla_te = [r for r in all_records if r.split == "test" and not r.is_synthetic]
    if max_ttpla_test:
        ttpla_te = ttpla_te[:max_ttpla_test]

    train_recs = ttpla_tr + synth_tr
    val_recs = ttpla_va + synth_va
    assert_no_leakage(train_recs + val_recs + ttpla_te)

    slices = {
        "ttpla_real_test": ttpla_te,
        "synth_val_all": synth_va,
        "synth_lowres_thin": [r for r in synth_va if r.labels.get("slice") == "lowres_thin"],
        "synth_highres_std": [r for r in synth_va if r.labels.get("slice") == "highres_std"],
        "synth_wide_fov_thin": [r for r in synth_va if r.labels.get("slice") == "wide_fov_thin"],
    }
    return train_recs, val_recs, slices


def _make_cascade_predict_fn(
    det_backend: YoloDetectorBackend,
    seg_inferencer: IceSegInferencer,
) -> Callable[[np.ndarray], np.ndarray]:
    """真实先导级联：YOLO11n 检测资产 ROI（含 10% 外扩）→ 逐 ROI UNetLite+CASP 精分割合成。"""

    def _predict(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        bx, sc, lb = det_backend.predict_boxes(img)
        if bx.numel() == 0:
            return seg_inferencer.predict(img).mask

        # 优先保留导线/绝缘子候选框（最多前 4 个高置信目标），避免高塔空背景稀释
        cand: list[tuple[float, float, float, float]] = []
        for b, s, c in zip(bx.tolist(), sc.tolist(), lb.tolist(), strict=True):
            if float(s) < 0.12:
                continue
            if int(c) in (0, 1):
                cand.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        if not cand:
            top = bx[0].tolist()
            cand.append((float(top[0]), float(top[1]), float(top[2]), float(top[3])))

        full = np.zeros((h, w), dtype=np.uint8)
        for x1, y1, x2, y2 in cand[:4]:
            bw = max(16.0, x2 - x1)
            bh = max(16.0, y2 - y1)
            px1 = max(0, int(x1 - 0.08 * bw))
            py1 = max(0, int(y1 - 0.10 * bh))
            px2 = min(w, int(x2 + 0.08 * bw))
            py2 = min(h, int(y2 + 0.10 * bh))
            if px2 - px1 < 16 or py2 - py1 < 16:
                continue
            pred = seg_inferencer.predict(img, roi_bbox=(px1, py1, px2, py2))
            rx1, ry1, rx2, ry2 = pred.roi_bbox
            cur = full[ry1:ry2, rx1:rx2]
            full[ry1:ry2, rx1:rx2] = np.where(pred.mask > 0, pred.mask, cur)
        return full

    return _predict


def _write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = [
        "# Stage 2 受控性能寻优与消融对比报告（v2.1 T07）",
        "",
        f"> 生成时间：`{report['timestamp']}`  ",
        (
            f"> 同口径环境：`epochs={report['seg_config']['epochs']}`，"
            f"`imgsz={report['seg_config']['train_size']}`，"
            "损失 `SegmentationLoss(ignore_index=255)`，"
            "增强 `IceAugment(degrade_p=0.35, hsv_p=0.5, letterbox_p=0.25)`。"
        ),
        "",
        "## 1. 检测架构对标（EXP-D1 GFLHead vs EXP-D2 YOLO11n-Detect）",
        "",
        (
            "| 实验项 | 参数量 (M) | 原图 mAP@0.50 | mAP@0.5:0.95 "
            "| AP@0.50/conductor | AP@0.50/tower | 640×480 CPU P50 (ms) | 640×480 CPU P95 (ms) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in report.get("detection", {}).get("variants", {}).items():
        m = v["raw_eval_metrics"]
        lat = v["latency_640x480_ms"]
        lines.append(
            f"| `{name}` | {v['params_m']} | {m.get('mAP@0.50', 0):.4f} "
            f"| {m.get('mAP@0.5:0.95', 0):.4f} "
            f"| {m.get('AP@0.50/conductor', 0):.4f} | {m.get('AP@0.50/tower', 0):.4f} "
            f"| {lat.get('p50_ms', 0):.1f} | {lat.get('p95_ms', 0):.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. 分割多架构受控消融（同一划分 · 同口径像素评估）",
            "",
            (
                "| 实验项 | 参数量 (M) | TTPLA实景细导线 Dice | 合成全切片 mIoU "
                "| 合成全切片 Dice_fg | 低清极细切片 (≤480p) Dice_fg | 大视场极细切片 Dice_fg "
                "| 冰界 BF1 | 640×480 CPU P50 (ms) | 640×480 CPU P95 (ms) |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, v in report.get("segmentation", {}).get("variants", {}).items():
        sl = v["slices"]
        tt = sl.get("ttpla_real_test", {}).get("dice_by_class", {}).get("exposed_asset", 0.0)
        sa = sl.get("synth_val_all", {})
        lo = sl.get("synth_lowres_thin", {})
        wf = sl.get("synth_wide_fov_thin", {})
        lat = v["latency_640x480_ms"]
        bf1 = sa.get("boundary_f1_ice")
        bf1_s = f"{bf1:.4f}" if bf1 is not None else "N/A"
        lines.append(
            f"| `{name}` | {v['params_m']} | {tt:.4f} | {sa.get('miou', 0):.4f} "
            f"| {sa.get('dice_fg_mean', 0):.4f} "
            f"| {lo.get('dice_fg_mean', 0):.4f} | {wf.get('dice_fg_mean', 0):.4f} "
            f"| {bf1_s} | {lat.get('p50_ms', 0):.1f} | {lat.get('p95_ms', 0):.1f} |"
        )

    pareto_s = ", ".join(report.get("pareto_frontier", []))
    lines.extend(
        [
            "",
            "## 3. Pareto 前沿与推荐选型",
            "",
            f"- **Pareto 非支配前沿（精度 × CPU 速度）**：`{pareto_s}`",
            f"- **默认检测推荐**：`{report.get('recommendation', {}).get('detector')}`",
            f"- **默认分割推荐**：`{report.get('recommendation', {}).get('seg')}`",
            (
                "- **诚实边界说明**：TTPLA 测试集仅含 `exposed_asset (1)` 真值无覆冰标签；"
                "4 类合成评估与 SCUT 预标注一致性检查（`reviewed=false`）仅作算法消融参考，"
                "不可替代人工复核现场测试集精度。"
            ),
            "",
        ]
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2 检测+分割同口径消融实验")
    ap.add_argument("--seg-manifest", default="data/manifests/ablation_seg_v21.jsonl")
    ap.add_argument("--seg-root", default="data/processed/ablation_seg_v21")
    ap.add_argument("--ttpla-manifest", default="data/manifests/detect_v1.jsonl")
    ap.add_argument("--ttpla-raw", default="data/raw/ttpla")
    ap.add_argument("--ttpla-coco", default="data/processed/ttpla_coco/annotations.json")
    ap.add_argument("--gfl-weights", default="artifacts/detector/det-smoke-0.1.0/best.pt")
    ap.add_argument(
        "--yolo-det-weights", default="artifacts/yolo/ttpla_yolo11n_det/weights/best.pt"
    )
    ap.add_argument("--scut-prelabel-manifest", default="data/manifests/seg_scut_v2.jsonl")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--yolo-seg-epochs", type=int, default=6)
    ap.add_argument("--train-size", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-ttpla-train", type=int, default=160)
    ap.add_argument("--max-ttpla-val", type=int, default=40)
    ap.add_argument("--max-ttpla-test", type=int, default=None)
    ap.add_argument("--det-eval-limit", type=int, default=None)
    ap.add_argument("--skip-yolo-seg", action="store_true")
    ap.add_argument(
        "--reuse-trained",
        action="store_true",
        help="若目标权重 best.pt 已存在则直接复用评测，跳过重复训练",
    )
    ap.add_argument(
        "--train-only",
        default=None,
        help="仅训练指定 PyTorch 实验名（逗号分隔），训练完保存每轮权重即退出，防长时间连续IO",
    )
    ap.add_argument("--report-json", default="artifacts/reports/perf_ablation_v21.json")
    ap.add_argument("--report-md", default="docs/perf_ablation_v21_report.md")
    args = ap.parse_args(argv)

    train_only_set = (
        {x.strip() for x in args.train_only.split(",") if x.strip()} if args.train_only else None
    )

    configure_hf_mirror("https://huggingface.co")
    configure_torch_cache()
    seg_root = paths.PROJ / args.seg_root
    all_seg = load_manifest(paths.PROJ / args.seg_manifest)
    train_recs, val_recs, eval_slices = _select_balanced_records(
        all_seg,
        max_ttpla_train=args.max_ttpla_train,
        max_ttpla_val=args.max_ttpla_val,
        max_ttpla_test=args.max_ttpla_test,
    )

    scut_prelabel_p = paths.PROJ / args.scut_prelabel_manifest
    scut_prelabel_recs = load_manifest(scut_prelabel_p)[:80] if scut_prelabel_p.exists() else []

    # 1. 检测对标
    det_report: dict[str, Any] = {}
    if not train_only_set:
        det_report = _evaluate_detectors(
            paths.PROJ / args.gfl_weights,
            paths.PROJ / args.yolo_det_weights,
            ttpla_manifest=paths.PROJ / args.ttpla_manifest,
            ttpla_raw=paths.PROJ / args.ttpla_raw,
            ttpla_coco=paths.PROJ / args.ttpla_coco,
            det_eval_limit=args.det_eval_limit,
        )

    # 2. 分割消融（PyTorch 三组 + YOLO11n-Seg + Cascade）
    train_ds = SegmentationDataset(
        train_recs,
        seg_root,
        size=args.train_size,
        train=True,
        seed=42,
        hsv_p=0.5,
        degrade_p=0.35,
        letterbox_p=0.25,
    )
    val_ds = SegmentationDataset(val_recs, seg_root, size=args.train_size, train=False, seed=42)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate
    )
    step_fn = make_seg_step(ignore_index=255)
    probe_640x480 = np.full((480, 640, 3), 128, dtype=np.uint8)

    seg_specs: list[tuple[str, Callable[[bool], torch.nn.Module]]] = [
        (
            "EXP-S1_UNetLite_base",
            lambda pre: UNetLite(
                backbone_name="mobilenetv4_conv_small",
                pretrained=pre,
                decoder_channels=64,
                use_casp=False,
            ),
        ),
        (
            "EXP-S2_UNetLite_CASP",
            lambda pre: UNetLite(
                backbone_name="mobilenetv4_conv_small",
                pretrained=pre,
                decoder_channels=64,
                use_casp=True,
            ),
        ),
        (
            "EXP-S_DL_DeepLabV3Plus_CASP",
            lambda pre: DeepLabV3PlusCASP(
                backbone_name="mobilenetv4_conv_small",
                pretrained=pre,
                decoder_channels=64,
            ),
        ),
    ]

    seg_variants: dict[str, Any] = {}
    s2_inferencer: IceSegInferencer | None = None

    for exp_name, build_fn in seg_specs:
        if train_only_set is not None and exp_name not in train_only_set:
            continue
        best_ckpt = Path("artifacts/ablation_v21") / exp_name / "v1" / "best.pt"
        reuse = bool(args.reuse_trained and best_ckpt.exists() and train_only_set is None)
        print(f"[ablation] start {exp_name} (reuse={reuse})", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        model = build_fn(not reuse)
        if reuse:
            ck_meta = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            best_val = dict(ck_meta.get("metrics") or {})
            train_seconds = 0.0
        else:
            t_start = time.perf_counter()
            cfg = TrainConfig(
                epochs=args.epochs,
                lr=1e-3,
                weight_decay=1e-4,
                backbone_lr_mult=0.2,
                patience=max(args.epochs, 6),
                out_dir="artifacts/ablation_v21",
                task=exp_name,
                version="v1",
            )
            best_val = fit(
                model,
                train_loader,
                val_loader,
                step_fn,
                cfg,
                monitor="dice_fg",
                mode="max",
                device="cpu",
            )
            train_seconds = round(time.perf_counter() - t_start, 2)
        if train_only_set is not None:
            print(
                f"[ablation] train-only finished {exp_name} in {train_seconds}s -> {best_ckpt}",
                flush=True,
            )
            continue
        load_into(model, best_ckpt, strict=True, device="cpu")
        model.eval()
        print(f"[ablation] evaluating {exp_name} across slices...", flush=True)

        inf = IceSegInferencer(model, SegInferConfig(input_size=args.train_size), device="cpu")
        if exp_name == "EXP-S2_UNetLite_CASP":
            s2_inferencer = inf

        slice_res = {
            sname: _evaluate_seg_slice(srecs, seg_root, lambda im, f=inf: f.predict(im).mask)
            for sname, srecs in eval_slices.items()
            if srecs
        }
        if scut_prelabel_recs:
            slice_res["scut_unreviewed_prelabel_agreement"] = _evaluate_seg_slice(
                scut_prelabel_recs, seg_root, lambda im, f=inf: f.predict(im).mask
            )
        lat_480p = latency_stats(lambda f=inf: f.predict(probe_640x480), 2, 15)
        seg_variants[exp_name] = {
            "weights": paths.rel_posix(best_ckpt),
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
            "train_seconds": train_seconds,
            "best_val": {k: round(float(v), 4) for k, v in best_val.items()},
            "slices": slice_res,
            "latency_640x480_ms": lat_480p,
        }

    if train_only_set is not None:
        print(f"[ablation] train-only batch done: {sorted(train_only_set)}", flush=True)
        return 0

    # EXP-Cascade: 真实 YOLO11n 检测 ROI 裁剪 + UNetLite+CASP 精分割
    yolo_det_p = paths.PROJ / args.yolo_det_weights
    if s2_inferencer is not None and yolo_det_p.exists():
        print("[ablation] evaluating EXP-Cascade_YOLO_UNetLite_CASP...", flush=True)
        from ultralytics import YOLO

        cas_ym = YOLO(str(yolo_det_p))
        cas_det = YoloDetectorBackend(
            cas_ym,
            cfg=YoloDetectorConfig(score_thr=0.10, nms_thr=0.50, imgsz=512, device="cpu"),
            model_label="yolo11n_det_cascade",
        )
        cas_fn = _make_cascade_predict_fn(cas_det, s2_inferencer)
        cas_slices = {
            sname: _evaluate_seg_slice(srecs, seg_root, cas_fn)
            for sname, srecs in eval_slices.items()
            if srecs
        }
        cas_lat = latency_stats(lambda: cas_fn(probe_640x480), 2, 15)
        det_params = round(sum(p.numel() for p in cas_ym.model.parameters()) / 1e6, 3)
        det_rel = paths.rel_posix(yolo_det_p)
        seg_rel = seg_variants["EXP-S2_UNetLite_CASP"]["weights"]
        seg_variants["EXP-Cascade_YOLO_UNetLite_CASP"] = {
            "weights": f"{det_rel} + {seg_rel}",
            "params_m": round(
                det_params + float(seg_variants["EXP-S2_UNetLite_CASP"]["params_m"]), 3
            ),
            "train_seconds": 0.0,
            "slices": cas_slices,
            "latency_640x480_ms": cas_lat,
        }

    # EXP-S3: Ultralytics YOLO11n-Seg（使用完全同批 train + val 记录）
    if not args.skip_yolo_seg:
        from ultralytics import YOLO, settings

        yolo_out = paths.PROJ / "artifacts" / "yolo"
        pre_dir = yolo_out / "pretrained"
        pre_dir.mkdir(parents=True, exist_ok=True)
        settings.update(
            {"runs_dir": str(yolo_out.resolve()), "weights_dir": str(pre_dir.resolve())}
        )

        y_best = yolo_out / "ablation_yolo11n_seg" / "weights" / "best.pt"
        y_reuse = bool(args.reuse_trained and y_best.exists())
        print(f"[ablation] start EXP-S3_YOLO11n_Seg (reuse={y_reuse})", flush=True)
        if y_reuse:
            y_train_s = 0.0
        else:
            y_subset_manifest = paths.PROJ / "data" / "interim" / "_ablation_yolo_seg_subset.jsonl"
            write_manifest(
                train_recs + val_recs + eval_slices["ttpla_real_test"], y_subset_manifest
            )
            y_ds_dir = paths.PROJ / "data" / "interim" / "yolo_ablation_seg_v21"
            data_yaml = export_yolo_seg_dataset(
                load_manifest(y_subset_manifest), seg_root, y_ds_dir
            )

            t_y0 = time.perf_counter()
            ym = YOLO(str(pre_dir / "yolo11n-seg.pt"))
            ym.train(
                data=str(data_yaml),
                epochs=args.yolo_seg_epochs,
                imgsz=args.train_size,
                batch=args.batch_size,
                device="cpu",
                project=str(yolo_out.resolve()),
                name="ablation_yolo11n_seg",
                exist_ok=True,
                workers=0,
                warmup_epochs=1.0,
                cos_lr=True,
                close_mosaic=2,
                cache="ram",
                save_period=1,
                plots=False,
                verbose=True,
            )
            y_train_s = round(time.perf_counter() - t_y0, 2)
            if not y_best.exists():
                y_best = yolo_out / "ablation_yolo11n_seg" / "weights" / "last.pt"
        y_loaded = YOLO(str(y_best))
        yb = YoloSegBackend(
            y_loaded,
            cfg=YoloSegConfig(input_size=args.train_size, conf_thr=0.20, device="cpu"),
            model_label="yolo11n-seg",
        )
        y_slices = {
            sname: _evaluate_seg_slice(srecs, seg_root, lambda im, f=yb: f.predict(im).mask)
            for sname, srecs in eval_slices.items()
            if srecs
        }
        if scut_prelabel_recs:
            y_slices["scut_unreviewed_prelabel_agreement"] = _evaluate_seg_slice(
                scut_prelabel_recs, seg_root, lambda im, f=yb: f.predict(im).mask
            )
        y_lat = latency_stats(lambda f=yb: f.predict(probe_640x480), 2, 15)
        seg_variants["EXP-S3_YOLO11n_Seg"] = {
            "weights": paths.rel_posix(y_best),
            "params_m": round(sum(p.numel() for p in y_loaded.model.parameters()) / 1e6, 3),
            "train_seconds": y_train_s,
            "slices": y_slices,
            "latency_640x480_ms": y_lat,
        }

    # 计算 Pareto 前沿：最大化 synth_val_all.miou，最小化 latency_640x480_ms.p50_ms
    points = []
    for k, v in seg_variants.items():
        score = float(v["slices"].get("synth_val_all", {}).get("miou", 0.0))
        lat = float(v["latency_640x480_ms"]["p50_ms"])
        points.append((k, score, lat))
    pareto: list[str] = []
    for name, sc, lt in points:
        dominated = any(
            (n2 != name) and (sc2 >= sc and lt2 <= lt) and (sc2 > sc or lt2 < lt)
            for n2, sc2, lt2 in points
        )
        if not dominated:
            pareto.append(name)

    best_seg = max(
        seg_variants.items(),
        key=lambda kv: (
            0.4
            * float(
                kv[1]["slices"]
                .get("ttpla_real_test", {})
                .get("dice_by_class", {})
                .get("exposed_asset", 0.0)
            )
            + 0.6 * float(kv[1]["slices"].get("synth_val_all", {}).get("miou", 0.0))
        ),
    )[0]
    det_vars = det_report.get("variants", {})
    best_det = (
        max(
            det_vars.items(),
            key=lambda kv: float(kv[1]["raw_eval_metrics"].get("mAP@0.50", 0.0)),
        )[0]
        if det_vars
        else "unknown"
    )

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "dataset": {
            "seg_manifest": args.seg_manifest,
            "n_train": len(train_recs),
            "n_val": len(val_recs),
            "slices": {k: len(v) for k, v in eval_slices.items()},
        },
        "seg_config": {
            "epochs": args.epochs,
            "yolo_seg_epochs": args.yolo_seg_epochs,
            "train_size": args.train_size,
            "batch_size": args.batch_size,
            "loss": "SegmentationLoss(ignore_index=255)",
            "aug": "IceAugment(degrade_p=0.35, hsv_p=0.5, letterbox_p=0.25)",
        },
        "detection": det_report,
        "segmentation": {"variants": seg_variants},
        "pareto_frontier": pareto,
        "recommendation": {"detector": best_det, "seg": best_seg},
    }
    out_json = paths.PROJ / args.report_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown_report(report, paths.PROJ / args.report_md)
    print(
        json.dumps(
            {"report": args.report_json, "pareto": pareto, "rec": report["recommendation"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
