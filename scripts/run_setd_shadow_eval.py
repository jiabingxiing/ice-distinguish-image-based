"""Monitor-Holdout test 划分上的视觉-only vs residual 融合影子对照评估。

影子口径：双模型并行推理、互不影响、不参与训练、不改动任何模型产物。
同一 batch 图像分别送入现役视觉基线（logits + class_biases 后 softmax）与
residual 融合运行时（"有气象"与"无气象"两种前向），逐图写出对照 CSV，
并汇总三种口径（视觉、融合 T=1.0、融合校准 T=1.485894）的指标，供是否
替换现役模型的决策参考。不构成任何"可用于生产"的结论。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type import IceTypeDataset, collate
from grid_ice_vision.data.manifest import (
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
)
from grid_ice_vision.data.weather_features import extract_weather_matrix
from grid_ice_vision.deployment.ice_type_fusion_runtime import IceTypeFusionRuntime
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.classifier import IceTypeLinearHead
from grid_ice_vision.features.ice_type.infer import IceTypeTorchModel
from grid_ice_vision.training.checkpoint import load_into
from grid_ice_vision.training.ice_type.fusion import atomic_write_json

FUSION_CALIBRATION_TEMPERATURE = 1.485894
"""融合模型 test 报告的校准温度；仅用于第三种对照输出，不改 checkpoint。"""

CSV_COLUMNS: tuple[str, ...] = (
    "image_id",
    "rel_path",
    "camera_id",
    "true_label",
    "visual_pred",
    "visual_prob_max",
    "fusion_pred",
    "fusion_prob_max",
    "fusion_calibrated_pred",
    "fusion_calibrated_prob_max",
    "fusion_nomatch_visual",
    "weather_valid_count",
    "agree_visual_fusion",
)


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else paths.PROJ / path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shadow A/B eval: visual-only vs residual fusion on test split"
    )
    parser.add_argument(
        "--visual-model-dir",
        default="artifacts/ice_type/gpu/original_ice_type_vits384_s42",
    )
    parser.add_argument(
        "--fusion-checkpoint",
        default="artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/best.pt",
    )
    parser.add_argument("--manifest", default="data/manifests/scut_ice_type_met_v1.jsonl")
    parser.add_argument("--out-dir", default="data/interim/setd_shadow_eval_20261214")
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "val", "test"),
        help="which manifest split to evaluate (test is the shadow default)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--limit", type=int, default=None, help="only evaluate the first N test records"
    )
    return parser


def _load_class_biases(model_dir: Path) -> np.ndarray:
    """读取视觉基线部署用的 class_biases.json（与 predict 脚本同口径）。"""
    biases_path = model_dir / "class_biases.json"
    payload = json.loads(biases_path.read_text(encoding="utf-8"))
    raw = payload.get("biases", payload) if isinstance(payload, dict) else payload
    biases = np.asarray(raw, dtype=np.float64).reshape(-1)
    if biases.shape != (len(ICE_TYPE_FOUR_CLASSES),):
        raise ValueError(f"class_biases must have {len(ICE_TYPE_FOUR_CLASSES)} values: {payload!r}")
    return biases


def _load_visual_model(
    model_dir: Path, device: torch.device
) -> tuple[IceTypeTorchModel, int | None]:
    """按 predict 脚本的方式加载视觉基线 IceTypeTorchModel（温度 1.0）。"""
    best_path = model_dir / "best.pt"
    config_path = model_dir / "model_config.yaml"
    if not best_path.is_file():
        raise FileNotFoundError(f"visual best.pt not found: {best_path}")
    mcfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    backbone_name = str(mcfg.get("backbone") or "")
    if not backbone_name:
        raise ValueError(f"model_config.yaml has no backbone: {config_path}")
    image_size = int(mcfg.get("image_size", 384)) if "vit" in backbone_name else None
    backbone = IceTypeBackbone(
        backbone_name,
        provider=str(mcfg.get("provider", "timm")),  # type: ignore[arg-type]
        pretrained=False,
        allow_fallback=False,
        pool=str(mcfg.get("pool", "gap")),  # type: ignore[arg-type]
        image_size=image_size,
    )
    head = IceTypeLinearHead(
        int(mcfg.get("feature_dim", 384)), len(ICE_TYPE_FOUR_CLASSES), dropout=0.0
    )
    model = IceTypeTorchModel(backbone, head, view_mode="full", temperature=1.0)
    missing, unexpected = load_into(model, best_path, strict=False, device=str(device))
    if missing or unexpected:
        print(
            f"[shadow-eval] visual load_into: missing={len(missing)} unexpected={len(unexpected)}"
        )
    return model.to(device).eval(), image_size


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """按行做数值稳定的 softmax，支持温度缩放。"""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _metrics_block(
    targets: np.ndarray, preds: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """sklearn 现算：accuracy / bacc / macro-F1 / 逐类 PRF1 / 混淆矩阵（行=true）。"""
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0
    )
    per_class = {
        str(name): {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for name, p, r, f, s in zip(class_names, precision, recall, f1, support, strict=True)
    }
    matrix = confusion_matrix(targets, preds, labels=labels)
    return {
        "n_samples": int(targets.size),
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 4),
        "per_class": per_class,
        "confusion": {"matrix": matrix.tolist(), "class_names": list(class_names)},
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda but torch.cuda.is_available() is False")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    configure_hf_mirror("https://hf-mirror.com")
    configure_torch_cache()

    visual_dir = _project_path(args.visual_model_dir)
    fusion_path = _project_path(args.fusion_checkpoint)
    manifest_path = _project_path(args.manifest)
    out_dir = _project_path(args.out_dir)
    biases = _load_class_biases(visual_dir)

    records: list[ManifestRecord] = load_manifest(manifest_path)
    assert_no_leakage(records)
    test_records = [
        record
        for record in records
        if record.split == args.split
        and str(record.labels.get("ice_type", "")) in ICE_TYPE_FOUR_CLASSES
        and not bool(record.labels.get("noise_candidate", False))
    ]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        test_records = test_records[: args.limit]
    if not test_records:
        raise ValueError(f"no eligible {args.split} records after filtering")

    visual_model, visual_image_size = _load_visual_model(visual_dir, device)
    runtime = IceTypeFusionRuntime(fusion_path, device=str(device))
    if visual_image_size is None or visual_image_size != runtime.image_size:
        raise ValueError(
            f"image_size mismatch: visual={visual_image_size} fusion={runtime.image_size}"
        )

    # 气象特征按 test_records 顺序提取；数据集预期不丢样本，行数逐一对齐校验。
    values, mask = extract_weather_matrix(test_records)
    normalized = runtime.normalizer.transform(values, mask)  # (N, 27) float32
    mask_float = mask.astype(np.float32)
    dataset = IceTypeDataset(
        test_records,
        root=paths.scut_root(),
        image_size=visual_image_size,
        roi_size=224,
        pad_value=114,
        view_mode="full",
        train=False,
        exclude_noise_candidates=False,
    )
    if len(dataset) != len(test_records):
        raise ValueError(
            f"dataset kept {len(dataset)} of {len(test_records)} records; "
            "weather rows would misalign"
        )
    loader: DataLoader[dict[str, Any]] = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    n_total = len(dataset)
    targets = np.zeros(n_total, dtype=np.int64)
    visual_pred_idx = np.zeros(n_total, dtype=np.int64)
    fusion_pred_idx = np.zeros(n_total, dtype=np.int64)
    fusion_cal_pred_idx = np.zeros(n_total, dtype=np.int64)
    visual_pmax = np.zeros(n_total, dtype=np.float64)
    fusion_pmax = np.zeros(n_total, dtype=np.float64)
    fusion_cal_pmax = np.zeros(n_total, dtype=np.float64)
    nomatch_visual = np.zeros(n_total, dtype=bool)
    visual_logits_all = np.zeros((n_total, len(ICE_TYPE_FOUR_CLASSES)), dtype=np.float64)
    fusion_logits_all = np.zeros((n_total, len(ICE_TYPE_FOUR_CLASSES)), dtype=np.float64)
    fusion_zero_all = np.zeros((n_total, len(ICE_TYPE_FOUR_CLASSES)), dtype=np.float64)
    total_batches = (n_total + args.batch_size - 1) // args.batch_size

    row = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            images = batch["image"].to(device, non_blocking=True)
            batch_len = len(batch["image_id"])
            start, end = row, row + batch_len
            weather = torch.from_numpy(normalized[start:end]).to(device)
            weather_mask = torch.from_numpy(mask_float[start:end]).to(device)
            visual_logits = visual_model(images).float().cpu().numpy()
            fusion_logits = runtime.model(images, weather, weather_mask)
            fusion_logits = fusion_logits.float().cpu().numpy()
            # 无气象对照：零值 + 零掩码；residual 分支在零掩码下等价视觉 head，
            # 其 argmax 与视觉 argmax 的一致性作为两模型共享骨干的校验。
            fusion_logits_zero = (
                runtime.model(images, torch.zeros_like(weather), torch.zeros_like(weather_mask))
                .float()
                .cpu()
                .numpy()
            )

            visual_probs = _softmax(visual_logits + biases[None, :])
            fusion_probs = _softmax(fusion_logits)
            fusion_cal_probs = _softmax(fusion_logits, FUSION_CALIBRATION_TEMPERATURE)
            visual_logits_all[start:end] = visual_logits
            fusion_logits_all[start:end] = fusion_logits
            fusion_zero_all[start:end] = fusion_logits_zero

            for offset in range(batch_len):
                index = start + offset
                record = dataset.records[index]
                targets[index] = ICE_TYPE_FOUR_CLASSES.index(record.labels["ice_type"])
                v_pred = int(np.argmax(visual_probs[offset]))
                f_pred = int(np.argmax(fusion_probs[offset]))
                fc_pred = int(np.argmax(fusion_cal_probs[offset]))
                zero_pred = int(np.argmax(fusion_logits_zero[offset]))
                visual_pred_idx[index] = v_pred
                fusion_pred_idx[index] = f_pred
                fusion_cal_pred_idx[index] = fc_pred
                visual_pmax[index] = float(visual_probs[offset, v_pred])
                fusion_pmax[index] = float(fusion_probs[offset, f_pred])
                fusion_cal_pmax[index] = float(fusion_cal_probs[offset, fc_pred])
                nomatch_visual[index] = zero_pred != v_pred
            row = end
            if (batch_index + 1) % 10 == 0 or batch_index + 1 == total_batches:
                print(f"[shadow-eval] batch {batch_index + 1}/{total_batches}")
    if row != n_total:
        raise RuntimeError("dataloader covered fewer rows than the dataset")

    csv_rows: list[dict[str, Any]] = []
    for index, record in enumerate(dataset.records):
        csv_rows.append(
            {
                "image_id": record.image_id,
                "rel_path": str(record.path),
                "camera_id": record.camera_id,
                "true_label": record.labels["ice_type"],
                "visual_pred": ICE_TYPE_FOUR_CLASSES[visual_pred_idx[index]],
                "visual_prob_max": round(float(visual_pmax[index]), 6),
                "fusion_pred": ICE_TYPE_FOUR_CLASSES[fusion_pred_idx[index]],
                "fusion_prob_max": round(float(fusion_pmax[index]), 6),
                "fusion_calibrated_pred": ICE_TYPE_FOUR_CLASSES[fusion_cal_pred_idx[index]],
                "fusion_calibrated_prob_max": round(float(fusion_cal_pmax[index]), 6),
                "fusion_nomatch_visual": bool(nomatch_visual[index]),
                "weather_valid_count": int(mask[index].sum()),
                "agree_visual_fusion": bool(visual_pred_idx[index] == fusion_pred_idx[index]),
            }
        )

    visual_metrics = _metrics_block(targets, visual_pred_idx, ICE_TYPE_FOUR_CLASSES)
    fusion_metrics = _metrics_block(targets, fusion_pred_idx, ICE_TYPE_FOUR_CLASSES)
    fusion_cal_metrics = _metrics_block(targets, fusion_cal_pred_idx, ICE_TYPE_FOUR_CLASSES)
    visual_correct = visual_pred_idx == targets
    fusion_correct = fusion_pred_idx == targets
    improved = fusion_correct & ~visual_correct
    degraded = visual_correct & ~fusion_correct
    weather_valid = mask.sum(axis=1) > 0
    agree_rate = float((visual_pred_idx == fusion_pred_idx).mean())

    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": (
            "shadow A/B eval of visual-only vs residual fusion on Monitor-Holdout "
            "test; both models run read-only side by side; no production claim"
        ),
        "n": int(n_total),
        "limit": args.limit,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "visual_model_dir": str(visual_dir),
        "visual_checkpoint": str(visual_dir / "best.pt"),
        "visual_checkpoint_sha256": sha256_file(visual_dir / "best.pt"),
        "visual_class_biases": biases.tolist(),
        "fusion_checkpoint": str(fusion_path),
        "fusion_checkpoint_sha256": sha256_file(fusion_path),
        "fusion_temperature": runtime.temperature,
        "fusion_calibration_temperature": FUSION_CALIBRATION_TEMPERATURE,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "metrics_note": (
            "sklearn metrics: accuracy / balanced_accuracy / macro_f1 / per-class "
            "precision-recall-f1 (zero_division=0) / confusion matrix rows=true"
        ),
        "visual": visual_metrics,
        "fusion": fusion_metrics,
        "fusion_calibrated": fusion_cal_metrics,
        "agreement": {
            "visual_vs_fusion": round(agree_rate, 4),
            "fusion_nomatch_visual_rate": round(float(nomatch_visual.mean()), 4),
            "confusion_shifts": {
                "improved": int(improved.sum()),
                "improved_weather_valid": int((improved & weather_valid).sum()),
                "degraded": int(degraded.sum()),
                "degraded_weather_valid": int((degraded & weather_valid).sum()),
            },
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    summary_path = out_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    # 完整 logits 落盘，供离线做「同口径后处理」公平对比（类别偏置、温度等）。
    np.savez_compressed(
        out_dir / "logits.npz",
        visual_logits=visual_logits_all,
        fusion_logits=fusion_logits_all,
        fusion_zero_logits=fusion_zero_all,
        targets=targets,
        camera_ids=np.asarray([record.camera_id for record in dataset.records]),
        weather_valid=np.asarray(
            [int(np.count_nonzero(mask_float[index])) for index in range(n_total)],
            dtype=np.int64,
        ),
    )

    print(
        f"[shadow-eval] n={n_total} visual_MF1={visual_metrics['macro_f1']:.4f} "
        f"fusion_MF1={fusion_metrics['macro_f1']:.4f} "
        f"fusion_cal_MF1={fusion_cal_metrics['macro_f1']:.4f} "
        f"agree={agree_rate:.4f}"
    )
    print(f"[shadow-eval] predictions={csv_path}")
    print(f"[shadow-eval] summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
