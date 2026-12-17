"""评估覆冰类型图像+微气象融合模型，并在验证集拟合温度。"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import (
    configure_hf_mirror,
    configure_torch_cache,
    load_config,
)
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_fusion import (
    IceTypeFusionDataset,
    collate_fusion,
)
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.data.weather_features import (
    WeatherNormalizer,
    extract_weather_matrix,
)
from grid_ice_vision.evaluation.ice_type.metrics import compute_ice_type_metrics
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.calibrate import MultiClassTemperatureScaler
from grid_ice_vision.features.ice_type.fusion import (
    IceTypeFusionNet,
    IceTypeFusionTorchModel,
)
from grid_ice_vision.training.ice_type.fusion import (
    _atomic_write_bytes,
    atomic_write_json,
)


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else paths.PROJ / path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评估覆冰类型图像+微气象融合模型")
    parser.add_argument("--config", default="configs/train/ice_type_fusion.yaml")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--checkpoint", default=None, help="best.pt 路径，与 --model-dir 二选一")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser


def _resolve_checkpoint(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.checkpoint and args.model_dir:
        raise ValueError("--checkpoint 与 --model-dir 不能同时使用")
    if args.checkpoint:
        return _project_path(args.checkpoint)
    if args.model_dir:
        return _project_path(args.model_dir) / "best.pt"
    data_cfg = cfg.get("data", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    training_cfg = cfg.get("training", {}) or {}
    task = str(data_cfg.get("task", cfg.get("task", "current")))
    variant = str(model_cfg.get("variant", "concat"))
    base = _project_path(str(training_cfg.get("out_dir", "artifacts/ice_type_fusion")))
    return base / f"{task}_{variant}" / "best.pt"


def _build_dataset(
    records: list[Any],
    *,
    checkpoint: dict[str, Any],
    data_cfg: dict[str, Any],
    classes: tuple[str, ...],
) -> IceTypeFusionDataset:
    task = str(checkpoint.get("task", "current"))
    label_key = "target_ice_type" if task == "future" else "ice_type"
    exclude_noise = bool(data_cfg.get("exclude_noise_candidates", True))
    valid_records = [
        record
        for record in records
        if not (exclude_noise and bool(record.labels.get("noise_candidate", False)))
        and str(record.labels.get(label_key, "")) in classes
    ]
    if not valid_records:
        raise ValueError("当前 split 没有可用覆冰类型样本")
    values, mask = extract_weather_matrix(valid_records)
    normalizer = WeatherNormalizer.from_dict(checkpoint["weather_normalizer"])
    view_mode = str(checkpoint.get("view_mode", "full"))
    image_size = int(checkpoint.get("image_size", 224))
    roi_map = (
        load_monitor_roi_table(str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv")))
        if view_mode in ("roi", "dual")
        else {}
    )
    dataset = IceTypeFusionDataset(
        valid_records,
        root=data_cfg.get("root"),
        image_size=image_size,
        roi_size=int(data_cfg.get("roi_size", image_size)),
        pad_value=int(data_cfg.get("pad_value", 114)),
        view_mode=view_mode,  # type: ignore[arg-type]
        roi_map=roi_map,
        mask_mode=str(data_cfg.get("mask_mode", "none")),  # type: ignore[arg-type]
        train=False,
        exclude_noise_candidates=exclude_noise,
        weather_values=values,
        weather_mask=mask,
        normalizer=normalizer,
    )
    if len(dataset) != len(valid_records):
        raise ValueError("数据集过滤后的样本数与气象矩阵不一致")
    return dataset


@torch.no_grad()
def _collect_split(
    model: IceTypeFusionTorchModel,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[str]]]:
    model.eval()
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    groups: dict[str, list[str]] = {
        "bureau": [],
        "monitor_id": [],
        "year": [],
        "resolution": [],
    }
    for raw_batch in loader:
        batch = dict(raw_batch)
        for key in ("image", "label", "weather", "weather_mask", "roi_image"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        output = model(
            batch["image"],
            batch["weather"],
            batch["weather_mask"],
            batch.get("roi_image"),
        )
        logits.append(output.float().cpu().numpy().astype(np.float64))
        targets.append(batch["label"].cpu().numpy().astype(np.int64))
        for key, values in groups.items():
            values.extend(str(value) for value in batch.get(key, []))
    if not logits:
        raise ValueError("当前 split 为空，无法评估")
    return np.concatenate(logits, axis=0), np.concatenate(targets, axis=0), groups


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = load_config(_project_path(args.config))
    checkpoint_path = _resolve_checkpoint(args, cfg)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config_path = checkpoint_path.parent / "model_config.yaml"
    model_config = (
        yaml.safe_load(model_config_path.read_text(encoding="utf-8")) or {}
        if model_config_path.is_file()
        else {}
    )
    metadata = dict(checkpoint.get("metadata", {}) or {})
    data_cfg = dict(metadata.get("data", cfg.get("data", {})) or {})
    training_cfg = dict(metadata.get("training", cfg.get("training", {})) or {})
    classes = tuple(str(name) for name in checkpoint["classes"])
    task = str(checkpoint.get("task", "current"))
    variant = str(checkpoint["variant"])
    view_mode = str(checkpoint.get("view_mode", "full"))

    manifest_path = _project_path(str(checkpoint["manifest_path"]))
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    actual_manifest_sha = sha256_file(manifest_path)
    expected_manifest_sha = checkpoint.get("manifest_sha256")
    if expected_manifest_sha and actual_manifest_sha != expected_manifest_sha:
        raise ValueError("manifest SHA 与训练 checkpoint 不一致，拒绝评估")

    backbone_config = dict(
        checkpoint.get("backbone", checkpoint.get("backbone_config", model_config.get("backbone")))
    )
    image_size = int(checkpoint.get("image_size", backbone_config.get("image_size", 224)))
    provider = str(backbone_config.get("provider", "timm"))
    pool = str(backbone_config.get("pool", "token_mean"))
    backbone = IceTypeBackbone(
        str(backbone_config.get("name", "vit_small_patch14_dinov2.lvd142m")),
        provider=provider,  # type: ignore[arg-type]
        pretrained=False,
        allow_fallback=False,
        pool=pool,  # type: ignore[arg-type]
        image_size=image_size,
    )
    model = IceTypeFusionNet(
        backbone,
        variant=variant,  # type: ignore[arg-type]
        num_classes=len(classes),
        met_dim=int(checkpoint.get("met_dim", 32)),
        dropout=0.0,
        met_dropout=0.0,
        view_mode=view_mode,  # type: ignore[arg-type]
    )
    expected_feature_dim = int(checkpoint.get("feature_dim", model.visual_dim))
    if model.visual_dim != expected_feature_dim:
        raise ValueError("checkpoint 特征维数与当前骨干/视角不一致")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    runtime_device = torch.device(args.device)
    torch_model = IceTypeFusionTorchModel(model, temperature=1.0).to(runtime_device)

    batch_size = int(args.batch_size or training_cfg.get("batch_size", 32))
    num_workers = int(
        args.num_workers if args.num_workers is not None else training_cfg.get("num_workers", 0)
    )

    def make_loader(split: str) -> DataLoader[dict[str, Any]]:
        split_records = [record for record in records if record.split == split]
        dataset = _build_dataset(
            split_records, checkpoint=checkpoint, data_cfg=data_cfg, classes=classes
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fusion,
        )

    val_logits, val_targets, _ = _collect_split(torch_model, make_loader("val"), runtime_device)
    scaler = MultiClassTemperatureScaler().fit(val_logits, val_targets)
    if args.split == "val":
        eval_logits, eval_targets, eval_groups = val_logits, val_targets, _
    else:
        eval_logits, eval_targets, eval_groups = _collect_split(
            torch_model, make_loader("test"), runtime_device
        )
    probabilities = scaler.predict_proba(eval_logits)
    metrics = compute_ice_type_metrics(
        probabilities,
        eval_targets,
        class_names=classes,
        groups=eval_groups,
    )

    checkpoint["temperature"] = scaler.temperature
    checkpoint["temperature_scaler"] = {
        **scaler.to_dict(),
        "fit_split": "val",
        "n_calibration_samples": len(val_targets),
    }
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    _atomic_write_bytes(checkpoint_path, buffer.getvalue())

    report_id = f"ice_type_fusion_{task}_{variant}"
    report = {
        **metrics,
        "id": report_id,
        "task": task,
        "variant": variant,
        "split": args.split,
        "classes": list(classes),
        "model_dir": str(checkpoint_path.parent),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_manifest_sha,
        "csv_sha256": checkpoint.get("csv_sha256", {}),
        "weather_normalizer": checkpoint["weather_normalizer"],
        "temperature_scaling": checkpoint["temperature_scaler"],
        "calibration_fit_split": "val",
        "n_calibration_samples": len(val_targets),
        "evaluation_note": (
            "val 同时用于温度拟合与指标计算，指标为校准后验证集口径"
            if args.split == "val"
            else "温度仅在 val 拟合，test 复用同一温度"
        ),
    }
    out_path = (
        _project_path(args.out)
        if args.out
        else paths.PROJ / "artifacts" / "reports" / f"{report_id}_{args.split}.json"
    )
    atomic_write_json(out_path, report)
    print(
        f"[fusion-eval] {report_id} split={args.split} n={report['n_samples']} "
        f"Macro-F1={report['macro_f1']:.4f} ECE={report['ece']:.4f} "
        f"T={scaler.temperature:.4f}"
    )
    print(f"[fusion-eval] report={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
