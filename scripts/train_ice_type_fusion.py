"""训练覆冰类型图像与微气象融合模型。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import (
    config_hash,
    configure_hf_mirror,
    configure_torch_cache,
    load_config,
)
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_fusion import IceTypeFusionDataset
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.data.weather_features import (
    WeatherNormalizer,
    extract_weather_matrix,
)
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.training.ice_type.fusion import fit_fusion_model


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else paths.PROJ / path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练覆冰类型图像+微气象融合模型")
    parser.add_argument("--config", default="configs/train/ice_type_fusion.yaml")
    parser.add_argument("--task", choices=("current", "future"), default=None)
    parser.add_argument("--variant", choices=("concat", "film", "residual"), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument(
        "--pool", choices=("gap", "cls", "token_mean", "cls+token_mean"), default=None
    )
    parser.add_argument("--init-checkpoint", default=None, help="复用既有视觉骨干权重")
    parser.add_argument("--freeze-backbone", action="store_true", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config_path = _project_path(args.config)
    cfg = load_config(config_path)
    model_config_path = _project_path(
        str(cfg.get("model_config", "configs/model/ice_type_fusion.yaml"))
    )
    cfg = load_config(config_path, model_config_path)

    data_cfg = dict(cfg.get("data", {}) or {})
    training_cfg = dict(cfg.get("training", {}) or {})
    model_cfg = dict(cfg.get("model", {}) or {})
    task = args.task or str(data_cfg.get("task", cfg.get("task", "current")))
    if task not in ("current", "future"):
        raise ValueError(f"不支持的任务: {task!r}")
    variant = args.variant or str(model_cfg.get("variant", "concat"))
    if variant not in ("concat", "film", "residual"):
        raise ValueError(f"不支持的融合方式: {variant!r}")
    if variant == "residual" and args.init_checkpoint is None:
        raise ValueError("residual 融合必须提供 --init-checkpoint 以复用视觉分类头")

    if args.seed is not None:
        training_cfg["seed"] = args.seed
    if args.epochs is not None:
        training_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        training_cfg["batch_size"] = args.batch_size
    if args.freeze_backbone is not None:
        training_cfg["freeze_backbone"] = args.freeze_backbone
    image_size = args.image_size or int(data_cfg.get("image_size", 224))
    data_cfg["image_size"] = image_size
    model_cfg["image_size"] = image_size
    if args.pool is not None:
        model_cfg["pool"] = args.pool
    data_cfg["task"] = task
    model_cfg["variant"] = variant

    seed = int(training_cfg.get("seed", 42))
    torch.manual_seed(seed)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()
    cpu_threads = int(training_cfg.get("cpu_threads", 0))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)

    manifest_key = "future_manifest" if task == "future" else "manifest"
    default_manifest = (
        "data/manifests/scut_ice_type_future6h_v1.jsonl"
        if task == "future"
        else "data/manifests/scut_ice_type_met_v1.jsonl"
    )
    manifest_path = _project_path(str(data_cfg.get(manifest_key, default_manifest)))
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    train_records = [record for record in records if record.split == "train"]
    val_records = [record for record in records if record.split == "val"]
    if args.max_train_samples is not None:
        if args.max_train_samples < 1:
            raise ValueError("--max-train-samples 必须为正数")
        train_records = train_records[: args.max_train_samples]
    if args.max_val_samples is not None:
        if args.max_val_samples < 1:
            raise ValueError("--max-val-samples 必须为正数")
        val_records = val_records[: args.max_val_samples]
    if not train_records or not val_records:
        raise ValueError("训练集或验证集为空")

    train_values, train_mask = extract_weather_matrix(train_records)
    normalizer = WeatherNormalizer().fit(train_values, train_mask)
    view_mode = str(data_cfg.get("view_mode", "full"))
    if view_mode not in ("full", "roi", "dual"):
        raise ValueError(f"不支持的视角: {view_mode!r}")
    roi_map = (
        load_monitor_roi_table(str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv")))
        if view_mode in ("roi", "dual")
        else {}
    )
    dataset_kwargs: dict[str, Any] = {
        "root": data_cfg.get("root"),
        "image_size": image_size,
        "roi_size": int(data_cfg.get("roi_size", image_size)),
        "pad_value": int(data_cfg.get("pad_value", 114)),
        "view_mode": view_mode,
        "roi_map": roi_map,
        "mask_mode": str(data_cfg.get("mask_mode", "none")),
        "exclude_noise_candidates": bool(data_cfg.get("exclude_noise_candidates", True)),
        "seed": seed,
    }
    train_dataset = IceTypeFusionDataset(
        train_records,
        weather_values=train_values,
        weather_mask=train_mask,
        normalizer=normalizer,
        train=True,
        allow_hflip=bool(data_cfg.get("allow_hflip", False)),
        **dataset_kwargs,
    )
    val_values, val_mask = extract_weather_matrix(val_records)
    val_dataset = IceTypeFusionDataset(
        val_records,
        weather_values=val_values,
        weather_mask=val_mask,
        normalizer=normalizer,
        train=False,
        **dataset_kwargs,
    )

    init_checkpoint = _project_path(args.init_checkpoint) if args.init_checkpoint else None
    if init_checkpoint is not None and not init_checkpoint.is_file():
        raise FileNotFoundError(f"初始化 checkpoint 不存在: {init_checkpoint}")
    provider = str(model_cfg.get("provider", "timm"))
    pool = str(model_cfg.get("pool", "token_mean"))
    backbone = IceTypeBackbone(
        str(model_cfg.get("backbone", "vit_small_patch14_dinov2.lvd142m")),
        provider=provider,  # type: ignore[arg-type]
        pretrained=bool(model_cfg.get("pretrained", True)) and init_checkpoint is None,
        allow_fallback=bool(model_cfg.get("allow_fallback", False)),
        pool=pool,  # type: ignore[arg-type]
        image_size=image_size,
    )
    expected_dim = int(model_cfg.get("feature_dim", 384))
    if backbone.feature_dim != expected_dim:
        raise ValueError(
            f"骨干特征维数 {backbone.feature_dim} 与配置 feature_dim={expected_dim} 不一致"
        )
    if init_checkpoint is not None:
        init_payload = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        init_state = dict(init_payload.get("state_dict", init_payload))
        backbone_state = {
            key.removeprefix("backbone."): value
            for key, value in init_state.items()
            if key.startswith("backbone.")
        }
        if not backbone_state:
            raise ValueError(f"初始化 checkpoint 不含 backbone 权重: {init_checkpoint}")
        incompatible = backbone.load_state_dict(backbone_state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "初始化骨干权重不匹配: "
                f"missing={incompatible.missing_keys[:5]}, "
                f"unexpected={incompatible.unexpected_keys[:5]}"
            )
    init_head_state: dict[str, torch.Tensor] | None = None
    if variant == "residual":
        if init_checkpoint is None:
            raise ValueError("residual 融合缺少初始化 checkpoint")
        init_payload = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        init_state = dict(init_payload.get("state_dict", init_payload))
        try:
            init_head_state = {
                "weight": init_state["head.fc.weight"],
                "bias": init_state["head.fc.bias"],
            }
        except KeyError as exc:
            raise ValueError("初始化 checkpoint 缺少 head.fc 权重") from exc

    weather_csv = _project_path(str(data_cfg.get("weather_csv") or paths.scut_csv()))
    if not weather_csv.is_file():
        raise FileNotFoundError(f"气象 CSV 不存在，无法记录训练溯源: {weather_csv}")
    out_dir = _project_path(
        args.out_dir
        or str(
            Path(str(training_cfg.get("out_dir", "artifacts/ice_type_fusion")))
            / f"{task}_{variant}"
        )
    )
    metadata = {
        "config_path": str(config_path),
        "model_config_path": str(model_config_path),
        "config_sha256": config_hash(cfg),
        "command": list(sys.argv),
        "image_size": image_size,
        "data": data_cfg,
        "training": training_cfg,
        "model": model_cfg,
        "weather_csv": str(weather_csv),
        "n_train_records": len(train_records),
        "n_val_records": len(val_records),
        "n_train_samples": len(train_dataset),
        "n_val_samples": len(val_dataset),
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "normalizer_fit_split": "train",
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
        "init_checkpoint_sha256": sha256_file(init_checkpoint) if init_checkpoint else None,
    }
    result = fit_fusion_model(
        train_dataset,
        val_dataset,
        backbone=backbone,
        weather_normalizer=normalizer,
        variant=variant,  # type: ignore[arg-type]
        classes=tuple(str(name) for name in model_cfg.get("classes", ICE_TYPE_FOUR_CLASSES)),
        met_dim=int(model_cfg.get("met_dim", 32)),
        dropout=float(model_cfg.get("dropout", 0.5)),
        met_dropout=float(model_cfg.get("met_dropout", 0.1)),
        view_mode=view_mode,  # type: ignore[arg-type]
        batch_size=int(training_cfg.get("batch_size", 32)),
        val_batch_size=int(training_cfg.get("val_batch_size", 32)),
        num_workers=int(training_cfg.get("num_workers", 0)),
        epochs=int(training_cfg.get("epochs", 20)),
        backbone_lr=float(training_cfg.get("backbone_lr", 1e-6)),
        head_lr=float(training_cfg.get("head_lr", 1e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 0.01)),
        label_smoothing=float(training_cfg.get("label_smoothing", 0.1)),
        grad_clip=float(training_cfg.get("grad_clip", 5.0)),
        patience=int(training_cfg.get("patience", 8)),
        amp=str(training_cfg.get("amp", "bf16")),  # type: ignore[arg-type]
        device=str(args.device or training_cfg.get("device", "cuda")),
        seed=seed,
        unfreeze_last_stages=int(training_cfg.get("unfreeze_last_stages", 1)),
        freeze_backbone=bool(training_cfg.get("freeze_backbone", False)),
        image_size=image_size,
        out_dir=out_dir,
        task=task,  # type: ignore[arg-type]
        manifest_path=manifest_path,
        csv_paths=(weather_csv,),
        metadata=metadata,
        init_head_state=init_head_state,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
