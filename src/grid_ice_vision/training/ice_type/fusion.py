"""覆冰类型图像与微气象融合模型的训练、早停与原子产物写出。"""

from __future__ import annotations

import copy
import io
import json
import os
import random
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence, Sized
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type_fusion import collate_fusion
from grid_ice_vision.data.manifest import sha256_file
from grid_ice_vision.data.weather_features import WeatherNormalizer
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.fusion import (
    FusionVariant,
    IceTypeFusionNet,
    IceTypeFusionTorchModel,
    ViewMode,
)


def _atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """在同目录写临时文件，刷新后原子替换目标文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """以 UTF-8、缩进 JSON 原子写出报告或训练历史。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_yaml(path: str | Path, payload: Mapping[str, Any]) -> None:
    text = yaml.safe_dump(dict(payload), allow_unicode=True, sort_keys=False)
    _atomic_write_bytes(path, text.encode("utf-8"))


def _display_path(path: str | Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(paths.PROJ.resolve()).as_posix()
        except ValueError:
            return str(p)
    return p.as_posix()


def _keep_frozen_bn_eval(module: nn.Module) -> None:
    """冻结的 BatchNorm 保持 eval，避免小批次改变统计量。"""
    for submodule in module.modules():
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm) and not any(
            parameter.requires_grad for parameter in submodule.parameters()
        ):
            submodule.eval()


def _dataset_labels(dataset: Dataset[dict[str, Any]]) -> np.ndarray:
    labels = getattr(dataset, "label_values", None)
    if labels is None:
        raise ValueError("训练数据集必须暴露 label_values，避免为类别统计逐张读图")
    return np.asarray(labels, dtype=np.int64).reshape(-1)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for key in ("image", "label", "weather", "weather_mask", "roi_image"):
        value = batch.get(key)
        if isinstance(value, Tensor):
            batch[key] = value.to(device, non_blocking=True)
    return batch


def _autocast_context(device: torch.device, amp: str) -> tuple[Any, torch.dtype | None]:
    if amp == "off":
        return torch.autocast(device_type=device.type, enabled=False), None
    if amp == "bf16":
        return (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True),
            torch.bfloat16,
        )
    if amp == "fp16" and device.type == "cuda":
        return (
            torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True),
            torch.float16,
        )
    raise ValueError("amp 仅支持 off、bf16 或 CUDA fp16")


@torch.no_grad()
def _collect_logits(
    model: IceTypeFusionTorchModel,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    amp: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    autocast, _ = _autocast_context(device, amp)
    with autocast:
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            output = model(
                batch["image"],
                batch["weather"],
                batch["weather_mask"],
                batch.get("roi_image"),
            )
            logits.append(output.float().cpu().numpy().astype(np.float64))
            targets.append(batch["label"].cpu().numpy().astype(np.int64))
    if not logits:
        raise ValueError("验证集为空，无法收集 logits")
    return np.concatenate(logits, axis=0), np.concatenate(targets, axis=0)


def fit_fusion_model(
    train_dataset: Dataset[dict[str, Any]],
    val_dataset: Dataset[dict[str, Any]],
    *,
    backbone: IceTypeBackbone,
    weather_normalizer: WeatherNormalizer,
    variant: FusionVariant = "concat",
    classes: Sequence[str] = ICE_TYPE_FOUR_CLASSES,
    met_dim: int = 32,
    dropout: float = 0.5,
    met_dropout: float = 0.1,
    view_mode: ViewMode = "full",
    batch_size: int = 32,
    val_batch_size: int = 32,
    num_workers: int = 0,
    epochs: int = 20,
    backbone_lr: float = 1e-6,
    head_lr: float = 1e-4,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.1,
    grad_clip: float = 5.0,
    patience: int = 8,
    amp: Literal["off", "bf16", "fp16"] = "bf16",
    device: str = "cuda",
    seed: int = 42,
    unfreeze_last_stages: int = 1,
    freeze_backbone: bool = False,
    image_size: int | None = None,
    collate_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] = collate_fusion,
    out_dir: str | Path = "artifacts/ice_type_fusion",
    task: Literal["current", "future"] = "current",
    manifest_path: str | Path | None = None,
    csv_paths: Sequence[str | Path] = (),
    metadata: Mapping[str, Any] | None = None,
    init_head_state: Mapping[str, Tensor] | None = None,
) -> dict[str, Any]:
    """训练融合模型并以验证集 Macro-F1 早停，原子写出四个标准产物。

    气象标准化器由调用方仅用训练集拟合后传入；本函数只使用并保存它，
    不会接触验证集或测试集的气象统计量。
    """
    if not isinstance(train_dataset, Sized) or not isinstance(val_dataset, Sized):
        raise TypeError("训练集和验证集必须实现 __len__")
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("训练集和验证集都必须非空")
    if batch_size < 1 or val_batch_size < 1 or epochs < 1 or patience < 1:
        raise ValueError("batch_size、val_batch_size、epochs 和 patience 必须为正数")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing 必须位于 [0, 1)")
    if len(classes) < 1:
        raise ValueError("classes 不能为空")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    runtime_device = torch.device(device)
    if runtime_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前 PyTorch 环境不可用")
    if runtime_device.type not in ("cpu", "cuda"):
        raise ValueError(f"不支持的训练设备: {device}")

    if freeze_backbone:
        backbone.freeze_all()
        trainable_backbone_params = 0
    else:
        trainable_backbone_params = backbone.unfreeze_last_stages(unfreeze_last_stages)

    model = IceTypeFusionNet(
        backbone,
        variant=variant,
        num_classes=len(classes),
        met_dim=met_dim,
        dropout=dropout,
        met_dropout=met_dropout,
        view_mode=view_mode,
    ).to(runtime_device)
    if init_head_state is not None:
        if variant != "residual":
            raise ValueError("init_head_state 只用于 residual 融合")
        model.head.visual_head.load_state_dict(dict(init_head_state), strict=True)
        for parameter in model.head.visual_head.parameters():
            parameter.requires_grad_(False)
    train_labels = _dataset_labels(train_dataset)
    if np.any(train_labels < 0) or np.any(train_labels >= len(classes)):
        raise ValueError("训练标签超出 classes 范围")
    counts = np.bincount(train_labels, minlength=len(classes)).astype(np.float64)
    class_weights = np.zeros(len(classes), dtype=np.float32)
    present = counts > 0
    class_weights[present] = (len(train_labels) / (len(classes) * counts[present])).astype(
        np.float32
    )
    weight_tensor = torch.as_tensor(class_weights, device=runtime_device)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator,
        pin_memory=runtime_device.type == "cuda",
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=runtime_device.type == "cuda",
    )

    param_groups = backbone.stage_parameter_groups(backbone_lr, head_lr, head=model.head)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    torch_model = IceTypeFusionTorchModel(model, temperature=1.0).to(runtime_device)

    output_dir = Path(out_dir)
    if not output_dir.is_absolute():
        output_dir = paths.PROJ / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    backbone_config = {
        "name": backbone.spec.name,
        "provider": backbone.provider,
        "pretrained": bool(backbone.spec.pretrained),
        "pool": backbone.pool,
        "image_size": image_size,
        "feature_dim": int(backbone.feature_dim),
        "is_fallback": bool(backbone.spec.is_fallback),
    }
    csv_sha256 = {
        _display_path(path): sha256_file(path) for path in csv_paths if Path(path).is_file()
    }
    manifest_sha = sha256_file(manifest_path) if manifest_path is not None else None
    model_config: dict[str, Any] = {
        "model_kind": "ice_type_fusion_torch",
        "task": task,
        "variant": variant,
        "backbone": backbone_config,
        "image_size": image_size,
        "temperature": 1.0,
        "classes": list(classes),
        "view_mode": view_mode,
        "feature_dim": int(model.visual_dim),
        "met_dim": met_dim,
        "met_input_dim": 54,
        "dropout": dropout,
        "met_dropout": met_dropout,
        "backbone_config": backbone_config,
        "weather_normalizer": weather_normalizer.to_dict(),
        "manifest_path": _display_path(manifest_path) if manifest_path is not None else None,
        "manifest_sha256": manifest_sha,
        "csv_sha256": csv_sha256,
        "seed": seed,
        "freeze_backbone": freeze_backbone,
        "unfreeze_last_stages": unfreeze_last_stages,
        "trainable_backbone_params": trainable_backbone_params,
        "metadata": dict(metadata or {}),
        "init_head_loaded": init_head_state is not None,
    }

    history: list[dict[str, float | int]] = []
    best_state: dict[str, Tensor] | None = None
    best_metrics: dict[str, float | int] = {}
    best_score = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()

    initial_logits, initial_targets = _collect_logits(torch_model, val_loader, runtime_device, amp)
    initial_predictions = initial_logits.argmax(axis=1)
    initial_metrics = {
        "epoch": 0,
        "val_macro_f1": float(macro_f1(initial_predictions, initial_targets, len(classes))),
        "val_balanced_accuracy": float(
            balanced_accuracy(initial_predictions, initial_targets, len(classes))
        ),
        "val_accuracy": float((initial_predictions == initial_targets).mean()),
        "train_loss": 0.0,
    }
    best_score = float(initial_metrics["val_macro_f1"])
    best_metrics = initial_metrics
    best_state = copy.deepcopy(torch_model.model.state_dict())
    history.append(initial_metrics)

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        torch_model.train()
        _keep_frozen_bn_eval(backbone)
        total_loss = 0.0
        seen = 0
        autocast, _ = _autocast_context(runtime_device, amp)
        with autocast:
            for raw_batch in train_loader:
                batch = _move_batch(raw_batch, runtime_device)
                optimizer.zero_grad(set_to_none=True)
                logits = torch_model(
                    batch["image"],
                    batch["weather"],
                    batch["weather_mask"],
                    batch.get("roi_image"),
                )
                target = batch["label"]
                loss = F.cross_entropy(
                    logits,
                    target,
                    weight=weight_tensor,
                    label_smoothing=label_smoothing,
                )
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(torch_model.parameters(), grad_clip)
                optimizer.step()
                batch_count = int(target.shape[0])
                total_loss += float(loss.detach()) * batch_count
                seen += batch_count
        scheduler.step()

        val_logits, val_targets = _collect_logits(torch_model, val_loader, runtime_device, amp)
        val_predictions = val_logits.argmax(axis=1)
        val_macro_f1 = float(macro_f1(val_predictions, val_targets, len(classes)))
        val_balanced_accuracy = float(balanced_accuracy(val_predictions, val_targets, len(classes)))
        val_accuracy = float((val_predictions == val_targets).mean())
        train_loss = total_loss / max(seen, 1)
        if not np.isfinite([train_loss, val_macro_f1, val_balanced_accuracy]).all():
            raise RuntimeError(f"第 {epoch} 轮出现非有限损失或指标")

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "val_balanced_accuracy": round(val_balanced_accuracy, 6),
                "val_accuracy": round(val_accuracy, 6),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "seconds": round(time.perf_counter() - epoch_started, 3),
            }
        )
        improved = val_macro_f1 > best_score + 1e-12
        if improved:
            best_score = val_macro_f1
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in torch_model.model.state_dict().items()
            }
            best_metrics = {
                "epoch": epoch,
                "val_macro_f1": round(val_macro_f1, 6),
                "val_balanced_accuracy": round(val_balanced_accuracy, 6),
                "val_accuracy": round(val_accuracy, 6),
                "train_loss": round(train_loss, 6),
            }
            checkpoint = {
                "state_dict": best_state,
                "backbone_config": backbone_config,
                "backbone": backbone_config,
                "image_size": image_size,
                "temperature": 1.0,
                "variant": variant,
                "classes": list(classes),
                "view_mode": view_mode,
                "feature_dim": int(model.visual_dim),
                "met_dim": met_dim,
                "dropout": dropout,
                "met_dropout": met_dropout,
                "weather_normalizer": weather_normalizer.to_dict(),
                "manifest_path": model_config["manifest_path"],
                "manifest_sha256": manifest_sha,
                "csv_sha256": csv_sha256,
                "seed": seed,
                "best_epoch": best_epoch,
                "metrics": best_metrics,
                "task": task,
                "init_head_loaded": init_head_state is not None,
                "metadata": dict(metadata or {}),
            }
            buffer = io.BytesIO()
            torch.save(checkpoint, buffer)
            _atomic_write_bytes(output_dir / "best.pt", buffer.getvalue())
            atomic_write_json(output_dir / "best_metrics.json", best_metrics)
        else:
            stale_epochs += 1
        atomic_write_json(output_dir / "history.json", history)
        print(
            f"[fusion] epoch={epoch}/{epochs} loss={train_loss:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} best={best_score:.4f}"
        )
        if stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("训练未产生有效 checkpoint")
    if best_epoch == 0:
        checkpoint = {
            "state_dict": best_state,
            "backbone_config": backbone_config,
            "backbone": backbone_config,
            "image_size": image_size,
            "temperature": 1.0,
            "variant": variant,
            "classes": list(classes),
            "view_mode": view_mode,
            "feature_dim": int(model.visual_dim),
            "met_dim": met_dim,
            "dropout": dropout,
            "met_dropout": met_dropout,
            "weather_normalizer": weather_normalizer.to_dict(),
            "manifest_path": model_config["manifest_path"],
            "manifest_sha256": manifest_sha,
            "csv_sha256": csv_sha256,
            "seed": seed,
            "best_epoch": 0,
            "metrics": best_metrics,
            "task": task,
            "init_head_loaded": init_head_state is not None,
            "metadata": dict(metadata or {}),
        }
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        _atomic_write_bytes(output_dir / "best.pt", buffer.getvalue())
        atomic_write_json(output_dir / "best_metrics.json", best_metrics)
    model_config["best_epoch"] = best_epoch
    model_config["best_metrics"] = best_metrics
    model_config["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    _atomic_write_yaml(output_dir / "model_config.yaml", model_config)

    return {
        "out_dir": str(output_dir),
        "checkpoint": str(output_dir / "best.pt"),
        "best_epoch": best_epoch,
        "best": best_metrics,
        "history": history,
        "weather_normalizer": weather_normalizer.to_dict(),
        "elapsed_seconds": model_config["elapsed_seconds"],
    }
