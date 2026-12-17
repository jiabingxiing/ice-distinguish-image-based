"""GPU 覆冰分类训练入口：冰型 / 导线覆冰有无 / 绝缘子覆冰有无。"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache, load_config
from grid_ice_vision.data.datasets.ice_type import IceTypeDataset, collate
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.data.shape_targets import NOT_APPLICABLE, SHAPE_TARGETS, shape_target_label
from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.classifier import IceTypeLinearHead
from grid_ice_vision.features.ice_type.infer import IceTypeTorchModel


class TargetedIceDataset(IceTypeDataset):
    """复用冰型图像预处理，按目标替换标签并过滤不适用样本。"""

    def __init__(self, records: list[Any], *, target: str, **kwargs: Any) -> None:
        self.target = target
        super().__init__(records, **kwargs)
        self.records = [r for r in self.records if shape_target_label(r, target) != NOT_APPLICABLE]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        item["label"] = torch.tensor(
            shape_target_label(self.records[idx], self.target), dtype=torch.long
        )
        return item


class SamTargetedIceDataset(TargetedIceDataset):
    """使用 SAM 前景 Mask 裁剪或去背景，标签与划分仍来自 canonical manifest。"""

    def __init__(
        self,
        records: list[Any],
        *,
        target: str,
        sam_mode: str,
        sam_root: str | Path,
        crop_padding: float = 0.2,
        **kwargs: Any,
    ) -> None:
        if sam_mode not in {"sam_crop", "sam_mask"}:
            raise ValueError(f"未知 sam_mode={sam_mode!r}")
        self.sam_mode = sam_mode
        self.sam_root = Path(sam_root)
        self.crop_padding = crop_padding
        inventory_path = self.sam_root / "prelabel_inventory.jsonl"
        self.sam_by_id: dict[str, dict[str, Any]] = {}
        for line in inventory_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("status") == "ok" and int(entry.get("n_instances", 0)) > 0:
                self.sam_by_id[str(entry["image_id"])] = entry
        super().__init__(records, target=target, **kwargs)
        self.records = [r for r in self.records if r.image_id in self.sam_by_id]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        entry = self.sam_by_id[record.image_id]
        if entry["rel_path"] != record.path or entry["source_sha256"] != record.sha256:
            raise ValueError(f"SAM 与原图身份不一致: {record.image_id}")
        img = load_image(self._resolve_path(record.path))
        height, width = img.shape[:2]
        mask = cv2.imread(str(self.sam_root / entry["foreground_mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (height, width):
            raise ValueError(f"SAM Mask 缺失或尺寸错误: {record.image_id}")
        foreground = mask > 0
        if not foreground.any():
            raise ValueError(f"SAM Mask 为空: {record.image_id}")
        if self.sam_mode == "sam_crop":
            x, y, w, h = cv2.boundingRect(foreground.astype(np.uint8))
            pad = round(max(w, h) * self.crop_padding)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(width, x + w + pad), min(height, y + h + pad)
            img = img[y1:y2, x1:x2]
        else:
            img = img.copy()
            img[~foreground] = int(self.pad_value)
        if self.aug is not None:
            img = self.aug(img)
        image = letterbox(img, self.image_size, pad_value=self.pad_value)
        return {
            "image": torch.from_numpy(to_chw(image)),
            "label": torch.tensor(shape_target_label(record, self.target), dtype=torch.long),
            "image_id": record.image_id,
            "monitor_id": record.camera_id,
            "bureau": str(record.labels.get("bureau", record.site_id)),
            "year": str(record.labels.get("ice_season", record.weather_event_id)),
            "resolution": f"{width}x{height}",
            "width": width,
            "height": height,
            "roi_available": False,
        }


def _device(value: str) -> torch.device:
    dev = torch.device(value)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前进程未看到可用 GPU")
    return dev


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _collect(
    model: IceTypeTorchModel,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(img)
        logits.append(out.float().cpu().numpy())
        targets.append(batch["label"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(targets)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU 覆冰分类训练")
    ap.add_argument("--config", default="configs/train/ice_classifier_gpu.yaml")
    ap.add_argument(
        "--target", required=True, choices=["ice_type", "line_icing", "insulator_icing"]
    )
    ap.add_argument("--protocol", choices=["monitor_holdout", "temporal_holdout"], default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--pool", choices=["gap", "cls", "token_mean", "cls+token_mean"], default=None)
    ap.add_argument("--unfreeze-last-stages", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--backbone-lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--amp", choices=["off", "bf16", "fp16", "auto"], default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sam-mode", choices=["original", "sam_crop", "sam_mask"], default="original")
    ap.add_argument("--sam-root", default="data/interim/sam_scut_sam31_20261211")
    ap.add_argument("--crop-padding", type=float, default=0.2)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()
    data_cfg = cfg.get("data", {}) or {}
    if args.image_size is not None:
        data_cfg["image_size"] = int(args.image_size)
    model_cfg = cfg.get("model", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    pool = str(args.pool or model_cfg.get("pool", "gap"))
    protocol = str(args.protocol or data_cfg.get("protocol", "monitor_holdout"))
    seed = int(args.seed if args.seed is not None else tr_cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device(str(args.device or tr_cfg.get("device", "cuda")))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    manifest_path = Path(str(data_cfg[manifest_key]))
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    classes = SHAPE_TARGETS[args.target]

    dataset_kwargs = {
        "target": args.target,
        "image_size": int(data_cfg.get("image_size", 224)),
        "roi_size": int(data_cfg.get("roi_size", 224)),
        "pad_value": int(data_cfg.get("pad_value", 114)),
        "view_mode": str(data_cfg.get("view_mode", "full")),
        "exclude_noise_candidates": bool(data_cfg.get("exclude_noise_candidates", True)),
    }
    dataset_cls = TargetedIceDataset if args.sam_mode == "original" else SamTargetedIceDataset
    sam_kwargs = (
        {}
        if args.sam_mode == "original"
        else {
            "sam_mode": args.sam_mode,
            "sam_root": paths.PROJ / args.sam_root,
            "crop_padding": float(args.crop_padding),
        }
    )
    ds_tr = dataset_cls(
        [r for r in records if r.split == "train"],
        train=True,
        allow_hflip=bool(data_cfg.get("allow_hflip", False)),
        seed=seed,
        **dataset_kwargs,
        **sam_kwargs,
    )
    ds_va = dataset_cls(
        [r for r in records if r.split == "val"],
        train=False,
        **dataset_kwargs,
        **sam_kwargs,
    )
    if not ds_tr.records or not ds_va.records:
        raise RuntimeError("训练集或验证集为空")

    batch_size = int(
        args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 32)
    )
    num_workers = int(
        args.num_workers if args.num_workers is not None else tr_cfg.get("num_workers", 4)
    )
    generator = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=max(batch_size, 32),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )

    backbone_name = str(args.backbone or model_cfg.get("backbone", "mobilenetv3_small_100"))
    backbone = IceTypeBackbone(
        backbone_name,
        provider=str(model_cfg.get("provider", "timm")),  # type: ignore[arg-type]
        pretrained=bool(model_cfg.get("pretrained", True)),
        allow_fallback=False,
        pool=pool,  # type: ignore[arg-type]
        image_size=int(data_cfg.get("image_size", 224)) if "vit" in backbone_name else None,
    )
    unfreeze = int(
        args.unfreeze_last_stages
        if args.unfreeze_last_stages is not None
        else tr_cfg.get("unfreeze_last_stages", 1)
    )
    trainable = backbone.unfreeze_last_stages(unfreeze)
    dropout = float(args.dropout if args.dropout is not None else tr_cfg.get("dropout", 0.2))
    head = IceTypeLinearHead(
        in_dim=backbone.feature_dim,
        num_classes=len(classes),
        dropout=dropout,
    )
    model = IceTypeTorchModel(backbone, head, view_mode="full", temperature=1.0).to(device)

    labels = np.asarray([shape_target_label(r, args.target) for r in ds_tr.records], dtype=np.int64)
    counts = np.bincount(labels, minlength=len(classes)).astype(np.float64)
    class_weights = torch.tensor(
        len(labels) / (len(classes) * np.maximum(counts, 1.0)), dtype=torch.float32, device=device
    )
    backbone_lr = float(
        args.backbone_lr if args.backbone_lr is not None else tr_cfg.get("backbone_lr", 1e-5)
    )
    head_lr = float(args.head_lr if args.head_lr is not None else tr_cfg.get("head_lr", 3e-4))
    weight_decay = float(
        args.weight_decay if args.weight_decay is not None else tr_cfg.get("weight_decay", 1e-4)
    )
    label_smoothing = float(
        args.label_smoothing
        if args.label_smoothing is not None
        else tr_cfg.get("label_smoothing", 0.0)
    )
    groups: list[dict[str, Any]] = []
    bb_params = [p for p in backbone.parameters() if p.requires_grad]
    if bb_params:
        groups.append({"params": bb_params, "lr": backbone_lr})
    groups.append({"params": head.parameters(), "lr": head_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    epochs = int(args.epochs if args.epochs is not None else tr_cfg.get("epochs", 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    patience = int(args.patience if args.patience is not None else tr_cfg.get("patience", 5))
    amp = str(args.amp or tr_cfg.get("amp", "bf16"))
    use_amp = device.type == "cuda" and amp in {"bf16", "fp16", "auto"}
    amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp == "fp16")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = paths.PROJ / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        for module in backbone.modules():
            if isinstance(module, torch.nn.BatchNorm2d) and not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()
        total_loss = 0.0
        seen = 0
        for batch in dl_tr:
            optimizer.zero_grad(set_to_none=True)
            img = batch["image"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(img)
                loss = F.cross_entropy(
                    logits,
                    target,
                    weight=class_weights,
                    label_smoothing=label_smoothing,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg.get("grad_clip", 5.0)))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * target.shape[0]
            seen += int(target.shape[0])
        scheduler.step()

        va_logits, va_y = _collect(model, dl_va, device, use_amp)
        va_pred = va_logits.argmax(axis=1)
        va_f1 = float(macro_f1(va_pred, va_y, len(classes)))
        va_bacc = float(balanced_accuracy(va_pred, va_y, len(classes)))
        row = {
            "epoch": epoch + 1,
            "train_loss": round(total_loss / max(seen, 1), 6),
            "val_macro_f1": round(va_f1, 6),
            "val_balanced_accuracy": round(va_bacc, 6),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(row)
        _atomic_json(out_dir / "history.json", history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _atomic_json(out_dir / "best_metrics.json", row)
            _atomic_torch_save(out_dir / "best.pt", {"state_dict": best_state, "metrics": row})
        if epoch + 1 - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError("训练未产出有效 checkpoint")
    _atomic_torch_save(
        out_dir / "best.pt", {"state_dict": best_state, "metrics": history[best_epoch - 1]}
    )
    _atomic_json(out_dir / "history.json", history)
    model_config = {
        "model_kind": "finetune_torch",
        "target": args.target,
        "classes": list(classes),
        "backbone": backbone.spec.name,
        "provider": str(model_cfg.get("provider", "timm")),
        "view_mode": "full",
        "pool": pool,
        "image_size": int(data_cfg.get("image_size", 224)),
        "roi_size": int(data_cfg.get("roi_size", 224)),
        "pad_value": int(data_cfg.get("pad_value", 114)),
        "feature_dim": backbone.feature_dim,
        "unfreeze_last_stages": unfreeze,
        "trainable_backbone_params": trainable,
        "protocol": protocol,
        "manifest_sha256": sha256_file(manifest_path),
        "seed": seed,
        "amp": amp if use_amp else "off",
        "batch_size": batch_size,
        "num_workers": num_workers,
        "epochs": epochs,
        "patience": patience,
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "class_weights": class_weights.detach().cpu().tolist(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "sam_mode": args.sam_mode,
        "sam_root": str(args.sam_root),
        "crop_padding": float(args.crop_padding),
        "n_train": len(ds_tr),
        "n_val": len(ds_va),
        "class_counts": {str(c): int(counts[i]) for i, c in enumerate(classes)},
    }
    (out_dir / "model_config.yaml").write_text(
        yaml.safe_dump(model_config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"out_dir": str(out_dir), "best_epoch": best_epoch, "val_macro_f1": best_f1}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
