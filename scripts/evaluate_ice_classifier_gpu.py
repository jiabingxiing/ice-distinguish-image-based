"""评估 GPU 覆冰分类模型，输出固定测试集指标与混淆矩阵。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache, load_config
from grid_ice_vision.data.datasets.ice_type import collate
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.data.shape_targets import SHAPE_TARGETS
from grid_ice_vision.evaluation.ice_type.visualization import render_confusion_heatmap
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.classifier import IceTypeLinearHead
from grid_ice_vision.features.ice_type.infer import IceTypeTorchModel
from grid_ice_vision.training.checkpoint import load_into
from train_ice_classifier_gpu import SamTargetedIceDataset, TargetedIceDataset


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="评估 GPU 覆冰分类模型")
    ap.add_argument("--config", default="configs/train/ice_classifier_gpu.yaml")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--tune-threshold", action="store_true", help="在 val 上选择二分类 Macro-F1 最优阈值"
    )
    ap.add_argument(
        "--tune-class-biases", action="store_true", help="在 val 上优化多分类 Macro-F1 的类别偏置"
    )
    ap.add_argument("--use-class-biases", action="store_true", help="测试时应用已保存的类别偏置")
    ap.add_argument("--sam-mode", choices=["original", "sam_crop", "sam_mask"], default=None)
    ap.add_argument("--sam-root", default="data/interim/sam_scut_sam31_20261211")
    ap.add_argument("--crop-padding", type=float, default=0.2)
    ap.add_argument("--sam-eligible", action="store_true", help="原图评估仅保留非空 SAM Mask 样本")
    ap.add_argument("--save-logits", action="store_true", help="保存按 image_id 对齐的评估 logits")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = paths.PROJ / model_dir
    mcfg = yaml.safe_load((model_dir / "model_config.yaml").read_text(encoding="utf-8")) or {}
    target = str(mcfg["target"])
    classes = tuple(str(v) for v in mcfg["classes"])
    if classes != SHAPE_TARGETS[target]:
        raise ValueError("模型类别与目标词表不一致")
    protocol = str(args.protocol or mcfg.get("protocol", "monitor_holdout"))
    data_cfg = cfg.get("data", {}) or {}
    manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    manifest_path = Path(str(data_cfg[manifest_key]))
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    sam_mode = str(args.sam_mode or mcfg.get("sam_mode", "original"))
    dataset_kwargs = {
        "target": target,
        "image_size": int(mcfg.get("image_size", 224)),
        "roi_size": int(mcfg.get("roi_size", 224)),
        "pad_value": int(mcfg.get("pad_value", 114)),
        "view_mode": "full",
        "train": False,
        "exclude_noise_candidates": bool(data_cfg.get("exclude_noise_candidates", True)),
    }
    if sam_mode == "original":
        ds = TargetedIceDataset([r for r in records if r.split == args.split], **dataset_kwargs)
        if args.sam_eligible:
            inventory_path = paths.PROJ / args.sam_root / "prelabel_inventory.jsonl"
            allowed = {
                str(json.loads(line)["image_id"])
                for line in inventory_path.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("status") == "ok"
                and int(json.loads(line).get("n_instances", 0)) > 0
            }
            ds.records = [r for r in ds.records if r.image_id in allowed]
    else:
        ds = SamTargetedIceDataset(
            [r for r in records if r.split == args.split],
            sam_mode=sam_mode,
            sam_root=paths.PROJ / args.sam_root,
            crop_padding=float(args.crop_padding),
            **dataset_kwargs,
        )
    if not ds.records:
        raise RuntimeError("评估集为空")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前进程未看到可用 GPU")
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        num_workers=int((cfg.get("training", {}) or {}).get("num_workers", 4)),
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    backbone = IceTypeBackbone(
        str(mcfg["backbone"]),
        provider=str(mcfg.get("provider", "timm")),  # type: ignore[arg-type]
        pretrained=False,
        allow_fallback=False,
        pool=str(mcfg.get("pool", "gap")),  # type: ignore[arg-type]
        image_size=int(mcfg.get("image_size", 224)) if "vit" in str(mcfg["backbone"]) else None,
    )
    head = IceTypeLinearHead(int(mcfg["feature_dim"]), len(classes), dropout=0.0)
    model = IceTypeTorchModel(backbone, head, view_mode="full", temperature=1.0)
    load_into(model, model_dir / "best.pt", strict=False, device=str(device))
    model.to(device).eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            out = model(img)
            logits.append(out.float().cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    logits_arr = np.concatenate(logits)
    y = np.concatenate(labels)
    if args.save_logits:
        logits_path = model_dir / f"logits_{protocol}_{args.split}.npz"
        tmp_path = logits_path.with_suffix(".npz.tmp")
        with tmp_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                image_ids=np.asarray([r.image_id for r in ds.records], dtype=str),
                labels=y.astype(np.int64),
                logits=logits_arr.astype(np.float32),
            )
        os.replace(tmp_path, logits_path)
    probs = torch.softmax(torch.from_numpy(logits_arr), dim=1).numpy()
    threshold_path = model_dir / "decision_threshold.json"
    threshold = 0.5
    if len(classes) == 2 and args.tune_threshold:
        if args.split != "val":
            raise ValueError("--tune-threshold 只能在 val 上使用")
        best = (-1.0, 0.5)
        for candidate in np.linspace(0.05, 0.95, 181):
            score = float(f1_score(y, probs[:, 1] >= candidate, average="macro", zero_division=0))
            if score > best[0]:
                best = (score, float(candidate))
        threshold = best[1]
        _atomic_json(
            threshold_path,
            {"threshold": threshold, "val_macro_f1": best[0], "protocol": protocol, "split": "val"},
        )
    elif len(classes) == 2 and threshold_path.exists():
        threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
    bias_path = model_dir / "class_biases.json"
    biases = np.zeros(len(classes), dtype=np.float64)
    if len(classes) > 2 and args.tune_class_biases:
        if args.split != "val":
            raise ValueError("--tune-class-biases 只能在 val 上使用")
        for _ in range(3):
            for class_idx in range(len(classes)):
                best = (-1.0, float(biases[class_idx]))
                for candidate in np.linspace(-0.5, 0.5, 21):
                    trial = biases.copy()
                    trial[class_idx] = candidate
                    score = float(
                        f1_score(
                            y, (logits_arr + trial).argmax(axis=1), average="macro", zero_division=0
                        )
                    )
                    if score > best[0]:
                        best = (score, float(candidate))
                biases[class_idx] = best[1]
        _atomic_json(
            bias_path,
            {"biases": biases.tolist(), "protocol": protocol, "split": "val"},
        )
    elif len(classes) > 2 and args.use_class_biases and bias_path.exists():
        biases = np.asarray(
            json.loads(bias_path.read_text(encoding="utf-8"))["biases"], dtype=np.float64
        )
    pred = (
        (probs[:, 1] >= threshold).astype(np.int64)
        if len(classes) == 2
        else (logits_arr + biases).argmax(axis=1)
    )
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    report: dict[str, Any] = {
        "target": target,
        "classes": list(classes),
        "protocol": protocol,
        "split": args.split,
        "n_samples": len(y),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class": {
            c: {
                "precision": float(cm[i, i] / max(cm[:, i].sum(), 1)),
                "recall": float(cm[i, i] / max(cm[i, :].sum(), 1)),
                "f1": float(2 * cm[i, i] / max(cm[i, :].sum() + cm[:, i].sum(), 1)),
                "support": int(cm[i, :].sum()),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "decision_threshold": threshold if len(classes) == 2 else None,
        "class_biases": biases.tolist() if len(classes) > 2 else None,
        "sam_mode": sam_mode,
        "sam_eligible": bool(args.sam_eligible or sam_mode != "original"),
        "model_dir": paths.rel_posix(model_dir),
        "manifest_sha256": sha256_file(manifest_path),
        "model_config": mcfg,
    }
    out_path = Path(args.out) if args.out else model_dir / f"eval_{protocol}_{args.split}.json"
    if not out_path.is_absolute():
        out_path = paths.PROJ / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(out_path, report)
    render_confusion_heatmap(
        cm,
        classes,
        model_dir / f"confusion_{protocol}_{args.split}.png",
        title=f"{target} | {protocol}/{args.split} (Macro-F1={report['macro_f1']:.3f})",
    )
    print(
        f"[eval] {target} {protocol}/{args.split} n={len(y)} "
        f"Macro-F1={report['macro_f1']:.4f} BAcc={report['balanced_accuracy']:.4f} "
        f"Acc={report['accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
