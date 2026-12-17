"""使用选定 GPU 分类权重对 SCUT/NW_data 全量清单预测并保留真实标签。"""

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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache, load_config
from grid_ice_vision.data.datasets.ice_type import IceTypeDataset, collate
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.data.shape_targets import SHAPE_TARGETS, shape_target_label
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.classifier import IceTypeLinearHead
from grid_ice_vision.features.ice_type.infer import IceTypeTorchModel
from grid_ice_vision.training.checkpoint import load_into


def _atomic_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="全量 NW_data 覆冰分类预测")
    ap.add_argument("--config", default="configs/train/ice_classifier_gpu.yaml")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", default="data/manifests/scut_ice_type_v1.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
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
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path
    records = load_manifest(manifest_path)
    assert_no_leakage(records)

    dataset = IceTypeDataset(
        records,
        root=paths.scut_root(),
        image_size=int(mcfg.get("image_size", 224)),
        roi_size=int(mcfg.get("roi_size", 224)),
        pad_value=int(mcfg.get("pad_value", 114)),
        view_mode="full",
        train=False,
        exclude_noise_candidates=False,
    )
    if len(dataset) != len(records):
        raise RuntimeError("预测数据集意外过滤样本")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前进程未看到可用 GPU")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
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
        image_size=int(mcfg.get("image_size", 224)) if "vit" in str(mcfg["backbone"]) else None,
    )
    head = IceTypeLinearHead(int(mcfg["feature_dim"]), len(classes), dropout=0.0)
    model = IceTypeTorchModel(backbone, head, view_mode="full", temperature=1.0)
    load_into(model, model_dir / "best.pt", strict=False, device=str(device))
    model.to(device).eval()

    threshold = 0.5
    threshold_path = model_dir / "decision_threshold.json"
    if len(classes) == 2 and threshold_path.exists():
        threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
    biases = np.zeros(len(classes), dtype=np.float64)
    bias_path = model_dir / "class_biases.json"
    if len(classes) > 2 and bias_path.exists():
        biases = np.asarray(
            json.loads(bias_path.read_text(encoding="utf-8"))["biases"], dtype=np.float64
        )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = paths.PROJ / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    checkpoint_sha = sha256_file(model_dir / "best.pt")
    written = 0
    with tmp_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            logits = model(img).float().cpu().numpy()
            probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
            if len(classes) == 2:
                pred = (probs[:, 1] >= threshold).astype(np.int64)
            else:
                pred = (logits + biases).argmax(axis=1)
            for i, image_id in enumerate(batch["image_id"]):
                record = records[written]
                if record.image_id != image_id:
                    raise RuntimeError(f"预测与清单顺序不一致: {record.image_id} != {image_id}")
                true_label = shape_target_label(record, target)
                applicable = true_label != -1
                eligible = applicable and not bool(record.labels.get("noise_candidate", False))
                row = {
                    "rel_path": record.path,
                    "image_id": record.image_id,
                    "split": record.split,
                    "camera_id": record.camera_id,
                    "noise_candidate": bool(record.labels.get("noise_candidate", False)),
                    "true_label": true_label if applicable else None,
                    "true_label_name": classes[true_label] if applicable else None,
                    "pred_label": int(pred[i]),
                    "pred_label_name": classes[int(pred[i])],
                    "probabilities": [round(float(v), 6) for v in probs[i]],
                    "applicable": applicable,
                    "eligible": eligible,
                    "model_dir": paths.rel_posix(model_dir),
                    "checkpoint_sha256": checkpoint_sha,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
            if written % 500 == 0:
                print(f"[predict] {target} {written}/{len(records)}", flush=True)
    if written != len(records):
        raise RuntimeError(f"预测数量不完整: {written} != {len(records)}")
    os.replace(tmp_path, out_path)
    _atomic_json(
        out_path.with_suffix(".meta.json"),
        {
            "target": target,
            "classes": list(classes),
            "n_images": written,
            "model_dir": paths.rel_posix(model_dir),
            "checkpoint_sha256": checkpoint_sha,
            "manifest_sha256": sha256_file(manifest_path),
            "decision_threshold": threshold if len(classes) == 2 else None,
            "class_biases": biases.tolist() if len(classes) > 2 else None,
            "model_config": mcfg,
        },
    )
    print(f"[predict] {target} done: {written} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
