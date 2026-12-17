"""SAM3.1 SCUT prelabeling with two single-GPU shard workers.

The source dataset is read-only. Every output is an unreviewed draft; SAM supplies
foreground masks while the existing heuristic splits exposed/ice/icicle classes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "src"))

from scripts.prelabel_scut import (  # noqa: E402
    _load_monitor_rois,
    _refine_four_class_with_ignore_ring,
)

from grid_ice_vision.common import paths  # noqa: E402
from grid_ice_vision.data.manifest import (  # noqa: E402
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
    write_manifest,
)
from grid_ice_vision.data.transforms.common import (  # noqa: E402
    _imread_unicode,
    imwrite_unicode,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SAM_CATEGORIES = (
    {"id": 1, "name": "insulator_string"},
    {"id": 2, "name": "ice_accretion"},
    {"id": 3, "name": "icicle_bridge"},
)


@dataclass(frozen=True)
class PrelabelItem:
    global_index: int
    rel_path: str
    image_id: str
    camera_id: str
    source_sha256: str
    record: ManifestRecord | None


def _load_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置必须是映射: {path}")
    return data


def _project_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJ / p


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.png")
    imwrite_unicode(tmp, image)
    os.replace(tmp, path)


def _append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    out: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # A crash can leave one truncated append; the image is retried.
    return out


def _camera_from_name(stem: str) -> str:
    match = re.match(r"^0*([A-Za-z]{2}\d{3,4})", stem)
    return match.group(1).upper() if match else "unknown"


def _enumerate_items(cfg: dict[str, Any]) -> list[PrelabelItem]:
    root = _project_path(cfg["data"]["source_root"])
    if not root.is_dir():
        raise FileNotFoundError(f"源目录不存在: {root}")
    records = load_manifest(_project_path(cfg["data"]["splits_manifest"]))
    by_path = {r.path: r for r in records}
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    items: list[PrelabelItem] = []
    for index, path in enumerate(files, start=1):
        rel = path.relative_to(root).as_posix()
        record = by_path.get(rel)
        items.append(
            PrelabelItem(
                global_index=index,
                rel_path=rel,
                image_id=record.image_id if record else path.stem,
                camera_id=record.camera_id if record else _camera_from_name(path.stem),
                source_sha256=record.sha256 if record and record.sha256 else sha256_file(path),
                record=record,
            )
        )
    return items


def _select_shard(
    items: list[PrelabelItem], shard_index: int, num_shards: int, sample_n: int
) -> list[PrelabelItem]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("shard_index/num_shards 非法")
    shards = [
        [item for item in items if (item.global_index - 1) % num_shards == index]
        for index in range(num_shards)
    ]
    if sample_n <= 0:
        return shards[shard_index]
    if sample_n > len(items):
        raise ValueError(f"sample_n={sample_n} 超过图片数 {len(items)}")
    base, remainder = divmod(sample_n, num_shards)
    result: list[PrelabelItem] = []
    for index, shard in enumerate(shards):
        count = base + (1 if index < remainder else 0)
        if count > len(shard):
            raise ValueError(f"sample_n={sample_n} 无法在 shard {index} 中分配 {count} 张")
        if index != shard_index:
            continue
        if count == 1:
            result = [shard[len(shard) // 2]]
        elif count > 1:
            indices = [i * (len(shard) - 1) // (count - 1) for i in range(count)]
            result = [shard[i] for i in indices]
    return result


def _mask_paths(out_root: Path, rel_path: str) -> tuple[Path, Path]:
    rel = Path(rel_path).with_suffix("")
    fg = out_root / "foreground_masks" / rel.parent / f"{rel.name}_fg.png"
    semantic = out_root / "semantic_masks" / rel.parent / f"{rel.name}_mask.png"
    return fg, semantic


def _normalized_box(
    raw: tuple[float, float, float, float], width: int, height: int
) -> tuple[list[float], list[int]]:
    x1, y1, x2, y2 = raw
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        raise ValueError("ROI 框面积为 0")
    center_box = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    pixel_box = [
        round(x1 * (width - 1)),
        round(y1 * (height - 1)),
        round(x2 * (width - 1)),
        round(y2 * (height - 1)),
    ]
    return center_box, pixel_box


def _polygon(mask: np.ndarray) -> list[float]:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 4:
        return []
    return [round(float(v), 2) for v in contour.reshape(-1)]


def _extract_instances(
    state: dict[str, Any],
    *,
    prompt_source: str,
    prompt: str,
    mask_threshold: float,
    limit: int,
) -> list[dict[str, Any]]:
    masks = state.get("masks")
    scores = state.get("scores")
    if masks is None or scores is None or len(masks) == 0:
        return []
    mask_arr = masks.detach().float().cpu().numpy() > mask_threshold
    if mask_arr.ndim == 4 and mask_arr.shape[1] == 1:
        mask_arr = mask_arr[:, 0]
    score_arr = scores.detach().float().cpu().numpy()
    order = np.argsort(score_arr)[::-1]
    out: list[dict[str, Any]] = []
    for idx in order:
        if len(out) >= limit:
            break
        mask = mask_arr[int(idx)]
        if not mask.any():
            continue
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        category = "ice_accretion" if "ice" in prompt.lower() else "insulator_string"
        out.append(
            {
                "mask": mask,
                "bbox_xyxy": [x, y, x + w, y + h],
                "score": round(float(score_arr[int(idx)]), 6),
                "prompt_source": prompt_source,
                "prompt": prompt,
                "category": category,
            }
        )
    return out


class Sam31Predictor:
    """Lazy wrapper around the official SAM3.1 image model."""

    def __init__(self, cfg: dict[str, Any], device: str) -> None:
        import ast
        import io
        import re
        from contextlib import redirect_stdout

        import torch
        import torch.nn.functional as F
        from sam3.model import vitdet
        from sam3.model.sam3_image_processor import Sam3Processor

        def fp32_addmm_act(activation: Any, linear: Any, mat1: Any) -> Any:
            """Dtype-preserving equivalent of the official BF16-only fused op."""
            out = F.linear(mat1, linear.weight, linear.bias)
            if activation in (torch.nn.functional.relu, torch.nn.ReLU):
                return F.relu(out)
            if activation in (torch.nn.functional.gelu, torch.nn.GELU):
                return F.gelu(out)
            return activation(out)

        # Keep the official four-level neck. The checkpoint omits level 3 because
        # scalp=1 discards it before use. Replace only the BF16-only fused MLP op
        # with an equivalent FP32 implementation for torch 2.15 compatibility.
        import sam3.model_builder as model_builder

        vitdet.addmm_act = fp32_addmm_act

        self.torch = torch
        self.device = device
        model_cfg = cfg["model"]
        checkpoint = _project_path(model_cfg["checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM3.1 权重不存在: {checkpoint}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        load_log = io.StringIO()
        with redirect_stdout(load_log):
            self.model = model_builder.build_sam3_image_model(
                checkpoint_path=str(checkpoint),
                load_from_HF=False,
                device="cuda",
                eval_mode=True,
                enable_segmentation=True,
                enable_inst_interactivity=False,
            )
        match = re.search(r"missing_keys=(\[[^\]]*\])", load_log.getvalue())
        missing = ast.literal_eval(match.group(1)) if match else []
        allowed_missing = {
            "backbone.vision_backbone.convs.3.conv_1x1.weight",
            "backbone.vision_backbone.convs.3.conv_1x1.bias",
            "backbone.vision_backbone.convs.3.conv_3x3.weight",
            "backbone.vision_backbone.convs.3.conv_3x3.bias",
        }
        unexpected_missing = set(missing) - allowed_missing
        if unexpected_missing:
            raise RuntimeError(f"SAM3.1 权重加载不完整: {sorted(unexpected_missing)}")
        self.processor = Sam3Processor(
            self.model,
            resolution=int(model_cfg["resolution"]),
            device="cuda",
            confidence_threshold=float(model_cfg["confidence_threshold"]),
        )
        self.mask_threshold = float(model_cfg["mask_threshold"])
        self.max_text_instances = int(model_cfg["max_text_instances"])

    def predict(
        self,
        image_rgb: np.ndarray,
        roi: tuple[float, float, float, float, str] | None,
        text_prompts: list[str],
    ) -> list[dict[str, Any]]:
        height, width = image_rgb.shape[:2]
        state = self.processor.set_image(Image.fromarray(image_rgb))
        instances: list[dict[str, Any]] = []
        if roi is not None:
            box, _pixel_box = _normalized_box(roi[:4], width, height)
            self.processor.reset_all_prompts(state)
            self.processor.add_geometric_prompt(box, True, state)
            instances.extend(
                _extract_instances(
                    state,
                    prompt_source="monitor_roi",
                    prompt=str(roi[4]),
                    mask_threshold=self.mask_threshold,
                    limit=1,
                )
            )
        if not instances:
            for prompt in text_prompts:
                self.processor.reset_all_prompts(state)
                self.processor.set_text_prompt(prompt, state)
                found = _extract_instances(
                    state,
                    prompt_source="text_fallback",
                    prompt=prompt,
                    mask_threshold=self.mask_threshold,
                    limit=self.max_text_instances,
                )
                instances.extend(found)
                if len(instances) >= self.max_text_instances:
                    instances = instances[: self.max_text_instances]
                    break
        self.processor.reset_all_prompts(state)
        return instances


def _run_signature(config_path: Path, metadata_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(config_path.read_bytes())
    digest.update(metadata_path.read_bytes())
    return digest.hexdigest()


def _load_resume(inventory_path: Path, out_root: Path, signature: str) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    for entry in _load_jsonl(inventory_path):
        if entry.get("run_signature") != signature:
            raise RuntimeError("输出目录属于不同模型/配置，请换新目录而不是混合结果")
        rel = entry["rel_path"]
        if entry.get("status") not in {"ok", "no_mask"}:
            continue
        fg, semantic = _mask_paths(out_root, rel)
        if fg.is_file() and semantic.is_file():
            done[rel] = entry
    return done


def _process_item(
    item: PrelabelItem,
    *,
    cfg: dict[str, Any],
    predictor: Sam31Predictor,
    rois: dict[str, tuple[float, float, float, float, str]],
    out_root: Path,
    signature: str,
    model_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_root = _project_path(cfg["data"]["source_root"])
    source_path = source_root / item.rel_path
    img = _imread_unicode(source_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {item.rel_path}")
    height, width = img.shape[:2]
    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    instances = predictor.predict(image_rgb, rois.get(item.camera_id), list(cfg["prompts"]["text"]))
    foreground = np.zeros((height, width), dtype=bool)
    coco_annotations: list[dict[str, Any]] = []
    for instance_idx, instance in enumerate(instances, start=1):
        foreground |= instance["mask"]
        x1, y1, x2, y2 = instance["bbox_xyxy"]
        polygon = _polygon(instance["mask"])
        coco_annotations.append(
            {
                "id": instance_idx,
                "image_id": item.global_index,
                "category_id": next(
                    c["id"] for c in SAM_CATEGORIES if c["name"] == instance["category"]
                ),
                "segmentation": [polygon] if polygon else [],
                "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                "area": int(instance["mask"].sum()),
                "iscrowd": 0,
                "score": instance["score"],
                "prompt_source": instance["prompt_source"],
                "prompt": instance["prompt"],
                "reviewed": False,
            }
        )
    semantic = _refine_four_class_with_ignore_ring(img, foreground)
    fg_path, semantic_path = _mask_paths(out_root, item.rel_path)
    _atomic_png(fg_path, (foreground.astype(np.uint8) * 255))
    _atomic_png(semantic_path, semantic)
    status = "ok" if instances else "no_mask"
    entry = {
        "rel_path": item.rel_path,
        "image_id": item.image_id,
        "camera_id": item.camera_id,
        "source_sha256": item.source_sha256,
        "width": width,
        "height": height,
        "status": status,
        "n_instances": len(instances),
        "prompt_sources": sorted({i["prompt_source"] for i in instances}),
        "foreground_mask": fg_path.relative_to(out_root).as_posix(),
        "semantic_mask": semantic_path.relative_to(out_root).as_posix(),
        "run_signature": signature,
        "model_name": model_metadata.get("model_name"),
        "model_sha256": model_metadata.get("weight_sha256"),
        "reviewed": False,
        "manifest": item.record.model_dump(mode="json") if item.record else None,
    }
    coco_image = {
        "id": item.global_index,
        "file_name": item.rel_path,
        "width": width,
        "height": height,
        "reviewed": False,
    }
    entry["coco_image"] = coco_image
    entry["coco_annotations"] = coco_annotations
    return entry, {"image": coco_image, "annotations": coco_annotations}


def _run_shard(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    config_path = _project_path(args.config)
    metadata_path = _project_path(cfg["model"]["metadata"])
    out_root = _project_path(cfg["output"]["root"])
    out_root.mkdir(parents=True, exist_ok=True)
    inventory_path = out_root / f"inventory_shard{args.shard_index}.jsonl"
    annotations_path = out_root / f"annotations_shard{args.shard_index}.json"
    progress_path = out_root / f"progress_shard{args.shard_index}.json"
    items = _enumerate_items(cfg)
    shard = _select_shard(items, args.shard_index, args.num_shards, args.sample_n)
    if args.list_only:
        print(json.dumps({"total": len(items), "shard": len(shard)}, ensure_ascii=False))
        return 0
    if not metadata_path.is_file():
        raise FileNotFoundError(f"模型元数据不存在: {metadata_path}")
    model_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    signature = _run_signature(config_path, metadata_path)
    done = _load_resume(inventory_path, out_root, signature)
    rois = _load_monitor_rois(_project_path(cfg["data"]["roi_csv"]))
    predictor = Sam31Predictor(cfg, args.device)
    started = time.time()
    processed = 0
    failures = 0
    consecutive_errors = 0
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    for item in shard:
        if item.rel_path in done:
            continue
        try:
            entry, coco = _process_item(
                item,
                cfg=cfg,
                predictor=predictor,
                rois=rois,
                out_root=out_root,
                signature=signature,
                model_metadata=model_metadata,
            )
            _append_jsonl(inventory_path, entry)
            coco_images.append(coco["image"])
            coco_annotations.extend(coco["annotations"])
            consecutive_errors = 0
        except Exception as exc:
            failures += 1
            consecutive_errors += 1
            _append_jsonl(
                inventory_path,
                {
                    "rel_path": item.rel_path,
                    "image_id": item.image_id,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "run_signature": signature,
                    "reviewed": False,
                },
            )
            if consecutive_errors >= 3:
                raise RuntimeError("连续 3 张图片失败，停止 worker 以防模型级故障") from exc
        processed += 1
        if processed % 10 == 0 or processed == len(shard):
            progress = {
                "shard_index": args.shard_index,
                "processed_this_run": processed,
                "resumed_skipped": len(done),
                "failures_this_run": failures,
                "elapsed_seconds": round(time.time() - started, 1),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            _atomic_json(progress_path, progress)
            print(json.dumps(progress, ensure_ascii=False), flush=True)
    _atomic_json(
        annotations_path,
        {
            "info": {
                "description": "SAM3.1 SCUT prelabel draft (reviewed=false)",
                "reviewed": False,
                "model_name": model_metadata.get("model_name"),
                "model_sha256": model_metadata.get("weight_sha256"),
            },
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": list(SAM_CATEGORIES),
        },
    )
    return 0 if failures == 0 else 1


def _preview(out_root: Path, source_root: Path, entries: list[dict[str, Any]]) -> None:
    usable = [e for e in entries if e.get("status") in {"ok", "no_mask"}]
    if not usable:
        return
    sample = [usable[i * (len(usable) - 1) // 23] for i in range(min(24, len(usable)))]
    tiles: list[np.ndarray] = []
    for entry in sample:
        img = _imread_unicode(source_root / entry["rel_path"], cv2.IMREAD_COLOR)
        mask = _imread_unicode(out_root / entry["semantic_mask"], cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        overlay = np.zeros_like(img)
        overlay[mask == 1] = (40, 200, 40)
        overlay[mask == 2] = (230, 180, 40)
        overlay[mask == 3] = (40, 60, 230)
        overlay[mask == 255] = (180, 180, 180)
        vis = cv2.addWeighted(img, 0.65, overlay, 0.35, 0)
        tiles.append(cv2.resize(vis, (240, 180), interpolation=cv2.INTER_AREA))
    if not tiles:
        return
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows * cols:
        tiles.append(blank)
    grid = np.vstack([np.hstack(tiles[i * cols : (i + 1) * cols]) for i in range(rows)])
    _atomic_png(out_root / "overlays/preview_contact_sheet.png", grid)


def _finalize(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    out_root = _project_path(cfg["output"]["root"])
    source_root = _project_path(cfg["data"]["source_root"])
    expected = {item.rel_path for item in _enumerate_items(cfg)}
    latest: dict[str, dict[str, Any]] = {}
    for shard_index in range(args.num_shards):
        inventory_path = out_root / f"inventory_shard{shard_index}.jsonl"
        for entry in _load_jsonl(inventory_path):
            latest[entry["rel_path"]] = entry
    missing = sorted(expected - set(latest))
    extra = sorted(set(latest) - expected)
    if missing or extra:
        raise RuntimeError(f"清单不完整: missing={len(missing)}, extra={len(extra)}")
    entries = [latest[rel] for rel in sorted(latest)]
    with (out_root / "prelabel_inventory.jsonl").open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    seg_records: list[ManifestRecord] = []
    unmatched: list[dict[str, Any]] = []
    for entry in entries:
        manifest = entry.get("manifest")
        if manifest is None:
            unmatched.append(entry)
            continue
        if entry.get("status") not in {"ok", "no_mask"}:
            continue
        fg = out_root / entry["foreground_mask"]
        semantic = out_root / entry["semantic_mask"]
        if not fg.is_file() or not semantic.is_file():
            raise RuntimeError(f"Mask 缺失: {entry['rel_path']}")
        record = ManifestRecord(**manifest)
        mask_path = paths.rel_posix(semantic)
        record = record.model_copy(
            update={
                "annotator": "sam3.1_prelabel",
                "reviewer": None,
                "label_version": "scut_seg_sam31_prelabel",
                "labels": {
                    **record.labels,
                    "reviewed": False,
                    "prelabel_source": "sam3.1",
                    "model_sha256": entry.get("model_sha256"),
                    "mask_path": mask_path,
                    "foreground_mask_path": paths.rel_posix(fg),
                    "n_instances": entry["n_instances"],
                },
            }
        )
        seg_records.append(record)
    assert_no_leakage(seg_records)
    write_manifest(seg_records, out_root / "seg_manifest.jsonl")
    with (out_root / "unmatched_inventory.jsonl").open("w", encoding="utf-8") as f:
        for entry in unmatched:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for entry in entries:
        if entry.get("status") not in {"ok", "no_mask"}:
            continue
        images.append(entry["coco_image"])
        for ann in entry.get("coco_annotations", []):
            annotations.append({**ann, "id": ann_id})
            ann_id += 1
    metadata_path = _project_path(cfg["model"]["metadata"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    _atomic_json(
        out_root / "annotations_prelabel.json",
        {
            "info": {
                "description": "SAM3.1 SCUT prelabel draft (reviewed=false)",
                "reviewed": False,
                **metadata,
            },
            "images": images,
            "annotations": annotations,
            "categories": list(SAM_CATEGORIES),
        },
    )
    status_counts = Counter(entry.get("status", "unknown") for entry in entries)
    source_counts = Counter(
        source for entry in entries for source in entry.get("prompt_sources", [])
    )
    summary = {
        "n_images": len(entries),
        "n_seg_manifest": len(seg_records),
        "n_unmatched": len(unmatched),
        "status_counts": dict(status_counts),
        "prompt_source_counts": dict(source_counts),
        "reviewed": False,
        "model": metadata,
        "output_dir": paths.rel_posix(out_root),
    }
    _atomic_json(out_root / "summary.json", summary)
    _preview(out_root, source_root, entries)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if status_counts.get("error", 0) == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SAM3.1 SCUT 双卡分片预标注")
    ap.add_argument("--config", default="configs/data/sam31_prelabel_v1.yaml")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--sample-n", type=int, default=0, help="全量前的确定性分层抽样数量")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args(argv)
    cfg = _load_config(_project_path(args.config))
    if args.finalize:
        return _finalize(args, cfg)
    return _run_shard(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
