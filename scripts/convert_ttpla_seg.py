"""将 TTPLA labelme 多边形标注转为 4 类语义分割掩码（用于 Stage 2 细导线预训练与域外评估）。

映射规则（严格遵循 configs/labels/taxonomy.yaml）：
- `cable` / `conductor` → `1` (`exposed_asset`)
- `void` → `255` (`ignore_border`)
- 其余（含背景与 `tower_*`）→ `0` (`background`)

支持可选下采样（如 `target_width=640`），模拟 SCUT 低清细导线（1–4 px 宽），
支撑 `UNetLite` vs `UNetLite+CASP` vs `DeepLabV3+CASP` vs `YOLO-Seg` 在细长目标上的公平对比。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))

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

CONDUCTOR_LABELS = frozenset({"cable", "conductor"})
VOID_LABELS = frozenset({"void"})


def rasterize_ttpla_mask(
    json_path: Path,
    height: int,
    width: int,
) -> tuple[np.ndarray, int]:
    """将单个 labelme JSON 光栅化为 (H, W) uint8 掩码，返回 (mask, conductor_count)。"""
    data = json.loads(json_path.read_text("utf-8"))
    mask = np.zeros((height, width), dtype=np.uint8)
    cond_count = 0

    for shape in data.get("shapes", []):
        raw_label = str(shape.get("label", "")).strip().lower()
        pts_raw = shape.get("points") or []
        if len(pts_raw) < 3:
            continue
        pts = np.round(np.asarray(pts_raw, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        if raw_label in CONDUCTOR_LABELS:
            cv2.fillPoly(mask, [pts], 1)
            cond_count += 1
        elif raw_label in VOID_LABELS:
            cv2.fillPoly(mask, [pts], 255)
    return mask, cond_count


def build_ttpla_seg(
    manifest_path: Path,
    raw_root: Path,
    out_root: Path,
    out_manifest: Path,
    *,
    target_width: int = 640,
    max_per_split: dict[str, int] | None = None,
) -> dict[str, Any]:
    records = load_manifest(manifest_path)
    assert_no_leakage(records)

    out_root.mkdir(parents=True, exist_ok=True)
    new_records: list[ManifestRecord] = []
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    conductor_pixels_total = 0

    for r in records:
        if max_per_split and counts.get(r.split, 0) >= max_per_split.get(r.split, 10**9):
            continue
        img_p = raw_root / r.path
        json_p = img_p.with_suffix(".json")
        if not img_p.exists() or not json_p.exists():
            continue
        img = _imread_unicode(img_p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        mask, cond_cnt = rasterize_ttpla_mask(json_p, h, w)
        if cond_cnt == 0:
            continue

        if target_width > 0 and w != target_width:
            scale = target_width / float(w)
            nw = target_width
            nh = max(32, round(h * scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            nh, nw = h, w

        if int((mask == 1).sum()) < 8:
            continue

        rel_img = f"{r.split}/{r.image_id}.jpg"
        rel_msk = f"{r.split}/{r.image_id}_mask.png"
        dst_img = out_root / rel_img
        dst_msk = out_root / rel_msk
        imwrite_unicode(dst_img, img)
        imwrite_unicode(dst_msk, mask)

        conductor_pixels_total += int((mask == 1).sum())
        counts[r.split] = counts.get(r.split, 0) + 1
        new_records.append(
            ManifestRecord(
                image_id=r.image_id,
                path=rel_img,
                sha256=sha256_file(dst_img),
                site_id=r.site_id,
                camera_id=r.camera_id,
                weather_event_id=r.weather_event_id,
                timestamp=r.timestamp,
                split=r.split,
                is_synthetic=False,
                scene_group=r.scene_group,
                labels={
                    **r.labels,
                    "mask_path": rel_msk,
                    "conductor_instances": cond_cnt,
                    "target_width": nw,
                },
                label_version="ttpla-seg-v1",
                width=nw,
                height=nh,
            )
        )

    assert_no_leakage(new_records)
    write_manifest(new_records, out_manifest)
    return {
        "out_root": str(out_root),
        "out_manifest": str(out_manifest),
        "counts": counts,
        "total": len(new_records),
        "mean_conductor_px": round(conductor_pixels_total / max(len(new_records), 1), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TTPLA 多边形 → 细导线语义分割集")
    ap.add_argument("--manifest", default="data/manifests/detect_v1.jsonl")
    ap.add_argument("--raw-root", default="data/raw/ttpla")
    ap.add_argument("--out-root", default="data/processed/ttpla_seg")
    ap.add_argument("--out-manifest", default="data/manifests/ttpla_seg_v1.jsonl")
    ap.add_argument("--target-width", type=int, default=640)
    args = ap.parse_args(argv)

    res = build_ttpla_seg(
        paths.PROJ / args.manifest,
        paths.PROJ / args.raw_root,
        paths.PROJ / args.out_root,
        paths.PROJ / args.out_manifest,
        target_width=args.target_width,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
