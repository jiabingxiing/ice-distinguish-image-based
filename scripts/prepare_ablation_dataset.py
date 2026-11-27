"""构建 Stage 2 受控消融统一 4 类分割数据集（TTPLA 实景细导线 + 参数化多类合成覆冰）。

合规红线（AGENTS.md §2）：
- `train` / `val` 混合真实 TTPLA（`exposed_asset=1`, `void=255`）与参数化合成 4 类场景
  （`0/1/2/3` 含 `icicle_bridge` 与 `255` 边界模糊环）；
- `test` split **严格仅保留真实 TTPLA 数据（`is_synthetic=false`）**，合成泛化/高低清/细导线
  专项切片放在 `val` 的 `labels.slice`（`lowres_thin` / `highres_std` / `wide_fov_thin`）中评估；
- 所有样本写入真实 `sha256` 并通过 `assert_no_leakage` 零泄漏校验。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from convert_ttpla_seg import build_ttpla_seg  # noqa: E402
from grid_ice_vision.common import paths  # noqa: E402
from grid_ice_vision.data.manifest import (  # noqa: E402
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
    write_manifest,
)
from grid_ice_vision.data.transforms.common import imwrite_unicode  # noqa: E402
from synthesize_ice import SHAPES, make_synthetic_scene  # noqa: E402


def _generate_synthetic_seg_split(
    out_root: Path,
    split: str,
    specs: list[dict[str, Any]],
) -> list[ManifestRecord]:
    out_sub = out_root / "synthetic" / split
    out_sub.mkdir(parents=True, exist_ok=True)
    records: list[ManifestRecord] = []

    for idx, sp in enumerate(specs):
        h = int(sp["height"])
        w = int(sp["width"])
        t_px = float(sp["thickness_px"])
        shape = str(sp["shape"])
        sag_px = float(sp["sag_px"])
        bare_r = int(sp["bare_radius_px"])
        degrade = bool(sp["degrade_lowres"])
        include_icicle = bool(sp["include_icicle"])
        seed = int(sp["seed"])

        img, mask, truth = make_synthetic_scene(
            height=h,
            width=w,
            thickness_px=t_px,
            shape=shape,
            sag_px=sag_px,
            seed=seed,
            bare_radius_px=bare_r,
            degrade_lowres=degrade,
            include_icicle=include_icicle,
            ignore_border=True,
        )
        img_id = f"synth_seg_{split}_{idx:04d}"
        rel_img = f"synthetic/{split}/{img_id}.jpg"
        rel_msk = f"synthetic/{split}/{img_id}_mask.png"
        dst_img = out_root / rel_img
        dst_msk = out_root / rel_msk
        imwrite_unicode(dst_img, img)
        imwrite_unicode(dst_msk, mask)

        records.append(
            ManifestRecord(
                image_id=img_id,
                path=rel_img,
                sha256=sha256_file(dst_img),
                site_id="SYNTH_ICE",
                camera_id="synth_cam",
                weather_event_id=f"synth_{split}_{idx:04d}",
                timestamp="synthetic",
                split=split,
                is_synthetic=True,
                scene_group="degraded_lowres" if degrade else "synthetic_clean",
                labels={
                    "source": "synthesize_ice_v21",
                    "slice": sp["slice"],
                    "mask_path": rel_msk,
                    "shape": shape,
                    "thickness_px": round(t_px, 2),
                    "bare_radius_px": bare_r,
                    "degrade_lowres": degrade,
                    "include_icicle": include_icicle,
                    "d_eq_mm_true": truth["d_eq_mm_true"],
                },
                label_version="synth_seg_v21",
                annotator="synthesize_ice_v21",
                width=w,
                height=h,
            )
        )
    return records


def build_ablation_dataset(
    *,
    ttpla_manifest: Path,
    ttpla_raw: Path,
    out_root: Path,
    out_manifest: Path,
    ttpla_target_width: int = 640,
    n_synth_train: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    ttpla_seg_manifest = out_root / "_ttpla_seg_tmp.jsonl"

    ttpla_summary = build_ttpla_seg(
        manifest_path=ttpla_manifest,
        raw_root=ttpla_raw,
        out_root=out_root,
        out_manifest=ttpla_seg_manifest,
        target_width=ttpla_target_width,
    )
    ttpla_records = load_manifest(ttpla_seg_manifest)

    rng = np.random.default_rng(seed)
    train_specs: list[dict[str, Any]] = []
    for i in range(n_synth_train):
        degrade = bool(i % 2 == 0)
        h, w = (480, 640) if degrade else (int(rng.choice([480, 576])), int(rng.choice([640, 768])))
        train_specs.append(
            {
                "height": h,
                "width": w,
                "thickness_px": float(rng.uniform(1.2, 11.5)),
                "shape": str(rng.choice(SHAPES)),
                "sag_px": float(rng.uniform(5.0, 55.0)),
                "bare_radius_px": int(rng.choice([1, 2, 3, 4, 5])),
                "degrade_lowres": degrade,
                "include_icicle": bool(i % 5 != 0),
                "slice": "lowres_thin" if degrade else "highres_std",
                "seed": int(rng.integers(1, 10_000_000)),
            }
        )

    val_specs: list[dict[str, Any]] = []
    # 18 张低清细导线切片 (<=480p + 画质退化)
    for i in range(18):
        val_specs.append(
            {
                "height": 480,
                "width": 640,
                "thickness_px": float(rng.uniform(1.5, 8.0)),
                "shape": str(SHAPES[i % len(SHAPES)]),
                "sag_px": float(rng.uniform(10.0, 45.0)),
                "bare_radius_px": int(rng.choice([1, 2])),
                "degrade_lowres": True,
                "include_icicle": True,
                "slice": "lowres_thin",
                "seed": 50_000 + i,
            }
        )
    # 18 张标准高清切片
    for i in range(18):
        val_specs.append(
            {
                "height": 576,
                "width": 768,
                "thickness_px": float(rng.uniform(2.5, 11.0)),
                "shape": str(SHAPES[i % len(SHAPES)]),
                "sag_px": float(rng.uniform(10.0, 50.0)),
                "bare_radius_px": int(rng.choice([3, 4, 5])),
                "degrade_lowres": False,
                "include_icicle": True,
                "slice": "highres_std",
                "seed": 60_000 + i,
            }
        )
    # 12 张大视场极细导线切片 (640x960, 验证级联 ROI vs 整图缩尺效应)
    for i in range(12):
        val_specs.append(
            {
                "height": 640,
                "width": 960,
                "thickness_px": float(rng.uniform(1.5, 4.5)),
                "shape": str(SHAPES[i % len(SHAPES)]),
                "sag_px": float(rng.uniform(15.0, 60.0)),
                "bare_radius_px": int(rng.choice([1, 2])),
                "degrade_lowres": False,
                "include_icicle": True,
                "slice": "wide_fov_thin",
                "seed": 70_000 + i,
            }
        )

    synth_train = _generate_synthetic_seg_split(out_root, "train", train_specs)
    synth_val = _generate_synthetic_seg_split(out_root, "val", val_specs)

    combined = ttpla_records + synth_train + synth_val
    assert_no_leakage(combined)
    write_manifest(combined, out_manifest)
    if ttpla_seg_manifest.exists():
        ttpla_seg_manifest.unlink()

    summary = {
        "manifest": paths.rel_posix(out_manifest),
        "root": paths.rel_posix(out_root),
        "ttpla": ttpla_summary,
        "synth_train": len(synth_train),
        "synth_val": len(synth_val),
        "total_records": len(combined),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 Stage 2 受控消融 4 类分割数据集")
    ap.add_argument("--ttpla-manifest", default="data/manifests/detect_v1.jsonl")
    ap.add_argument("--ttpla-raw", default="data/raw/ttpla")
    ap.add_argument("--out-root", default="data/processed/ablation_seg_v21")
    ap.add_argument("--out-manifest", default="data/manifests/ablation_seg_v21.jsonl")
    ap.add_argument("--target-width", type=int, default=640)
    ap.add_argument("--n-synth-train", type=int, default=80)
    args = ap.parse_args(argv)

    summary = build_ablation_dataset(
        ttpla_manifest=paths.PROJ / args.ttpla_manifest,
        ttpla_raw=paths.PROJ / args.ttpla_raw,
        out_root=paths.PROJ / args.out_root,
        out_manifest=paths.PROJ / args.out_manifest,
        ttpla_target_width=args.target_width,
        n_synth_train=args.n_synth_train,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
