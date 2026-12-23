"""PLAN V3.4 P3：生成光度扰动增强视图 sanity contact sheet 并提取增强视图多层 Patch token。

只抽取 Train 的增强视图（validation / OOF 始终用原始视图）；图像坐标不变，valid mask 与原视图一致。
缓存写入 `artifacts/ice_type/v34/cache/`，不覆盖 V3.1/V3.2/V3.3 缓存，不入 Git。

用法：
    uv run python scripts/cache_v34_augmented_tokens.py --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache


class _AugDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: list[Any], roi_map: dict[str, Any], view_seed_val: int) -> None:
        self.records = records
        self.roi_map = roi_map
        self.view_seed_val = int(view_seed_val)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
        from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw
        from grid_ice_vision.training.ice_type.v34_augment import (
            apply_photometric_perturbation,
            sample_photometric_params,
            view_seed,
        )

        r = self.records[i]
        full = load_image(paths.native_path(paths.scut_root()) / r.path)
        crop = resolve_view_crops(full, self.roi_map.get(r.camera_id), "R1")["roi"]
        vs = view_seed(self.view_seed_val, r.image_id)
        params = sample_photometric_params(vs)
        aug = apply_photometric_perturbation(crop, params, noise_seed=vs)
        x = torch.from_numpy(to_chw(letterbox(aug, 224, 114))).float()
        return {
            "x": x,
            "label": int(r["label"]),
            "image_id": r.image_id,
            "camera_id": r.camera_id,
            "y_name": r.labels["ice_type"],
        }


def _make_contact_sheet(
    records: list[Any], roi_map: dict[str, Any], out_dir: Path, seed_base: int = 42
) -> None:
    from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.transforms.common import letterbox, load_image
    from grid_ice_vision.training.ice_type.v34_augment import (
        apply_photometric_perturbation,
        sample_photometric_params,
        view_seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_base)
    tiles_per_class = 32
    for cls in ICE_TYPE_FOUR_CLASSES:
        pool = [r for r in records if r.labels["ice_type"] == cls]
        pick = rng.choice(len(pool), size=min(tiles_per_class, len(pool)), replace=False)
        canvas: list[np.ndarray] = []
        for pi in pick.tolist():
            r = pool[pi]
            full = load_image(paths.native_path(paths.scut_root()) / r.path)
            crop = resolve_view_crops(full, roi_map.get(r.camera_id), "R1")["roi"]
            orig224 = cv2.resize(
                letterbox(crop, 224, 114), (160, 160), interpolation=cv2.INTER_AREA
            )
            vs = view_seed(seed_base, r.image_id)
            params = sample_photometric_params(vs)
            aug = apply_photometric_perturbation(crop, params, noise_seed=vs)
            aug224 = cv2.resize(letterbox(aug, 224, 114), (160, 160), interpolation=cv2.INTER_AREA)
            # 上下排列原图/增强图成对，每行 4 对（8 张小图）共 8 行 -> 生成两张 sheet
            pair = np.concatenate([orig224, aug224], axis=1)
            canvas.append(pair)
        # 每张 4 行 × 4 对（即 16 对），分成 2 张 sheet 方便查看
        for page in range(2):
            sub = canvas[page * 16 : (page + 1) * 16]
            if not sub:
                continue
            while len(sub) < 16:
                sub.append(np.zeros_like(sub[0]))
            rows = [np.concatenate(sub[r * 4 : (r + 1) * 4], axis=1) for r in range(4)]
            sheet = np.concatenate(rows, axis=0)
            cv2.imwrite(str(out_dir / f"sanity_{cls}_page{page}.jpg"), sheet)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--view-seed", type=int, default=42)
    args = ap.parse_args(argv)

    from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
    from grid_ice_vision.features.ice_type.tokens import forward_multilayer_tokens
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_augment import (
        aug_policy_hash,
        sample_photometric_params,
        view_seed,
    )
    from grid_ice_vision.training.ice_type.v34_protocol import (
        BACKBONE,
        BACKBONE_TAG,
        CACHE_DIR_V34,
        CLASSES,
        IMAGE_SIZE,
        LAYERS,
        MANIFEST_MONITOR,
        PLOT_DIR_V34,
        ensure_v34_dirs,
        sha256_file,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    configure_hf_mirror()
    configure_torch_cache()

    all_recs = load_manifest(MANIFEST_MONITOR)
    tr_recs = [
        r
        for r in all_recs
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")

    # 1. Sanity contact sheet（覆盖四类与不同 Camera，左原图右增强图）
    sheet_dir = PLOT_DIR_V34 / "p3_augmentation_sanity"
    _make_contact_sheet(tr_recs, roi_map, sheet_dir, seed_base=int(args.view_seed))

    out_cache = CACHE_DIR_V34 / f"v34_aug_tokens_vseed{args.view_seed}_train.npz"
    meta_path = CACHE_DIR_V34 / f"v34_aug_tokens_vseed{args.view_seed}_meta.json"

    # 2. 参数台账（每张图的 transform policy、参数和 seed 保存本地 JSON，不入库）
    param_ledger = [
        {
            "image_id": r.image_id,
            "view_seed": view_seed(int(args.view_seed), r.image_id),
            "params": sample_photometric_params(view_seed(int(args.view_seed), r.image_id)),
        }
        for r in tr_recs
    ]
    (CACHE_DIR_V34 / f"v34_aug_params_vseed{args.view_seed}_train.json").write_text(
        json.dumps({"policy_hash": aug_policy_hash(), "items": param_ledger}, ensure_ascii=False),
        encoding="utf-8",
    )

    if out_cache.exists() and meta_path.exists():
        with np.load(out_cache, allow_pickle=False) as z:
            ids_cached = list(z["image_ids"].astype(str))
        if ids_cached == [r.image_id for r in tr_recs]:
            print(f"[P3 cache] 复用已存在且对齐的增强缓存 {out_cache}", flush=True)
            return 0

    records_payload = [
        {
            "image_id": r.image_id,
            "camera_id": r.camera_id,
            "path": r.path,
            "labels": r.labels,
            "label": CLASSES.index(str(r.labels["ice_type"])),
        }
        for r in tr_recs
    ]
    # 转成属性可访问形式供 dataset 使用
    from types import SimpleNamespace

    ds_items = [
        SimpleNamespace(path=r.path, camera_id=r.camera_id, image_id=r.image_id, labels=r.labels)
        for r in tr_recs
    ]

    # _AugDataset 同时用 r["label"] 和 r.image_id：包装 dict 与属性兼容
    class _Item(dict):
        __getattr__ = dict.__getitem__

    ds_items = [_Item(**r) for r in records_payload]
    ds = _AugDataset(ds_items, roi_map, int(args.view_seed))  # type: ignore[arg-type]
    backbone = IceTypeBackbone(
        BACKBONE, pretrained=True, allow_fallback=False, pool="cls", image_size=IMAGE_SIZE
    )
    backbone.eval()
    backbone.freeze_all()
    backbone.to(device)
    loader = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
    )

    cls_l, patch_l, ids_l = [], [], []
    t0 = time.perf_counter()
    for bi, batch in enumerate(loader):
        x = batch["x"].to(device, non_blocking=True)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ),
        ):
            tok = forward_multilayer_tokens(backbone, x, list(LAYERS), image_size=IMAGE_SIZE)
        cls_l.append(tok["cls"].float().cpu().numpy().astype(np.float16))
        patch_l.append(tok["patch"].float().cpu().numpy().astype(np.float16))
        ids_l.extend(batch["image_id"])
        if (bi + 1) % 10 == 0:
            print(
                f"[P3 cache] {bi + 1}/{len(loader)} batches ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    ids_arr = np.asarray(ids_l).astype(str)
    assert list(ids_arr) == [r.image_id for r in tr_recs]
    np.savez(out_cache, cls=np.concatenate(cls_l), patch=np.concatenate(patch_l), image_ids=ids_arr)
    write_json(
        meta_path,
        {
            "schema": "v34-aug-token-cache-v1",
            "backbone": BACKBONE,
            "backbone_tag": BACKBONE_TAG,
            "layers_1based": list(LAYERS),
            "image_size": IMAGE_SIZE,
            "view": "R1",
            "augmentation_policy": "v34_photometric_mild_v1",
            "augmentation_policy_hash": aug_policy_hash(),
            "view_seed": int(args.view_seed),
            "manifest_sha256": sha256_file(MANIFEST_MONITOR),
            "n_samples": len(ids_arr),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "device": device,
        },
    )
    print(f"[P3 cache] saved {out_cache} ({len(ids_arr)} samples)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
