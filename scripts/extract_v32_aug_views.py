"""PLAN V3.2 P6：多视图缓存增强（multi-view cached augmentation）的 Patch token 缓存抽取。

对 A1–A5 每个增强组，预生成 K 份 deterministic augmented view：每张图的增强种子
由 `view_seed_for(group, view_index, image_id)` 派生（与 DataLoader worker 数无关）。
只扩 train split（val/test 永远原图，不增强）。输出：
- artifacts/ice_type/v32/feature_cache/v32_aug_{group}_v{k}_train.npz
- artifacts/reports/ice_type_v32_augmentation_registry.json

用法：
    python scripts/extract_v32_aug_views.py --groups A1,A2,A3,A4,A5 --views 2 --device cuda:3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw
from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter
from grid_ice_vision.features.ice_type.augmentation_v32 import describe_group, view_seed_for
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.tokens import forward_multilayer_tokens

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
FEAT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "feature_cache"
MANIFEST = PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl"
LAYERS = [3, 6, 9, 12]
IMAGE_SIZE = 224


class AugViewDataset(Dataset[dict[str, Any]]):
    def __init__(
        self, records: list[dict[str, Any]], roi_map: dict[str, Any], group: str, view_index: int
    ) -> None:
        self.records = records
        self.roi_map = roi_map
        self.group = group
        self.view_index = view_index

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.records[i]
        img = load_image(paths.native_path(paths.scut_root()) / r["path"])
        roi = self.roi_map.get(r["camera_id"])
        crop = resolve_view_crops(img, roi, "R1")["roi"]
        seed = view_seed_for(self.group, self.view_index, r["image_id"])
        aug = BitexAugmenter(BitexAugConfig(group=self.group, seed=seed))  # type: ignore[arg-type]
        g = aug(crop)
        x = torch.from_numpy(to_chw(letterbox(g, IMAGE_SIZE, 114))).float()
        return {"x": x, "label": int(r["label"]), "image_id": r["image_id"]}


def _train_records() -> list[dict[str, Any]]:
    recs = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]
    valid = [
        r
        for r in recs
        if r["split"] == "train"
        and not bool(r["labels"].get("noise_candidate", False))
        and str(r["labels"].get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
    ]
    classes = {"glaze": 0, "rime": 1, "wet_snow": 2, "mixed": 3}
    return [
        {
            "image_id": r["image_id"],
            "path": r["path"],
            "camera_id": r["camera_id"],
            "label": classes[str(r["labels"]["ice_type"])],
        }
        for r in valid
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="A1,A2,A3,A4,A5")
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args(argv)
    configure_hf_mirror()
    configure_torch_cache()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    recs = _train_records()
    print(f"[aug] train records {len(recs)}", flush=True)

    backbone = IceTypeBackbone(
        "vit_small_patch16_dinov3.lvd1689m",
        pretrained=True,
        allow_fallback=False,
        pool="cls",
        image_size=IMAGE_SIZE,
    )
    backbone.eval()
    backbone.freeze_all()
    backbone.to(args.device)

    for group in groups:
        for k in range(args.views):
            out = FEAT_DIR / f"v32_aug_{group}_v{k}_train.npz"
            if out.exists():
                print(f"[aug] skip existing {out.name}", flush=True)
                continue
            ds = AugViewDataset(recs, roi_map, group, k)
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            cls_l, pm_l, reg_l, patch_l, y_l, ids = [], [], [], [], [], []
            t0 = time.perf_counter()
            for batch in loader:
                x = batch["x"].to(args.device, non_blocking=True)
                with (
                    torch.inference_mode(),
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16),
                ):
                    tok = forward_multilayer_tokens(backbone, x, LAYERS, image_size=IMAGE_SIZE)
                cls_l.append(tok["cls"].float().cpu().numpy().astype(np.float16))
                pm_l.append(tok["patch_mean"].float().cpu().numpy().astype(np.float16))
                reg_l.append(tok["register_mean"].float().cpu().numpy().astype(np.float16))
                patch_l.append(tok["patch"].float().cpu().numpy().astype(np.float16))
                y_l.append(batch["label"].numpy().astype(np.int64))
                ids.extend(batch["image_id"])
            meta = {
                "schema": "v3.2-aug-view-v1",
                "group": group,
                "view_index": k,
                "view_seed_for": "view_seed_for(group,view_index,image_id)",
                "view": "R1",
                "image_size": IMAGE_SIZE,
                "layers_1based": LAYERS,
                "split": "train",
                "n_samples": len(recs),
                "seed_derivation": "sha256('v32aug-view|group|view_index|image_id')[:4]",
            }
            np.savez(
                out,
                cls=np.concatenate(cls_l),
                patch_mean=np.concatenate(pm_l),
                register_mean=np.concatenate(reg_l),
                patch=np.concatenate(patch_l),
                y=np.concatenate(y_l),
                image_ids=np.asarray(ids),
                meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
            )
            print(f"[aug] {out.name} n={len(recs)} in {time.perf_counter() - t0:.0f}s", flush=True)

    reg = {
        "schema": "v3.2-augmentation-registry-v1",
        "groups": {g: describe_group(g) for g in groups},
        "views_per_group": args.views,
        "view_rule": "epoch -> view index = (epoch + seed) % views",
        "note": "multi-view cached augmentation (not online random augmentation)",
    }
    (REPORT_DIR / "ice_type_v32_augmentation_registry.json").write_text(
        json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
