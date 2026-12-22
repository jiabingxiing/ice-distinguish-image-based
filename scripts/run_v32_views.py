# ruff: noqa: E501
"""PLAN V3.2 P3：Full / ROI / 扩展 ROI / 多视角 与输入分辨率消融。

- 统一 readout：M0 `ml_patch_attn`（与 P1 相同协议、同 valid mask）；
- 224：R1（P2 M0 基线）、R3、R0、R5、R4；
- 336/448：R1、R3（在 224 结果之后做 1–2 个最值得的视角）；
- R5 = Full+ROI 双视角、共享同一 DINOv3 backbone（同一冻结权重）；
- 输出：artifacts/reports/ice_type_v32_view_resolution.csv / .json

用法：
    python scripts/run_v32_views.py --device cuda:2 --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.training.ice_type.v31_cache import cache_path, load_cache
from grid_ice_vision.training.ice_type.v31_train import TrainConfig, train_torch_head
from grid_ice_vision.training.ice_type.v32_cache import (
    compute_valid_masks_for_records,
    save_valid_mask,
    valid_mask_path,
)
from grid_ice_vision.training.ice_type.v32_eval import (
    evaluate_v32,
    load_masks,
    seed_everything,
    train_eval_token_head,
)
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary
from grid_ice_vision.training.ice_type.v32_train import DualViewHeadV32

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_view_resolution.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_view_resolution.json"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"
VARIANT = "v32p3"


def _variant_for(view: str, size: int) -> str:
    """R1/224 是 V3.1 的 base 缓存（已带 patch）；其余视角/分辨率为 v32p3 新抽缓存。"""
    return "base" if (view == "R1" and int(size) == 224) else VARIANT


DEFAULT_SETTINGS = "R3:224,R0:224,R5:224,R4:224,R1:336,R3:336,R1:448,R3:448"


def _load(view: str, size: int) -> dict[str, dict[str, Any]]:
    out = {}
    for split in ("train", "val", "test"):
        out[split] = load_cache(
            cache_path(
                protocol="monitor_holdout",
                view=view,
                image_size=size,
                backbone_tag="dinov3s16",
                variant=_variant_for(view, size),
                split=split,
            )
        )
    return out


def _ensure_masks(view: str, size: int) -> dict[str, np.ndarray]:
    grid = (size // 16, size // 16)
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    for split in ("train", "val", "test"):
        p = valid_mask_path("monitor_holdout", view, size, "dinov3s16", split)
        if p.exists():
            continue
        c = load_cache(
            cache_path(
                protocol="monitor_holdout",
                view=view,
                image_size=size,
                backbone_tag="dinov3s16",
                variant=VARIANT,
                split=split,
            )
        )
        rs = [
            r
            for r in recs
            if r.split == split
            and not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
        ]
        ids = np.asarray([r.image_id for r in rs])
        if list(ids) != list(np.asarray(c["image_ids"]).astype(str)):
            raise ValueError(f"{view}{size} {split}: image_id order mismatch")
        ds = [
            {
                "image_id": r.image_id,
                "camera_id": r.camera_id,
                "width": int(r.width or 0),
                "height": int(r.height or 0),
            }
            for r in rs
        ]
        _, mask = compute_valid_masks_for_records(
            ds, view=view, image_size=size, roi_map=roi_map, grid=grid
        )
        save_valid_mask(
            p, ids, mask, {"view": view, "image_size": size, "split": split, "grid": list(grid)}
        )
    return load_masks("monitor_holdout", view, size)


def _dual_head_train_eval(
    caches0: dict[str, Any],
    caches1: dict[str, Any],
    masks0: dict[str, np.ndarray],
    masks1: dict[str, np.ndarray],
    *,
    seed: int,
    device: str,
    epochs: int = 40,
) -> dict[str, Any]:
    """R5 双视角：共享 readout 分别读 Full 和 ROI 后拼接。"""
    meta = caches0["train"]["meta"]
    seed_everything(seed)
    head = DualViewHeadV32(
        embed_dim=int(meta["embed_dim"]),
        num_layers=len(meta["layers_1based"]),
        hidden=512,
        dropout=0.2,
    ).to(device)

    def _mk(c0: dict[str, Any], c1: dict[str, Any], s: str) -> dict[str, Any]:
        d = {
            "tokens": {
                "patch_full": torch.from_numpy(np.asarray(c0[s]["patch"], dtype=np.float16)),
                "cls_full": torch.from_numpy(np.asarray(c0[s]["cls"], dtype=np.float16)),
                "patch_mask_full": torch.from_numpy(masks0[s]),
                "patch_roi": torch.from_numpy(np.asarray(c1[s]["patch"], dtype=np.float16)),
                "cls_roi": torch.from_numpy(np.asarray(c1[s]["cls"], dtype=np.float16)),
                "patch_mask_roi": torch.from_numpy(masks1[s]),
            }
        }
        return d

    tr = _mk(caches0, caches1, "train")
    va = _mk(caches0, caches1, "val")
    te = _mk(caches0, caches1, "test")
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        hidden=512,
        patience=8,
        seed=seed,
        device=device,
    )
    head, info = train_torch_head(
        head, tr, np.asarray(caches0["train"]["y"]), va, np.asarray(caches0["val"]["y"]), cfg=cfg
    )
    head = head.to("cpu").eval()
    lg = []
    with torch.no_grad():
        for s in range(0, len(caches0["test"]["y"]), 128):
            b = torch.arange(s, min(s + 128, len(caches0["test"]["y"])))
            tt = {k: v[b].to("cpu").float() for k, v in te["tokens"].items()}
            lg.append(head(tt).float().cpu().numpy())
    lg = np.concatenate(lg)
    ev = evaluate_v32(lg, caches0["test"], boot=1000, seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": int(sum(p.numel() for p in head.parameters())),
        }
    )
    return {"ev": ev, "logits": lg, "state": head.state_dict()}


def _write_geometry_audit() -> dict[str, Any]:
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    valid = [
        r
        for r in recs
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
    ]
    from grid_ice_vision.training.ice_type.v32_cache import view_crop_shape

    out: dict[str, Any] = {
        "n_valid": len(valid),
        "roi_missing": sum(1 for r in valid if r.camera_id not in roi_map),
    }
    for view in ("R0", "R1", "R3", "R4"):
        hs = []
        for r in valid:
            ch, cw = view_crop_shape(
                int(r.width or 0), int(r.height or 0), roi_map.get(r.camera_id), view
            )
            hs.append((ch, cw))
        out[view] = {
            "mean_crop_h": round(float(np.mean([h for h, _ in hs])), 1),
            "mean_crop_w": round(float(np.mean([w for _, w in hs])), 1),
            "min_side": int(min(min(h, w) for h, w in hs)),
            "max_side": int(max(max(h, w) for h, w in hs)),
        }
    (REPORT_DIR / "ice_type_v32_view_geometry_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--settings", default=DEFAULT_SETTINGS)
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    settings = [s.split(":") for s in args.settings.split(",") if s.strip()]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for d in (PRED_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    )
    raw.setdefault("settings", {})
    raw["meta"] = {
        "readout": "ml_patch_attn",
        "seeds": seeds,
        "protocol": "monitor_holdout",
        "mask": "v32 valid mask",
    }
    geo = _write_geometry_audit()
    raw["geometry_audit"] = geo

    for view, size_s in settings:
        size = int(size_s)
        key = f"{view}_{size}"
        if key in raw["settings"] and len(raw["settings"][key].get("seeds", [])) == len(seeds):
            continue
        t0 = time.perf_counter()
        if view == "R5":
            c0 = _load("R0", size)
            c1 = _load("R1", size)
            m0 = _ensure_masks("R0", size)
            m1 = _ensure_masks("R1", size)
            per = []
            for seed in seeds:
                r = _dual_head_train_eval(c0, c1, m0, m1, seed=seed, device=args.device)
                ev = r["ev"]
                per.append(
                    {
                        "seed": seed,
                        "macro_f1": ev["macro_f1"],
                        "accuracy": ev["accuracy"],
                        "balanced_accuracy": ev["balanced_accuracy"],
                        "best_epoch": ev["best_epoch"],
                        "best_val_macro_f1": ev["best_val_macro_f1"],
                        "train_seconds": ev["train_seconds"],
                        "n_params": ev["n_params"],
                    }
                )
                print(f"[P3] {key} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
            raw["settings"][key] = {
                "view": view,
                "image_size": size,
                "seeds": per,
                "summary": seed_summary([s["macro_f1"] for s in per]),
            }
        else:
            caches = _load(view, size)
            masks = _ensure_masks(view, size)
            per = []
            for seed in seeds:
                r = train_eval_token_head(
                    "ml_patch_attn",
                    caches,
                    masks,
                    seed=seed,
                    device=args.device,
                    epochs=40,
                    hidden=512,
                    dropout=0.2,
                    boot=1000,
                )
                ev = r["ev"]
                per.append(
                    {
                        "seed": seed,
                        "macro_f1": ev["macro_f1"],
                        "accuracy": ev["accuracy"],
                        "balanced_accuracy": ev["balanced_accuracy"],
                        "best_epoch": ev["best_epoch"],
                        "best_val_macro_f1": ev["best_val_macro_f1"],
                        "train_seconds": ev["train_seconds"],
                        "n_params": ev["n_params"],
                    }
                )
                np.savez(
                    PRED_DIR / f"views_{view}_{size}_seed{seed}.npz",
                    logits=r["logits"].astype(np.float32),
                    y=np.asarray(caches["test"]["y"], dtype=np.int64),
                    image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
                )
                torch.save(r["head_state"], CKPT_DIR / f"views_{view}_{size}_seed{seed}.pt")
                print(f"[P3] {key} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
            raw["settings"][key] = {
                "view": view,
                "image_size": size,
                "seeds": per,
                "summary": seed_summary([s["macro_f1"] for s in per]),
            }
        OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        print(
            f"[P3] {key} summary={raw['settings'][key]['summary']} ({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )

    # CSV
    rows: list[dict[str, Any]] = []
    for key, item in raw["settings"].items():
        for s in item["seeds"]:
            rows.append(
                {
                    "setting": key,
                    "view": item["view"],
                    "image_size": item["image_size"],
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s.get("accuracy", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "best_epoch": s.get("best_epoch", ""),
                    "best_val_macro_f1": s.get("best_val_macro_f1", ""),
                    "n_params": s.get("n_params", ""),
                    "train_seconds": s.get("train_seconds", ""),
                }
            )
    # add R1_224 M0 baseline (from P2)
    p2 = json.loads((REPORT_DIR / "ice_type_v32_patch_readout.json").read_text(encoding="utf-8"))
    for s in p2["readouts"]["ml_patch_attn"]["seeds"]:
        rows.append(
            {
                "setting": "R1_224",
                "view": "R1",
                "image_size": 224,
                "seed": s["seed"],
                "macro_f1": s["macro_f1"],
                "accuracy": s.get("accuracy", ""),
                "balanced_accuracy": s.get("balanced_accuracy", ""),
                "best_epoch": s.get("best_epoch", ""),
                "best_val_macro_f1": s.get("best_val_macro_f1", ""),
                "n_params": s.get("n_params", ""),
                "train_seconds": s.get("train_seconds", ""),
            }
        )
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("[P3] wrote", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
