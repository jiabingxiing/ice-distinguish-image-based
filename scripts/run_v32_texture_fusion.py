# ruff: noqa: E501
"""PLAN V3.2 P5：最佳视觉 Patch readout + Patch 对齐纹理的双路融合消融（F0–F6 + 负对照）。

- F0 visual-only = P2 最佳 readout；
- F1 texture-only = P4 最佳纹理基线；
- F2 global concat / F3 patch concat / F4 gated residual / F5 texture-guided attn / F6 cross-attention；
- 负对照：texture shuffle across samples / patch order shuffle / texture zero。
- 输出：artifacts/reports/ice_type_v32_fusion_ablation.csv / .json

用法：
    python scripts/run_v32_texture_fusion.py --device cuda:2 --seeds 42,43,44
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
from grid_ice_vision.features.ice_type.fusion_v32 import FUSION_KINDS, build_fusion_head
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v31_train import (
    TrainConfig,
    train_torch_head,
)
from grid_ice_vision.training.ice_type.v32_cache import TEXTURE_CACHE_DIR, ensure_v32_dirs
from grid_ice_vision.training.ice_type.v32_eval import load_masks, seed_everything
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_fusion_ablation.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_fusion_ablation.json"
PATCH_JSON = REPORT_DIR / "ice_type_v32_patch_readout.json"
TEX_BASE_JSON = REPORT_DIR / "ice_type_v32_texture_baseline.json"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"


def _load_tex_tensor(
    name: str, split: str, mask: np.ndarray, scaler: dict[str, np.ndarray] | None = None
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    z = np.load(TEXTURE_CACHE_DIR / f"v32_tex_{name}_{split}.npz", allow_pickle=False)
    tok = z["tokens"].astype(np.float32)
    valid = z["valid"].astype(bool) & mask
    if scaler is None:
        x = tok[valid]
        scaler = {
            "mu": x.mean(axis=0).astype(np.float32),
            "sd": (x.std(axis=0) + 1e-6).astype(np.float32),
        }
    out = (tok - scaler["mu"]) / scaler["sd"]
    out = np.where(valid[..., None], out, 0.0).astype(np.float32)
    return torch.from_numpy(out), scaler


def _train_eval_fusion(
    kind: str,
    seed: int,
    tr: dict[str, Any],
    va: dict[str, Any],
    te: dict[str, Any],
    cache_test: dict[str, Any],
    *,
    embed_dim: int,
    num_layers: int,
    tex_dim: int,
    device: str,
) -> dict[str, Any]:
    from grid_ice_vision.training.ice_type.v31_train import predict_torch_head
    from grid_ice_vision.training.ice_type.v32_eval import evaluate_v32

    seed_everything(seed)
    head = build_fusion_head(
        kind,
        embed_dim=embed_dim,
        num_layers=num_layers,
        texture_dim=tex_dim,
        hidden=512,
        dropout=0.2,
    )
    cfg = TrainConfig(
        epochs=40,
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
        head,
        tr,
        np.asarray(tr["_y"], dtype=np.int64),
        va,
        np.asarray(va["_y"], dtype=np.int64),
        cfg=cfg,
    )
    logits = predict_torch_head(head, te, device="cpu")
    ev = evaluate_v32(logits, cache_test, boot=1000, seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": int(sum(p.numel() for p in head.parameters())),
        }
    )
    return {"ev": ev, "logits": logits, "state": head.state_dict()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--skip-negative", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    ensure_v32_dirs()

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)
    embed_dim = int(caches["train"]["meta"]["embed_dim"])
    num_layers = len(caches["train"]["meta"]["layers_1based"])

    patch_raw = json.loads(PATCH_JSON.read_text(encoding="utf-8"))
    best_readout = patch_raw.get("best_readout", "ml_patch_attn")
    tex_raw = json.loads(TEX_BASE_JSON.read_text(encoding="utf-8"))
    choice = tex_raw.get("choice", {})
    screen = tex_raw.get("screen_logreg_macro_f1", {})
    # P5 使用「单配置最强」的 Patch 对齐纹理配置（screen logreg 最高）
    tex_name = (
        max(screen, key=lambda k: screen[k])
        if screen
        else choice.get("best_combo", "lglcm32_lbp8_w24")
    )
    print(f"[P5] best_readout={best_readout} tex_name={tex_name}", flush=True)

    # --- 组装 fusion token dict
    tr_tex, scaler = _load_tex_tensor(tex_name, "train", masks["train"])
    va_tex, _ = _load_tex_tensor(tex_name, "val", masks["val"], scaler)
    te_tex, _ = _load_tex_tensor(tex_name, "test", masks["test"], scaler)
    tex_dim = int(tr_tex.shape[-1])

    def _mk(split: str, tex: torch.Tensor) -> dict[str, Any]:
        c = caches[split]
        d = {
            "tokens": {
                "patch": torch.from_numpy(np.asarray(c["patch"], dtype=np.float16)),
                "cls": torch.from_numpy(np.asarray(c["cls"], dtype=np.float16)),
                "patch_mask": torch.from_numpy(masks[split]),
                "texture": tex,
            },
            "_y": np.asarray(c["y"], dtype=np.int64),
        }
        return d

    tr, va, te = _mk("train", tr_tex), _mk("val", va_tex), _mk("test", te_tex)

    raw: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    )
    raw.setdefault("fusion", {})
    raw["meta"] = {
        "best_readout": best_readout,
        "texture_config": tex_name,
        "texture_dim": tex_dim,
        "seeds": seeds,
    }

    t0 = time.perf_counter()
    for kind in FUSION_KINDS:
        if kind in raw["fusion"] and len(raw["fusion"][kind].get("seeds", [])) == len(seeds):
            continue
        per_seed = []
        for seed in seeds:
            r = _train_eval_fusion(
                kind,
                seed,
                tr,
                va,
                te,
                caches["test"],
                embed_dim=embed_dim,
                num_layers=num_layers,
                tex_dim=tex_dim,
                device=args.device,
            )
            ev = r["ev"]
            per_seed.append(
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
                PRED_DIR / f"fusion_{kind}_seed{seed}.npz",
                logits=r["logits"].astype(np.float32),
                y=np.asarray(caches["test"]["y"], dtype=np.int64),
                image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
                meta=np.asarray(json.dumps({"fusion": kind, "seed": seed, "texture": tex_name})),
            )
            torch.save(r["state"], CKPT_DIR / f"fusion_{kind}_seed{seed}.pt")
            print(f"[P5] {kind} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
        raw["fusion"][kind] = {
            "seeds": per_seed,
            "summary": seed_summary([s["macro_f1"] for s in per_seed]),
            "n_params": per_seed[0]["n_params"],
        }
        OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 负对照（对 gated_residual 最佳融合）
    neg_arch = "gated_residual"
    if not args.skip_negative:
        raw.setdefault("negatives", {})
        for neg in ("texture_shuffle", "patch_permutation", "texture_zero"):
            if neg in raw["negatives"]:
                continue
            if neg == "texture_shuffle":
                g = torch.Generator().manual_seed(20261222)
                perm = torch.randperm(tr["tokens"]["texture"].shape[0], generator=g).numpy()
                tr2 = dict(tr)
                tr2["tokens"] = dict(tr["tokens"])
                tr2["tokens"]["texture"] = tr["tokens"]["texture"][perm]
                va2 = dict(va)
                va2["tokens"] = dict(va["tokens"])
                va2["tokens"]["texture"] = va["tokens"]["texture"][
                    torch.randperm(va["tokens"]["texture"].shape[0], generator=g).numpy()
                ]
                te2 = dict(te)
                te2["tokens"] = dict(te["tokens"])
                te2["tokens"]["texture"] = te["tokens"]["texture"][
                    torch.randperm(te["tokens"]["texture"].shape[0], generator=g).numpy()
                ]
            elif neg == "patch_permutation":
                g = torch.Generator().manual_seed(20261223)

                def _perm(tt: torch.Tensor, g: torch.Generator = g) -> torch.Tensor:
                    n, p, _ = tt.shape
                    out = torch.empty_like(tt)
                    for i in range(n):
                        perm = torch.randperm(p, generator=g)
                        out[i] = tt[i][perm]
                    return out

                tr2 = dict(tr)
                tr2["tokens"] = dict(tr["tokens"])
                tr2["tokens"]["texture"] = _perm(tr["tokens"]["texture"])
                va2 = dict(va)
                va2["tokens"] = dict(va["tokens"])
                va2["tokens"]["texture"] = _perm(va["tokens"]["texture"])
                te2 = dict(te)
                te2["tokens"] = dict(te["tokens"])
                te2["tokens"]["texture"] = _perm(te["tokens"]["texture"])
            else:  # texture_zero
                tr2 = dict(tr)
                tr2["tokens"] = dict(tr["tokens"])
                tr2["tokens"]["texture"] = torch.zeros_like(tr["tokens"]["texture"])
                va2 = dict(va)
                va2["tokens"] = dict(va["tokens"])
                va2["tokens"]["texture"] = torch.zeros_like(va["tokens"]["texture"])
                te2 = dict(te)
                te2["tokens"] = dict(te["tokens"])
                te2["tokens"]["texture"] = torch.zeros_like(te["tokens"]["texture"])
            per_seed = []
            for seed in seeds:
                r = _train_eval_fusion(
                    neg_arch,
                    seed,
                    tr2,
                    va2,
                    te2,
                    caches["test"],
                    embed_dim=embed_dim,
                    num_layers=num_layers,
                    tex_dim=tex_dim,
                    device=args.device,
                )
                ev = r["ev"]
                per_seed.append(
                    {
                        "seed": seed,
                        "macro_f1": ev["macro_f1"],
                        "accuracy": ev["accuracy"],
                        "balanced_accuracy": ev["balanced_accuracy"],
                    }
                )
            raw["negatives"][neg] = {
                "arch": neg_arch,
                "seeds": per_seed,
                "summary": seed_summary([s["macro_f1"] for s in per_seed]),
            }
            OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[P5] negative {neg}: {raw['negatives'][neg]['summary']}", flush=True)

    # ---- 汇总 CSV（F0/F1 来自 P2/P4 记录）
    rows: list[dict[str, Any]] = []
    p2 = patch_raw["readouts"][best_readout]
    for s in p2["seeds"]:
        rows.append(
            {
                "f_id": "F0",
                "arch": f"visual_only:{best_readout}",
                "seed": s["seed"],
                "macro_f1": s["macro_f1"],
                "accuracy": s.get("accuracy", ""),
                "balanced_accuracy": s.get("balanced_accuracy", ""),
                "note": "P2 best readout",
            }
        )
    # F1: texture best baseline (from P4 raw: pick max mean across T1..T3 torch_mlp)
    tf = tex_raw.get("feature_sets", {})
    cand = []
    for tid in ("T1", "T2", "T3"):
        if tid in tf and "mlp" in tf[tid]:
            cand.append((tf[tid]["mlp"]["mean"], tid))
    if cand:
        best_tid = max(cand)[1]
        for e in tf[best_tid]["mlp"]["per_seed"]:
            rows.append(
                {
                    "f_id": "F1",
                    "arch": f"texture_only:{best_tid}",
                    "seed": e.get("seed"),
                    "macro_f1": e["macro_f1"],
                    "accuracy": e.get("accuracy", ""),
                    "balanced_accuracy": e.get("balanced_accuracy", ""),
                    "note": "P4 best texture baseline",
                }
            )
    for i, kind in enumerate(FUSION_KINDS):
        if kind not in raw["fusion"]:
            continue
        for s in raw["fusion"][kind]["seeds"]:
            rows.append(
                {
                    "f_id": f"F{2 + i}",
                    "arch": kind,
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s.get("accuracy", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "note": "fusion",
                }
            )
    for neg, item in raw.get("negatives", {}).items():
        for s in item["seeds"]:
            rows.append(
                {
                    "f_id": f"NEG:{neg}",
                    "arch": item.get("arch", ""),
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s.get("accuracy", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "note": "negative control",
                }
            )
    if rows:
        fields: list[str] = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print(f"[P5] done in {time.perf_counter() - t0:.1f}s -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
