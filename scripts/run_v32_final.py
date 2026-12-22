"""PLAN V3.2 P8：最终候选冻结 + 5 seeds（42–46）统一评估 → ice_type_v32_seed_summary.csv。

候选（最多 3 个，由 P2/P5/P7 的 3-seed 结果选）：
  1. 纯视觉最佳 Patch readout（P2）；
  2. 最佳 Patch + 空间纹理融合（P5）；
  3. 最佳域鲁棒训练版本（P7，如有）。
配置冻结后跑 5 seeds；历史 42–44 结果从原 JSON 读取，补跑 45–46。

用法：
    python scripts/run_v32_final.py --device cuda:2
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v32_eval import (
    load_masks,
    train_eval_token_head,
)
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_seed_summary.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_final_seeds.json"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, PROJ / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _pick_candidates() -> list[dict[str, Any]]:
    p2 = json.loads((REPORT_DIR / "ice_type_v32_patch_readout.json").read_text(encoding="utf-8"))
    best_readout = max(p2["readouts"], key=lambda k: p2["readouts"][k]["summary"]["mean"])
    p5 = json.loads((REPORT_DIR / "ice_type_v32_fusion_ablation.json").read_text(encoding="utf-8"))
    best_fusion = max(p5["fusion"], key=lambda k: p5["fusion"][k]["summary"]["mean"])
    p7 = json.loads(
        (REPORT_DIR / "ice_type_v32_domain_generalization.json").read_text(encoding="utf-8")
    )
    dv = {k: v for k, v in p7.get("d_variants", {}).items() if k != "D1"}
    best_d = max(dv, key=lambda k: dv[k]["summary"]["mean"]) if dv else None
    cands = [
        {
            "candidate_id": "C1",
            "kind": "visual_readout",
            "name": best_readout,
            "desc": "纯视觉最佳 Patch readout",
        },
        {
            "candidate_id": "C2",
            "kind": "fusion",
            "name": best_fusion,
            "desc": "最佳 Patch + 空间纹理融合",
        },
    ]
    if best_d is not None:
        cands.append(
            {"candidate_id": "C3", "kind": "domain", "name": best_d, "desc": "最佳域鲁棒训练版本"}
        )
    return cands


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    cands = _pick_candidates()
    out: dict[str, Any] = (
        json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    )
    out["candidates"] = cands
    out.setdefault("results", {})

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)

    for c in cands:
        cid = c["candidate_id"]
        name = c["name"]
        kind = c["kind"]
        have = out["results"].get(cid, {}).get("seeds", [])
        for seed in seeds:
            if any(s["seed"] == seed for s in have):
                continue
            if kind == "visual_readout":
                r = train_eval_token_head(
                    name,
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
                logits = r["logits"]
                state = r["head_state"]
            elif kind == "fusion":
                mod = _load_script("run_v32_texture_fusion")
                # rebuild fusion inputs (same as run_v32_texture_fusion main)
                p5j = json.loads(
                    (REPORT_DIR / "ice_type_v32_fusion_ablation.json").read_text(encoding="utf-8")
                )
                tex_name = p5j["meta"]["texture_config"]
                tr_tex, scaler = mod._load_tex_tensor(tex_name, "train", masks["train"])
                va_tex, _ = mod._load_tex_tensor(tex_name, "val", masks["val"], scaler)
                te_tex, _ = mod._load_tex_tensor(tex_name, "test", masks["test"], scaler)

                def _mk(split: str, tex: torch.Tensor) -> dict[str, Any]:
                    cc = caches[split]
                    return {
                        "tokens": {
                            "patch": torch.from_numpy(np.asarray(cc["patch"], dtype=np.float16)),
                            "cls": torch.from_numpy(np.asarray(cc["cls"], dtype=np.float16)),
                            "patch_mask": torch.from_numpy(masks[split]),
                            "texture": tex,
                        },
                        "_y": np.asarray(cc["y"], dtype=np.int64),
                    }

                tr, va, te = _mk("train", tr_tex), _mk("val", va_tex), _mk("test", te_tex)
                rr = mod._train_eval_fusion(
                    name,
                    seed,
                    tr,
                    va,
                    te,
                    caches["test"],
                    embed_dim=int(caches["train"]["meta"]["embed_dim"]),
                    num_layers=len(caches["train"]["meta"]["layers_1based"]),
                    tex_dim=int(tr_tex.shape[-1]),
                    device=args.device,
                )
                ev = rr["ev"]
                logits = rr["logits"]
                state = rr["state"]
            else:  # domain
                modd = _load_script("run_v32_domain")
                rr = modd._train_d(name, caches, masks, seed=seed, device=args.device)
                ev = rr["ev"]
                logits = rr["logits"]
                state = None
            have.append(
                {
                    "seed": seed,
                    "macro_f1": ev["macro_f1"],
                    "accuracy": ev.get("accuracy"),
                    "balanced_accuracy": ev.get("balanced_accuracy"),
                    "best_epoch": ev.get("best_epoch"),
                    "best_val_macro_f1": ev.get("best_val_macro_f1"),
                }
            )
            np.savez(
                PRED_DIR / f"final_{cid}_{name}_seed{seed}.npz",
                logits=np.asarray(logits, dtype=np.float32),
                y=np.asarray(caches["test"]["y"], dtype=np.int64),
                image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
            )
            if state is not None:
                torch.save(state, CKPT_DIR / f"final_{cid}_{name}_seed{seed}.pt")
            print(f"[P8] {cid} {name} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
        out["results"][cid] = {
            "candidate_id": cid,
            "kind": kind,
            "name": name,
            "desc": c["desc"],
            "seeds": have,
            "summary": seed_summary([s["macro_f1"] for s in have]),
        }
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # CSV
    rows: list[dict[str, Any]] = []
    for cid, item in out["results"].items():
        for s in item["seeds"]:
            rows.append(
                {
                    "candidate_id": cid,
                    "kind": item["kind"],
                    "name": item["name"],
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s.get("accuracy", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "best_epoch": s.get("best_epoch", ""),
                    "best_val_macro_f1": s.get("best_val_macro_f1", ""),
                }
            )
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("[P8] wrote", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
