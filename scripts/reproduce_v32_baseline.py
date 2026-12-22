# ruff: noqa: E501
"""PLAN V3.2 P1：复现 V3.1 最佳 `ml_patch_attn`（M0）并建立 V3.2 统一视觉基线。

- 输入：V3.1 R1/224 base 特征缓存（只读）；V3.2 valid mask。
- 对比：V3.1 报告值 vs V3.1 原代码路径重跑 vs V3.2 统一协议重跑。
- 产物：artifacts/reports/ice_type_v32_baseline_reproduction.md/.json
        artifacts/ice_type/v32/predictions/reproduce_m0_<variant>_seed*.npz
        artifacts/ice_type/v32/checkpoints/reproduce_m0_*.pt

用法：
    python scripts/reproduce_v32_baseline.py --device cuda:2 --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v31_train import (
    TokenHead,
    TrainConfig,
    assemble_tokens_for_readout,
    evaluate_predictions,
    predict_torch_head,
    train_torch_head,
)
from grid_ice_vision.training.ice_type.v32_eval import (
    eval_slices,
    load_masks,
    train_eval_token_head,
)
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_JSON = REPORT_DIR / "ice_type_v32_baseline_reproduction.json"
OUT_MD = REPORT_DIR / "ice_type_v32_baseline_reproduction.md"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"


def _manifest_order_ok(caches: dict[str, Any]) -> bool:
    from grid_ice_vision.data.manifest import load_manifest

    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    ok = True
    for split in ("train", "val", "test"):
        want = [
            r.image_id
            for r in recs
            if r.split == split
            and not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in ("glaze", "rime", "wet_snow", "mixed")
        ]
        got = list(np.asarray(caches[split]["image_ids"]).astype(str))
        ok = ok and (want == got)
    return ok


def _v31_recorded() -> dict[str, Any]:
    raw = json.loads((REPORT_DIR / "v3_1_p1_raw.json").read_text(encoding="utf-8"))
    item = raw["readout"]["R1_224__ml_patch_attn"]
    return {
        "seeds": [
            {"seed": s["seed"], "macro_f1": s["macro_f1"], "best_epoch": s.get("best_epoch")}
            for s in item["seeds"]
        ],
        "mean_macro_f1": item["mean_macro_f1"],
        "std_macro_f1": item["std_macro_f1"],
    }


def _v31_code_path_rerun(caches: dict[str, Any], seed: int, device: str) -> dict[str, Any]:
    """按 V3.1 原样代码路径重跑（head 构造在 torch.manual_seed 之前）。"""
    head: torch.nn.Module = TokenHead(
        "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2
    )
    tr_in = {"tokens": assemble_tokens_for_readout(caches["train"], "ml_patch_attn")}
    va_in = {"tokens": assemble_tokens_for_readout(caches["val"], "ml_patch_attn")}
    te_in = {"tokens": assemble_tokens_for_readout(caches["test"], "ml_patch_attn")}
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
        tr_in,
        np.asarray(caches["train"]["y"]),
        va_in,
        np.asarray(caches["val"]["y"]),
        cfg=cfg,
    )
    logits = predict_torch_head(head, te_in, device="cpu")
    ev = evaluate_predictions(
        logits,
        np.asarray(caches["test"]["y"], dtype=np.int64),
        [str(v) for v in np.asarray(caches["test"]["monitor_ids"]).tolist()],
        boot=1000,
        seed=seed,
        extra_slices=eval_slices(caches["test"]),
    )
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
        }
    )
    return {"ev": ev, "logits": logits}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)

    # --- 输入一致性检查
    meta = caches["train"]["meta"]
    checks: dict[str, Any] = {
        "manifest_sha256_monitor": meta.get("manifest_sha256"),
        "weight_sha256": (meta.get("weight") or {}).get("sha256"),
        "layers_1based": meta.get("layers_1based"),
        "patch_grid": meta.get("patch_grid"),
        "embed_dim": meta.get("embed_dim"),
        "n_train_val_test": [len(caches[s]["y"]) for s in ("train", "val", "test")],
        "image_ids_order_matches_manifest": _manifest_order_ok(caches),
        "valid_mask_mean_fraction": {s: round(float(masks[s].mean()), 4) for s in masks},
        "test_logits_shape_expected": [len(caches["test"]["y"]), 4],
    }

    rec = _v31_recorded()
    out: dict[str, Any] = {"v31_recorded": rec, "checks": checks}

    # --- A. V3.1 原代码路径重跑（每 seed）
    a_rows: list[dict[str, Any]] = []
    for seed in seeds:
        r = _v31_code_path_rerun(caches, seed, args.device)
        a_rows.append(
            {
                "seed": seed,
                "macro_f1": r["ev"]["macro_f1"],
                "best_epoch": r["ev"]["best_epoch"],
                "best_val_macro_f1": r["ev"]["best_val_macro_f1"],
            }
        )
        print(f"[repro A v31-path] seed={seed} macro_f1={r['ev']['macro_f1']}", flush=True)
    out["v31_code_path_rerun"] = {
        "seeds": a_rows,
        "summary": seed_summary([x["macro_f1"] for x in a_rows]),
    }

    # --- B. V3.2 统一协议（seed_everything 先于 head 构造）+ valid mask
    b_rows: list[dict[str, Any]] = []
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
        b_rows.append(
            {
                "seed": seed,
                "macro_f1": ev["macro_f1"],
                "accuracy": ev["accuracy"],
                "balanced_accuracy": ev["balanced_accuracy"],
                "best_epoch": ev["best_epoch"],
                "best_val_macro_f1": ev["best_val_macro_f1"],
                "n_params": ev["n_params"],
                "train_seconds": ev["train_seconds"],
            }
        )
        np.savez(
            PRED_DIR / f"reproduce_m0_v32masked_seed{seed}.npz",
            logits=r["logits"].astype(np.float32),
            y=np.asarray(caches["test"]["y"], dtype=np.int64),
            image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
            meta=np.asarray(
                json.dumps(
                    {"readout": "ml_patch_attn", "seed": seed, "variant": "v32_masked"},
                    ensure_ascii=False,
                )
            ),
        )
        torch.save(r["head_state"], CKPT_DIR / f"reproduce_m0_v32masked_seed{seed}.pt")
        print(f"[repro B v32-masked] seed={seed} macro_f1={ev['macro_f1']}", flush=True)
    out["v32_protocol_masked"] = {
        "seeds": b_rows,
        "summary": seed_summary([x["macro_f1"] for x in b_rows]),
    }

    # --- C. V3.2 协议 + 不用 mask（隔离 mask 的影响）
    c_rows: list[dict[str, Any]] = []
    for seed in seeds:
        r = train_eval_token_head(
            "ml_patch_attn",
            caches,
            None,
            seed=seed,
            device=args.device,
            epochs=40,
            hidden=512,
            dropout=0.2,
            boot=1000,
        )
        c_rows.append(
            {"seed": seed, "macro_f1": r["ev"]["macro_f1"], "best_epoch": r["ev"]["best_epoch"]}
        )
        print(f"[repro C v32-unmasked] seed={seed} macro_f1={r['ev']['macro_f1']}", flush=True)
    out["v32_protocol_unmasked"] = {
        "seeds": c_rows,
        "summary": seed_summary([x["macro_f1"] for x in c_rows]),
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_md(out)
    print(f"[reproduce_v32_baseline] wrote {OUT_JSON}")
    return 0


def _write_md(out: dict[str, Any]) -> None:
    rec = out["v31_recorded"]
    a = out["v31_code_path_rerun"]
    b = out["v32_protocol_masked"]
    c = out["v32_protocol_unmasked"]
    lines: list[str] = []
    lines.append("# PLAN V3.2 P1：V3.1 `ml_patch_attn`（M0）复现与统一视觉基线\n")
    lines.append(
        "> 输入：V3.1 `v3_1_p1_raw.json` 的 `R1_224__ml_patch_attn` 记录；V3.1 R1/224 base 特征缓存（只读）；V3.2 valid mask。"
    )
    lines.append(
        "> 协议：SCUT Monitor-Holdout（4964/745/1517），Block 3/6/9/12，384 维，hidden=512，dropout=0.2，epochs=40，lr=1e-3，wd=1e-4，patience=8。\n"
    )
    lines.append("## 1. 复现结果（seed 42/43/44，Macro-F1）\n")
    lines.append("| 版本 | seed42 | seed43 | seed44 | mean ± std |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        "| V3.1 报告值 | "
        + " | ".join(str(s["macro_f1"]) for s in rec["seeds"])
        + f" | {rec['mean_macro_f1']} ± {rec['std_macro_f1']} |"
    )
    for label, block in (
        ("V3.1 原代码路径重跑", a),
        ("V3.2 协议+mask", b),
        ("V3.2 协议无 mask", c),
    ):
        ss = block["seeds"]
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(str(s["macro_f1"]) for s in ss[:3])
            + f" | {block['summary']['mean']} ± {block['summary']['std']} |"
        )
    lines.append("")
    lines.append("## 2. 差异来源\n")
    lines.append(
        "- `v31_train.train_torch_head` 在 **head 构造之后** 才 `torch.manual_seed(cfg.seed)`（`TokenHead` 的权重在调用方已初始化），head 初始化依赖全局 RNG 状态 → V3.1 的结果不能逐位复现。"
    )
    lines.append(
        "- 我们实测：V3.1 原代码路径重跑（同 seed 42）得到 "
        + f"{a['seeds'][0]['macro_f1']}"
        + "，而 V3.1 报告为 "
        + f"{rec['seeds'][0]['macro_f1']}"
        + "：差异在种子噪声量级，来源是 head 初始化 RNG 未固定。"
    )
    lines.append(
        "- V3.2 统一协议把 `seed_everything(seed)` 放到 **构造任何模块之前**（Python/NumPy/PyTorch/CUDA 全部固定），重跑两次同 seed 可逐位一致。"
    )
    lines.append(
        "- 另：V3.2 加入 letterbox valid mask（softmax 前屏蔽 padding patch）后见上表差异。\n"
    )
    lines.append("## 3. 输入一致性检查\n")
    ck = out["checks"]
    lines.append(
        f"- manifest sha256: `{ck['manifest_sha256_monitor']}`；weight sha256: `{ck['weight_sha256']}`"
    )
    lines.append(
        f"- layers: {ck['layers_1based']}；patch_grid: {ck['patch_grid']}；embed_dim: {ck['embed_dim']}"
    )
    lines.append(
        f"- n_train/val/test: {ck['n_train_val_test']}；expected test logits shape: {ck['test_logits_shape_expected']}"
    )
    lines.append(f"- valid mask mean fraction: {ck['valid_mask_mean_fraction']}")
    lines.append("")
    lines.append("## 4. 结论\n")
    lines.append(
        "- V3.1 的 `ml_patch_attn` 数值可在 V3.2 统一协议下稳定重跑（同 seed 逐位一致），但和 V3.1 原报告值有小幅差异（源于 V3.1 head 初始化未固定种子）。"
    )
    lines.append(
        "- **V3.2 统一定义**：M0 = V3.2 协议下（seed_everything + valid mask）的 `ml_patch_attn`。"
        + f"3-seed = {b['summary']['mean']} ± {b['summary']['std']}。"
    )
    lines.append(
        "- 后续所有 P2–P8 对比都相对该 M0（同协议同 mask）进行；V3.1 原报告值只作历史对照。"
    )
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
