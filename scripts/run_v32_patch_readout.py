# ruff: noqa: E501
"""PLAN V3.2 P2：多层 Patch Attention 改进（M0–M3）3 seeds + 注意力可视化 + Patch Occlusion。

- 数据：SCUT Monitor-Holdout，R1/224，Block 3/6/9/12，frozen DINOv3 ViT-S/16，valid mask。
- 候选：M0 ml_patch_attn（V3.1 原式）；M1 layer_specific；M2a layer_static；M2b layer_dynamic；M3 cls_guided。
- 产物：artifacts/reports/ice_type_v32_patch_readout.csv / .json
        artifacts/reports/ice_type_v32_patch_visualization/
        artifacts/reports/ice_type_v32_patch_occlusion.csv
        artifacts/ice_type/v32/{predictions,checkpoints,attention_maps}/

用法：
    python scripts/run_v32_patch_readout.py --device cuda:2 --seeds 42,43,44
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
from grid_ice_vision.data.transforms.common import letterbox, load_image
from grid_ice_vision.features.ice_type.patch_readout_v32 import (
    attention_entropy,
    attention_topk_ratio,
)
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v32_eval import load_masks, train_eval_token_head
from grid_ice_vision.training.ice_type.v32_protocol import PATCH_READOUTS, seed_summary
from grid_ice_vision.training.ice_type.v32_train import (
    TokenHeadV32,
    make_token_inputs,
    predict_with_attention,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_patch_readout.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_patch_readout.json"
VIZ_DIR = REPORT_DIR / "ice_type_v32_patch_visualization"
OCC_CSV = REPORT_DIR / "ice_type_v32_patch_occlusion.csv"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"
ATTN_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "attention_maps"

#: M0–M3 的定义（计划 §6.7）
READOUT_DESC = {
    "ml_patch_attn": "M0 当前 ml_patch_attn（共享 AttentionPooling + 层间算术平均）",
    "ml_patch_attn_layer_specific": "M1 每层独立 AttentionPooling，层间算术平均",
    "ml_patch_attn_layer_static": "M2a 共享池化 + 可学习静态层权重 softmax",
    "ml_patch_attn_layer_dynamic": "M2b 每层独立池化 + 样本自适应层权重",
    "ml_patch_attn_cls_guided": "M3 CLS 作 query 的单头缩放点积注意力，层间平均",
}

_IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _to_rgb_u8(view_bgr: np.ndarray, size: int) -> np.ndarray:
    """letterbox 后的 BGR uint8 → RGB uint8（只用于可视化）。"""
    lb = letterbox(view_bgr, size, 114)
    return np.ascontiguousarray(lb[:, :, ::-1])


def _save_visualization(
    best_kind: str,
    seed: int,
    caches: dict[str, Any],
    masks: dict[str, np.ndarray],
    record: dict[str, Any],
) -> dict[str, Any]:
    """把 best readout 的 attention 做成 2D 热力图 + 原图 overlay + 统计。"""
    import cv2

    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    grid = tuple(int(v) for v in caches["test"]["patch_grid"])

    head = TokenHeadV32(
        best_kind,
        embed_dim=int(caches["test"]["meta"]["embed_dim"]),
        num_layers=len(caches["test"]["meta"]["layers_1based"]),
        hidden=512,
        dropout=0.2,
    )
    sd = torch.load(
        CKPT_DIR / f"patch_readout_{best_kind}_seed{seed}.pt", map_location="cpu", weights_only=True
    )
    head.load_state_dict(sd)
    head.eval()

    toks = {"tokens": make_token_inputs(caches["test"], masks["test"])}
    logits, pw, lw = predict_with_attention(head, toks, device="cuda:2", batch_size=64)
    np.savez_compressed(
        ATTN_DIR / f"patch_attention_{best_kind}_seed{seed}_test.npz",
        patch_weights=pw.astype(np.float32),
        layer_weights=(lw if lw is not None else np.zeros((0,))),
    )

    pred = logits.argmax(1)
    y = np.asarray(caches["test"]["y"], dtype=np.int64)
    ids = np.asarray(caches["test"]["image_ids"]).astype(str)
    n = len(y)

    w = torch.from_numpy(pw.astype(np.float32))
    ent = attention_entropy(w).mean(dim=1).numpy()  # (N,)
    topk = attention_topk_ratio(w, k=20).mean(dim=1).numpy()
    # spatial centroid on normalized grid
    coords_y: list[float] = []
    coords_x: list[float] = []
    yy, xx = np.meshgrid(np.arange(grid[0]), np.arange(grid[1]), indexing="ij")
    flat_y, flat_x = yy.reshape(-1) / max(grid[0] - 1, 1), xx.reshape(-1) / max(grid[1] - 1, 1)
    for i in range(n):
        a = pw[i].mean(axis=0)
        coords_y.append(float((a * flat_y).sum() / max(a.sum(), 1e-12)))
        coords_x.append(float((a * flat_x).sum() / max(a.sum(), 1e-12)))

    stats_rows = [
        {
            "image_id": ids[i],
            "label": int(y[i]),
            "pred": int(pred[i]),
            "correct": int(pred[i] == y[i]),
            "entropy": round(float(ent[i]), 4),
            "topk20_ratio": round(float(topk[i]), 4),
            "centroid_y": round(coords_y[i], 3),
            "centroid_x": round(coords_x[i], 3),
        }
        for i in range(n)
    ]
    with (VIZ_DIR / "patch_attention_stats_best.csv").open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(stats_rows[0]))
        wtr.writeheader()
        wtr.writerows(stats_rows)

    # 按类抽样：每类 1 correct + 1 wrong
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.manifest import load_manifest

    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    rec_by_id = {r.image_id: r for r in recs}
    picked: list[int] = []
    for c in range(4):
        idxc = np.where(y == c)[0]
        ok = idxc[pred[idxc] == c]
        bad = idxc[pred[idxc] != c]
        if len(ok):
            picked.append(int(ok[np.argmax(ent[ok])]))
        if len(bad):
            picked.append(int(bad[np.argmax(ent[bad])]))

    panels: list[np.ndarray] = []
    for i in picked:
        rec = rec_by_id[str(ids[i])]
        img = load_image(paths.native_path(paths.scut_root()) / rec.path)
        roi = roi_map.get(rec.camera_id)
        crop = resolve_view_crops(img, roi, "R1")["roi"]
        rgb = _to_rgb_u8(crop, 224)
        heat = pw[i].mean(axis=0).reshape(grid).astype(np.float32)
        heat = cv2.resize(heat, (224, 224), interpolation=cv2.INTER_NEAREST)
        hm = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-6)
        hc = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        overlay = (
            (0.55 * rgb.astype(np.float32) + 0.45 * hc.astype(np.float32))
            .clip(0, 255)
            .astype(np.uint8)
        )
        fname = f"sample_{i}_{'correct' if pred[i] == y[i] else 'wrong'}.png"
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        ax[0].imshow(rgb)
        ax[0].set_title(f"img {i} label={int(y[i])} pred={int(pred[i])}")
        ax[0].axis("off")
        ax[1].imshow(overlay)
        ax[1].set_title("attention overlay")
        ax[1].axis("off")
        fig.tight_layout()
        fig.savefig(VIZ_DIR / fname, dpi=110)
        plt.close(fig)
        panels.append(overlay)

    # 汇总图
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for j, ax in enumerate(axes.ravel()):
        if j < len(picked):
            i = picked[j]
            heat = pw[i].mean(axis=0).reshape(grid).astype(np.float32)
            ax.imshow(heat, cmap="jet")
            ax.set_title(f"i={i} y={int(y[i])} p={int(pred[i])} ent={ent[i]:.2f}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "summary_grid.png", dpi=110)
    plt.close(fig)

    return {
        "best_readout": best_kind,
        "seed": seed,
        "n_test": n,
        "mean_entropy": round(float(ent.mean()), 4),
        "mean_topk20_ratio": round(float(topk.mean()), 4),
        "sample_panels": picked,
        "files": ["summary_grid.png", "patch_attention_stats_best.csv"],
    }


def _occlusion(
    kind: str,
    seed: int,
    caches: dict[str, Any],
    masks: dict[str, np.ndarray],
    *,
    k_frac: float = 0.1,
) -> dict[str, Any]:
    """Patch Occlusion：top-k 高注意力 / 随机 / 低注意力 patch 置零，比较 logit/概率变化。"""
    meta = caches["test"]["meta"]
    head = TokenHeadV32(
        kind,
        embed_dim=int(meta["embed_dim"]),
        num_layers=len(meta["layers_1based"]),
        hidden=512,
        dropout=0.2,
    )
    head.load_state_dict(
        torch.load(
            CKPT_DIR / f"patch_readout_{kind}_seed{seed}.pt", map_location="cpu", weights_only=True
        )
    )
    head.eval()
    toks = make_token_inputs(caches["test"], masks["test"])
    y = np.asarray(caches["test"]["y"], dtype=np.int64)
    logits0, pw, _ = predict_with_attention(head, {"tokens": toks}, device="cuda:2", batch_size=64)
    prob0 = torch.softmax(torch.from_numpy(logits0), 1).numpy()
    p_true0 = prob0[np.arange(len(y)), y]

    patch = toks["patch"].clone()  # (N,L,G,C) float16
    attn = pw.mean(axis=1)  # (N,G)
    mask = masks["test"]
    n, g = attn.shape[0], attn.shape[1]
    k = max(1, round(k_frac * g))
    rng = np.random.default_rng(20261222)

    def _run(mask_sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pt = patch.clone()
        for i in range(n):
            sel = mask_sel[i]
            pt[i][:, sel, :] = 0
        toks2 = dict(toks)
        toks2["patch"] = pt
        lg, _, _ = predict_with_attention(head, {"tokens": toks2}, device="cuda:2", batch_size=64)
        return lg, torch.softmax(torch.from_numpy(lg), 1).numpy()

    topk_sel = np.zeros((n, g), dtype=bool)
    low_sel = np.zeros((n, g), dtype=bool)
    rnd_sel = np.zeros((n, g), dtype=bool)
    for i in range(n):
        valid = np.where(mask[i])[0]
        order = valid[np.argsort(-attn[i][valid])]
        topk_sel[i, order[:k]] = True
        low_sel[i, order[-k:]] = True
        rnd_sel[i, rng.choice(valid, size=min(k, len(valid)), replace=False)] = True

    rows: list[dict[str, Any]] = []
    base_pred = logits0.argmax(1)
    for name, sel in (("topk", topk_sel), ("random", rnd_sel), ("low", low_sel)):
        lg, pr = _run(sel)
        p_true = pr[np.arange(n), y]
        rows.append(
            {
                "readout": kind,
                "seed": seed,
                "occlusion": name,
                "k_frac": k_frac,
                "k": k,
                "mean_p_true_before": round(float(p_true0.mean()), 4),
                "mean_p_true_after": round(float(p_true.mean()), 4),
                "mean_p_true_drop": round(float(p_true0.mean() - p_true.mean()), 4),
                "mean_logit_true_drop": round(
                    float((logits0[np.arange(n), y] - lg[np.arange(n), y]).mean()), 4
                ),
                "accuracy_after": round(float((lg.argmax(1) == y).mean()), 4),
                "flip_rate": round(float((lg.argmax(1) != base_pred).mean()), 4),
            }
        )
    return {"rows": rows}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--readouts", default=",".join(PATCH_READOUTS))
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    readouts = [s.strip() for s in args.readouts.split(",") if s.strip()]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for d in (CKPT_DIR, PRED_DIR, ATTN_DIR):
        d.mkdir(parents=True, exist_ok=True)

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)
    embed_dim = int(caches["train"]["meta"]["embed_dim"])
    num_layers = len(caches["train"]["meta"]["layers_1based"])

    raw: dict[str, Any] = {
        "readouts": {},
        "meta": {"protocol": "monitor_holdout", "view": "R1", "image_size": 224, "seeds": seeds},
    }
    if OUT_JSON.exists():
        raw = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    for kind in readouts:
        if kind in raw["readouts"] and len(raw["readouts"][kind].get("seeds", [])) == len(seeds):
            print(f"[P2] skip done {kind}")
            continue
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            r = train_eval_token_head(
                kind,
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
            per_seed.append(
                {
                    "seed": seed,
                    "macro_f1": ev["macro_f1"],
                    "accuracy": ev["accuracy"],
                    "balanced_accuracy": ev["balanced_accuracy"],
                    "macro_f1_ci": ev.get("macro_f1_ci"),
                    "per_class": ev.get("per_class"),
                    "worst_group": ev.get("worst_group"),
                    "best_epoch": ev["best_epoch"],
                    "best_val_macro_f1": ev["best_val_macro_f1"],
                    "train_seconds": ev["train_seconds"],
                    "n_params": ev["n_params"],
                }
            )
            np.savez(
                PRED_DIR / f"patch_readout_{kind}_seed{seed}.npz",
                logits=r["logits"].astype(np.float32),
                y=np.asarray(caches["test"]["y"], dtype=np.int64),
                image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
                meta=np.asarray(
                    json.dumps({"readout": kind, "seed": seed, "view": "R1", "image_size": 224})
                ),
            )
            torch.save(r["head_state"], CKPT_DIR / f"patch_readout_{kind}_seed{seed}.pt")
            print(
                f"[P2] {kind} seed={seed} macro_f1={ev['macro_f1']} n_params={ev['n_params']}",
                flush=True,
            )
        raw["readouts"][kind] = {
            "readout": kind,
            "description": READOUT_DESC.get(kind, ""),
            "dim": embed_dim,
            "seeds": per_seed,
            "summary": seed_summary([s["macro_f1"] for s in per_seed]),
            "n_params": per_seed[0]["n_params"],
        }
        OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[P2] {kind} summary={raw['readouts'][kind]['summary']}", flush=True)

    # ---- CSV
    rows: list[dict[str, Any]] = []
    for kind, item in raw["readouts"].items():
        for s in item["seeds"]:
            ci = s.get("macro_f1_ci") or {}
            rows.append(
                {
                    "readout": kind,
                    "seed": s["seed"],
                    "macro_f1": s["macro_f1"],
                    "accuracy": s["accuracy"],
                    "balanced_accuracy": s["balanced_accuracy"],
                    "ci_low": ci.get("ci_low", ""),
                    "ci_high": ci.get("ci_high", ""),
                    "best_epoch": s.get("best_epoch", ""),
                    "best_val_macro_f1": s.get("best_val_macro_f1", ""),
                    "train_seconds": s.get("train_seconds", ""),
                    "n_params": s.get("n_params", ""),
                    "worst_k_camera": (s.get("worst_group") or {}).get("worst_k_mean_macro_f1", ""),
                    "group_mean_camera": (s.get("worst_group") or {}).get(
                        "group_mean_macro_f1", ""
                    ),
                }
            )
    _write_csv(OUT_CSV, rows)

    # ---- best readout
    best_kind = max(raw["readouts"], key=lambda k: raw["readouts"][k]["summary"]["mean"])
    print(f"[P2] best readout = {best_kind}")
    raw["best_readout"] = best_kind

    # attention stats for all readouts (seed 42 checkpoint)
    attn_lines: list[dict[str, Any]] = []
    for kind in raw["readouts"]:
        try:
            head = TokenHeadV32(
                kind, embed_dim=embed_dim, num_layers=num_layers, hidden=512, dropout=0.2
            )
            sd = torch.load(
                CKPT_DIR / f"patch_readout_{kind}_seed42.pt", map_location="cpu", weights_only=True
            )
            head.load_state_dict(sd)
            head.eval()
            _, pw, _ = predict_with_attention(
                head,
                {"tokens": make_token_inputs(caches["test"], masks["test"])},
                device="cuda:2",
                batch_size=64,
            )
            w = torch.from_numpy(pw.astype(np.float32))
            attn_lines.append(
                {
                    "readout": kind,
                    "seed": 42,
                    "mean_entropy": round(float(attention_entropy(w).mean()), 4),
                    "mean_topk20_ratio": round(float(attention_topk_ratio(w, 20).mean()), 4),
                }
            )
        except Exception as e:  # pragma: no cover
            print("attn stats failed", kind, e)
    (REPORT_DIR / "ice_type_v32_patch_attention_stats.csv").write_text(
        "\n".join(
            [",".join(attn_lines[0].keys())]
            + [",".join(str(v) for v in r.values()) for r in attn_lines]
        )
        + "\n",
        encoding="utf-8",
    )
    raw["attention_stats"] = attn_lines

    # ---- attention visualization + occlusion for the best readout (seed 42)
    viz = _save_visualization(best_kind, 42, caches, masks, raw["readouts"][best_kind])
    raw["visualization"] = viz
    occ = _occlusion(best_kind, 42, caches, masks)
    # also M0 for comparison when best != M0
    if best_kind != "ml_patch_attn":
        occ2 = _occlusion("ml_patch_attn", 42, caches, masks)
        occ["rows"] = occ["rows"] + occ2["rows"]
    _write_csv(OCC_CSV, occ["rows"])
    raw["occlusion"] = occ["rows"]
    OUT_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[P2] done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
