"""PLAN V3.1 P6：BiTex 四种数据增强的独立消融（A0–A5）。

固定 P1 最佳固定读出与 R1 224 视觉缓存：只改 train 增强，val/test 永不增强。
A1–A5 用 `extract_v31.py --augment A* --variant aug_A*` 抽取的 train 特征缓存。

产物：
- v3_1_p6_bitex_augmentation_ablation.csv
- v3_1_p6_augmentation_config_registry.json
- v3_1_p6_augmentation_report.md
- v3_1_p6_raw.json

用法：
    python scripts/run_v31_p6.py --device cuda:3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig
from grid_ice_vision.training.ice_type.v31_eval import (
    load_view,
    mean_std,
    train_fixed_head,
)
from grid_ice_vision.training.ice_type.v31_train import fixed_readout_matrix

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p6_raw.json"
GROUPS = ["A0", "A1", "A2", "A3", "A4", "A5"]


def _pick_readout() -> str:
    p = REPORT_DIR / "v3_1_p1_raw.json"
    fixed = (
        "cls_final",
        "patch_mean_final",
        "cls_patch_mean_final",
        "ml_cls_concat",
        "ml_patch_mean_concat",
        "mid_patch_final_cls",
    )
    if not p.exists():
        return "cls_patch_mean_final"
    raw = json.loads(p.read_text(encoding="utf-8"))
    cands = [
        (v["mean_macro_f1"], v["readout"])
        for v in raw.get("readout", {}).values()
        if v.get("readout") in fixed
    ]
    cands.sort(reverse=True)
    return str(cands[0][1]) if cands else "cls_patch_mean_final"


def _variant(group: str) -> str:
    return "base" if group == "A0" else f"aug_{group}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = (
        json.loads(RAW_JSON.read_text(encoding="utf-8")) if RAW_JSON.exists() else {}
    )
    raw.setdefault("groups", {})
    readout = raw.get("readout") or _pick_readout()
    raw["readout"] = readout
    print(f"[P6] readout={readout}", flush=True)

    # 配置注册表
    registry = {
        "protocol": "monitor_holdout",
        "view": "R1",
        "image_size": 224,
        "readout": readout,
        "augment_seed": 42,
        "groups": {},
    }
    for g in GROUPS:
        registry["groups"][g] = BitexAugConfig(group=g, seed=42).describe()  # type: ignore[arg-type]

    c0 = load_view("monitor_holdout", "R1", 224)
    y = {s: np.asarray(c0[s]["y"], dtype=np.int64) for s in ("train", "val", "test")}
    x_va = fixed_readout_matrix(c0["val"], readout)
    x_te = fixed_readout_matrix(c0["test"], readout)
    ctest = c0["test"]

    t0 = time.perf_counter()
    for g in GROUPS:
        if g in raw["groups"] and len(raw["groups"][g].get("seeds", [])) == len(seeds):
            continue
        variant = _variant(g)
        try:
            c = load_view("monitor_holdout", "R1", 224, variant=variant)
            x_tr = fixed_readout_matrix(c["train"], readout)
        except FileNotFoundError as exc:
            print(f"[P6] {g} cache missing: {exc}", flush=True)
            continue
        print(f"[P6] {g} ({variant}) ...", flush=True)
        per_seed = []
        for seed in seeds:
            ev = train_fixed_head(
                x_tr,
                y["train"],
                x_va,
                y["val"],
                x_te,
                ctest,
                seed=seed,
                epochs=args.epochs,
                hidden=512,
                dropout=0.2,
                device=args.device,
                boot=1000,
            )
            per_seed.append(ev)
        f1s = [s["macro_f1"] for s in per_seed]
        raw["groups"][g] = {
            "variant": variant,
            "seeds": per_seed,
            "mean_macro_f1": mean_std(f1s)[0],
            "std_macro_f1": mean_std(f1s)[1],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {g}: mean={raw['groups'][g]['mean_macro_f1']}", flush=True)

    # CSV
    rows = []
    base_mean = raw["groups"]["A0"]["mean_macro_f1"] if "A0" in raw["groups"] else None
    for g in GROUPS:
        item = raw["groups"].get(g)
        if not item:
            continue
        for s in item["seeds"]:
            ci = s.get("macro_f1_ci") or {}
            rows.append(
                {
                    "group": g,
                    "variant": item["variant"],
                    "seed": s["seed"],
                    "n_test": s.get("n_test", ""),
                    "macro_f1": s.get("macro_f1", ""),
                    "balanced_accuracy": s.get("balanced_accuracy", ""),
                    "accuracy": s.get("accuracy", ""),
                    "macro_f1_ci_low": ci.get("ci_low", ""),
                    "macro_f1_ci_high": ci.get("ci_high", ""),
                    "worst_k_camera": (s.get("worst_group") or {}).get("worst_k_mean_macro_f1", ""),
                    "val_macro_f1": s.get("best_val_macro_f1", ""),
                    "best_epoch": s.get("best_epoch", ""),
                    "n_params": s.get("n_params", ""),
                    "train_seconds": s.get("train_seconds", ""),
                    "delta_vs_A0": round(float(s.get("macro_f1", 0)) - float(base_mean or 0), 4),
                }
            )
    _write_csv(REPORT_DIR / "v3_1_p6_bitex_augmentation_ablation.csv", rows)
    (REPORT_DIR / "v3_1_p6_augmentation_config_registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _write_report(raw, registry)
    RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[P6] done in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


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


def _write_report(raw: dict[str, Any], registry: dict[str, Any]) -> None:
    lines = ["# PLAN V3.1 P6：BiTex 四种数据增强独立消融报告\n"]
    lines.append(
        f"- 固定：R1 ROI 224，DINOv3 ViT-S/16 冻结特征，读出 `{raw.get('readout')}`，"
        "3 seeds（42/43/44）。"
    )
    lines.append("- 只改 train 增强；val/test 永不增强；同一原图增强后继承原 split。\n")
    lines.append("| 组 | 增强 | mean Macro-F1 | std | Δ vs A0 |")
    lines.append("|---|---|---:|---:|---:|")
    base = raw["groups"].get("A0", {}).get("mean_macro_f1", 0) or 0
    for g in GROUPS:
        it = raw["groups"].get(g)
        if not it:
            continue
        d = round(it["mean_macro_f1"] - base, 4)
        lines.append(
            f"| {g} | {registry['groups'][g].get('group')} | "
            f"{it['mean_macro_f1']} | {it['std_macro_f1']} | {d:+.4f} |"
        )
    lines.append("\n## 增强配置\n")
    lines.append("| 组 | 设定 |")
    lines.append("|---|---|")
    desc = {
        "A0": "无增强",
        "A1": "水平翻转 p=0.5",
        "A2": "高斯噪声 sigma ~ U(0.01,0.05)（[0,1] 像素空间，×255 换算）",
        "A3": "亮度增强 像素乘数 ~ U(1.1,1.3)",
        "A4": "亮度降低 像素乘数 ~ U(0.7,0.9)",
        "A5": (
            "A1–A4 独立组合：hflip p=0.5, noise p=0.5, brighten p=0.25, "
            "darken p=0.25，顺序 hflip→noise→brighten→darken"
        ),
    }
    for g in GROUPS:
        lines.append(f"| {g} | {desc[g]} |")
    lines.append("\n## 边界\n")
    lines.append("- 不调用 VLM、不做专家逐张标签保持验证；仅程序化像素范围/日志/类别指标检查。")
    lines.append(
        "- 主实验按论文正文的乘法系数实现；论文公式排版存在加减常数不一致，未声称为原代码复现。"
    )
    lines.append("- 负结果/无提升如实报告，不作为停止条件。")
    (REPORT_DIR / "v3_1_p6_augmentation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
