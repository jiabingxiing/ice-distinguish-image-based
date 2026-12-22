"""PLAN V3.1 P2：Full / ROI / Multi-view（R0–R5）视图实验。

固定 P1 最佳固定读出（auto：读 v3_1_p1_raw.json 的 readout 平均 Macro-F1 最高者），
224 px，3 seeds（42/43/44）。R5 为 R0 Full 与 R1 ROI 两个冻结特征的拼接双视图
（共享同一冻结 DINOv3 ViT-S/16 骨干，不做分别读取的独立骨干对照）。

产物：
- v3_1_p2_roi_view_definitions.md
- v3_1_p2_full_roi_multiview.csv
- v3_1_p2_raw.json（逐 seed 明细）
- v3_1_p2_roi_qualitative_samples/（本地图，不入 Git）

用法：
    python scripts/run_v31_p2.py --device cuda:3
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
from grid_ice_vision.training.ice_type.v31_eval import (
    load_view,
    mean_std,
    train_fixed_head,
)
from grid_ice_vision.training.ice_type.v31_train import fixed_readout_matrix

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p2_raw.json"
VIEW_DIR = REPORT_DIR / "v3_1_p2_roi_qualitative_samples"

VIEW_META = {
    "R0": {"mode": "full", "expand": 1.0, "desc": "整图 letterbox"},
    "R1": {
        "mode": "roi",
        "expand": 1.0,
        "desc": "monitor_roi_v1.csv 终端 ROI（结构显著性先验，非人工框）",
    },
    "R3": {"mode": "roi_expand_1.2", "expand": 1.2, "desc": "R1 ROI 以中心外扩 1.2×"},
    "R4": {"mode": "roi_expand_1.5", "expand": 1.5, "desc": "R1 ROI 以中心外扩 1.5×"},
    "R5": {
        "mode": "dual",
        "expand": 1.0,
        "desc": "R0 Full + R1 ROI 双视图特征拼接（共享冻结骨干）",
    },
}


def _pick_readout() -> str:
    p = REPORT_DIR / "v3_1_p1_raw.json"
    if not p.exists():
        return "cls_patch_mean_final"
    raw = json.loads(p.read_text(encoding="utf-8"))
    readout = raw.get("readout", {})
    fixed = (
        "cls_final",
        "patch_mean_final",
        "cls_patch_mean_final",
        "ml_cls_concat",
        "ml_patch_mean_concat",
        "mid_patch_final_cls",
    )
    cands = [
        (v["mean_macro_f1"], k, v["readout"])
        for k, v in readout.items()
        if v.get("readout") in fixed
    ]
    if not cands:
        return "cls_patch_mean_final"
    cands.sort(reverse=True)
    return str(cands[0][2])


def _view_matrix(
    caches: dict[str, dict[str, Any]], view: str, split: str, readout: str
) -> np.ndarray:
    """返回某 view 某 split 的固定读出特征矩阵；R5= R0+R1 拼接。"""
    if view == "R5":
        a = fixed_readout_matrix(caches["R0"][split], readout)
        b = fixed_readout_matrix(caches["R1"][split], readout)
        return np.concatenate([a, b], axis=1)
    return fixed_readout_matrix(caches[view][split], readout)


def _load_all_views() -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for v in ("R0", "R1", "R3", "R4"):
        out[v] = load_view("monitor_holdout", v, 224)
    return out


def _run_view(
    caches: dict[str, dict[str, Any]],
    view: str,
    readout: str,
    seeds: list[int],
    device: str,
    epochs: int = 40,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    x_tr = _view_matrix(caches, view, "train", readout)
    y_tr = np.asarray(caches[("R1" if view == "R5" else view)]["train"]["y"], dtype=np.int64)
    x_va = _view_matrix(caches, view, "val", readout)
    y_va = np.asarray(caches[("R1" if view == "R5" else view)]["val"]["y"], dtype=np.int64)
    x_te = _view_matrix(caches, view, "test", readout)
    cache_test = caches[("R1" if view == "R5" else view)]["test"]
    rows: list[dict[str, Any]] = []
    logits_list: list[np.ndarray] = []
    for seed in seeds:
        ev = train_fixed_head(
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            cache_test,
            seed=seed,
            epochs=epochs,
            hidden=512,
            dropout=0.2,
            device=device,
            boot=1000,
            return_logits=True,
        )
        logits_list.append(np.asarray(ev.pop("logits")))
        rows.append(ev)
        print(f"[P2] {view} seed {seed}: macro_f1={ev['macro_f1']}", flush=True)
    return rows, logits_list


def _row(e: dict[str, Any], view: str, readout: str) -> dict[str, Any]:
    ci = e.get("macro_f1_ci") or {}
    return {
        "experiment_id": f"P2_{view}_224_{readout}_s{e['seed']}",
        "view": view,
        "view_mode": VIEW_META[view]["mode"],
        "expand": VIEW_META[view]["expand"],
        "readout": readout,
        "image_size": 224,
        "seed": e["seed"],
        "n_test": e.get("n_test", ""),
        "macro_f1": e.get("macro_f1", ""),
        "balanced_accuracy": e.get("balanced_accuracy", ""),
        "accuracy": e.get("accuracy", ""),
        "macro_f1_ci_low": ci.get("ci_low", ""),
        "macro_f1_ci_high": ci.get("ci_high", ""),
        "worst_k_camera": (e.get("worst_group") or {}).get("worst_k_mean_macro_f1", ""),
        "val_macro_f1": e.get("best_val_macro_f1", ""),
        "best_epoch": e.get("best_epoch", ""),
        "n_params": e.get("n_params", ""),
        "train_seconds": e.get("train_seconds", ""),
    }


def _save_qualitative() -> int:
    """保存每个 view 的样例图（本地，不入 Git）。返回保存图片数。"""
    import cv2

    from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.data.transforms.common import load_image

    records = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    roi_map = load_monitor_roi_table(PROJ / "configs" / "data" / "monitor_roi_v1.csv")
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    picked = {}
    for r in records:
        cls = str(r.labels.get("ice_type"))
        if r.split == "test" and cls not in picked and r.camera_id in roi_map:
            picked[cls] = r
        if len(picked) == 4:
            break
    n = 0
    for cls, r in picked.items():
        img = load_image(paths.native_path(paths.scut_root()) / r.path)
        crops = resolve_view_crops(img, roi_map.get(r.camera_id), "R1")
        crops2 = resolve_view_crops(img, roi_map.get(r.camera_id), "R3")
        crops3 = resolve_view_crops(img, roi_map.get(r.camera_id), "R4")
        for name, crop in [
            ("full", img),
            ("roi", next(iter(crops.values()))),
            ("roi_expand_1.2", next(iter(crops2.values()))),
            ("roi_expand_1.5", next(iter(crops3.values()))),
        ]:
            p = VIEW_DIR / f"{cls}_{name}.jpg"
            cv2.imwrite(str(p), crop)
            n += 1
    return n


def _write_report(raw: dict[str, Any], readout: str, n_samples: int) -> None:
    lines: list[str] = []
    lines.append("# PLAN V3.1 P2：Full / ROI / Multi-view 视图实验报告\n")
    lines.append(
        "> 协议：SCUT Monitor-Holdout（有效 4964/745/1517），冻结 DINOv3 ViT-S/16，"
        f"固定读出 `{readout}`，图像 224（letterbox，ImageNet mean/std），3 seeds（42/43/44）\n"
    )
    lines.append("## 1. View 定义\n")
    lines.append("| 视图 | mode | expand | 定义 |")
    lines.append("|---|---|---:|---|")
    for v in ("R0", "R1", "R3", "R4", "R5"):
        lines.append(
            f"| {v} | {VIEW_META[v]['mode']} | {VIEW_META[v]['expand']} | {VIEW_META[v]['desc']} |"
        )
    lines.append("")
    lines.append(
        "- ROI 来源：`configs/data/monitor_roi_v1.csv`，382 个终端；由多帧结构显著性生成，"
        "是**终端视角先验，不是精确人工设备框或覆冰 mask**。"
    )
    lines.append(
        "- R2 未执行：现有检测器只在 TTPLA 域训练，SCUT 上没有可用 bbox 产物；"
        "按计划 §8.1 不因缺少精确 ROI 而阻塞，也不拿域外检测框当设备框。"
    )
    lines.append("- R5 由 R0/R1 同一冻结骨干的特征拼接（共享骨干），未做“分别读取独立骨干”的对照。")
    lines.append("\n## 2. 结果（test Macro-F1，3 seeds）\n")
    lines.append("| 视图 | mean | std | 各 seed |")
    lines.append("|---|---:|---:|---|")
    for v in ("R0", "R1", "R3", "R4", "R5"):
        item = raw["views"].get(v)
        if not item:
            continue
        ss = ",".join(f"{s['macro_f1']:.4f}" for s in item["seeds"])
        lines.append(f"| {v} | {item['mean_macro_f1']:.4f} | {item['std_macro_f1']:.4f} | {ss} |")
    lines.append("\n## 3. 相对 R1 的配对差（同 seed、按 camera group bootstrap）\n")
    lines.append("| 视图 | Δ vs R1 | 95% CI | p(Δ>0) |")
    lines.append("|---|---:|---|---:|")
    for v in ("R0", "R3", "R4", "R5"):
        item = raw.get("delta_vs_R1", {}).get(v)
        if item:
            lines.append(
                f"| {v} | {item['delta']:+.4f} | "
                f"[{item['ci_low']:.4f}, {item['ci_high']:.4f}] | {item['p_positive']:.3f} |"
            )
    lines.append("\n## 4. 结论与边界\n")
    lines.append("- 视图比较为单变量：同一 manifest/split/读出/分辨率/seed 下只改 view。")
    lines.append("- 不要求 ROI 一定优于 Full；结果如实报告，含负结果。")
    lines.append(
        "- 分辨率 224/336/448 的代表性对照在 P1 的 `v3_1_p1_resolution_ablation.csv`（R1）。"
    )
    lines.append(
        f"- 定性样例：`v3_1_p2_roi_qualitative_samples/`（{n_samples} 张，本地保留，不入 Git）。"
    )
    lines.append(
        "- ROI 质量的不确定性：ROI 为终端级固定视角，非逐图设备框；缺失终端回退中心裁切"
        "（`roi_available` 字段记录）。"
    )
    (REPORT_DIR / "v3_1_p2_roi_view_definitions.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--readout", default="auto")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    readout = _pick_readout() if args.readout == "auto" else args.readout

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = {}
    if RAW_JSON.exists():
        raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    raw.setdefault("views", {})
    raw.setdefault("delta_vs_R1", {})

    caches = _load_all_views()
    t0 = time.perf_counter()
    preds: dict[str, list[np.ndarray]] = {}
    for v in ("R0", "R1", "R3", "R4", "R5"):
        if v in raw["views"] and len(raw["views"][v].get("seeds", [])) == len(seeds):
            continue
        print(f"[P2] view {v} ...", flush=True)
        per_seed, logits = _run_view(caches, v, readout, seeds, args.device, args.epochs)
        preds[v] = logits
        raw["views"][v] = {
            "readout": readout,
            "seeds": per_seed,
            "mean_macro_f1": mean_std([s["macro_f1"] for s in per_seed])[0],
            "std_macro_f1": mean_std([s["macro_f1"] for s in per_seed])[1],
        }
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # 逐 seed 预测级 paired group bootstrap（Δ vs R1，按 camera group 重采样）
    if all(v in preds for v in ("R0", "R1", "R3", "R4", "R5")):
        from grid_ice_vision.evaluation.group_bootstrap import paired_group_bootstrap_delta

        y = np.asarray(caches["R1"]["test"]["y"], dtype=np.int64)
        cams = [str(x) for x in np.asarray(caches["R1"]["test"]["monitor_ids"]).tolist()]
        for v in ("R0", "R3", "R4", "R5"):
            ds = [
                paired_group_bootstrap_delta(
                    preds[v][i].argmax(1),
                    preds["R1"][i].argmax(1),
                    y,
                    cams,
                    n_resamples=1000,
                    seed=42 + i,
                )
                for i in range(len(seeds))
            ]
            raw["delta_vs_R1"][v] = {
                "delta": round(float(np.mean([d["delta"] for d in ds])), 4),
                "ci_low": round(float(np.mean([d["ci_low"] for d in ds])), 4),
                "ci_high": round(float(np.mean([d["ci_high"] for d in ds])), 4),
                "p_positive": round(float(np.mean([d["p_positive"] for d in ds])), 4),
                "note": "3 seeds 的 paired camera-group bootstrap 均值（每 seed 1000 次重采样）",
            }
        np.savez(
            REPORT_DIR / "v3_1_p2_preds.npz",
            **{f"{v}_{i}": p for v, ps in preds.items() for i, p in enumerate(ps)},
        )

    rows = []
    for v in ("R0", "R1", "R3", "R4", "R5"):
        for s in raw["views"][v]["seeds"]:
            rows.append(_row(s, v, readout))
    _write_csv(REPORT_DIR / "v3_1_p2_full_roi_multiview.csv", rows)

    n_samples = _save_qualitative()
    _write_report(raw, readout, n_samples)
    RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[P2] done in {time.perf_counter() - t0:.1f}s", flush=True)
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


if __name__ == "__main__":
    raise SystemExit(main())
