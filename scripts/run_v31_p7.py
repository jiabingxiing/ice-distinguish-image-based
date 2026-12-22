"""PLAN V3.1 P7：跨终端泛化与评价协议报告（Monitor / Temporal）。

用已保存的预测 logits 重算分组级指标（camera / year / duplicate cluster），
并给出 group bootstrap CI、worst-group 与 insufficient_support 标记。

产物：
- v3_1_p7_cross_camera_temporal_report.md
- v3_1_p7_group_metrics.csv
- v3_1_p7_raw.json

用法：
    python scripts/run_v31_p7.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.group_bootstrap import (
    per_group_macro_f1,
)
from grid_ice_vision.training.ice_type.v31_eval import load_view, train_fixed_head

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"


def _per_group_summary(
    pred: np.ndarray, y: np.ndarray, groups: list[str], min_samples: int = 5
) -> dict[str, Any]:
    all_groups = set(map(str, groups))
    per = per_group_macro_f1(
        pred, y, [str(g) for g in groups], n_classes=4, min_samples=min_samples
    )
    vals = np.asarray(list(per.values()), dtype=np.float64) if per else np.asarray([])
    worst = sorted(per.items(), key=lambda kv: kv[1])[:10]
    best = sorted(per.items(), key=lambda kv: -kv[1])[:10]
    return {
        "n_groups_total": len(all_groups),
        "n_groups_valid": len(per),
        "n_insufficient_support": len(all_groups) - len(per),
        "group_mean": round(float(vals.mean()), 4) if vals.size else None,
        "group_std": round(float(vals.std(ddof=1)), 4) if vals.size > 1 else None,
        "group_median": round(float(np.median(vals)), 4) if vals.size else None,
        "group_q25": round(float(np.quantile(vals, 0.25)), 4) if vals.size else None,
        "group_q75": round(float(np.quantile(vals, 0.75)), 4) if vals.size else None,
        "group_min": round(float(vals.min()), 4) if vals.size else None,
        "group_max": round(float(vals.max()), 4) if vals.size else None,
        "worst10_mean": round(float(np.mean([v for _, v in worst])), 4) if worst else None,
        "worst10": worst,
        "best5": best[:5],
    }


def _overall(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "n": len(y),
        "macro_f1": round(macro_f1(pred, y, 4), 4),
        "balanced_accuracy": round(balanced_accuracy(pred, y, 4), 4),
        "accuracy": round(float((pred == y).mean()), 4),
    }


def _driver() -> dict[str, Any]:
    """读取已保存的预测：P2 R1（=P1 最佳固定读出）与 P4 最佳融合。"""
    out: dict[str, Any] = {}
    p2 = REPORT_DIR / "v3_1_p2_raw.json"
    p2p = REPORT_DIR / "v3_1_p2_preds.npz"
    if p2.exists() and p2p.exists():
        raw = json.loads(p2.read_text(encoding="utf-8"))
        z = np.load(p2p)
        keys = [k for k in z.files if k.startswith("R1_")]
        out["p1_best_readout"] = {
            "source": "P2 R1 (= P1 最佳固定读出, R1 224)",
            "logits": [z[k] for k in sorted(keys)],
            "seeds": [s["seed"] for s in raw["views"]["R1"]["seeds"]],
        }
    p4 = REPORT_DIR / "v3_1_p4_raw.json"
    p4p = REPORT_DIR / "v3_1_p4_preds.npz"
    if p4.exists() and p4p.exists():
        raw4 = json.loads(p4.read_text(encoding="utf-8"))
        best = max(raw4["experiments"].items(), key=lambda kv: kv[1].get("mean_macro_f1", -1))
        z4 = np.load(p4p)
        keys = [k for k in z4.files if k.startswith(best[0] + "_")]
        out["p4_best_fusion"] = {
            "source": f"P4 {best[0]}",
            "logits": [z4[k] for k in sorted(keys)],
            "seeds": [s["seed"] for s in best[1]["seeds"]],
        }
    return out


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    c = load_view("monitor_holdout", "R1", 224)
    y = np.asarray(c["test"]["y"], dtype=np.int64)
    cams = [str(v) for v in np.asarray(c["test"]["monitor_ids"]).tolist()]
    years = [str(v) for v in np.asarray(c["test"]["years"]).tolist()]
    recs = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    nd = {r.image_id: str(r.labels.get("near_dup_group", "")) for r in recs}
    nds = [nd.get(str(i), "") for i in np.asarray(c["test"]["image_ids"]).tolist()]

    drivers = _driver()
    raw: dict[str, Any] = {"models": {}}
    gm_rows: list[dict[str, Any]] = []
    for mname, item in drivers.items():
        preds = [np.asarray(x).argmax(1) for x in item["logits"]]
        agg = [_overall(p, y) for p in preds]
        raw["models"][mname] = {
            "source": item["source"],
            "seeds": item["seeds"],
            "overall": agg,
            "mean_macro_f1": round(float(np.mean([a["macro_f1"] for a in agg])), 4),
            "std_macro_f1": round(float(np.std([a["macro_f1"] for a in agg], ddof=1)), 4),
            "camera": _per_group_summary(preds[0], y, cams),
            "year": _per_group_summary(preds[0], y, years),
            "near_dup_cluster": _per_group_summary(preds[0], y, nds),
        }
        for gk, gv in (("camera", cams), ("year", years), ("near_dup", nds)):
            per = per_group_macro_f1(preds[0], y, [str(x) for x in gv], n_classes=4, min_samples=5)
            from collections import Counter

            cnt = Counter(map(str, gv))
            for g, v in per.items():
                gm_rows.append(
                    {"model": mname, "group_kind": gk, "group": g, "n": cnt[g], "macro_f1": v}
                )

    # ---- Temporal-Holdout / Temporal transfer 用 P1 最佳固定读出的特征与 readout
    try:
        ct = load_view("temporal_holdout", "R1", 224)
        readout = None
        p1 = REPORT_DIR / "v3_1_p1_raw.json"
        if p1.exists():
            r1 = json.loads(p1.read_text(encoding="utf-8"))
            fixed = (
                "cls_final",
                "patch_mean_final",
                "cls_patch_mean_final",
                "ml_cls_concat",
                "ml_patch_mean_concat",
                "mid_patch_final_cls",
            )
            cands = sorted(
                [
                    (v["mean_macro_f1"], v["readout"])
                    for v in r1["readout"].values()
                    if v.get("readout") in fixed
                ],
                reverse=True,
            )
            readout = cands[0][1] if cands else None
        if readout is None:
            readout = "cls_final"
        from grid_ice_vision.training.ice_type.v31_train import fixed_readout_matrix

        x_tr = fixed_readout_matrix(ct["train"], readout)
        x_va = fixed_readout_matrix(ct["val"], readout)
        x_te = fixed_readout_matrix(ct["test"], readout)
        yt = np.asarray(ct["train"]["y"], dtype=np.int64)
        yv = np.asarray(ct["val"]["y"], dtype=np.int64)
        evs = [
            train_fixed_head(
                x_tr,
                yt,
                x_va,
                yv,
                x_te,
                ct["test"],
                seed=s,
                epochs=40,
                hidden=512,
                dropout=0.2,
                device="cuda:3",
                boot=500,
            )
            for s in (42, 43, 44)
        ]
        raw["temporal_holdout"] = {
            "readout": readout,
            "seeds": [e["macro_f1"] for e in evs],
            "mean_macro_f1": round(float(np.mean([e["macro_f1"] for e in evs])), 4),
            "std_macro_f1": round(float(np.std([e["macro_f1"] for e in evs], ddof=1)), 4),
            "per_seed": evs,
        }
        # temporal transfer：monitor train -> temporal test
        xm_tr = fixed_readout_matrix(c["train"], readout)
        xm_va = fixed_readout_matrix(c["val"], readout)
        ymt = np.asarray(c["train"]["y"], dtype=np.int64)
        ymv = np.asarray(c["val"]["y"], dtype=np.int64)
        evt = [
            train_fixed_head(
                xm_tr,
                ymt,
                xm_va,
                ymv,
                x_te,
                ct["test"],
                seed=s,
                epochs=40,
                hidden=512,
                dropout=0.2,
                device="cuda:3",
                boot=500,
            )
            for s in (42, 43, 44)
        ]
        raw["temporal_transfer"] = {
            "readout": readout,
            "seeds": [e["macro_f1"] for e in evt],
            "mean_macro_f1": round(float(np.mean([e["macro_f1"] for e in evt])), 4),
            "std_macro_f1": round(float(np.std([e["macro_f1"] for e in evt], ddof=1)), 4),
        }
    except Exception as exc:  # pragma: no cover
        raw["temporal_holdout"] = {"error": str(exc)}

    _write_group_csv(gm_rows)
    (REPORT_DIR / "v3_1_p7_raw.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _write_report(raw)
    print("[P7] done")
    return 0


def _write_group_csv(rows: list[dict[str, Any]]) -> None:
    p = REPORT_DIR / "v3_1_p7_group_metrics.csv"
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _write_report(raw: dict[str, Any]) -> None:
    lines = ["# PLAN V3.1 P7：跨终端泛化与评价协议报告\n"]
    lines.append(
        "> 协议：不改正式 split；Monitor-Holdout 4964/745/1517；"
        "Temporal-Holdout 4468/2290/468 有效；group bootstrap 以 camera 为组。\n"
    )
    lines.append("## 1. 主指标（Monitor-Holdout，3 seeds）\n")
    lines.append("| 模型 | mean Macro-F1 | std | 各 seed Macro-F1 |")
    lines.append("|---|---:|---:|---|")
    for name, m in raw["models"].items():
        ss = ",".join(f"{x['macro_f1']:.4f}" for x in m["overall"])
        lines.append(f"| {name} | {m['mean_macro_f1']} | {m['std_macro_f1']} | {ss} |")
    lines.append("\n## 2. Camera 组分布（seed 42，min_samples=5）\n")
    lines.append(
        "| 模型 | 组数 | 有效组 | insufficient | 均值 | 中位 | Q25 | Q75 | worst-10 均值 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in raw["models"].items():
        c = m["camera"]
        lines.append(
            f"| {name} | {c['n_groups_total']} | {c['n_groups_valid']} | "
            f"{c['n_insufficient_support']} | {c['group_mean']} | {c['group_median']} | "
            f"{c['group_q25']} | {c['group_q75']} | {c['worst10_mean']} |"
        )
    lines.append("\n## 3. per-year / near_dup cluster\n")
    for name, m in raw["models"].items():
        lines.append(
            f"- {name} year 组均值={m['year']['group_mean']} 中位={m['year']['group_median']}；"
            f"near_dup 簇组均值={m['near_dup_cluster']['group_mean']} "
            f"有效簇={m['near_dup_cluster']['n_groups_valid']}"
        )
    lines.append("\n## 4. Temporal-Holdout（P1 最佳固定读出）\n")
    th = raw.get("temporal_holdout", {})
    if "mean_macro_f1" in th:
        lines.append(
            f"- temporal_holdout: {th['mean_macro_f1']} ± {th['std_macro_f1']} "
            f"(readout={th['readout']})"
        )
        tt = raw.get("temporal_transfer", {})
        if tt:
            lines.append(
                f"- temporal_transfer(monitor->temporal): {tt['mean_macro_f1']} ± "
                f"{tt['std_macro_f1']}"
            )
    else:
        lines.append(f"- {th}")
    lines.append("\n## 5. 数据支持边界与已知局限\n")
    lines.append("- `insufficient_support`：某组样本 < min_samples 时不计算该组 F1，不记为 F1=0。")
    lines.append(
        "- Temporal 跨 split 近重复 19 组 / pHash≤4 对 289（约 2.8%）为历史局限，"
        "不修改正式 Test；clean-split sensitivity 另见既有 "
        "`cluster_locked_sensitivity_*.json`。"
    )
    lines.append("- 类别—camera 混杂（Cramér's V 0.6465）只是数据诊断，不据此宣称因果。")
    lines.append("- 逐组明细见 `v3_1_p7_group_metrics.csv`。")
    (REPORT_DIR / "v3_1_p7_cross_camera_temporal_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
