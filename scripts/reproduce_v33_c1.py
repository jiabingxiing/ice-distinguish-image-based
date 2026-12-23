# ruff: noqa: E501
"""PLAN V3.3 P1：C1 五 Seed 冻结基线复核与统一预测台账。

以 V3.2 C1（冻结 DINOv3 ViT-S/16 + ml_patch_attn，R1/224，valid mask）的真实配置：
- 重新加载 5 个 seed 的 C1 checkpoint（只含 readout + 轻量分类头参数，骨干冻结）；
- 对 Train / Val / Test 生成统一预测记录（sample_id / split / true / pred / logits /
  probabilities / confidence / margin / entropy / camera_hash / year / seed / checkpoint_sha）；
- 与 V3.2 保存的 test logits 比对并复算指标；
- 保存 C1 读出特征（供 P4/P5 复用）到 `artifacts/ice_type/v33/predictions/`。

产出：
- artifacts/reports/ice_type_v33_c1_seed_reproduction.json
- artifacts/reports/ice_type_v33_c1_predictions/（本地，不入 Git）
- artifacts/reports/ice_type_v33_baseline_metrics.csv
- artifacts/reports/ice_type_v33_p1_report.md

用法：
    python scripts/reproduce_v33_c1.py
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

from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.evaluation.ice_type_error_analysis import summarize_predictions
from grid_ice_vision.training.ice_type.v32_protocol import visual_cache_key
from grid_ice_vision.training.ice_type.v32_train import make_token_inputs
from grid_ice_vision.training.ice_type.v33_protocol import (
    BACKBONE,
    BACKBONE_TAG,
    C1_HEAD_KWARGS,
    C1_READOUT,
    CLASSES,
    IMAGE_SIZE,
    LAYERS,
    PREDICTION_DIR,
    PROTOCOL,
    REPORT_DIR,
    SEEDS_FINAL,
    VIEW,
    build_prediction_rows,
    c1_checkpoint_sha,
    c1_forward,
    c1_logits_path,
    config_sha256,
    ensure_v33_dirs,
    git_commit,
    gpu_device_mapping,
    load_v33_caches,
    load_v33_masks,
    make_c1_head,
    manifest_sha256,
    mask_fingerprint,
    prediction_arrays,
    write_csv,
    write_json,
)

FOUR = CLASSES
PRED_REPORT_DIR = REPORT_DIR / "ice_type_v33_c1_predictions"


def _best_epochs() -> dict[int, dict[str, Any]]:
    p = REPORT_DIR / "ice_type_v32_final_seeds.json"
    out: dict[int, dict[str, Any]] = {}
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        for s in d.get("results", {}).get("C1", {}).get("seeds", []):
            out[int(s["seed"])] = s
    return out


def _weight_sha() -> str:
    from grid_ice_vision.training.ice_type.v32_cache import weight_sha256

    return weight_sha256(BACKBONE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    man_sha = manifest_sha256()
    cfg_sha = config_sha256()
    weight_sha = _weight_sha()
    cache_key = visual_cache_key(
        protocol=PROTOCOL,
        view=VIEW,
        image_size=IMAGE_SIZE,
        backbone=BACKBONE,
        weight_sha256=weight_sha,
        layers=LAYERS,
    )
    best_epochs = _best_epochs()
    caches = load_v33_caches()
    masks = load_v33_masks()

    # 验证缓存顺序与 manifest 一致（防止 sample_id 错位）
    manifest_ids = {
        split: np.asarray(caches[split]["image_ids"]).astype(str)
        for split in ("train", "val", "test")
    }
    mask_fps = {
        split: mask_fingerprint(masks[split], manifest_ids[split])
        for split in ("train", "val", "test")
    }
    cache_meta = {split: caches[split].get("meta", {}) for split in ("train", "val", "test")}
    split_order_ok = all(
        cache_meta[s].get("manifest_sha256") == man_sha for s in ("train", "val", "test")
    )
    if not split_order_ok:
        raise RuntimeError(
            "缓存 manifest_sha256 与当前 manifest 不一致，停止（不能继续用不一致产物）"
        )

    seeds_out: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for seed in SEEDS_FINAL:
        head = make_c1_head(seed)
        n_trainable = int(sum(p.numel() for p in head.parameters() if p.requires_grad))
        if n_trainable != 0:
            raise RuntimeError(f"seed {seed}: C1 head 应全部冻结，得到 {n_trainable} 可训练参数")
        seed_rec: dict[str, Any] = {
            "seed": int(seed),
            "checkpoint_sha": c1_checkpoint_sha(seed),
            "config_sha256": cfg_sha,
            "manifest_sha256": man_sha,
            "backbone_weight_sha256": weight_sha,
            "cache_key": cache_key,
            "valid_mask_fingerprint": mask_fps,
            "best_epoch": best_epochs.get(seed, {}).get("best_epoch"),
            "best_val_macro_f1": best_epochs.get(seed, {}).get("best_val_macro_f1"),
            "n_trainable_params": n_trainable,
            "n_params": int(sum(p.numel() for p in head.parameters())),
            "readout": C1_READOUT,
            "view": VIEW,
            "image_size": IMAGE_SIZE,
            "layers": list(LAYERS),
            "head_kwargs": dict(C1_HEAD_KWARGS),
            "splits": {},
        }
        for split in ("train", "val", "test"):
            c = caches[split]
            ids = np.asarray(c["image_ids"]).astype(str)
            y = np.asarray(c["y"], dtype=np.int64)
            cams = np.asarray(c["monitor_ids"]).astype(str)
            years = np.asarray(c["years"]).astype(str)
            quality = np.asarray(c["quality_scores"], dtype=np.float32)
            resolutions = np.asarray(c["resolutions"]).astype(str)
            toks = make_token_inputs(c, masks[split])
            fwd = c1_forward(
                head, toks, device=args.device, batch_size=args.batch_size, with_attention=False
            )
            logits = np.asarray(fwd["logits"], dtype=np.float32)
            feats = np.asarray(fwd["features"], dtype=np.float32)
            if not np.isfinite(logits).all():
                raise RuntimeError(f"seed {seed} {split}: logits 含 NaN/Inf")
            # 与 V3.2 保存的 test logits 比对
            v32_diff: dict[str, Any] | None = None
            if split == "test":
                with np.load(c1_logits_path(seed), allow_pickle=False) as z:
                    lg32 = np.asarray(z["logits"], dtype=np.float32)
                    ids32 = np.asarray(z["image_ids"]).astype(str)
                    y32 = np.asarray(z["y"], dtype=np.int64)
                if not (np.array_equal(ids32, ids) and np.array_equal(y32, y)):
                    raise RuntimeError(f"seed {seed}: test 顺序与 V3.2 保存 logits 不一致")
                v32_diff = {
                    "max_abs_diff": float(np.abs(logits - lg32).max()),
                    "mean_abs_diff": float(np.abs(logits - lg32).mean()),
                    "argmax_identical": bool((logits.argmax(1) == lg32.argmax(1)).all()),
                }
            summ = summarize_predictions(logits, y)
            pred = logits.argmax(1)
            seed_rec["splits"][split] = {
                "n": len(y),
                "macro_f1": round(float(macro_f1(pred, y, 4)), 4),
                "accuracy": round(float((pred == y).mean()), 4),
                "balanced_accuracy": round(float(balanced_accuracy(pred, y, 4)), 4),
                "per_class_f1": {k: summ["per_class"][k]["f1"] for k in FOUR},
                "per_class_support": {k: summ["per_class"][k]["support"] for k in FOUR},
                "v32_saved_logits_diff": v32_diff,
            }
            # 台账 CSV（逐样本）
            rows = build_prediction_rows(
                split=split,
                image_ids=ids,
                y=y,
                logits=logits,
                camera_ids=cams,
                years=years,
                seed=seed,
                checkpoint_sha=seed_rec["checkpoint_sha"],
                manifest_sha=man_sha,
                quality_scores=quality,
                resolutions=resolutions,
            )
            write_csv(PRED_REPORT_DIR / f"c1_seed{seed}_{split}.csv", rows)
            # npz（含读出特征，供后续 P4/P5 复用）
            arrays = prediction_arrays(
                split=split,
                image_ids=ids,
                y=y,
                logits=logits,
                camera_ids=cams,
                years=years,
                seed=seed,
                checkpoint_sha=seed_rec["checkpoint_sha"],
                manifest_sha=man_sha,
                features=feats,
            )
            arrays["quality_scores"] = quality
            arrays["resolutions"] = resolutions
            arrays["probs"] = np.asarray(arrays["probs"], dtype=np.float32)
            out_npz = PREDICTION_DIR / f"c1_seed{seed}_{split}.npz"
            tmp = out_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(out_npz)
            # 指标行
            row = {
                "seed": seed,
                "split": split,
                "n": len(y),
                "macro_f1": seed_rec["splits"][split]["macro_f1"],
                "accuracy": seed_rec["splits"][split]["accuracy"],
                "balanced_accuracy": seed_rec["splits"][split]["balanced_accuracy"],
                "macro_precision": summ["macro_precision"],
                "macro_recall": summ["macro_recall"],
                "pr_auc_macro": summ["pr_auc"]["macro"],
            }
            for k in FOUR:
                row[f"precision_{k}"] = summ["per_class"][k]["precision"]
                row[f"recall_{k}"] = summ["per_class"][k]["recall"]
                row[f"f1_{k}"] = summ["per_class"][k]["f1"]
                row[f"support_{k}"] = summ["per_class"][k]["support"]
                row[f"pr_auc_{k}"] = summ["pr_auc"]["per_class"][k]
            metric_rows.append(row)
            print(
                f"[P1] seed={seed} split={split} n={len(y)} macro_f1={seed_rec['splits'][split]['macro_f1']}"
                + (f" v32_max_diff={v32_diff['max_abs_diff']:.2e}" if v32_diff else ""),
                flush=True,
            )
        seeds_out.append(seed_rec)

    # 汇总
    test_vals = [s["splits"]["test"]["macro_f1"] for s in seeds_out]
    val_vals = [s["splits"]["val"]["macro_f1"] for s in seeds_out]
    summary = {
        "test": {
            "n_seeds": len(test_vals),
            "mean": round(float(np.mean(test_vals)), 4),
            "std": round(float(np.std(test_vals, ddof=1)), 4),
            "min": round(float(min(test_vals)), 4),
            "max": round(float(max(test_vals)), 4),
        },
        "val": {
            "n_seeds": len(val_vals),
            "mean": round(float(np.mean(val_vals)), 4),
            "std": round(float(np.std(val_vals, ddof=1)), 4),
        },
        "expected_v32_test": {"mean": 0.5926, "std": 0.0368},
    }
    # 每类 F1 五 seed 均值（test）
    per_class_mean: dict[str, float] = {}
    for k in FOUR:
        vals = [s["splits"]["test"]["per_class_f1"][k] for s in seeds_out]
        per_class_mean[k] = round(float(np.mean(vals)), 4)
    summary["test_per_class_f1_mean"] = per_class_mean

    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "protocol": PROTOCOL,
            "view": VIEW,
            "image_size": IMAGE_SIZE,
            "layers": list(LAYERS),
            "backbone": BACKBONE,
            "backbone_tag": BACKBONE_TAG,
            "readout": C1_READOUT,
            "head_kwargs": dict(C1_HEAD_KWARGS),
            "classes": list(FOUR),
            "seeds": list(SEEDS_FINAL),
            "manifest_sha256": man_sha,
            "config_sha256": cfg_sha,
            "backbone_weight_sha256": weight_sha,
            "cache_key": cache_key,
            "valid_mask_fingerprint": mask_fps,
            "cache_manifest_sha_matches": split_order_ok,
        },
        "seeds": seeds_out,
        "summary": summary,
        "runtime": {
            "inference_wall_seconds": round(time.perf_counter() - t0, 2),
            "device_requested": args.device,
            "gpu_mapping": gpu_device_mapping(args.device),
            "batch_size": args.batch_size,
        },
        "notes": [
            "C1 checkpoint 仅含 ml_patch_attn 读出 + 轻量分类头参数；DINOv3 特征来自冻结缓存，骨干未训练",
            "Test 已在 V1–V3.2 多次观察，是重复观测过的开发性 Holdout，不是全新独立盲测",
            "本文件只记录可公开摘要；逐样本台账在本地 ice_type_v33_c1_predictions/ 与 artifacts/ice_type/v33/predictions/",
        ],
    }
    write_json(REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json", payload)
    write_csv(REPORT_DIR / "ice_type_v33_baseline_metrics.csv", metric_rows)

    # P1 report
    lines = [
        "# PLAN V3.3 P1：C1 五 Seed 冻结基线复核与统一预测台账\n",
        f"> 生成时间：{payload['generated_at']}；分支 commit `{payload['git_commit']}`\n",
        "> 研究阶段结论，不是生产准入；`severity.ice_type.mode` 保持 `none_rule`/shadow。\n",
        "## 1. C1 真实配置（已核验）\n",
        f"- 骨干：`{BACKBONE}`（冻结；特征来自 V3.1 R1/224 base 缓存，weight sha256 `{weight_sha[:16]}…`）",
        f"- 读出：`{C1_READOUT}`，layers={list(LAYERS)}，view=`{VIEW}`，image_size={IMAGE_SIZE}，valid mask（letterbox content coverage≥0.5）",
        f"- 头：hidden={C1_HEAD_KWARGS['hidden']}，dropout={C1_HEAD_KWARGS['dropout']}，attn_hidden={C1_HEAD_KWARGS['attn_hidden']}；可训练参数全部冻结（推理）",
        f"- 类别顺序：{list(FOUR)}",
        f"- manifest sha256：`{man_sha}`；config sha256：`{cfg_sha}`；cache key：`{cache_key}`",
        f"- valid mask fingerprint：`{mask_fps['test']}`（test）",
        "",
        "## 2. 五 Seed 复核结果（Monitor-Holdout Test，n=1517）\n",
        "| seed | checkpoint sha256(前16) | best_epoch | Macro-F1 | Accuracy | BalancedAcc | 与 V3.2 保存 logits max|diff| | argmax 一致 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in seeds_out:
        t = s["splits"]["test"]
        d = t["v32_saved_logits_diff"]
        lines.append(
            f"| {s['seed']} | {s['checkpoint_sha'][:16]} | {s['best_epoch']} | {t['macro_f1']} | {t['accuracy']} | {t['balanced_accuracy']} | {d['max_abs_diff']:.2e} | {d['argmax_identical']} |"
        )
    lines += [
        "",
        f"- 五 Seed Test Macro-F1：**{summary['test']['mean']} ± {summary['test']['std']}**（V3.2 报告 0.5926 ± 0.0368）",
        f"- 五 Seed Val Macro-F1：{summary['val']['mean']} ± {summary['val']['std']}",
        f"- 五 Seed Test 每类 F1 均值：{per_class_mean}",
        "",
        "## 3. 预测台账\n",
        "- `artifacts/reports/ice_type_v33_c1_predictions/c1_seed{seed}_{split}.csv`：逐样本 `sample_id, split, true_label, pred_label, logits[4], probabilities[4], confidence, margin, entropy, camera_id_hash, year_bucket, seed, checkpoint_sha`。",
        "- `artifacts/ice_type/v33/predictions/c1_seed{seed}_{split}.npz`：同一批预测数组 + C1 读出特征（384 维，供 P4/P5 复用），均为本地文件、不入 Git。",
        "- 所有样本可通过 `sample_id` 与本地 Manifest 对应；报告中只使用脱敏 `camera_id_hash`。",
        "",
        "## 4. 协议标记\n",
        "- Monitor Test 已被 V1–V3.2 多次观察，是**重复观测过的开发性 Holdout**；后续模型选择只依赖 Train 内 Group-CV 与 Val，Test 只做阶段性报告。",
        "- Temporal-Holdout 因 252/468 image_id 与 Monitor train 重叠，全部标记 exploratory / contaminated，V3.3 不引用其 0.736。",
        "- 本阶段未修改正式 Manifest / Split / Test，未修改生产配置。",
        "",
        "## 5. 复现命令\n",
        "```bash",
        "cd grid-ice-vision",
        ".venv/bin/python scripts/audit_v33.py",
        ".venv/bin/python scripts/reproduce_v33_c1.py",
        "```",
    ]
    (REPORT_DIR / "ice_type_v33_p1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[P1] done in {time.perf_counter() - t0:.1f}s; test summary={summary['test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
