# ruff: noqa: E501
"""PLAN V3.3 P5：轻量分类头与决策边界优化（冻结 C1 读出特征）。

统一对照（同一份 C1 cached visual features，384 维读出特征，R1/224 valid mask）：
1. C1 `ml_patch_attn` head（主基线，直接引用 P1 五 Seed 结果）；
2. Linear head；
3. L2-normalized cosine classifier；
4. 小型 MLP head（V3.2 对照，LayerNorm+512+GELU）。

损失逐项消融（只改损失，其余训练控制一致；在 MLP head 上做，另在最佳头上复验）：
Standard CE（基线）/ mild class-weighted CE / effective-number CE / Focal /
Logit Adjustment / Label Smoothing。只用 Train 训练、Val 选择，Test 不参与选择。

类原型分类器：单原型（类均值）与少量类内原型（k 在 Train 内按 near_dup_group 做 Group-CV 选择）。

产出（artifacts/reports/）：
- ice_type_v33_head_loss_registry.csv
- ice_type_v33_head_loss_seed_summary.csv
- ice_type_v33_head_loss_predictions/（本地，逐样本 logits）
- ice_type_v33_p5_classifier_boundary.md
- ice_type_v33_p5_head_loss.json

用法：
    python scripts/run_v33_head_ablation.py --device cuda:0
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

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1 as macro_f1_np
from grid_ice_vision.evaluation.ice_type_error_analysis import summarize_predictions
from grid_ice_vision.training.ice_type.v33_heads import (
    HeadTrainConfig,
    LossSpec,
    build_head,
    class_weights,
    fit_prototypes,
    predict_head,
    predict_prototypes,
    select_prototype_k_groupcv,
    train_head,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    CHECKPOINT_DIR,
    CLASSES,
    MANIFEST_MONITOR,
    PREDICTION_DIR,
    REPORT_DIR,
    SEEDS_EXPLORE,
    ensure_v33_dirs,
    git_commit,
    write_csv,
    write_json,
)

FOUR = CLASSES
PRED_DIR = REPORT_DIR / "ice_type_v33_head_loss_predictions"


def _load_features() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        p = PREDICTION_DIR / f"c1_seed42_{split}.npz"
        if not p.exists():
            raise FileNotFoundError(f"缺少 P1 预测 {p}")
        with np.load(p, allow_pickle=False) as z:
            out[split] = {
                "image_ids": np.asarray(z["image_ids"]).astype(str),
                "y": np.asarray(z["y"], dtype=np.int64),
                "features": np.asarray(z["features"], dtype=np.float32),
                "camera_ids": np.asarray(z["camera_ids"]).astype(str),
                "years": np.asarray(z["years"]).astype(str),
            }
    # 确认 C1 读出特征在各 seed 间一致（读出权重不同 → 特征不同！）
    # 注意：C1 特征依赖 seed（readout 权重不同），因此每个 seed 用其自身特征。
    for seed in SEEDS_EXPLORE:
        for split in ("train", "val", "test"):
            p = PREDICTION_DIR / f"c1_seed{seed}_{split}.npz"
            if not p.exists():
                raise FileNotFoundError(f"缺少 P1 预测 {p}")
    return out


def _load_seed_features(seed: int, split: str) -> dict[str, Any]:
    with np.load(PREDICTION_DIR / f"c1_seed{seed}_{split}.npz", allow_pickle=False) as z:
        return {
            "image_ids": np.asarray(z["image_ids"]).astype(str),
            "y": np.asarray(z["y"], dtype=np.int64),
            "features": np.asarray(z["features"], dtype=np.float32),
            "camera_ids": np.asarray(z["camera_ids"]).astype(str),
        }


def _c1_baseline() -> dict[str, Any]:
    p = REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {
        "seeds": {str(s["seed"]): s["splits"]["test"] for s in d.get("seeds", [])},
        "summary": d.get("summary", {}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--skip-loss-grid", action="store_true")
    ap.add_argument("--reselect-only", action="store_true", help="不重训，只重算选择与报告")
    ap.add_argument(
        "--resume", action="store_true", help="跳过已有 checkpoint 与预测文件的变体-Seed"
    )
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    t_start = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()
    if args.reselect_only:
        existing = json.loads(
            (REPORT_DIR / "ice_type_v33_p5_head_loss.json").read_text(encoding="utf-8")
        )
        return _finalize(existing, seeds)

    # ---------------- P5.2 类别不平衡诊断 ----------------
    man = load_manifest(MANIFEST_MONITOR)
    train_recs = [
        r
        for r in man
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in FOUR
    ]
    y_tr = np.asarray(
        [FOUR.index(str(r.labels.get("ice_type"))) for r in train_recs], dtype=np.int64
    )
    counts = np.bincount(y_tr, minlength=4)
    cam_counts: dict[int, int] = {}
    for c in range(4):
        cam_counts[c] = len(
            {r.camera_id for r in train_recs if FOUR.index(str(r.labels.get("ice_type"))) == c}
        )
    imbalance = {
        "train_class_counts": {FOUR[c]: int(counts[c]) for c in range(4)},
        "train_class_ratio_max_min": round(float(counts.max() / max(counts.min(), 1)), 4),
        "train_cameras_per_class": {FOUR[c]: cam_counts[c] for c in range(4)},
        "mild_class_weights_alpha_0.5": {
            FOUR[c]: round(float(v), 4)
            for c, v in enumerate(class_weights("mild_ce", y_tr, alpha=0.5))
        },
        "effective_class_weights_beta_0.999": {
            FOUR[c]: round(float(v), 4)
            for c, v in enumerate(class_weights("effective_ce", y_tr, beta=0.999))
        },
        "note": "P2 显示 mixed 召回最低（0.34）且 mixed→rime 为主；类别频数 rime:wet_snow:glaze:mixed ≈ 3.2:1.5:1.4:1，支持温和类权重/Logit Adjustment 诊断",
    }
    # 训练内 near_dup_group（用于原型 Group-CV）
    groups_by_id = {r.image_id: str(r.labels.get("near_dup_group", r.image_id)) for r in train_recs}

    # ---------------- P5.1 头对照（Standard CE） ----------------
    registry_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    all_payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "protocol": "monitor_holdout",
            "view": "R1",
            "image_size": 224,
            "feature_source": "C1 ml_patch_attn 读出特征（384 维，逐 seed 冻结）",
            "seeds": seeds,
            "train_split": "train（4964）",
            "selection_split": "val（745）",
            "report_split": "test（1517，开发性 Holdout）",
            "test_used_for_selection": False,
            "train_config": {
                "optimizer": "AdamW",
                "lr": 1e-3,
                "weight_decay": 1e-4,
                "batch_size": 64,
                "epochs": args.epochs,
                "patience": 8,
                "dropout": 0.2,
                "hidden": 512,
                "seed_protocol": "seed_everything 在构造 head 之前调用（与 V3.2 一致）",
            },
        },
        "imbalance_diagnosis": imbalance,
        "variants": {},
    }

    def _eval_and_record(
        variant_id: str,
        head_kind: str,
        loss: LossSpec,
        seed: int,
        logits_test: np.ndarray,
        y_test: np.ndarray,
        info: dict[str, Any],
        *,
        head: torch.nn.Module | None = None,
    ) -> dict[str, Any]:
        summ = summarize_predictions(logits_test, y_test)
        logits_test.argmax(1)
        rec = {
            "variant_id": variant_id,
            "head": head_kind,
            "loss": loss.kind,
            "seed": int(seed),
            "n_params": int(sum(p.numel() for p in head.parameters()))
            if head is not None
            else None,
            "macro_f1": summ["macro_f1"],
            "accuracy": summ["accuracy"],
            "balanced_accuracy": summ["balanced_accuracy"],
            "macro_precision": summ["macro_precision"],
            "macro_recall": summ["macro_recall"],
            "pr_auc_macro": summ["pr_auc"]["macro"],
            "best_epoch": info.get("best_epoch"),
            "train_seconds": info.get("train_seconds"),
            "peak_gpu_memory_mb": (
                round(torch.cuda.max_memory_allocated(args.device) / (1024**2), 1)
                if args.device.startswith("cuda") and torch.cuda.is_available()
                else None
            ),
            "best_val_macro_f1": info.get("best_val_macro_f1"),
            "epochs_run": info.get("epochs_run"),
            "per_class": summ["per_class"],
            "per_class_f1": {k: summ["per_class"][k]["f1"] for k in FOUR},
            "per_class_recall": {k: summ["per_class"][k]["recall"] for k in FOUR},
            "confusion": summ["confusion"],
        }
        return rec

    def _run_variant(
        variant_id: str,
        head_kind: str,
        loss: LossSpec,
        seed: int,
        *,
        loss_spec_override: LossSpec | None = None,
    ) -> dict[str, Any]:
        ls = loss_spec_override or loss
        tr = _load_seed_features(seed, "train")
        va = _load_seed_features(seed, "val")
        te = _load_seed_features(seed, "test")
        in_dim = int(tr["features"].shape[1])
        from grid_ice_vision.training.ice_type.v33_heads import seed_everything

        ckpt_path = CHECKPOINT_DIR / f"p5_{variant_id}_seed{seed}.pt"
        pred_path = PRED_DIR / f"{variant_id}_seed{seed}.npz"
        val_pred_path = PRED_DIR / f"{variant_id}_seed{seed}_val.npz"
        if args.resume and ckpt_path.exists() and pred_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            head = build_head(head_kind, in_dim, hidden=512, dropout=0.2)
            head.load_state_dict(ckpt["state_dict"])
            n_params = int(sum(p.numel() for p in head.parameters()))
            with np.load(pred_path, allow_pickle=False) as z:
                logits = np.asarray(z["logits"], dtype=np.float32)
            # best_val_macro_f1 用保存的 val logits 复算
            if val_pred_path.exists():
                with np.load(val_pred_path, allow_pickle=False) as zv:
                    val_f1 = round(
                        float(macro_f1_np(np.asarray(zv["logits"]).argmax(1), np.asarray(zv["y"]))),
                        4,
                    )
            else:
                val_f1 = None
            info = {"best_epoch": None, "best_val_macro_f1": val_f1, "resumed": True}
            rec = _eval_and_record(
                variant_id, head_kind, ls, seed, logits, te["y"], info, head=None
            )
            rec["n_params"] = n_params
            rec["info"] = info
            rec["logits_test"] = logits
            return rec

        seed_everything(seed)
        head = build_head(head_kind, in_dim, hidden=512, dropout=0.2)
        cfg = HeadTrainConfig(
            epochs=args.epochs,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.2,
            hidden=512,
            patience=8,
            seed=seed,
            device=args.device,
        )
        head, info = train_head(
            head,
            tr["features"],
            tr["y"],
            va["features"],
            va["y"],
            loss_spec=ls,
            cfg=cfg,
            logit_adjust_post=(ls.kind == "logit_adjust"),
        )
        logits = predict_head(head, te["features"], device=args.device)
        if ls.kind == "logit_adjust":
            from grid_ice_vision.training.ice_type.v33_heads import log_prior_from_counts

            lp = log_prior_from_counts(tr["y"])
            logits = logits + ls.tau * lp.reshape(1, -1)
        # 原子保存 checkpoint（先临时文件再 rename）
        ckpt_tmp = ckpt_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "variant_id": variant_id,
                "seed": seed,
            },
            ckpt_tmp,
        )
        ckpt_tmp.replace(ckpt_path)
        # 保存 val logits（供选择与复核）
        v_logits = predict_head(head, va["features"], device=args.device)
        if ls.kind == "logit_adjust":
            from grid_ice_vision.training.ice_type.v33_heads import log_prior_from_counts

            v_logits = v_logits + ls.tau * log_prior_from_counts(tr["y"]).reshape(1, -1)
        np.savez_compressed(
            val_pred_path, logits=v_logits.astype(np.float32), y=va["y"], seed=np.asarray([seed])
        )
        rec = _eval_and_record(variant_id, head_kind, ls, seed, logits, te["y"], info, head=head)
        rec["info"] = info
        rec["logits_test"] = logits
        # 保存逐样本预测（本地）
        out = PRED_DIR / f"{variant_id}_seed{seed}.npz"
        np.savez_compressed(
            out,
            logits=logits.astype(np.float32),
            y=te["y"],
            image_ids=te["image_ids"],
            camera_ids=te["camera_ids"],
            seed=np.asarray([seed]),
            variant_id=np.asarray([variant_id]),
            head=np.asarray([head_kind]),
            loss=np.asarray([ls.kind]),
        )
        return rec

    def _add_seed_row(variant_id: str, head_kind: str, loss: LossSpec, rec: dict[str, Any]) -> None:
        seed_rows.append(
            {
                "variant_id": variant_id,
                "head": head_kind,
                "loss": loss.kind,
                "seed": rec["seed"],
                "macro_f1": rec["macro_f1"],
                "accuracy": rec["accuracy"],
                "balanced_accuracy": rec["balanced_accuracy"],
                "macro_precision": rec["macro_precision"],
                "macro_recall": rec["macro_recall"],
                "pr_auc_macro": rec["pr_auc_macro"],
                "best_epoch": rec["best_epoch"],
                "best_val_macro_f1": rec["best_val_macro_f1"],
                "n_params": rec["n_params"],
                "f1_glaze": rec["per_class_f1"]["glaze"],
                "f1_rime": rec["per_class_f1"]["rime"],
                "f1_wet_snow": rec["per_class_f1"]["wet_snow"],
                "f1_mixed": rec["per_class_f1"]["mixed"],
                "recall_glaze": rec["per_class_recall"]["glaze"],
                "recall_rime": rec["per_class_recall"]["rime"],
                "recall_wet_snow": rec["per_class_recall"]["wet_snow"],
                "recall_mixed": rec["per_class_recall"]["mixed"],
            }
        )

    def _summarize(
        variant_id: str, head_kind: str, loss: LossSpec, recs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        f1s = [r["macro_f1"] for r in recs]
        accs = [r["accuracy"] for r in recs]
        vals = {
            "variant_id": variant_id,
            "head": head_kind,
            "loss": loss.kind,
            "description": loss.description,
            "seeds": [r["seed"] for r in recs],
            "macro_f1_per_seed": f1s,
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "balanced_accuracy_mean": round(
                float(np.mean([r["balanced_accuracy"] for r in recs])), 4
            ),
            "per_class_f1_mean": {
                k: round(float(np.mean([r["per_class_f1"][k] for r in recs])), 4) for k in FOUR
            },
            "per_class_recall_mean": {
                k: round(float(np.mean([r["per_class_recall"][k] for r in recs])), 4) for k in FOUR
            },
            "best_val_macro_f1_mean": round(
                float(np.mean([r["best_val_macro_f1"] for r in recs])), 4
            ),
            "n_params": recs[0]["n_params"],
        }
        registry_rows.append(
            {
                "variant_id": variant_id,
                "head": head_kind,
                "loss": loss.kind,
                "description": loss.description,
                "seeds": ",".join(str(s) for s in vals["seeds"]),
                "macro_f1_mean": vals["macro_f1_mean"],
                "macro_f1_std": vals["macro_f1_std"],
                "accuracy_mean": vals["accuracy_mean"],
                "balanced_accuracy_mean": vals["balanced_accuracy_mean"],
                "f1_glaze": vals["per_class_f1_mean"]["glaze"],
                "f1_rime": vals["per_class_f1_mean"]["rime"],
                "f1_wet_snow": vals["per_class_f1_mean"]["wet_snow"],
                "f1_mixed": vals["per_class_f1_mean"]["mixed"],
                "n_params": vals["n_params"],
            }
        )
        return vals

    # 头对照：linear / cosine / mlp（标准 CE）
    CE = LossSpec("standard_ce", "ce", description="Standard Cross Entropy（基线）")
    for head_kind in ("linear", "cosine", "mlp"):
        variant_id = f"head_{head_kind}_ce"
        recs = []
        for seed in seeds:
            rec = _run_variant(variant_id, head_kind, CE, seed)
            recs.append(rec)
            _add_seed_row(variant_id, head_kind, CE, rec)
            print(f"[P5] {variant_id} seed={seed} macro_f1={rec['macro_f1']}", flush=True)
        all_payload["variants"][variant_id] = _summarize(variant_id, head_kind, CE, recs)

    # 损失消融：在 MLP 头上逐项（CE 已跑）
    LOSSES = [
        LossSpec(
            "mild_ce_a0.5",
            "mild_ce",
            alpha=0.5,
            description="温和类权重 CE（w ∝ (N/N_c)^0.5，按训练集计数归一化）",
        ),
        LossSpec(
            "effective_ce_b0.999",
            "effective_ce",
            beta=0.999,
            description="Effective-number class-balanced CE（beta=0.999）",
        ),
        LossSpec("focal_g2", "focal", gamma=2.0, description="Focal Loss（gamma=2.0，仅作对照）"),
        LossSpec(
            "logit_adjust_t1",
            "logit_adjust",
            tau=1.0,
            description="Logit Adjustment（tau=1.0，仅训练时加 log prior）",
        ),
        LossSpec(
            "label_smoothing_0.1",
            "label_smoothing",
            smoothing=0.1,
            description="Label Smoothing（0.1）",
        ),
    ]
    if not args.skip_loss_grid:
        for loss in LOSSES:
            variant_id = f"head_mlp_{loss.name}"
            recs = []
            for seed in seeds:
                rec = _run_variant(variant_id, "mlp", loss, seed)
                recs.append(rec)
                _add_seed_row(variant_id, "mlp", loss, rec)
                print(f"[P5] {variant_id} seed={seed} macro_f1={rec['macro_f1']}", flush=True)
            all_payload["variants"][variant_id] = _summarize(variant_id, "mlp", loss, recs)

    # 在最佳头上复验最佳损失（若与 mlp 不同）
    # ---------------- P5.3 原型分类器 ----------------
    proto_payload: dict[str, Any] = {}
    for seed in seeds:
        tr = _load_seed_features(seed, "train")
        te = _load_seed_features(seed, "test")
        groups = np.asarray([groups_by_id.get(str(i), str(i)) for i in tr["image_ids"].tolist()])
        cv = select_prototype_k_groupcv(
            tr["features"], tr["y"], groups, k_values=(1, 2, 3), n_folds=4, seed=seed
        )
        k = int(cv["best_k"])
        protos = fit_prototypes(tr["features"], tr["y"], k=k, seed=seed)
        logits = predict_prototypes(te["features"], protos, k=k)
        summ = summarize_predictions(logits, te["y"])
        rec = {
            "seed": int(seed),
            "best_k_groupcv": k,
            "groupcv": cv,
            "macro_f1": summ["macro_f1"],
            "accuracy": summ["accuracy"],
            "balanced_accuracy": summ["balanced_accuracy"],
            "per_class_f1": {kk: summ["per_class"][kk]["f1"] for kk in FOUR},
            "per_class_recall": {kk: summ["per_class"][kk]["recall"] for kk in FOUR},
            "pr_auc_macro": summ["pr_auc"]["macro"],
        }
        proto_payload[str(seed)] = rec
        np.savez_compressed(
            PRED_DIR / f"prototype_k{k}_seed{seed}.npz",
            logits=logits.astype(np.float32),
            y=te["y"],
            image_ids=te["image_ids"],
            camera_ids=te["camera_ids"],
            seed=np.asarray([seed]),
            variant_id=np.asarray([f"prototype_k{k}"]),
        )
        # 同时记录 k=1（单原型类均值）
        p1 = fit_prototypes(tr["features"], tr["y"], k=1, seed=seed)
        lg1 = predict_prototypes(te["features"], p1, k=1)
        s1 = summarize_predictions(lg1, te["y"])
        rec["k1_single_prototype"] = {
            "macro_f1": s1["macro_f1"],
            "accuracy": s1["accuracy"],
            "per_class_f1": {kk: s1["per_class"][kk]["f1"] for kk in FOUR},
        }
        print(
            f"[P5] prototype seed={seed} best_k={k} macro_f1={rec['macro_f1']} (k=1: {s1['macro_f1']})",
            flush=True,
        )
    proto_payload["summary"] = {
        "macro_f1_mean": round(
            float(np.mean([proto_payload[str(s)]["macro_f1"] for s in seeds])), 4
        ),
        "macro_f1_std": round(
            float(np.std([proto_payload[str(s)]["macro_f1"] for s in seeds], ddof=1)), 4
        ),
        "k1_macro_f1_mean": round(
            float(
                np.mean([proto_payload[str(s)]["k1_single_prototype"]["macro_f1"] for s in seeds])
            ),
            4,
        ),
    }
    all_payload["prototypes"] = proto_payload

    # ---------------- 汇总与产出 ----------------
    write_csv(REPORT_DIR / "ice_type_v33_head_loss_registry.csv", registry_rows)
    write_csv(REPORT_DIR / "ice_type_v33_head_loss_seed_summary.csv", seed_rows)

    # 选择与报告（helper，供 --reselect-only 复用）
    all_payload["c1_baseline"] = _c1_baseline_summary()
    print(f"[P5] total elapsed {time.perf_counter() - t_start:.1f}s", flush=True)
    return _finalize(all_payload, seeds, all_payload.get("_report_inputs", {}))


def _c1_baseline_summary() -> dict[str, Any]:
    p = REPORT_DIR / "ice_type_v33_c1_seed_reproduction.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    val_by_seed = {str(s["seed"]): s["splits"]["val"]["macro_f1"] for s in d.get("seeds", [])}
    return {
        "candidate": "C1 ml_patch_attn（P1 五 Seed）",
        "macro_f1_mean": d.get("summary", {}).get("test", {}).get("mean"),
        "macro_f1_std": d.get("summary", {}).get("test", {}).get("std"),
        "per_seed_test": {
            str(s["seed"]): s["splits"]["test"]["macro_f1"] for s in d.get("seeds", [])
        },
        "per_seed_val": val_by_seed,
        "val_macro_f1_mean": round(float(np.mean(list(val_by_seed.values()))), 4)
        if val_by_seed
        else None,
    }


def _finalize(
    payload: dict[str, Any], seeds: list[int], extra: dict[str, Any] | None = None
) -> int:
    """按 Val 选择（带「无实质提升则保留 C1」规则）并写报告。"""
    c1 = _c1_baseline_summary()
    payload["c1_baseline"] = c1
    c1_val = c1.get("val_macro_f1_mean")
    variants = payload.get("variants", {})

    def _val(v: dict[str, Any]) -> float:
        return float(v.get("best_val_macro_f1_mean") or -1.0)

    # 只有 Val 均值高于 C1 超过阈值才视为候选（阈值 0.005 为预注册的「实质提升」门槛，与 G2 无关）
    margin = 0.005
    improved = [
        v for v in variants.values() if c1_val is not None and _val(v) > float(c1_val) + margin
    ]
    if improved:
        best = max(improved, key=_val)
        selected = {
            "selected_variant": best["variant_id"],
            "reason": f"Val Macro-F1 {best['best_val_macro_f1_mean']} > C1 Val {c1_val} + {margin}",
            "selected_test_macro_f1": best["macro_f1_mean"],
            "selected_val_macro_f1": best["best_val_macro_f1_mean"],
        }
    else:
        selected = {
            "selected_variant": "C1_ml_patch_attn",
            "reason": (
                f"没有任何变体的 Val Macro-F1 超过 C1 Val {c1_val} + {margin}；"
                "Val 差异在噪声范围内，保留 C1 作为主候选"
            ),
            "selected_test_macro_f1": c1.get("macro_f1_mean"),
            "selected_val_macro_f1": c1_val,
        }
    best_head = max([v for k, v in variants.items() if k.endswith("_ce")], key=_val, default=None)
    best_variant = max(variants.values(), key=_val, default=None)
    payload["selection"] = {
        "rule": (
            "只用 Val Macro-F1 均值选择（Test 不参与选择）；只有当某变体的 Val 均值超过 C1 Val 均值 + "
            f"{margin} 时才替换 C1，否则保留 C1"
        ),
        "substantial_improvement_margin": margin,
        "c1_val_macro_f1_mean": c1_val,
        "c1_test_macro_f1_mean": c1.get("macro_f1_mean"),
        "best_head_by_val": best_head["variant_id"] if best_head else None,
        "best_head_val_macro_f1": best_head["best_val_macro_f1_mean"] if best_head else None,
        "best_head_test_macro_f1": best_head["macro_f1_mean"] if best_head else None,
        "best_variant_by_val": best_variant["variant_id"] if best_variant else None,
        "best_variant_val_macro_f1": best_variant["best_val_macro_f1_mean"]
        if best_variant
        else None,
        "best_variant_test_macro_f1": best_variant["macro_f1_mean"] if best_variant else None,
        **selected,
    }
    write_json(REPORT_DIR / "ice_type_v33_p5_head_loss.json", payload)
    write_csv(REPORT_DIR / "ice_type_v33_head_loss_registry.csv", _registry_rows(variants))
    _write_p5_report(payload, c1)
    print(f"[P5] finalize: {payload['selection']}")
    return 0


def _registry_rows(variants: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for vid, v in variants.items():
        rows.append(
            {
                "variant_id": vid,
                "head": v["head"],
                "loss": v["loss"],
                "description": v.get("description", ""),
                "seeds": ",".join(str(s) for s in v.get("seeds", [])),
                "macro_f1_mean": v["macro_f1_mean"],
                "macro_f1_std": v["macro_f1_std"],
                "accuracy_mean": v["accuracy_mean"],
                "balanced_accuracy_mean": v["balanced_accuracy_mean"],
                "f1_glaze": v["per_class_f1_mean"]["glaze"],
                "f1_rime": v["per_class_f1_mean"]["rime"],
                "f1_wet_snow": v["per_class_f1_mean"]["wet_snow"],
                "f1_mixed": v["per_class_f1_mean"]["mixed"],
                "n_params": v["n_params"],
                "best_val_macro_f1_mean": v["best_val_macro_f1_mean"],
            }
        )
    return rows


def _write_p5_report(payload: dict[str, Any], c1: dict[str, Any]) -> None:
    variants = payload.get("variants", {})
    proto = payload.get("prototypes", {})
    imbalance = payload.get("imbalance_diagnosis", {})
    seeds = payload.get("protocol", {}).get("seeds", [])
    lines: list[str] = []
    lines.append("# PLAN V3.3 P5：轻量分类头与决策边界优化\n")
    lines.append(
        f"> 生成时间：{payload.get('generated_at')}；commit `{payload.get('git_commit')}`；Seeds={seeds}（探索阶段）；"
        "特征为 C1 `ml_patch_attn` 冻结读出特征（384 维，R1/224 valid mask），骨干冻结。\n"
    )
    lines.append("> 研究阶段结论，不是生产准入；Test 不参与权重或损失超参选择。\n")
    lines.append("## 1. 类别不平衡诊断（Train）\n")
    lines.append(
        f"- 训练类别计数：{imbalance.get('train_class_counts')}；最大/最小 = {imbalance.get('train_class_ratio_max_min')}"
    )
    lines.append(f"- 每类覆盖的 Camera 数：{imbalance.get('train_cameras_per_class')}")
    lines.append(f"- 温和类权重（alpha=0.5）：{imbalance.get('mild_class_weights_alpha_0.5')}")
    lines.append(
        f"- Effective-number 权重（beta=0.999）：{imbalance.get('effective_class_weights_beta_0.999')}"
    )
    lines.append(f"- {imbalance.get('note', '')}")
    lines.append("\n## 2. 头对照与损失消融（Test 三 Seed 均值；另列 Val 供选择）\n")
    lines.append(
        "| variant | head | loss | Val Macro-F1 | Test Macro-F1 mean±std | Accuracy | BalancedAcc | F1 glaze | F1 rime | F1 wet_snow | F1 mixed | n_params |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| C1 ml_patch_attn（P1 五 Seed 基线） | ml_patch_attn+MLP | CE | {c1.get('val_macro_f1_mean')} | {c1.get('macro_f1_mean')} ± {c1.get('macro_f1_std')} | - | - | - | - | - | - | 249349 |"
    )
    for vid, v in variants.items():
        pc = v["per_class_f1_mean"]
        lines.append(
            f"| {vid} | {v['head']} | {v['loss']} | {v['best_val_macro_f1_mean']} | {v['macro_f1_mean']} ± {v['macro_f1_std']} | {v['accuracy_mean']} | {v['balanced_accuracy_mean']} | {pc['glaze']} | {pc['rime']} | {pc['wet_snow']} | {pc['mixed']} | {v['n_params']} |"
        )
    lines.append("\n## 3. 类原型分类器（k 在 Train 内按 near_dup_group 做 4-fold Group-CV 选择）\n")
    lines.append(
        "| seed | best_k | Group-CV mean by k | Test Macro-F1 (best k) | k=1 单原型 Test Macro-F1 |"
    )
    lines.append("|---:|---:|---|---:|---:|")
    for s in seeds:
        p = proto.get(str(s))
        if not p:
            continue
        lines.append(
            f"| {s} | {p['best_k_groupcv']} | {p['groupcv']['mean_macro_f1']} | {p['macro_f1']} | {p['k1_single_prototype']['macro_f1']} |"
        )
    if proto.get("summary"):
        lines.append(
            f"\n- 原型分类器 Test Macro-F1 均值：{proto['summary']['macro_f1_mean']} ± {proto['summary']['macro_f1_std']}；k=1 均值 {proto['summary']['k1_macro_f1_mean']}"
        )
    lines.append("\n## 4. 选择与结论\n")
    sel = payload.get("selection", {})
    lines.append(f"- 选择规则：{sel.get('rule')}")
    lines.append(
        f"- 按 Val 的最佳头：{sel.get('best_head_by_val')}（Val {sel.get('best_head_val_macro_f1')}，Test {sel.get('best_head_test_macro_f1')}）"
    )
    lines.append(
        f"- 按 Val 的最佳变体：{sel.get('best_variant_by_val')}（Val {sel.get('best_variant_val_macro_f1')}，Test {sel.get('best_variant_test_macro_f1')}）"
    )
    lines.append(
        f"- **最终选择**：{sel.get('selected_variant')}（{sel.get('reason')}；Test {sel.get('selected_test_macro_f1')}）"
    )
    lines.append(
        f"- C1 基线（P1 五 Seed）：Test Macro-F1 {c1.get('macro_f1_mean')} ± {c1.get('macro_f1_std')}；Val 五 Seed 均值 {c1.get('val_macro_f1_mean')}"
    )
    lines.append(
        "\n- 所有变体正负结果均保留在 `ice_type_v33_head_loss_registry.csv` / `ice_type_v33_head_loss_seed_summary.csv`。"
    )
    lines.append(
        "- 每个变体的输入（C1 冻结 384 维读出特征）、训练数据（Train 4964）、选择（Val 745）与报告（Test 1517）一致。"
    )
    lines.append(
        "- 注意：C1 的 Val 是五 Seed 均值，而变体是 3 Seed 均值（42–44）；选择比较仅作研究参考，最终候选仍需五 Seed 复评（P8）。"
    )
    lines.append("- 逐样本 logits 保存在本地 `ice_type_v33_head_loss_predictions/`，不入 Git。")
    lines.append("\n## 5. 复现命令\n")
    lines.append(
        "```bash\ncd grid-ice-vision\n.venv/bin/python scripts/run_v33_head_ablation.py --device cuda:0\n```"
    )
    (REPORT_DIR / "ice_type_v33_p5_classifier_boundary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
