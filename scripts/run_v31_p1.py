# ruff: noqa: E501
"""PLAN V3.1 P1：DINOv3 多层 CLS/Patch/Register 读出与分辨率消融。

固定协议：SCUT Monitor-Holdout（manifest 固定、noise 过滤固定）、frozen DINOv3 ViT-S/16、
ROI（R1）224 为默认；分辨率消融用 R1 224/336/448。

产物：
- artifacts/reports/v3_1_p1_dinov3_token_readout.csv
- artifacts/reports/v3_1_p1_multilayer_features.csv
- artifacts/reports/v3_1_p1_resolution_ablation.csv
- artifacts/reports/v3_1_p1_token_feature_report.md
- artifacts/reports/v3_1_p1_raw.json（逐实验逐 seed 明细，供 P4/P7 复用）

用法：
    python scripts/run_v31_p1.py --device cuda:2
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

import contextlib

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v31_cache import load_cache
from grid_ice_vision.training.ice_type.v31_train import (
    FIXED_READOUTS,
    FeatureHead,
    TokenHead,
    TrainConfig,
    assemble_tokens_for_readout,
    evaluate_predictions,
    fixed_readout_matrix,
    path_for,
    predict_torch_head,
    readout_feature_dim,
    train_torch_head,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p1_raw.json"


def _load_view(
    protocol: str, view: str, size: int, variant: str = "base"
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        p = path_for(
            protocol=protocol,
            view=view,
            image_size=size,
            backbone_tag="dinov3s16",
            variant=variant,
            split=split,
        )
        out[split] = load_cache(p)
    return out


def _split_meta(cache: dict[str, Any]) -> dict[str, Any]:
    return {
        "image_ids": np.asarray(cache["image_ids"]).astype(str),
        "cams": [str(v) for v in np.asarray(cache["monitor_ids"]).tolist()],
        "years": [str(v) for v in np.asarray(cache["years"]).tolist()],
        "resolutions": [str(v) for v in np.asarray(cache["resolutions"]).tolist()],
        "y": np.asarray(cache["y"], dtype=np.int64),
        "q": np.asarray(cache["quality_scores"], dtype=np.float32),
    }


def _evaluate(
    logits: np.ndarray,
    cache_test: dict[str, Any],
    *,
    boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    meta = _split_meta(cache_test)
    return evaluate_predictions(
        logits,
        meta["y"],
        meta["cams"],
        boot=boot,
        seed=seed,
        extra_slices={
            "year": np.asarray(meta["years"]),
            "resolution": np.asarray(meta["resolutions"]),
        },
    )


def _fixed_torch(
    caches: dict[str, dict[str, Any]],
    readout: str,
    *,
    hidden: int,
    seed: int,
    epochs: int,
    device: str,
    dropout: float,
) -> dict[str, Any]:
    import torch

    X_tr = fixed_readout_matrix(caches["train"], readout)
    X_va = fixed_readout_matrix(caches["val"], readout)
    X_te = fixed_readout_matrix(caches["test"], readout)
    y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
    y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
    # 标准化只用 train 拟合（与特征选择/分类器调参同样只用 train/val）
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    tr_in = {"x": torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))}
    va_in = {"x": torch.from_numpy(((X_va - mu) / sd).astype(np.float32))}
    te_in = {"x": torch.from_numpy(((X_te - mu) / sd).astype(np.float32))}
    head = FeatureHead(X_tr.shape[1], 4, hidden=hidden, dropout=dropout)
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=dropout,
        hidden=hidden,
        patience=8,
        seed=seed,
        device=device,
    )
    head, info = train_torch_head(head, tr_in, y_tr, va_in, y_va, cfg=cfg)
    logits = predict_torch_head(head, te_in, device="cpu")
    ev = _evaluate(logits, caches["test"], seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": sum(p.numel() for p in head.parameters()),
        }
    )
    return ev


def _token_torch(
    caches: dict[str, dict[str, Any]],
    readout: str,
    *,
    hidden: int,
    seed: int,
    epochs: int,
    device: str,
    dropout: float,
) -> dict[str, Any]:

    c_tr, c_va, c_te = caches["train"], caches["val"], caches["test"]
    meta_tr = c_tr["meta"]
    embed_dim = int(meta_tr["embed_dim"])
    n_layers = len(meta_tr["layers_1based"])
    tr_in = {"tokens": assemble_tokens_for_readout(c_tr, readout)}
    va_in = {"tokens": assemble_tokens_for_readout(c_va, readout)}
    te_in = {"tokens": assemble_tokens_for_readout(c_te, readout)}
    # token 已由 timm 逐层 LayerNorm（norm=True），头里还有 LayerNorm；
    # 不再做全量 float32 标准化（4964×4×196×384 的 float32 临时张量会占 15GB）。
    y_tr = np.asarray(c_tr["y"], dtype=np.int64)
    y_va = np.asarray(c_va["y"], dtype=np.int64)
    head = TokenHead(
        readout,
        embed_dim=embed_dim,
        num_layers=n_layers,
        hidden=hidden,
        dropout=dropout,
    )
    cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=dropout,
        hidden=hidden,
        patience=8,
        seed=seed,
        device=device,
    )
    head, info = train_torch_head(head, tr_in, y_tr, va_in, y_va, cfg=cfg)
    logits = predict_torch_head(head, te_in, device="cpu")
    ev = _evaluate(logits, c_te, seed=seed)
    ev.update(
        {
            "seed": seed,
            "best_epoch": info["best_epoch"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "train_seconds": info["train_seconds"],
            "n_params": sum(p.numel() for p in head.parameters()),
        }
    )
    return ev


def _sklearn_baselines(
    caches: dict[str, dict[str, Any]],
    readout: str,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Logistic / LinearSVM / RBF-SVM / small MLP 对照（标准化与调参只用 train/val）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    X_tr = fixed_readout_matrix(caches["train"], readout)
    X_va = fixed_readout_matrix(caches["val"], readout)
    X_te = fixed_readout_matrix(caches["test"], readout)
    y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
    y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
    sc = StandardScaler().fit(X_tr)
    Z_tr, Z_va, Z_te = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)
    results: list[dict[str, Any]] = []
    c_grid = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

    def _best(clf_fn: Any, kind: str, c_grid_: list[float]) -> None:
        best = None
        for c in c_grid_:
            clf = clf_fn(c)
            clf.fit(Z_tr, y_tr)
            score = macro_f1(clf.predict(Z_va), y_va, 4)
            if best is None or score > best[0]:
                best = (score, c, clf)
        assert best is not None
        score, c, clf = best
        logits = clf.decision_function(Z_te)
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)
        ev = _evaluate(logits, caches["test"], seed=seed)
        ev.update({"seed": seed, "classifier": kind, "best_C": c, "val_macro_f1": round(score, 4)})
        results.append(ev)

    _best(
        lambda c: LogisticRegression(
            C=c, class_weight="balanced", max_iter=3000, random_state=seed
        ),
        "logistic",
        c_grid,
    )
    _best(
        lambda c: LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=5000),
        "linear_svm",
        c_grid,
    )
    _best(
        lambda c: SVC(
            C=c,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
            random_state=seed,
        ),
        "rbf_svm",
        [0.1, 0.3, 1.0, 3.0, 10.0],
    )
    clf = MLPClassifier(
        hidden_layer_sizes=(128,),
        alpha=1e-3,
        max_iter=400,
        early_stopping=True,
        random_state=seed,
    )
    clf.fit(Z_tr, y_tr)
    logits = np.log(np.clip(clf.predict_proba(Z_te), 1e-9, 1.0))
    ev = _evaluate(logits, caches["test"], seed=seed)
    ev.update(
        {
            "seed": seed,
            "classifier": "sklearn_mlp",
            "val_macro_f1": round(macro_f1(clf.predict(Z_va), y_va, 4), 4),
        }
    )
    results.append(ev)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V3.1 P1 token readout & resolution ablation")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--only", default=None, choices=["readout", "multilayer", "resolution"])
    args = ap.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(v) for v in args.seeds.split(",")]
    t0 = time.perf_counter()

    raw: dict[str, Any] = {"readout": {}, "multilayer": {}, "resolution": {}}
    if RAW_JSON.exists():
        with contextlib.suppress(json.JSONDecodeError):
            raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    for k in ("readout", "multilayer", "resolution"):
        raw.setdefault(k, {})

    # ---------- readout ablation（224 R1，固定 4 层 token 已缓存）
    if args.only in (None, "readout"):
        caches = _load_view("monitor_holdout", "R1", 224)
        meta = caches["train"]["meta"]
        n_layers = len(meta["layers_1based"])
        embed_dim = int(meta["embed_dim"])
        readouts = [
            *list(FIXED_READOUTS),
            "patch_attn",
            "cls_patch_attn",
            "layer_weighted_cls",
            "layer_weighted_patch",
            "ml_patch_attn",
        ]
        for readout in readouts:
            key = f"R1_224__{readout}"
            if key in raw["readout"]:
                continue
            print(f"[P1 readout] {readout} ...", flush=True)
            if readout in FIXED_READOUTS:
                per_seed = []
                for seed in seeds:
                    ev = _fixed_torch(
                        caches,
                        readout,
                        hidden=512,
                        seed=seed,
                        epochs=args.epochs,
                        device=args.device,
                        dropout=0.2,
                    )
                    per_seed.append(ev)
                sk = _sklearn_baselines(caches, readout, seed=seeds[0])
            else:
                per_seed = []
                for seed in seeds:
                    ev = _token_torch(
                        caches,
                        readout,
                        hidden=512,
                        seed=seed,
                        epochs=args.epochs,
                        device=args.device,
                        dropout=0.2,
                    )
                    per_seed.append(ev)
                sk = []
            f1s = [s["macro_f1"] for s in per_seed]
            raw["readout"][key] = {
                "readout": readout,
                "dim": readout_feature_dim(readout, n_layers, embed_dim),
                "seeds": per_seed,
                "mean_macro_f1": round(float(np.mean(f1s)), 4),
                "std_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
                "sklearn": sk,
            }
            print(
                f"  {readout}: mean test={raw['readout'][key]['mean_macro_f1']} "
                f"std={raw['readout'][key]['std_macro_f1']}",
                flush=True,
            )
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- multi-layer feature comparison（单层 CLS/Patch Mean 与多层组合）
    if args.only in (None, "multilayer"):
        caches = _load_view("monitor_holdout", "R1", 224)
        meta = caches["train"]["meta"]
        layers_1b = list(meta["layers_1based"])
        # 单层 cls / patch_mean（feature 直接取第 li 列）
        for li, layer in enumerate(layers_1b):
            for token in ("cls", "patch_mean"):
                key = f"R1_224__L{layer}_{token}"
                if key in raw["multilayer"]:
                    continue
                print(f"[P1 multilayer] {key} ...", flush=True)
                per_seed = []
                for seed in seeds:
                    import torch

                    X_tr = np.asarray(caches["train"][token], dtype=np.float32)[:, li]
                    X_va = np.asarray(caches["val"][token], dtype=np.float32)[:, li]
                    X_te = np.asarray(caches["test"][token], dtype=np.float32)[:, li]
                    mu = X_tr.mean(axis=0, keepdims=True)
                    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
                    tr_in = {"x": torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))}
                    va_in = {"x": torch.from_numpy(((X_va - mu) / sd).astype(np.float32))}
                    te_in = {"x": torch.from_numpy(((X_te - mu) / sd).astype(np.float32))}
                    head = FeatureHead(X_tr.shape[1], 4, hidden=512, dropout=0.2)
                    cfg = TrainConfig(
                        epochs=args.epochs,
                        batch_size=64,
                        lr=1e-3,
                        seed=seed,
                        device=args.device,
                        hidden=512,
                    )
                    head, info = train_torch_head(
                        head,
                        tr_in,
                        np.asarray(caches["train"]["y"]),
                        va_in,
                        np.asarray(caches["val"]["y"]),
                        cfg=cfg,
                    )
                    ev = _evaluate(
                        predict_torch_head(head, te_in, device="cpu"), caches["test"], seed=seed
                    )
                    ev.update(
                        {
                            "best_epoch": info["best_epoch"],
                            "best_val_macro_f1": info["best_val_macro_f1"],
                        }
                    )
                    per_seed.append(ev)
                f1s = [s["macro_f1"] for s in per_seed]
                raw["multilayer"][key] = {
                    "layer": layer,
                    "token": token,
                    "seeds": per_seed,
                    "mean_macro_f1": round(float(np.mean(f1s)), 4),
                    "std_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
                }
                print(f"  {key}: mean={raw['multilayer'][key]['mean_macro_f1']}", flush=True)
        # 多层组合（固定读出）
        for readout in ("ml_cls_concat", "ml_patch_mean_concat", "mid_patch_final_cls"):
            key = f"R1_224__{readout}"
            if key in raw["multilayer"]:
                continue
            print(f"[P1 multilayer] {key} ...", flush=True)
            per_seed = []
            for seed in seeds:
                ev = _fixed_torch(
                    caches,
                    readout,
                    hidden=512,
                    seed=seed,
                    epochs=args.epochs,
                    device=args.device,
                    dropout=0.2,
                )
                per_seed.append(ev)
            f1s = [s["macro_f1"] for s in per_seed]
            raw["multilayer"][key] = {
                "layer": "multi",
                "token": readout,
                "seeds": per_seed,
                "mean_macro_f1": round(float(np.mean(f1s)), 4),
                "std_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
            }
            print(f"  {key}: mean={raw['multilayer'][key]['mean_macro_f1']}", flush=True)
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- resolution ablation（224/336/448，代表性读出）
    if args.only in (None, "resolution"):
        for size in (224, 336, 448):
            caches = _load_view("monitor_holdout", "R1", size)
            for readout in ("cls_final", "cls_patch_mean_final", "ml_patch_mean_concat"):
                key = f"R1_{size}__{readout}"
                if key in raw["resolution"]:
                    continue
                print(f"[P1 resolution] {key} ...", flush=True)
                per_seed = []
                for seed in seeds:
                    ev = _fixed_torch(
                        caches,
                        readout,
                        hidden=512,
                        seed=seed,
                        epochs=args.epochs,
                        device=args.device,
                        dropout=0.2,
                    )
                    per_seed.append(ev)
                f1s = [s["macro_f1"] for s in per_seed]
                raw["resolution"][key] = {
                    "image_size": size,
                    "readout": readout,
                    "seeds": per_seed,
                    "mean_macro_f1": round(float(np.mean(f1s)), 4),
                    "std_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
                }
                print(f"  {key}: mean={raw['resolution'][key]['mean_macro_f1']}", flush=True)
                RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_csvs(raw)
    _write_report(raw, elapsed=time.perf_counter() - t0)
    print(f"[P1] done in {time.perf_counter() - t0:.1f}s -> {RAW_JSON}")
    return 0


def _write_csvs(raw: dict[str, Any]) -> None:
    def _base(row: dict[str, Any]) -> dict[str, Any]:
        ev = row
        ci = ev.get("macro_f1_ci") or {}
        return {
            "readout": ev.get("readout", ""),
            "dim": ev.get("dim", ""),
            "seed": ev.get("seed", ""),
            "n_test": ev.get("n_test", ""),
            "macro_f1": ev.get("macro_f1", ""),
            "balanced_accuracy": ev.get("balanced_accuracy", ""),
            "accuracy": ev.get("accuracy", ""),
            "ci_low": ci.get("ci_low", ""),
            "ci_high": ci.get("ci_high", ""),
            "val_macro_f1": ev.get("best_val_macro_f1", ev.get("val_macro_f1", "")),
            "best_epoch": ev.get("best_epoch", ""),
            "n_params": ev.get("n_params", ""),
            "train_seconds": ev.get("train_seconds", ""),
            "classifier": ev.get("classifier", "torch_mlp_head"),
            "worst_k_camera": (ev.get("worst_group") or {}).get("worst_k_mean_macro_f1", ""),
        }

    # readout CSV: 每个 readout × 每个 seed；另含 sklearn 基线行
    rows: list[dict[str, Any]] = []
    for _key, item in raw["readout"].items():
        for s in item["seeds"]:
            r = _base(s)
            r["readout"] = item["readout"]
            r["dim"] = item["dim"]
            rows.append(r)
        for s in item.get("sklearn", []):
            r = _base(s)
            r["readout"] = item["readout"]
            r["dim"] = item["dim"]
            r["seed"] = 42
            rows.append(r)
    _write_csv(REPORT_DIR / "v3_1_p1_dinov3_token_readout.csv", rows)

    rows2: list[dict[str, Any]] = []
    for _key, item in raw["multilayer"].items():
        for s in item["seeds"]:
            r = _base(s)
            r["readout"] = (
                f"L{item['layer']}_{item['token']}"
                if isinstance(item["layer"], int)
                else item["token"]
            )
            r["dim"] = readout_feature_dim(
                item["token"] if isinstance(item["layer"], str) else "cls_final", 4, 384
            )
            rows2.append(r)
    _write_csv(REPORT_DIR / "v3_1_p1_multilayer_features.csv", rows2)

    rows3: list[dict[str, Any]] = []
    for _key, item in raw["resolution"].items():
        for s in item["seeds"]:
            r = _base(s)
            r["readout"] = item["readout"]
            r["image_size"] = item["image_size"]
            r["dim"] = readout_feature_dim(item["readout"], 4, 384)
            rows3.append(r)
    _write_csv(REPORT_DIR / "v3_1_p1_resolution_ablation.csv", rows3)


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
        for r in rows:
            w.writerow(r)


def _write_report(raw: dict[str, Any], *, elapsed: float) -> None:
    def _mean_std(item: dict[str, Any]) -> str:
        return f"{item.get('mean_macro_f1', '')} ± {item.get('std_macro_f1', '')}"

    lines: list[str] = []
    lines.append("# PLAN V3.1 P1：DINOv3 多层 Token 读出与分辨率消融报告\n")
    lines.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；耗时 {elapsed:.1f}s")
    lines.append(
        "> 协议：SCUT Monitor-Holdout（4964/745/1517，noise 过滤）；冻结 DINOv3 ViT-S/16；ROI R1；224 px；3 seeds（42/43/44）"
    )
    lines.append(
        "> 固定读出用 torch MLP 头（hidden=512）；注意力池化/层加权用 TokenReadout + 同一 MLP 头；sklearn 基线另列。\n"
    )
    lines.append("## 1. 读出方式消融（R1 224）\n")
    lines.append("| readout | 维度 | test Macro-F1 (mean ± std) | sklearn 最佳 |")
    lines.append("|---|---:|---:|---|")
    for item in sorted(raw["readout"].values(), key=lambda x: -float(x.get("mean_macro_f1", 0))):
        sk = item.get("sklearn") or []
        sk_best = max(sk, key=lambda s: float(s.get("macro_f1", 0))) if sk else None
        sk_txt = f"{sk_best['classifier']} {sk_best['macro_f1']}" if sk_best else "—"
        lines.append(f"| {item['readout']} | {item['dim']} | {_mean_std(item)} | {sk_txt} |")
    lines.append("\n### sklearn 基线（seed 42，确定性）\n")
    lines.append("| readout | classifier | val Macro-F1 | test Macro-F1 |")
    lines.append("|---|---|---:|---:|")
    for item in raw["readout"].values():
        for s in item.get("sklearn", []):
            lines.append(
                f"| {item['readout']} | {s['classifier']} | {s.get('val_macro_f1', '')} | {s['macro_f1']} |"
            )
    lines.append("\n## 2. 多层 Token 对比（R1 224）\n")
    lines.append("| 层/组合 | token | test Macro-F1 (mean ± std) |")
    lines.append("|---|---|---:|")
    for item in raw["multilayer"].values():
        layer = item["layer"]
        label = f"L{layer}" if isinstance(layer, int) else str(layer)
        lines.append(f"| {label} | {item['token']} | {_mean_std(item)} |")
    lines.append("\n## 3. 分辨率消融（R1，代表读出）\n")
    lines.append("| 分辨率 | readout | test Macro-F1 (mean ± std) |")
    lines.append("|---|---|---:|")
    for item in raw["resolution"].values():
        lines.append(f"| {item['image_size']} | {item['readout']} | {_mean_std(item)} |")
    lines.append(
        "\n## 4. 结论与边界\n\n"
        "- 所有比较共享同一 manifest/split/view（ROI R1）/预处理；test 只报告，不参与任何选择。\n"
        "- 单层结果用于观察层间差异；多层拼接/加权/注意力池化与单层结果在同一 3 seeds 下比较。\n"
        "- 本阶段不设置性能门槛；即使 DINOv3 低于历史 MobileNet SVM 基线（0.5539，Full 224），也完整报告并继续 P2。\n"
        "- 历史 P3 的“ROI”实际是 Full 视角（见 P0 审计），本表 view 为真实 ROI，不能与 P3 数字直接排名。\n"
    )
    (REPORT_DIR / "v3_1_p1_token_feature_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
