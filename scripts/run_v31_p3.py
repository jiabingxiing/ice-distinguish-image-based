"""PLAN V3.1 P3：显式纹理分支（GLCM / LBP）消融。

数据：SCUT Monitor-Holdout 的 R1 视图（ROI 224）纹理缓存（`X_texture`）。
协议：所有标准化/调参只用 train/val；test 只在最后报告。

产物：
- v3_1_p3_glcm_ablation.csv
- v3_1_p3_lbp_ablation.csv
- v3_1_p3_texture_feature_report.md
- v3_1_p3_texture_maps/（本地派生图）
- v3_1_p3_raw.json

用法：
    python scripts/run_v31_p3.py --device cuda:3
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
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v31_cache import (
    texture_config_from_name,
)
from grid_ice_vision.training.ice_type.v31_eval import (
    align_texture_rows,
    evaluate_logits,
    load_view,
    train_fixed_head,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
RAW_JSON = REPORT_DIR / "v3_1_p3_raw.json"
MAP_DIR = REPORT_DIR / "v3_1_p3_texture_maps"

# 已有纹理缓存的 variant 名（extract_v31.py 的 --variant 参数）
TEXTURE_VARIANTS = {
    "glcm_bitex": "glcm_bitex",
    "glcm": "glcm",
    "glcm_scale": "glcm_scale",
    "glcm_l16": "glcm_l16",
    "glcm_l32": "glcm_l32",
    "glcm_w15": "glcm_w15",
    "lbp": "lbp",
    "lbp16": "lbp16",
    "glcm+lbp": "glcm_lbp",
}


def _names_for(name: str) -> list[str]:
    from grid_ice_vision.features.ice_type.texture import texture_feature_names

    cfg = texture_config_from_name(name)
    assert cfg is not None
    include, glcm, lbp = cfg
    return texture_feature_names(glcm=glcm, lbp=lbp, include=include)


def _desc(name: str) -> dict[str, Any]:
    cfg = texture_config_from_name(name)
    assert cfg is not None
    include, glcm, lbp = cfg
    return {
        "name": name,
        "family": "+".join(include),
        "levels": glcm.levels if "glcm" in include else None,
        "window_size": glcm.window_size if "glcm" in include else None,
        "distances": list(glcm.distances) if "glcm" in include else None,
        "angles": list(glcm.angles) if "glcm" in include else None,
        "mode": glcm.mode if "glcm" in include else None,
        "lbp_points": lbp.points if "lbp" in include else None,
        "lbp_radius": lbp.radius if "lbp" in include else None,
        "dim": len(_names_for(name)),
    }


def _align_texture(caches: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    recs_all = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    for split in ("train", "val", "test"):
        recs = [r for r in recs_all if r.split == split]
        caches[split]["X_texture"] = align_texture_rows(caches[split], recs)
    return caches


def _load_tex(name: str) -> dict[str, dict[str, Any]]:
    return _align_texture(
        load_view("monitor_holdout", "R1", 224, variant=f"tex_{TEXTURE_VARIANTS[name]}")
    )


def _eta_squared(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Train 上的单特征 eta^2（类间平方和 / 总平方和），用于特征筛选诊断。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    grand = x.mean(axis=0)
    ss_total = ((x - grand) ** 2).sum(axis=0)
    ss_between = np.zeros(x.shape[1], dtype=np.float64)
    for c in np.unique(y):
        m = y == c
        ss_between += m.sum() * (x[m].mean(axis=0) - grand) ** 2
    return np.where(ss_total > 1e-12, ss_between / np.maximum(ss_total, 1e-12), 0.0)


def _sklearn_baselines(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    cache_test: dict[str, Any],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    sc = StandardScaler().fit(x_tr)
    ztr, zva, zte = sc.transform(x_tr), sc.transform(x_va), sc.transform(x_te)
    out: list[dict[str, Any]] = []

    def _run(clf_fn: Any, kind: str, grid: list[float]) -> None:
        best = None
        for c in grid:
            clf = clf_fn(c)
            clf.fit(ztr, y_tr)
            s = macro_f1(clf.predict(zva), y_va, 4)
            if best is None or s > best[0]:
                best = (s, c, clf)
        assert best is not None
        s, c, clf = best
        logits = clf.decision_function(zte)
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)
        ev = evaluate_logits(logits, cache_test, boot=500, seed=seed)
        ev.update({"classifier": kind, "best_C": c, "val_macro_f1": round(s, 4), "seed": seed})
        out.append(ev)

    grid = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    _run(
        lambda c: LogisticRegression(
            C=c, class_weight="balanced", max_iter=3000, random_state=seed
        ),
        "logistic",
        grid,
    )
    _run(
        lambda c: LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=5000),
        "linear_svm",
        grid,
    )
    _run(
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
    return out


def _row_from_ev(ev: dict[str, Any], *, name: str, dim: int, classifier: str) -> dict[str, Any]:
    ci = ev.get("macro_f1_ci") or {}
    return {
        "experiment_id": f"P3_{name}_{classifier}_s{ev.get('seed', 42)}",
        "config": name,
        "dim": dim,
        "classifier": classifier,
        "seed": ev.get("seed", 42),
        "n_test": ev.get("n_test", ""),
        "macro_f1": ev.get("macro_f1", ""),
        "balanced_accuracy": ev.get("balanced_accuracy", ""),
        "accuracy": ev.get("accuracy", ""),
        "macro_f1_ci_low": ci.get("ci_low", ""),
        "macro_f1_ci_high": ci.get("ci_high", ""),
        "val_macro_f1": ev.get("best_val_macro_f1", ev.get("val_macro_f1", "")),
        "best_epoch": ev.get("best_epoch", ""),
        "n_params": ev.get("n_params", ""),
        "train_seconds": ev.get("train_seconds", ""),
    }


def _mlp_seeds(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    cache_test: dict[str, Any],
    seeds: list[int],
    device: str,
) -> list[dict[str, Any]]:
    out = []
    for seed in seeds:
        ev = train_fixed_head(
            x_tr,
            y_tr,
            x_va,
            y_va,
            x_te,
            cache_test,
            seed=seed,
            epochs=40,
            hidden=512,
            dropout=0.2,
            device=device,
            boot=500,
        )
        ev["classifier"] = "mlp_torch"
        out.append(ev)
    return out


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


def _save_maps() -> int:
    """保存 GLCM 纹理图样例（本地，不入 Git）。"""
    import cv2

    from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.data.transforms.common import load_image
    from grid_ice_vision.features.ice_type.texture import GlcmConfig, glcm_texture_map

    records = load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    roi_map = load_monitor_roi_table(PROJ / "configs" / "data" / "monitor_roi_v1.csv")
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    cfg = GlcmConfig(distances=(1,), angles=(0.0,), levels=64, window_size=7, mode="windowed")
    picked: dict[str, Any] = {}
    for r in records:
        if (
            r.split == "test"
            and r.camera_id in roi_map
            and str(r.labels.get("ice_type")) not in picked
        ):
            picked[str(r.labels.get("ice_type"))] = r
        if len(picked) == 4:
            break
    n = 0
    for cls, r in picked.items():
        img = load_image(paths.native_path(paths.scut_root()) / r.path)
        crop = next(iter(resolve_view_crops(img, roi_map.get(r.camera_id), "R1").values()))
        m = glcm_texture_map(crop, cfg=cfg, feature="contrast")
        m = (m / max(float(m.max()), 1e-6) * 255).astype(np.uint8)
        cv2.imwrite(str(MAP_DIR / f"{cls}_glcm_contrast.png"), m)
        cv2.imwrite(str(MAP_DIR / f"{cls}_roi.jpg"), crop)
        n += 2
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw: dict[str, Any] = {}
    if RAW_JSON.exists():
        raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    raw.setdefault("configs", {})

    t0 = time.perf_counter()
    all_glcm_rows: list[dict[str, Any]] = []

    for name in TEXTURE_VARIANTS:
        key = name
        if key in raw["configs"]:
            continue
        print(f"[P3] {name} ...", flush=True)
        caches = _load_tex(name)
        x_tr = np.asarray(caches["train"]["X_texture"], dtype=np.float32)
        x_va = np.asarray(caches["val"]["X_texture"], dtype=np.float32)
        x_te = np.asarray(caches["test"]["X_texture"], dtype=np.float32)
        y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
        y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
        names = _names_for(name)
        eta = _eta_squared(x_tr, y_tr)
        raw["configs"][key] = {
            "desc": _desc(name),
            "eta2_mean": round(float(eta.mean()), 4),
            "eta2_top": [
                {"name": names[i], "eta2": round(float(eta[i]), 4)} for i in np.argsort(-eta)[:15]
            ],
            "sklearn": [],
            "mlp": [],
        }
        sk = _sklearn_baselines(x_tr, y_tr, x_va, y_va, x_te, caches["test"], seed=42)
        mlp = _mlp_seeds(x_tr, y_tr, x_va, y_va, x_te, caches["test"], seeds, args.device)
        raw["configs"][key]["sklearn"] = sk
        raw["configs"][key]["mlp"] = mlp
        for ev in sk:
            all_glcm_rows.append(
                _row_from_ev(ev, name=name, dim=x_tr.shape[1], classifier=ev["classifier"])
            )
        for ev in mlp:
            all_glcm_rows.append(
                _row_from_ev(ev, name=name, dim=x_tr.shape[1], classifier="mlp_torch")
            )
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {name} dim={x_tr.shape[1]} best_sk={max(e['macro_f1'] for e in sk)}", flush=True)

    # LBP 全图对照（view R0）：与 R1 ROI 对照
    for extra in ("lbp", "lbp16"):
        key = f"{extra}_full"
        if key in raw["configs"]:
            continue
        try:
            caches = _align_texture(
                load_view("monitor_holdout", "R0", 224, variant=f"tex_{extra}_full")
            )
        except FileNotFoundError:
            continue
        x_tr = np.asarray(caches["train"]["X_texture"], dtype=np.float32)
        x_va = np.asarray(caches["val"]["X_texture"], dtype=np.float32)
        x_te = np.asarray(caches["test"]["X_texture"], dtype=np.float32)
        y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
        y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
        d = _desc(extra)
        d["name"] = key
        d["view"] = "R0"
        raw["configs"][key] = {
            "desc": d,
            "eta2_mean": None,
            "eta2_top": [],
            "sklearn": [],
            "mlp": [],
        }
        sk = _sklearn_baselines(x_tr, y_tr, x_va, y_va, x_te, caches["test"], seed=42)
        mlp = _mlp_seeds(x_tr, y_tr, x_va, y_va, x_te, caches["test"], seeds, args.device)
        raw["configs"][key]["sklearn"] = sk
        raw["configs"][key]["mlp"] = mlp
        all_glcm_rows.extend(
            _row_from_ev(e, name=key, dim=x_tr.shape[1], classifier=e["classifier"]) for e in sk
        )
        all_glcm_rows.extend(
            _row_from_ev(e, name=key, dim=x_tr.shape[1], classifier="mlp_torch") for e in mlp
        )
        RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # 由缓存的 GLCM 特征派生：方向平均（对角度取均值） vs 方向拼接（原维）
    # 以及 distance 子集（d=1/2/4 各自）
    derived = raw.setdefault("derived", {})
    if "glcm_scale_angle_mean" not in derived:
        caches = _load_tex("glcm_scale")
        y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
        y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
        x_tr = np.asarray(caches["train"]["X_texture"], dtype=np.float32)
        x_va = np.asarray(caches["val"]["X_texture"], dtype=np.float32)
        x_te = np.asarray(caches["test"]["X_texture"], dtype=np.float32)
        names = _names_for("glcm_scale")
        groups: dict[str, list[int]] = {}
        for i, nm in enumerate(names):
            base = nm.rsplit("_a", 1)[0]
            groups.setdefault(base, []).append(i)
        xm_tr = np.stack([x_tr[:, idx].mean(1) for idx in groups.values()], axis=1)
        xm_va = np.stack([x_va[:, idx].mean(1) for idx in groups.values()], axis=1)
        xm_te = np.stack([x_te[:, idx].mean(1) for idx in groups.values()], axis=1)
        sk = _sklearn_baselines(xm_tr, y_tr, xm_va, y_va, xm_te, caches["test"], seed=42)
        mlp = _mlp_seeds(xm_tr, y_tr, xm_va, y_va, xm_te, caches["test"], seeds, args.device)
        derived["glcm_scale_angle_mean"] = {"dim": int(xm_tr.shape[1]), "sklearn": sk, "mlp": mlp}
        all_glcm_rows.extend(
            _row_from_ev(
                e, name="glcm_scale_angle_mean", dim=xm_tr.shape[1], classifier=e["classifier"]
            )
            for e in sk
        )
        all_glcm_rows.extend(
            _row_from_ev(
                e, name="glcm_scale_angle_mean", dim=xm_tr.shape[1], classifier="mlp_torch"
            )
            for e in mlp
        )
    if "glcm_distances" not in derived:
        caches = _load_tex("glcm")
        y_tr = np.asarray(caches["train"]["y"], dtype=np.int64)
        y_va = np.asarray(caches["val"]["y"], dtype=np.int64)
        names = _names_for("glcm")
        x_all = {
            s: np.asarray(caches[s]["X_texture"], dtype=np.float32)
            for s in ("train", "val", "test")
        }
        run: dict[str, Any] = {}
        for d in (1, 2, 4):
            idx = [i for i, nm in enumerate(names) if f"_d{d}_" in nm]
            sk = _sklearn_baselines(
                x_all["train"][:, idx],
                y_tr,
                x_all["val"][:, idx],
                y_va,
                x_all["test"][:, idx],
                caches["test"],
                seed=42,
            )
            run[f"d{d}"] = {"dim": len(idx), "sklearn": sk}
            all_glcm_rows.extend(
                _row_from_ev(e, name=f"glcm_d{d}", dim=len(idx), classifier=e["classifier"])
                for e in sk
            )
        derived["glcm_distances"] = run

    # CSV: glcm family vs lbp family
    glcm_out = [r for r in all_glcm_rows if r["config"].startswith("glcm")]
    lbp_out = [r for r in all_glcm_rows if r["config"].startswith("lbp")]
    _write_csv(REPORT_DIR / "v3_1_p3_glcm_ablation.csv", glcm_out)
    _write_csv(REPORT_DIR / "v3_1_p3_lbp_ablation.csv", lbp_out)

    n_maps = _save_maps()
    _write_report(raw, n_maps)
    RAW_JSON.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[P3] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


def _write_report(raw: dict[str, Any], n_maps: int) -> None:
    lines = ["# PLAN V3.1 P3：显式纹理分支（GLCM / LBP）报告\n"]
    lines.append(
        "> 数据：SCUT Monitor-Holdout，R1 ROI，224；标准化/调参只用 train/val；test 仅报告。\n"
    )
    lines.append("## 1. GLCM 论文复现基线（BiTex 参照）\n")
    lines.append("- 设定：128 灰度级、7×7 局部窗口、方向 0°/45°/90°、7 个统计量 → 21 维。")
    d = raw["configs"].get("glcm_bitex")
    if d:
        lines.append(
            f"- train 特征 eta²：均值 {d['eta2_mean']}；top-3 "
            f"{', '.join(x['name'] for x in d['eta2_top'][:3])}"
        )
        lines.append("\n| 分类器 | test Macro-F1 |")
        lines.append("|---|---:|")
        for ev in d["sklearn"]:
            lines.append(f"| {ev['classifier']} | {ev['macro_f1']} |")
        f1s = [e["macro_f1"] for e in d["mlp"]]
        lines.append(f"| mlp_torch (3 seed) | {np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} |")
    lines.append("\n## 2. GLCM 多尺度扩展\n")
    lines.append("| 配置 | 维度 | 最佳 sklearn | mlp(3seed) |")
    lines.append("|---|---:|---:|---:|")
    for k, d in raw["configs"].items():
        if "glcm" not in k:
            continue
        best = max([e["macro_f1"] for e in d["sklearn"]], default=0)
        f1s = [e["macro_f1"] for e in d["mlp"]]
        lines.append(f"| {k} | {d['desc']['dim']} | {best} | {np.mean(f1s):.4f} |")
    for k, d in raw.get("derived", {}).items():
        if "sklearn" in d:
            best = max([e["macro_f1"] for e in d["sklearn"]], default=0)
            f1s = [e["macro_f1"] for e in d["mlp"]]
            lines.append(f"| {k} | {d['dim']} | {best} | {np.mean(f1s):.4f} |")
    lines.append(
        "\n- 方向平均（对 4 方向取均值）vs 方向拼接（原维）在同一 `glcm_scale` 配置下比较。"
    )
    lines.append(
        "- 多尺度覆盖：levels 16/32/64/128；distance 1/2/4；angle 0/45/90/135；"
        "window 7/15/31（部分组合，非全笛卡尔积）。"
    )
    lines.append("\n## 3. LBP\n")
    lines.append("| 配置 | 维度 | 最佳 sklearn | mlp(3seed) |")
    lines.append("|---|---:|---:|---:|")
    for k, d in raw["configs"].items():
        if "lbp" not in k:
            continue
        best = max([e["macro_f1"] for e in d["sklearn"]], default=0)
        f1s = [e["macro_f1"] for e in d["mlp"]]
        lines.append(f"| {k} | {d['desc']['dim']} | {best} | {np.mean(f1s):.4f} |")
    lines.append("\n- LBP：P=8,R=1 与 P=16,R=2 的 uniform 直方图；view 为 ROI（与 GLCM 同视图）。")
    lines.append("\n## 4. 结论与边界\n")
    lines.append("- 纹理单分支弱不否定其互补价值；融合在 P4。")
    lines.append("- 全部结果（含负结果）如实报告，不做 test 上的参数选择。")
    lines.append(f"- 纹理图样例：`v3_1_p3_texture_maps/`（{n_maps} 张，本地，不入 Git）。")
    (REPORT_DIR / "v3_1_p3_texture_feature_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
