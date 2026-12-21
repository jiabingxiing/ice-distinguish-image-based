"""覆冰类型纹理特征的统计分析与传统基线（PLAN_ICE_TYPE_RESEARCH_V1 §5.4、§5.5）。

产出（全部写 `artifacts/reports/`）：
- `ice_type_texture_analysis.md` / `.json`：每类特征分布、ANOVA/Kruskal-Wallis、
  两两效应量（Cohen's d 与 Cliff's delta）、相关矩阵；
- `ice_type_texture_gallery/`：特征分布图、成对散点图、相关矩阵热力图；
- `ice_type_texture_baselines.json`：GLCM(+LBP) → SVM-RBF / Logistic / (XGBoost) 的四分类指标。

红线（计划 §5.4）：
- 标准化统计量与特征筛选**只用 train 拟合**，val 只用于确认配置，**test 不参与任何选择**；
- 本脚本的 test 指标只作报告，不做阈值、特征或模型的挑选；
- 报告不写客户/站点真实名称。

用法：
    uv run python scripts/analyze_ice_type_texture.py --feature-tag glcm_roi_v1
    uv run python scripts/analyze_ice_type_texture.py --feature-tag glcm_roi_v1 --skip-xgboost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import (
    balanced_accuracy,
    macro_f1,
)
from grid_ice_vision.features.ice_type.calibrate import MultiClassTemperatureScaler
from grid_ice_vision.features.ice_type.texture import (
    GlcmConfig,
    LbpConfig,
    texture_feature_names,
)
from grid_ice_vision.training.ice_type.feature_extractor import (
    cache_stem,
    load_feature_cache,
)

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
GALLERY_DIR = REPORT_DIR / "ice_type_texture_gallery"


def _load(cfg: dict[str, Any], tag: str, split: str) -> dict[str, Any]:
    data_cfg = cfg.get("data", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}
    size = int(data_cfg.get("image_size", 224))
    stem = cache_stem(str(data_cfg.get("protocol", "monitor_holdout")), size, tag)
    if bool(data_cfg.get("use_roi", True)):
        stem += "_roi"
    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = PROJ / feat_dir
    path = feat_dir / f"{stem}_{split}_features.npz"
    cache = load_feature_cache(path)
    if "X_texture" not in cache:
        raise KeyError(
            f"{path} 没有 X_texture；先用 scripts/run_ice_type_research.py extract --texture 抽取"
        )
    return cache


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """两独立样本 Cohen's d（合并标准差）。"""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    if pooled <= 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta：P(a>b) − P(a<b)，取值 [-1,1]，非参数效应量。"""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    # 用排序后的秩次计算，避免 N*M 内存
    combined = np.concatenate([a, b])
    order = combined.argsort()
    ranks = np.empty(len(combined), dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    r_a = ranks[: len(a)].sum()
    u = r_a - len(a) * (len(a) + 1) / 2.0
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


def _stats_block(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, Any]:
    """逐特征统计：类别均值/标准差、ANOVA F 与 p、Kruskal-Wallis H 与 p、最大效应量对。"""
    from scipy import stats

    out: dict[str, Any] = {}
    classes = [c for c in range(len(ICE_TYPE_FOUR_CLASSES)) if np.any(y == c)]
    for j, name in enumerate(names):
        col = X[:, j].astype(np.float64)
        groups = [col[y == c] for c in classes]
        means = {ICE_TYPE_FOUR_CLASSES[c]: round(float(col[y == c].mean()), 4) for c in classes}
        stds = {ICE_TYPE_FOUR_CLASSES[c]: round(float(col[y == c].std()), 4) for c in classes}
        rec: dict[str, Any] = {"means": means, "stds": stds}
        try:
            f_stat, p_anova = stats.f_oneway(*groups)
            rec["anova_f"] = round(float(f_stat), 4)
            rec["anova_p"] = float(p_anova)
        except Exception:
            rec["anova_f"] = None
            rec["anova_p"] = None
        try:
            h_stat, p_kw = stats.kruskal(*groups)
            rec["kruskal_h"] = round(float(h_stat), 4)
            rec["kruskal_p"] = float(p_kw)
        except Exception:
            rec["kruskal_h"] = None
            rec["kruskal_p"] = None
        # 两两效应量：取绝对值最大的那一对
        best: dict[str, Any] = {"max_abs_d": 0.0, "max_abs_cliff": 0.0}
        for i in range(len(classes)):
            for k in range(i + 1, len(classes)):
                ci, ck = classes[i], classes[k]
                d = _cohens_d(col[y == ci], col[y == ck])
                cd = _cliffs_delta(col[y == ci], col[y == ck])
                if abs(d) >= best["max_abs_d"]:
                    best["max_abs_d"] = round(abs(d), 4)
                    best["max_d_pair"] = [ICE_TYPE_FOUR_CLASSES[ci], ICE_TYPE_FOUR_CLASSES[ck]]
                    best["signed_d"] = round(d, 4)
                if abs(cd) >= best["max_abs_cliff"]:
                    best["max_abs_cliff"] = round(abs(cd), 4)
                    best["max_cliff_pair"] = [ICE_TYPE_FOUR_CLASSES[ci], ICE_TYPE_FOUR_CLASSES[ck]]
                    best["signed_cliff"] = round(cd, 4)
        rec.update(best)
        out[name] = rec
    return out


def _select_by_train(
    X_tr: np.ndarray, y_tr: np.ndarray, names: list[str], *, min_f: float, top_k: int
) -> tuple[list[int], dict[str, Any]]:
    """在 **train** 上用 ANOVA F 选特征（test 绝不参与）。返回列索引与选择记录。"""
    from scipy import stats

    classes = [c for c in range(len(ICE_TYPE_FOUR_CLASSES)) if np.any(y_tr == c)]
    f_scores = []
    for j in range(X_tr.shape[1]):
        col = X_tr[:, j].astype(np.float64)
        groups = [col[y_tr == c] for c in classes]
        try:
            f_stat, p = stats.f_oneway(*groups)
        except Exception:
            f_stat, p = 0.0, 1.0
        f_scores.append((float(f_stat), float(p), j))
    kept = [j for f, p, j in f_scores if np.isfinite(f) and f >= min_f]
    kept_sorted = sorted(kept, key=lambda j: -next(f for f, _, jj in f_scores if jj == j))
    chosen = kept_sorted[:top_k] if top_k > 0 else kept_sorted
    if not chosen:
        chosen = list(range(X_tr.shape[1]))
    return chosen, {
        "strategy": "train_only_anova_f",
        "min_f": min_f,
        "top_k": top_k,
        "n_considered": len(names),
        "n_selected": len(chosen),
        "selected": [names[j] for j in chosen],
        "best_f": [
            {"name": names[j], "f": round(f, 3), "p": float(p)}
            for f, p, j in sorted(f_scores, key=lambda t: -t[0])[:10]
        ],
    }


def _fit_and_eval(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    kind: str,
    seed: int = 42,
) -> dict[str, Any]:
    """在 train 上拟合标准化+SVM/Logistic，val 确认，test 只报告。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    scaler = StandardScaler().fit(X_tr)  # 只用 train 拟合
    Z_tr, Z_va, Z_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    def build() -> Any:
        if kind == "svm_rbf":
            return SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                decision_function_shape="ovr",
                random_state=seed,
                probability=False,
            )
        if kind == "logistic":
            return LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=3000, random_state=seed
            )
        raise ValueError(f"未知 kind={kind!r}")

    def scores(model: Any, Z: np.ndarray) -> np.ndarray:
        """统一取「每类一个分数」的矩阵，列顺序必须与 ICE_TYPE_FOUR_CLASSES 一致。"""
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(Z), dtype=np.float64)
        else:
            df = np.asarray(model.decision_function(Z), dtype=np.float64)
            if df.ndim == 1:
                df = np.stack([-df, df], axis=1)
            probs = df
        # SVC(decision_function_shape="ovr") 与 LogisticRegression 都返回 (n, n_classes)；
        # 若出现列数不符（例如二分类器或类别缺失），显式报错而不是让下游猜。
        if probs.ndim != 2 or probs.shape[1] != nc:
            raise ValueError(
                f"分类器输出列数 {probs.shape} 与类别数 {nc} 不一致；"
                "请检查 classifier 类型或训练集是否缺少类别"
            )
        return probs

    nc = len(ICE_TYPE_FOUR_CLASSES)
    clf = build()
    clf.fit(Z_tr, y_tr)
    out: dict[str, Any] = {
        "kind": kind,
        "n_train": len(y_tr),
        "n_val": len(y_va),
        "n_test": len(y_te),
    }
    val_logits = scores(clf, Z_va)
    val_pred = val_logits.argmax(axis=1)
    out["val"] = {
        "macro_f1": round(macro_f1(val_pred, y_va, nc), 4),
        "balanced_accuracy": round(balanced_accuracy(val_pred, y_va, nc), 4),
    }
    # 温度标定只用 val
    temp = MultiClassTemperatureScaler()
    temp.fit(val_logits, y_va)
    test_logits = scores(clf, Z_te)
    test_pred = test_logits.argmax(axis=1)
    probs = temp.predict_proba(test_logits)
    out["test"] = {
        "macro_f1": round(macro_f1(test_pred, y_te, nc), 4),
        "balanced_accuracy": round(balanced_accuracy(test_pred, y_te, nc), 4),
        "temperature": round(temp.temperature, 4),
        "per_class_recall": {
            ICE_TYPE_FOUR_CLASSES[c]: round(
                float((test_pred[y_te == c] == c).mean()) if np.any(y_te == c) else 0.0, 4
            )
            for c in range(nc)
        },
        "support": {ICE_TYPE_FOUR_CLASSES[c]: int((y_te == c).sum()) for c in range(nc)},
    }
    from sklearn.metrics import log_loss

    out["test"]["nll"] = round(
        float(log_loss(y_te, np.clip(probs, 1e-9, 1.0), labels=list(range(nc)))), 4
    )
    return out


def _plots(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    out_dir: Path,
    top_names: list[str],
) -> dict[str, str]:
    """特征分布图、成对散点图与相关矩阵热力图（matplotlib 未安装时静默跳过）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # 1) 前 8 个最具判别力特征的分布（箱线图）
    n_show = min(8, len(top_names))
    if n_show:
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        for k in range(n_show):
            ax = axes.flat[k]
            j = names.index(top_names[k])
            data = [X[y == c, j] for c in range(len(ICE_TYPE_FOUR_CLASSES)) if np.any(y == c)]
            labels = [
                ICE_TYPE_FOUR_CLASSES[c]
                for c in range(len(ICE_TYPE_FOUR_CLASSES))
                if np.any(y == c)
            ]
            ax.boxplot(data, tick_labels=labels, patch_artist=True)
            ax.set_title(top_names[k], fontsize=8)
            ax.tick_params(labelsize=7)
        for k in range(n_show, 8):
            axes.flat[k].axis("off")
        fig.suptitle("Top discriminative GLCM/LBP features by class (train)")
        p = out_dir / "feature_distributions.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made["distributions"] = str(p)

    # 2) 前两名特征的两两散点图
    if len(top_names) >= 2:
        j1, j2 = names.index(top_names[0]), names.index(top_names[1])
        fig, ax = plt.subplots(figsize=(6, 5))
        for c in range(len(ICE_TYPE_FOUR_CLASSES)):
            m = y == c
            if np.any(m):
                ax.scatter(
                    X[m, j1],
                    X[m, j2],
                    s=6,
                    alpha=0.5,
                    label=ICE_TYPE_FOUR_CLASSES[c],
                    color=colors[c],
                )
        ax.set_xlabel(top_names[0])
        ax.set_ylabel(top_names[1])
        ax.legend(fontsize=7)
        ax.set_title("Top-2 feature pair scatter (train)")
        p = out_dir / "top2_scatter.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made["top2_scatter"] = str(p)

    # 3) 相关矩阵
    if X.shape[1] >= 2:
        n_use = min(X.shape[1], 40)
        C = np.corrcoef(X[:, :n_use].T)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(f"Feature correlation (first {n_use})")
        fig.colorbar(im, ax=ax, fraction=0.046)
        p = out_dir / "correlation.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made["correlation"] = str(p)
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="覆冰类型纹理特征统计与传统基线")
    ap.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ap.add_argument("--feature-tag", default="glcm_roi_v1")
    ap.add_argument("--min-f", type=float, default=4.0, help="train 上 ANOVA F 的最小阈值")
    ap.add_argument("--top-k", type=int, default=0, help="保留前 k 个特征；0 表示不限制")
    ap.add_argument("--skip-xgboost", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))

    glcm = GlcmConfig.from_config(cfg)
    lbp = LbpConfig.from_config(cfg)
    method = str((cfg.get("texture", {}) or {}).get("method", "glcm"))
    include = tuple(v for v in method.split("+") if v in ("glcm", "lbp")) or ("glcm",)
    names = texture_feature_names(glcm=glcm, lbp=lbp, include=include)

    tr = _load(cfg, args.feature_tag, "train")
    va = _load(cfg, args.feature_tag, "val")
    te = _load(cfg, args.feature_tag, "test")
    X_tr = np.asarray(tr["X_texture"], dtype=np.float32)
    y_tr = np.asarray(tr["y"], dtype=np.int64)
    X_va = np.asarray(va["X_texture"], dtype=np.float32)
    y_va = np.asarray(va["y"], dtype=np.int64)
    X_te = np.asarray(te["X_texture"], dtype=np.float32)
    y_te = np.asarray(te["y"], dtype=np.int64)
    if X_tr.shape[1] != len(names):
        print(
            f"[warn] 特征名数量 {len(names)} 与 X_texture 维数 {X_tr.shape[1]} 不一致；"
            "按实际维数截断/补齐命名",
            file=sys.stderr,
        )
        names = (names + [f"f{i}" for i in range(X_tr.shape[1])])[: X_tr.shape[1]]
    print(
        f"[texture] train {X_tr.shape} val {X_va.shape} test {X_te.shape} "
        f"classes={np.bincount(y_tr, minlength=4).tolist()}",
        flush=True,
    )

    # ---- 统计（只用 train 做选择，val 确认，test 报告）
    stats_train = _stats_block(X_tr, y_tr, names)
    chosen, select_rec = _select_by_train(X_tr, y_tr, names, min_f=args.min_f, top_k=args.top_k)
    top_names = [n for n in select_rec["selected"][:8]]

    gallery = _plots(X_tr, y_tr, names, out_dir=GALLERY_DIR, top_names=top_names)

    # ---- 传统基线（全部训练集，以及 train 筛选后的子集各跑一遍）
    baselines: dict[str, Any] = {}
    for label, cols in (
        ("all_features", list(range(X_tr.shape[1]))),
        ("train_selected", chosen),
    ):
        Xs_tr, Xs_va, Xs_te = X_tr[:, cols], X_va[:, cols], X_te[:, cols]
        for kind in ("svm_rbf", "logistic"):
            key = f"{label}__{kind}"
            baselines[key] = _fit_and_eval(Xs_tr, y_tr, Xs_va, y_va, Xs_te, y_te, kind=kind)
            b = baselines[key]
            print(
                f"[baseline] {key}: val={b['val']['macro_f1']} test={b['test']['macro_f1']}",
                flush=True,
            )
        if not args.skip_xgboost:
            try:
                import xgboost as xgb  # noqa: F401

                baselines[f"{label}__xgboost"] = _fit_xgboost(Xs_tr, y_tr, Xs_va, y_va, Xs_te, y_te)
                print(
                    f"[baseline] {label}__xgboost: "
                    f"test={baselines[f'{label}__xgboost']['test']['macro_f1']}",
                    flush=True,
                )
            except ImportError:
                baselines[f"{label}__xgboost"] = {"skipped": "xgboost 未安装（.[fusion] 可选依赖）"}

    report = {
        "feature_tag": args.feature_tag,
        "protocol": str((cfg.get("data", {}) or {}).get("protocol", "monitor_holdout")),
        "image_size": int((cfg.get("data", {}) or {}).get("image_size", 224)),
        "texture_config": {
            "include": list(include),
            "glcm": {
                "distances": list(glcm.distances),
                "angles": list(glcm.angles),
                "levels": glcm.levels,
                "window_size": glcm.window_size,
                "mode": glcm.mode,
                "features": list(glcm.features),
            },
            "lbp": {"radius": lbp.radius, "points": lbp.points, "method": lbp.method},
        },
        "feature_names": names,
        "n_features": len(names),
        "splits": {
            "train": len(y_tr),
            "val": len(y_va),
            "test": len(y_te),
        },
        "class_support_train": {
            ICE_TYPE_FOUR_CLASSES[c]: int((y_tr == c).sum())
            for c in range(len(ICE_TYPE_FOUR_CLASSES))
        },
        "selection": select_rec,
        "stats_train": stats_train,
        "baselines": baselines,
        "figures": gallery,
        "leakage_guard": (
            "标准化与特征选择只用 train；val 只确认配置；test 仅报告，不参与任何选择"
        ),
    }

    out_json = Path(args.out or (REPORT_DIR / "ice_type_texture_analysis.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = _render_md(report)
    (REPORT_DIR / "ice_type_texture_analysis.md").write_text(md, encoding="utf-8")
    print(f"[texture] saved {out_json}")
    print(f"[texture] saved {REPORT_DIR / 'ice_type_texture_analysis.md'}")
    return 0


def _fit_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    import xgboost as xgb

    nc = len(ICE_TYPE_FOUR_CLASSES)
    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=nc,
        random_state=42,
        tree_method="hist",
    )
    clf.fit(X_tr, y_tr)
    va_probs = clf.predict_proba(X_va)
    te_probs = clf.predict_proba(X_te)
    va_pred, te_pred = va_probs.argmax(1), te_probs.argmax(1)
    temp = MultiClassTemperatureScaler()
    temp.fit(np.log(np.clip(va_probs, 1e-9, 1.0)), y_va)
    from sklearn.metrics import log_loss

    return {
        "kind": "xgboost",
        "val": {
            "macro_f1": round(macro_f1(va_pred, y_va, nc), 4),
            "balanced_accuracy": round(balanced_accuracy(va_pred, y_va, nc), 4),
        },
        "test": {
            "macro_f1": round(macro_f1(te_pred, y_te, nc), 4),
            "balanced_accuracy": round(balanced_accuracy(te_pred, y_te, nc), 4),
            "nll": round(
                float(log_loss(y_te, np.clip(te_probs, 1e-9, 1.0), labels=list(range(nc)))), 4
            ),
            "per_class_recall": {
                ICE_TYPE_FOUR_CLASSES[c]: round(
                    float((te_pred[y_te == c] == c).mean()) if np.any(y_te == c) else 0.0, 4
                )
                for c in range(nc)
            },
            "support": {ICE_TYPE_FOUR_CLASSES[c]: int((y_te == c).sum()) for c in range(nc)},
        },
        "xgboost_version": getattr(xgb, "__version__", "unknown"),
    }


def _render_md(r: dict[str, Any]) -> str:
    lines: list[str] = []
    a = lines.append
    a("# 覆冰类型纹理特征统计与基线报告（P2）")
    a("")
    a(f"> 特征标签：`{r['feature_tag']}`；协议：{r['protocol']}；输入尺寸 {r['image_size']} px")
    a(f"> 特征维数：{r['n_features']}（{r['texture_config']['include']}）")
    sp = r["splits"]
    a(f"> 样本：train {sp['train']} / val {sp['val']} / test {sp['test']}")
    a("")
    a("## 1. 纹理参数")
    a("")
    g = r["texture_config"]["glcm"]
    a(
        f"- GLCM：距离 {g['distances']}，方向 {g['angles']}，量化 {g['levels']} 级，"
        f"窗口 {g['window_size']}，mode={g['mode']}"
    )
    a(f"- 统计量：{', '.join(g['features'])}")
    if "lbp" in r["texture_config"]["include"]:
        lb = r["texture_config"]["lbp"]
        a(f"- LBP：radius={lb['radius']}，points={lb['points']}，method={lb['method']}")
    a("")
    a("> kurtosis 口径：共生矩阵诱导的灰度差分布的 Pearson 峰度（正态为 3）；")
    a(
        "> Haralick 原始 14 特征与 BiTex 论文均未给出该式，本实现为显式声明定义，"
        "见 `texture.py` 文档。"
    )
    a("")
    a("## 2. train 上的单变量判别力（ANOVA / Kruskal-Wallis）")
    a("")
    a("| 特征 | ANOVA F | p | Kruskal H | 最大 \|d\| | 该对 | 最大 \|Cliff\| |")
    a("|---|---:|---:|---:|---:|---|---:|")
    rows = sorted(
        r["stats_train"].items(),
        key=lambda kv: kv[1].get("anova_f") or 0.0,
        reverse=True,
    )
    for name, s in rows[:25]:
        pair = " vs ".join(s.get("max_d_pair", []) or [])
        a(
            f"| `{name}` | {s.get('anova_f')} | {_fmt_p(s.get('anova_p'))} | "
            f"{s.get('kruskal_h')} | {s.get('max_abs_d')} | {pair} | {s.get('max_abs_cliff')} |"
        )
    a("")
    a("## 3. 特征选择（**只用 train**）")
    a("")
    sel = r["selection"]
    a(f"- 策略：{sel['strategy']}，min_f={sel['min_f']}，top_k={sel['top_k']}（0=不限）")
    a(f"- 入选 {sel['n_selected']} / {sel['n_considered']} 维")
    a(f"- 入选特征：`{', '.join(sel['selected'][:20])}`" + (" …" if sel["n_selected"] > 20 else ""))
    a("")
    a("## 4. 传统基线（test 指标只报告，不参与选择）")
    a("")
    a("| 特征集 | 分类器 | val Macro-F1 | test Macro-F1 | test BAcc | test NLL |")
    a("|---|---|---:|---:|---:|---:|")
    for key, b in r["baselines"].items():
        if "skipped" in b:
            a(f"| {key.split('__')[0]} | {key.split('__')[1]} | — | — | — | {b['skipped']} |")
            continue
        a(
            f"| {key.split('__')[0]} | {key.split('__')[1]} | {b['val']['macro_f1']} | "
            f"{b['test']['macro_f1']} | {b['test']['balanced_accuracy']} | "
            f"{b['test'].get('nll', '—')} |"
        )
    a("")
    a("## 5. 逐类 Recall（最佳纹理基线）")
    a("")
    best_key = _best_key(r["baselines"])
    if best_key:
        b = r["baselines"][best_key]
        a(f"- 最佳：`{best_key}`（test Macro-F1 = {b['test']['macro_f1']}）")
        a("")
        a("| 类别 | support | recall |")
        a("|---|---:|---:|")
        for c in ICE_TYPE_FOUR_CLASSES:
            supp = b["test"]["support"].get(c, 0)
            rec = b["test"]["per_class_recall"].get(c)
            a(f"| {c} | {supp} | {rec} |")
    a("")
    a("## 6. 泄漏防护与结论")
    a("")
    a(f"- {r['leakage_guard']}")
    a("- 纹理单分支的绝对水平仅作**可解释基线**参考；它与视觉骨干的差距在 P3/P4 量化。")
    a("- 若纹理单分支接近随机，仍可进入融合对照，但不得宣称纹理已被证明有效（计划 §5 Gate 2）。")
    if r.get("figures"):
        a("")
        a("## 7. 图")
        for k, v in r["figures"].items():
            a(f"- {k}: `{Path(v).relative_to(PROJ) if Path(v).is_relative_to(PROJ) else v}`")
    a("")
    return "\n".join(lines)


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def _best_key(baselines: dict[str, Any]) -> str | None:
    best: tuple[float, str] | None = None
    for k, b in baselines.items():
        if "skipped" in b:
            continue
        f1 = float(b["test"]["macro_f1"])
        if best is None or f1 > best[0]:
            best = (f1, k)
    return best[1] if best else None


if __name__ == "__main__":
    raise SystemExit(main())
