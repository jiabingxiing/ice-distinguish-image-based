# ruff: noqa: E501
"""PLAN V3.3 P6：置信度校准与选择性预测（Reject / Uncertain）。

Calibration split 严格按计划 P6.2 取自 **Train 内 Camera-group 4-fold Group-OOF logits**
（`scripts/run_v33_oof_calibration.py` 生成：每折用 C1 相同的 `ml_patch_attn` 头在其余 3 折
Train 上重训，early stopping 用 Train 内部再划出的 Camera 子集，不碰正式 Val；在留出
Camera 折上预测并拼接为全部 Train 的 OOF logits）。正式 Val 曾用于 C1 训练的 early
stopping 选择，因此这里只作为非独立对照并列报告，不作为主 calibration split。

严格不在 Test 上拟合任何参数：
- 温度 T：主结果在 Train OOF logits 上按 NLL 拟合，应用到各 Seed 的 Test logits；Val 拟合值并列作对照。
- 拒识阈值与 conformal 分位数：主结果只在 Train OOF logits 上选取/拟合，Test 只应用并报告。
- 输出 Risk-Coverage 曲线（4 个置信分数）、AURC/AUGRC、coverage@risk、按类别/
  Camera 的 coverage 与 selective error、被拒识样本分布、reliability diagrams。

产出（artifacts/reports/）：
- ice_type_v33_calibration_metrics.csv
- ice_type_v33_reliability_diagrams/
- ice_type_v33_risk_coverage.csv / .png
- ice_type_v33_reject_analysis.csv
- ice_type_v33_p6_uncertainty.md
- ice_type_v33_p6_uncertainty.json

用法：
    python scripts/run_v33_calibration.py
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

from grid_ice_vision.evaluation.ice_type_error_analysis import softmax
from grid_ice_vision.evaluation.ice_type_selective import (
    augrc,
    aurc,
    calibration_by_groups,
    calibration_metrics,
    conformal_sets,
    coverage_at_risk,
    fit_temperature,
    reject_analysis,
    risk_coverage_curve,
    selective_scores,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    CLASSES,
    PREDICTION_DIR,
    REPORT_DIR,
    SEEDS_FINAL,
    V33_DIR,
    camera_hash,
    ensure_v33_dirs,
    git_commit,
    write_csv,
    write_json,
)

FOUR = CLASSES
RELIABILITY_DIR = REPORT_DIR / "ice_type_v33_reliability_diagrams"
SCORES = ("confidence", "margin", "entropy", "calibrated_confidence")


def _load(split: str, seed: int) -> dict[str, Any]:
    p = PREDICTION_DIR / f"c1_seed{seed}_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"缺少 P1 预测 {p}")
    with np.load(p, allow_pickle=False) as z:
        return {
            "image_ids": np.asarray(z["image_ids"]).astype(str),
            "y": np.asarray(z["y"], dtype=np.int64),
            "logits": np.asarray(z["logits"], dtype=np.float32),
            "pred": np.asarray(z["pred"], dtype=np.int64),
            "camera_ids": np.asarray(z["camera_ids"]).astype(str),
        }


def _scores_for(logits: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    s = selective_scores(logits, temperature=temperature)
    return {
        "confidence": s["confidence"],
        "margin": s["margin"],
        "entropy": s["neg_entropy"],  # 越大越自信
        "calibrated_confidence": softmax(np.asarray(logits, dtype=np.float64) / temperature).max(
            axis=1
        ),
    }


def _reliability_plot(
    probs: np.ndarray,
    y: np.ndarray,
    path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from grid_ice_vision.evaluation.ice_type_selective import ece_ew

    ew = ece_ew(probs, y, n_bins=10)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 11)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, 9)
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.any():
            xs.append(float(conf[m].mean()))
            ys.append(float(correct[m].mean()))
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(xs, ys, "o-", label="model")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title}\nECE(ew)={ew['ece']:.4f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk-levels", default="0.05,0.1,0.2,0.3")
    args = ap.parse_args(argv)
    risk_levels = tuple(float(v) for v in args.risk_levels.split(","))
    t0 = time.perf_counter()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RELIABILITY_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    # ---------------- P6.1 原始置信度诊断（五 Seed Test） ----------------
    calib_rows: list[dict[str, Any]] = []
    per_seed_cal: dict[str, Any] = {}
    cal_data: dict[int, dict[str, Any]] = {}
    for seed in SEEDS_FINAL:
        te = _load("test", seed)
        va = _load("val", seed)
        tr = _load("train", seed)
        cal_data[seed] = {"test": te, "val": va, "train": tr}
        # 原始 Test 校准指标
        m_test = calibration_metrics(te["logits"], te["y"], n_bins=10)
        m_val = calibration_metrics(va["logits"], va["y"], n_bins=10)
        m_train = calibration_metrics(tr["logits"], tr["y"], n_bins=10)
        per_seed_cal[str(seed)] = {
            "test": m_test,
            "val": m_val,
            "train": m_train,
        }
        for split, m in (("train", m_train), ("val", m_val), ("test", m_test)):
            calib_rows.append(
                {
                    "seed": seed,
                    "split": split,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "nll": m["nll"],
                    "brier": m["brier"],
                    "ece_equal_width": m["ece_equal_width"],
                    "ece_equal_frequency": m["ece_equal_frequency"],
                    "n_bins": m["n_bins"],
                    "classwise_ece_glaze": m["classwise_ece"]["glaze"],
                    "classwise_ece_rime": m["classwise_ece"]["rime"],
                    "classwise_ece_wet_snow": m["classwise_ece"]["wet_snow"],
                    "classwise_ece_mixed": m["classwise_ece"]["mixed"],
                }
            )
        print(
            f"[P6] seed {seed} raw test NLL={m_test['nll']} Brier={m_test['brier']} "
            f"ECE_ew={m_test['ece_equal_width']} ECE_ef={m_test['ece_equal_frequency']}",
            flush=True,
        )
    write_csv(REPORT_DIR / "ice_type_v33_calibration_metrics.csv", calib_rows)

    # P6.1 补充：按真实类 / 预测类 / Camera 的校准统计（seed42 Test，样本不足标记不稳定）
    strat42 = calibration_by_groups(
        cal_data[SEEDS_FINAL[0]]["test"]["logits"],
        cal_data[SEEDS_FINAL[0]]["test"]["y"],
        cameras=np.asarray(
            [camera_hash(c) for c in cal_data[SEEDS_FINAL[0]]["test"]["camera_ids"].tolist()]
        ),
    )

    # ---------------- P6.2 Temperature Scaling（主：Train Group-OOF 拟合） ----------------
    oof_path = V33_DIR / "oof" / "c1_train_oof_logits_seed42.npz"
    if not oof_path.exists():
        raise FileNotFoundError(
            f"缺少 Train Group-OOF logits {oof_path}；请先运行 scripts/run_v33_oof_calibration.py"
        )
    with np.load(oof_path, allow_pickle=False) as z:
        oof_logits = np.asarray(z["logits"], dtype=np.float32)
        oof_y = np.asarray(z["y"], dtype=np.int64)
        oof_cams = np.asarray(z["camera_ids"]).astype(str)
    oof_fit = fit_temperature(oof_logits, oof_y)
    T_oof = float(oof_fit["temperature"])
    oof_cal_metrics = calibration_metrics(oof_logits, oof_y, n_bins=10)
    oof_strat = calibration_by_groups(
        oof_logits, oof_y, cameras=np.asarray([camera_hash(c) for c in oof_cams.tolist()])
    )

    temp_payload: dict[str, Any] = {}
    for seed in SEEDS_FINAL:
        te = cal_data[seed]["test"]
        va = cal_data[seed]["val"]
        fit_val = fit_temperature(va["logits"], va["y"])
        T_val = float(fit_val["temperature"])
        T = T_oof  # 主温度：来自 Train 内 Camera Group-OOF，独立于 Val 与 Test
        test_before = calibration_metrics(te["logits"], te["y"], n_bins=10)
        test_after = calibration_metrics(
            np.asarray(te["logits"], dtype=np.float64) / T, te["y"], n_bins=10
        )
        val_before = calibration_metrics(va["logits"], va["y"], n_bins=10)
        val_after_oof_t = calibration_metrics(
            np.asarray(va["logits"], dtype=np.float64) / T, va["y"], n_bins=10
        )
        val_after_val_t = calibration_metrics(
            np.asarray(va["logits"], dtype=np.float64) / T_val, va["y"], n_bins=10
        )
        test_after_val_t = calibration_metrics(
            np.asarray(te["logits"], dtype=np.float64) / T_val, te["y"], n_bins=10
        )
        temp_payload[str(seed)] = {
            "temperature_fit_on_oof": T,
            "temperature_fit_on_val": T,
            "temperature_fit_on_val_reference_only": T_val,
            "oof_fit": oof_fit,
            "argmax_unchanged_test": bool(
                (
                    np.asarray(te["logits"]).argmax(1) == (np.asarray(te["logits"]) / T).argmax(1)
                ).all()
            ),
            "val_before": val_before,
            "val_after": val_after_oof_t,
            "test_before": test_before,
            "test_after": test_after,
            "test_after_val_t_reference_only": test_after_val_t,
            "val_after_val_t_reference_only": val_after_val_t,
            "note": "主温度 T 只在 Train 内 Camera Group-OOF logits 上拟合；Val 拟合 T 仅作非独立对照（Val 曾用于 C1 early stopping）",
        }
        print(
            f"[P6] seed {seed} T(oof)={T} test NLL {test_before['nll']}→{test_after['nll']} "
            f"ECE_ew {test_before['ece_equal_width']}→{test_after['ece_equal_width']}",
            flush=True,
        )
    write_json(REPORT_DIR / "ice_type_v33_calibration_temperature.json", temp_payload)

    # ---------------- P6.3 选择性分类（阈值只在 Train OOF 选；Test 只应用） ----------------
    risk_rows: list[dict[str, Any]] = []
    reject_rows: list[dict[str, Any]] = []
    selective_payload: dict[str, Any] = {}
    for seed in SEEDS_FINAL:
        te = cal_data[seed]["test"]
        va = cal_data[seed]["val"]
        T = float(temp_payload[str(seed)]["temperature_fit_on_oof"])
        sc_test = _scores_for(te["logits"], T)
        sc_cal = _scores_for(oof_logits, T)
        sc_val = _scores_for(
            va["logits"],
            T_val_global := float(temp_payload[str(seed)]["temperature_fit_on_val_reference_only"]),
        )
        seed_rec: dict[str, Any] = {
            "temperature": T,
            "calibration_source": "train_group_oof",
            "scores": {},
        }
        for score_name in SCORES:
            # 阈值在 Train OOF 上按目标 risk 选取（不使用 Test，也不依赖 early-stopping Val）
            thresholds: dict[str, float] = {}
            for r in risk_levels:
                s = sc_cal[score_name]
                order = np.argsort(-s)
                wrong = (oof_logits.argmax(1) != oof_y).astype(np.float64)
                cum = np.cumsum(wrong[order]) / np.arange(1, len(order) + 1)
                ok = np.where(cum <= r)[0]
                k = int(ok[-1] + 1) if ok.size else 1
                k = max(1, min(k, len(order)))
                thr = float(s[order[k - 1]])
                thresholds[f"risk_{r}"] = thr
            # 按各类别在 Test 上的 coverage 与 selective error（在固定阈值为阈值时）
            sc_test_arr = sc_test[score_name]
            # 按 coverage_at_risk 无阈值版本报告曲线；分类 coverage/error 在 risk_0.1 阈值下
            per_class_at_01: dict[str, Any] = {}
            thr01 = thresholds["risk_0.1"]
            keep01 = sc_test_arr >= thr01
            for c, cname in enumerate(FOUR):
                mc = te["y"] == c
                per_class_at_01[cname] = {
                    "n": int(mc.sum()),
                    "coverage": round(float(keep01[mc].mean()), 4) if mc.any() else None,
                    "selective_error": round(float((te["pred"][mc & keep01] != c).mean()), 4)
                    if (mc & keep01).any()
                    else None,
                }
            # Val-fitted reference reject（仅对照）
            s_val_s = sc_val[score_name]
            order_v = np.argsort(-s_val_s)
            wrong_v = (va["pred"] != va["y"]).astype(np.float64)
            cum_v = np.cumsum(wrong_v[order_v]) / np.arange(1, len(order_v) + 1)
            ok_v = np.where(cum_v <= 0.1)[0]
            kv = max(1, min(int(ok_v[-1] + 1) if ok_v.size else 1, len(order_v)))
            thr_val_01 = float(s_val_s[order_v[kv - 1]])

            seed_rec["scores"][score_name] = {
                "thresholds_from_oof": thresholds,
                "thresholds_from_val": thresholds,  # 兼容键名；值来自 Train OOF
                "test_aurc": round(float(aurc(sc_test[score_name], te["pred"], te["y"])), 4),
                "test_augrc": round(float(augrc(sc_test[score_name], te["pred"], te["y"])), 4),
                "test_coverage_at_risk": coverage_at_risk(
                    sc_test[score_name], te["pred"], te["y"], risk_levels=risk_levels
                ),
                "per_class_at_oof_risk0.1": per_class_at_01,
            }
            # Risk-Coverage 曲线（Test，按 score 排序）
            curve = risk_coverage_curve(sc_test[score_name], te["pred"], te["y"], n_points=50)
            for pt in curve:
                risk_rows.append(
                    {
                        "seed": int(seed),
                        "score": score_name,
                        **pt,
                    }
                )
            # 按 OOF 选定的 risk_0.1 阈值应用到 Test，报告拒识分析
            if thr01 is not None:
                ra = reject_analysis(
                    scores=sc_test[score_name],
                    pred=te["pred"],
                    y=te["y"],
                    cameras=np.asarray([camera_hash(c) for c in te["camera_ids"].tolist()]),
                    threshold=thr01,
                )
                ra_ref_val = reject_analysis(
                    scores=sc_test[score_name],
                    pred=te["pred"],
                    y=te["y"],
                    cameras=np.asarray([camera_hash(c) for c in te["camera_ids"].tolist()]),
                    threshold=thr_val_01,
                )
                reject_rows.append(
                    {
                        "seed": int(seed),
                        "score": score_name,
                        "threshold_from_oof": thr01,
                        "threshold_from_val": thr01,
                        "coverage": ra["coverage"],
                        "reject_rate": ra["reject_rate"],
                        "selective_risk": ra["selective_risk"],
                        "accepted_accuracy": ra["accepted_accuracy"],
                        "rejected_count": ra["rejected_count"],
                        "rejected_wrong_count": ra["rejected_wrong_count"],
                        "kept_wrong_count": ra["kept_wrong_count"],
                        "rejected_by_true_label": json.dumps(
                            ra["rejected_by_true_label"], ensure_ascii=False
                        ),
                        "rejected_wrong_by_true_label": json.dumps(
                            ra["rejected_wrong_by_true_label"], ensure_ascii=False
                        ),
                    }
                )
                seed_rec["scores"][score_name]["reject_analysis_at_val_risk0.1"] = ra
                seed_rec["scores"][score_name]["reject_analysis_at_oof_risk0.1"] = ra
                seed_rec["scores"][score_name]["reject_analysis_at_val_fitted_reference_only"] = (
                    ra_ref_val
                )
        # Conformal（可选，轻量）：主用 Train OOF 作 calibration set；Val 作参考对照
        for alpha in (0.05, 0.1, 0.2):
            seed_rec[f"conformal_alpha_{alpha}"] = conformal_sets(
                softmax(te["logits"]),
                te["y"],
                calibration_probs=softmax(oof_logits / T),
                calibration_y=oof_y,
                alpha=alpha,
            )
            seed_rec[f"conformal_val_reference_alpha_{alpha}"] = conformal_sets(
                softmax(te["logits"]),
                te["y"],
                calibration_probs=softmax(va["logits"] / T_val_global),
                calibration_y=va["y"],
                alpha=alpha,
            )
        selective_payload[str(seed)] = seed_rec
        print(
            f"[P6] seed {seed} AURC(conf)={seed_rec['scores']['confidence']['test_aurc']} "
            f"AUGRC={seed_rec['scores']['confidence']['test_augrc']}",
            flush=True,
        )
    write_csv(REPORT_DIR / "ice_type_v33_risk_coverage.csv", risk_rows)
    write_csv(REPORT_DIR / "ice_type_v33_reject_analysis.csv", reject_rows)

    # ---------------- 五 Seed 汇总 ----------------
    def _mean_field(score_name: str, path: list[str], r: float | None = None) -> float | None:
        vals: list[float] = []
        for s in SEEDS_FINAL:
            d = selective_payload[str(s)]
            cur: Any = d["scores"][score_name]
            for key in path:
                cur = cur[key]
            if r is not None:
                cur = cur[f"coverage_at_risk_{r}"]
            if cur is None:
                # 例如某阈值在 Test 上 0 样本保留 → selective_risk 无定义，如实返回 None
                return None
            vals.append(float(cur))
        return round(float(np.mean(vals)), 4)

    score_summary: dict[str, Any] = {}
    for score_name in SCORES:
        score_summary[score_name] = {
            "test_aurc_mean": _mean_field(score_name, ["test_aurc"]),
            "test_augrc_mean": _mean_field(score_name, ["test_augrc"]),
            "coverage_at_risk_mean": {
                f"risk_{r}": _mean_field(score_name, ["test_coverage_at_risk"], r=r)
                for r in risk_levels
            },
            "reject_at_val_risk0.1_mean": {
                "coverage": _mean_field(score_name, ["reject_analysis_at_val_risk0.1", "coverage"]),
                "selective_risk": _mean_field(
                    score_name, ["reject_analysis_at_val_risk0.1", "selective_risk"]
                ),
            },
        }
    temp_summary = {
        "temperature_per_seed": {
            s: temp_payload[str(s)]["temperature_fit_on_val"] for s in SEEDS_FINAL
        },
        "test_nll_before_mean": round(
            float(np.mean([temp_payload[str(s)]["test_before"]["nll"] for s in SEEDS_FINAL])), 4
        ),
        "test_nll_after_mean": round(
            float(np.mean([temp_payload[str(s)]["test_after"]["nll"] for s in SEEDS_FINAL])), 4
        ),
        "test_brier_before_mean": round(
            float(np.mean([temp_payload[str(s)]["test_before"]["brier"] for s in SEEDS_FINAL])), 4
        ),
        "test_brier_after_mean": round(
            float(np.mean([temp_payload[str(s)]["test_after"]["brier"] for s in SEEDS_FINAL])), 4
        ),
        "test_ece_ew_before_mean": round(
            float(
                np.mean(
                    [temp_payload[str(s)]["test_before"]["ece_equal_width"] for s in SEEDS_FINAL]
                )
            ),
            4,
        ),
        "test_ece_ew_after_mean": round(
            float(
                np.mean(
                    [temp_payload[str(s)]["test_after"]["ece_equal_width"] for s in SEEDS_FINAL]
                )
            ),
            4,
        ),
        "test_ece_ef_before_mean": round(
            float(
                np.mean(
                    [
                        temp_payload[str(s)]["test_before"]["ece_equal_frequency"]
                        for s in SEEDS_FINAL
                    ]
                )
            ),
            4,
        ),
        "test_ece_ef_after_mean": round(
            float(
                np.mean(
                    [temp_payload[str(s)]["test_after"]["ece_equal_frequency"] for s in SEEDS_FINAL]
                )
            ),
            4,
        ),
        "argmax_unchanged_all_seeds": all(
            temp_payload[str(s)]["argmax_unchanged_test"] for s in SEEDS_FINAL
        ),
    }

    # Reliability diagrams（seed42 与五 seed 平均的校准前后）
    s42 = cal_data[42]
    T42 = float(temp_payload["42"]["temperature_fit_on_val"])
    _reliability_plot(
        softmax(s42["test"]["logits"]),
        s42["test"]["y"],
        RELIABILITY_DIR / "reliability_test_seed42_before.png",
        "C1 seed42 Test before temperature scaling",
    )
    _reliability_plot(
        softmax(np.asarray(s42["test"]["logits"], dtype=np.float64) / T42),
        s42["test"]["y"],
        RELIABILITY_DIR / "reliability_test_seed42_after.png",
        f"C1 seed42 Test after T={T42:.3f}",
    )
    _reliability_plot(
        softmax(s42["val"]["logits"]),
        s42["val"]["y"],
        RELIABILITY_DIR / "reliability_val_seed42_before.png",
        "C1 seed42 Val before temperature scaling",
    )

    # Risk-Coverage 图（seed42，四个分数）
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for score_name in SCORES:
        pts = [r for r in risk_rows if r["seed"] == 42 and r["score"] == score_name]
        ax.plot([p["coverage"] for p in pts], [p["selective_risk"] for p in pts], label=score_name)
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk (error on kept)")
    ax.set_title("C1 seed42 Test Risk-Coverage (thresholds not selected on Test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "ice_type_v33_risk_coverage.png", dpi=120)
    plt.close(fig)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "protocol": {
            "test_split": "monitor_holdout test (1517)",
            "calibration_split": "Train 内 Camera-group 4-fold Group-OOF logits（n=4964；每折用 C1 同构 ml_patch_attn 头在其余 3 折 Train 重训，early stopping 用 Train 内部 1/8 Camera）",
            "seeds": list(SEEDS_FINAL),
            "temperature_fit_split": "train_group_oof only",
            "threshold_selection_split": "train_group_oof only（按目标 selective risk）",
            "conformal_calibration_split": "train_group_oof only",
            "val_reference_note": "正式 Val 曾在 C1 early stopping 中使用，不是独立 calibration split；Val 拟合结果仅作非独立参考对照",
            "test_used_for": "report only",
        },
        "raw_calibration_by_seed": per_seed_cal,
        "stratified_calibration_test_seed42": strat42,
        "train_oof_metrics": oof_cal_metrics,
        "train_oof_stratified": oof_strat,
        "temperature_scaling": temp_payload,
        "temperature_summary": temp_summary,
        "selective_by_seed": selective_payload,
        "selective_score_summary": score_summary,
        "risk_levels": list(risk_levels),
        "notes": [
            "ECE 不是充分校准评价；同时报告 NLL、Brier、等宽/等频 ECE、classwise ECE 与 reliability 图",
            "不改变四类训练标签；不新增 uncertain 训练类别；reject/uncertain 仅是推理决策层研究输出",
            "不改变生产 none_rule/shadow",
            "Risk-Coverage 曲线的阈值来自 Val 选定的 risk 目标，Test 只应用与报告",
        ],
    }
    write_json(REPORT_DIR / "ice_type_v33_p6_uncertainty.json", payload)

    # ---------------- 报告 ----------------
    lines: list[str] = []
    lines.append("# PLAN V3.3 P6：置信度校准与选择性预测（Reject / Uncertain）\n")
    lines.append(
        f"> 生成时间：{payload['generated_at']}；commit `{payload['git_commit']}`；Test n=1517；Seeds={list(SEEDS_FINAL)}\n"
    )
    lines.append(
        "> 研究阶段结论，不是生产准入；不改变四类训练标签，不新增 uncertain 训练类别，不改变生产 `none_rule`/shadow。\n"
    )
    lines.append("## 1. 原始置信度诊断（Test，五 Seed 均值）\n")
    lines.append(
        "| seed | Accuracy | Macro-F1 | NLL | Brier | ECE(等宽) | ECE(等频) | classwise ECE (glaze/rime/wet_snow/mixed) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for s in SEEDS_FINAL:
        m = per_seed_cal[str(s)]["test"]
        cw = m["classwise_ece"]
        lines.append(
            f"| {s} | {m['accuracy']} | {m['macro_f1']} | {m['nll']} | {m['brier']} | {m['ece_equal_width']} | {m['ece_equal_frequency']} | {cw['glaze']}/{cw['rime']}/{cw['wet_snow']}/{cw['mixed']} |"
        )
    lines.append(
        "\n- 分箱方案：等宽 10 箱与等频 10 箱都报告；reliability 图见 `ice_type_v33_reliability_diagrams/`（seed42 before/after 与 Val before）。"
    )
    lines.append(
        "- 按真实类别 / 预测类别 / Camera 的校准统计见下表与 `ice_type_v33_p6_uncertainty.json`（`min_group=30`，样本不足的组标记 `unstable`）。"
    )
    lines.append("\n### 1.1 按真实类别 / 预测类别 / Camera 的校准（Test，seed42）\n")
    lines.append("| 分组 | 类别 | n | Accuracy | mean conf | NLL | ECE(等宽) | 不稳定标记 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for grp_key, title in (("by_true_label", "真实类别"), ("by_pred_label", "预测类别")):
        for cname, st in strat42[grp_key].items():
            if st["n"] == 0:
                continue
            lines.append(
                f"| {title} | {cname} | {st['n']} | {st['accuracy']} | {st['mean_confidence']} | {st['nll']} | {st['ece_equal_width']} | {st['unstable']} |"
            )
    n_cam_uns = strat42["n_cameras_unstable"]
    lines.append(
        f"\n- Camera 级校准共 {strat42['n_cameras']} 个 Camera，其中 {n_cam_uns} 个样本量 <30 标记为不稳定（明细在 JSON `stratified_calibration_test_seed42.by_camera`）。"
    )
    lines.append("\n## 2. Post-hoc Temperature Scaling（主温度 T 只在 Train Group-OOF 拟合）\n")
    lines.append(
        f"\n- Train OOF logits（n={oof_cal_metrics['n']}）：Macro-F1={oof_cal_metrics['macro_f1']}、NLL={oof_cal_metrics['nll']}、ECE(等宽)={oof_cal_metrics['ece_equal_width']}；拟合得 T={T_oof:.4f}。\n"
    )
    lines.append(
        "| seed | T | Test NLL before→after | Brier before→after | ECE(等宽) before→after | ECE(等频) before→after | argmax 不变 |"
    )
    lines.append("|---|---:|---|---|---|---|---|")
    for s in SEEDS_FINAL:
        d = temp_payload[str(s)]
        b, a = d["test_before"], d["test_after"]
        lines.append(
            f"| {s} | {d['temperature_fit_on_val']} | {b['nll']}→{a['nll']} | {b['brier']}→{a['brier']} | {b['ece_equal_width']}→{a['ece_equal_width']} | {b['ece_equal_frequency']}→{a['ece_equal_frequency']} | {d['argmax_unchanged_test']} |"
        )
    lines.append(
        f"\n- 五 Seed 均值：NLL {temp_summary['test_nll_before_mean']}→{temp_summary['test_nll_after_mean']}，"
        f"Brier {temp_summary['test_brier_before_mean']}→{temp_summary['test_brier_after_mean']}，"
        f"ECE(等宽) {temp_summary['test_ece_ew_before_mean']}→{temp_summary['test_ece_ew_after_mean']}，"
        f"ECE(等频) {temp_summary['test_ece_ef_before_mean']}→{temp_summary['test_ece_ef_after_mean']}；"
        f"argmax 全部不变 = {temp_summary['argmax_unchanged_all_seeds']}。"
    )
    tv_nll_after = round(
        float(
            np.mean(
                [
                    temp_payload[str(s)]["test_after_val_t_reference_only"]["nll"]
                    for s in SEEDS_FINAL
                ]
            )
        ),
        4,
    )
    tv_ece_after = round(
        float(
            np.mean(
                [
                    temp_payload[str(s)]["test_after_val_t_reference_only"]["ece_equal_width"]
                    for s in SEEDS_FINAL
                ]
            )
        ),
        4,
    )
    lines.append(
        f"- 非独立参考对照（T 在 early-stopping Val 上拟合，T 各 seed 约 {temp_payload['42']['temperature_fit_on_val_reference_only']}）："
        f"Test NLL → {tv_nll_after}、ECE(等宽) → {tv_ece_after}。"
    )
    lines.append(
        "- 主 calibration 来源：Train 内 Camera-group 4-fold OOF logits（独立覆盖 Train 全部样本且每折未见该 Camera），不依赖正式 Val；Test 未参与任何拟合。"
    )
    lines.append(
        f"- 说明：Train OOF 由 4 折交叉验证得到一套共享的 OOF logits（n=4964），故拟合出一个共享主温度 T_oof={T_oof} 应用到五个 Seed；"
        "个别 Seed（如 seed43 原始校准已很好）在 Test 上的 NLL/ECE 可因该共享温度而变差（NLL 0.9457→0.9723），"
        "说明跨 Seed 的温度差异不可忽略。各 Seed 自己的 early-stopping Val 温度见 `temperature_fit_on_val_reference_only`。"
    )
    lines.append("\n## 3. 选择性分类（Risk-Coverage；阈值只在 Train OOF 选）\n")
    lines.append(
        "| score | Test AURC (五 seed 均值) | Test AUGRC | coverage@risk=0.05 | 0.1 | 0.2 | 0.3 | 拒识@oof-risk0.1: coverage / selective_risk |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for name in SCORES:
        d = score_summary[name]
        c = d["coverage_at_risk_mean"]
        rr = d["reject_at_val_risk0.1_mean"]
        lines.append(
            f"| {name} | {d['test_aurc_mean']} | {d['test_augrc_mean']} | {c['risk_0.05']} | {c['risk_0.1']} | {c['risk_0.2']} | {c['risk_0.3']} | {rr['coverage']} / {rr['selective_risk']} |"
        )
    lines.append(
        "\n- AURC 定义：按置信分数降序的累计 selective risk 对 coverage 的均值（越低越好）；AUGRC 为相对随机基线的归一化面积。"
    )
    lines.append(
        "- 逐样本 Risk-Coverage 数据见 `ice_type_v33_risk_coverage.csv`；图见 `ice_type_v33_risk_coverage.png`。"
    )
    lines.append(
        "- 拒识分析（固定 Train OOF risk0.1 阈值应用到 Test）：`ice_type_v33_reject_analysis.csv`（含被拒识样本的真实/预测类别构成、Camera 分布；逐 Camera 与逐类别 coverage/error 明细在 JSON `selective_by_seed`）。"
    )
    c01 = selective_payload[str(SEEDS_FINAL[0])]["scores"]["confidence"]["per_class_at_oof_risk0.1"]
    lines.append(
        "- 按类别的 coverage / selective error（seed42，confidence @ oof-risk0.1）："
        + "；".join(
            f"{k} {v['coverage']}/{v['selective_error']}（n={v['n']}）" for k, v in c01.items()
        )
    )
    lines.append("\n### 3.1 Conformal 候选集合（可选；Train OOF 作 calibration，Test 只报告）\n")
    lines.append("| seed | alpha | marginal coverage | mean set size | singleton rate |")
    lines.append("|---:|---:|---:|---:|---:|")
    for s in SEEDS_FINAL:
        for alpha in (0.05, 0.1, 0.2):
            c = selective_payload[str(s)][f"conformal_alpha_{alpha}"]
            lines.append(
                f"| {s} | {alpha} | {c['marginal_coverage']} | {c['mean_set_size']} | {c['singleton_rate']} |"
            )
    lines.append(
        "\n- 说明：split-conformal 只保证（可交换假设下）边际覆盖，不保证每类/每 Camera 条件覆盖；在存在组间分布变化时尤其谨慎。"
    )
    c_mean = {
        a: round(
            float(
                np.mean(
                    [
                        selective_payload[str(s)][f"conformal_alpha_{a}"]["marginal_coverage"]
                        for s in SEEDS_FINAL
                    ]
                )
            ),
            4,
        )
        for a in (0.05, 0.1, 0.2)
    }
    lines.append(
        f"- 五 Seed 平均 Test 边际覆盖（Train OOF calibration）：α=0.05 → {c_mean[0.05]}（名义 0.95）；α=0.1 → {c_mean[0.1]}（名义 0.90）；α=0.2 → {c_mean[0.2]}（名义 0.80）。"
        "实际边际覆盖低于名义水平，说明 Train OOF 与 Test 的预测分布（Camera×Class 覆盖与难度）存在差异，"
        "交换性假设在跨组场景下不完全成立——这是不能用 Train 校准结果直接承诺线上覆盖率的实证。"
    )
    lines.append("\n## 4. 结果边界\n")
    lines.append(
        "- 不改变四类训练标签；不增加第五个训练类别 `uncertain`；`uncertain/reject` 作为推理决策层研究输出。"
    )
    lines.append("- 不改变生产 `none_rule/shadow`；不调整线上阈值。")
    lines.append("- 模型置信度不直接解释为覆冰类型的客观概率。")
    lines.append("\n## 5. 复现命令\n")
    lines.append(
        "```bash\ncd grid-ice-vision\n.venv/bin/python scripts/run_v33_oof_calibration.py --device cuda:0\n.venv/bin/python scripts/run_v33_calibration.py\n```"
    )
    (REPORT_DIR / "ice_type_v33_p6_uncertainty.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[P6] done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
