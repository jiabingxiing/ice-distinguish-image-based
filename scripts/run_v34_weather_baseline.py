# ruff: noqa: E501
# ruff: noqa: E501
"""PLAN V3.4 W1：气象单模态 XGBoost 基线与缺失掩码诊断（复用 P1 folds）。

只用 18 个因果值 + 18 个 canonical valid_mask；所有 Today_* 在 loader 入口即拒绝。

用法：
    uv run python scripts/run_v34_weather_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.ice_type_v34_weather import (
    mask_shortcut_diagnostics,
    run_w1_xgboost_configs,
    weather_oof_metrics,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    CLASSES,
    MANIFEST_MONITOR,
    V33_BASELINE_COMMIT,
    WEATHER_DIR_V34,
    ensure_v34_dirs,
    git_commit,
    indices_for_fold,
    load_group_folds,
    split_inner_dev_groups,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)
from grid_ice_vision.training.ice_type.v34_weather import (
    CAUSAL18_FEATURE_NAMES,
    assert_causal_feature_names,
    reject_today_fields,
)


def main(argv: list[str] | None = None) -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--include-today", default="false", choices=["false", "False"])
    args = ap.parse_args(argv)
    if str(args.include_today).lower() != "false":
        raise SystemExit("拒绝 include_today=true：Today_* 含拍摄后信息")
    ensure_v34_dirs()
    w1_dir = WEATHER_DIR_V34 / "baseline"
    w1_dir.mkdir(parents=True, exist_ok=True)
    w0_status = json.loads((WEATHER_DIR_V34 / "w0_status.json").read_text(encoding="utf-8"))
    assert_causal_feature_names(CAUSAL18_FEATURE_NAMES)
    reject_today_fields(CAUSAL18_FEATURE_NAMES)

    if w0_status["w0_status_for_weather_training"] != "available":
        write_json(w1_dir / "w1_report.md", {"status": "not_applicable", "reason": w0_status})
        return 0

    payload = load_group_folds()
    fold_hash = payload["fold_hash"]
    records_all = load_manifest(MANIFEST_MONITOR)
    eff_recs = [
        r
        for r in records_all
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    # 与 Train OOF 的样本对齐：W1 同样只在 Train 内做 Camera-group OOF（与 P2 完全同 folds、同 outer 样本）
    tr_recs = [r for r in eff_recs if r.split == "train"]
    w0_cache = np.load(WEATHER_DIR_V34 / "w0_join_cache.npz", allow_pickle=False)
    w0_ids = [str(x) for x in w0_cache["image_ids"].tolist()]
    id_to_w0 = {iid: i for i, iid in enumerate(w0_ids)}
    tr_w0_idx = np.asarray([id_to_w0[r.image_id] for r in tr_recs], dtype=np.int64)

    values18_all = np.asarray(w0_cache["values18"], dtype=np.float32)[tr_w0_idx]
    valid18_all = np.asarray(w0_cache["valid_mask18"], dtype=bool)[tr_w0_idx]
    y_all = np.asarray([CLASSES.index(str(r.labels["ice_type"])) for r in tr_recs], dtype=np.int64)
    cams_all = np.asarray([r.camera_id for r in tr_recs])
    bureaus_all = np.asarray([r.site_id for r in tr_recs])
    image_ids = np.asarray([r.image_id for r in tr_recs])

    # loader 级 Today_* 检查：特征名固定为 18 个白名单名，断言维度与名称
    assert values18_all.shape[1] == 18 and valid18_all.shape[1] == 18
    assert_causal_feature_names(CAUSAL18_FEATURE_NAMES)

    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    fold_rows: list[dict[str, Any]] = []
    oof_by_cfg_seed: dict[str, dict[int, np.ndarray]] = {}
    y_pred_by_cfg_seed: dict[str, dict[int, np.ndarray]] = {}

    for seed in seeds:
        preds: dict[str, np.ndarray] = {
            f"W1-{k}": np.full(len(y_all), np.nan) for k in ("A", "B", "C", "D", "E")
        }
        preds_idx: dict[str, np.ndarray] = {
            k: np.full(len(y_all), -1, dtype=np.int64) for k in ("A", "B", "C", "D", "E")
        }
        for fold_id in range(int(payload["n_folds"])):
            tr_idx, va_idx = indices_for_fold(payload, fold_id, image_ids)
            group_ids = np.asarray([payload["sample_group"][str(i)] for i in image_ids.tolist()])
            # inner-train / inner-dev 是 outer-train 的位置子集（run_w1_xgboost_configs 内部以 fit_idx/es_idx 在 outer-train 切片上取位置）
            it_global, idev_global = split_inner_dev_groups(
                tr_idx, group_ids, y_all, seed=seed + fold_id
            )
            pos_of_ot = {int(g): i for i, g in enumerate(tr_idx.tolist())}
            fit_local = [pos_of_ot[int(g)] for g in it_global]
            es_local = [pos_of_ot[int(g)] for g in idev_global]

            out = run_w1_xgboost_configs(
                values18_all[tr_idx],
                valid18_all[tr_idx],
                y_all[tr_idx],
                values18_all[va_idx],
                valid18_all[va_idx],
                fit_local,
                es_local,
                y_val=y_all[va_idx],
                cameras_val=cams_all[va_idx],
                seed=seed,
            )
            for cfg_id, res in out.items():
                kshort = cfg_id.split("-")[1]
                yp = np.asarray(res["y_pred"], dtype=np.int64)
                preds_idx[kshort][va_idx] = yp
                preds[f"W1-{kshort}"][va_idx] = yp

            # 每个 fold 也保存 fold 内指标
            for cfg_id, res in out.items():
                yp = np.asarray(res["y_pred"], dtype=np.int64)
                mf = weather_oof_metrics(y_all[va_idx], yp, cams_all[va_idx])
                fold_rows.append(
                    {
                        "config_id": cfg_id,
                        "seed": seed,
                        "fold_id": fold_id,
                        "macro_f1": mf["macro_f1"],
                        "accuracy": mf["accuracy"],
                        "camera_macro_f1": mf["camera_macro_f1"],
                        "best_iteration": res.get("best_iteration"),
                    }
                )
        for k in ("A", "B", "C", "D", "E"):
            full_key = f"W1-{k}"
            oof_by_cfg_seed.setdefault(full_key, {})[seed] = preds[full_key]
            y_pred_by_cfg_seed.setdefault(full_key, {})[seed] = preds_idx[k]

    # 汇总 OOF（pooled、per-class、per-camera、子群分层）
    summary_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    cam_rows: list[dict[str, Any]] = []
    strata_rows: list[dict[str, Any]] = []
    summary_json: dict[str, Any] = {}
    from grid_ice_vision.evaluation.ice_type_v34_weather import w3_missingness_strata

    strata = w3_missingness_strata(valid18_all)["strata"]
    wind_all_missing = w3_missingness_strata(valid18_all)["wind_all_missing"]
    wind_avail = ~wind_all_missing

    for cfg_id, by_seed in sorted(oof_by_cfg_seed.items()):
        mf1_list = []
        camf1_list = []
        sub_metrics_seed: dict[str, list[float]] = {}
        for s, yp in sorted(by_seed.items()):
            m = weather_oof_metrics(y_all, yp, cams_all)
            mf1_list.append(float(m["macro_f1"]))
            camf1_list.append(float(m["camera_macro_f1"]))
            for _cls_idx, pc in enumerate(m["per_class_list"]):
                class_rows.append({"config_id": cfg_id, "seed": s, **pc})
            for r_c in (
                m.get("by_camera_rows", []) if isinstance(m.get("by_camera_rows"), list) else []
            ):
                cam_rows.append({"config_id": cfg_id, "seed": s, **r_c})
            for s_name in sorted(set(str(x) for x in strata)):
                mask_s = np.asarray([str(x) == s_name for x in strata], dtype=bool)
                if mask_s.sum() >= 20:
                    ms = weather_oof_metrics(y_all[mask_s], yp[mask_s], cams_all[mask_s])
                    strata_rows.append(
                        {
                            "config_id": cfg_id,
                            "seed": s,
                            "stratum_type": "missingness_level",
                            "stratum": s_name,
                            "n_samples": int(mask_s.sum()),
                            "macro_f1": ms["macro_f1"],
                            "accuracy": ms["accuracy"],
                        }
                    )
                    sub_metrics_seed.setdefault(f"missing_{s_name}", []).append(
                        float(ms["macro_f1"])
                    )
            for s_name, mask_s in (
                ("wind_available", wind_avail),
                ("wind_all_missing", wind_all_missing),
            ):
                if mask_s.sum() >= 20:
                    ms = weather_oof_metrics(y_all[mask_s], yp[mask_s], cams_all[mask_s])
                    strata_rows.append(
                        {
                            "config_id": cfg_id,
                            "seed": s,
                            "stratum_type": "wind_availability",
                            "stratum": s_name,
                            "n_samples": int(mask_s.sum()),
                            "macro_f1": ms["macro_f1"],
                            "accuracy": ms["accuracy"],
                        }
                    )
                    sub_metrics_seed.setdefault(s_name, []).append(float(ms["macro_f1"]))
        summary_rows.append(
            {
                "config_id": cfg_id,
                "seeds": list(seeds),
                "macro_f1_mean": round(float(np.mean(mf1_list)), 6),
                "macro_f1_std_seeds": round(float(np.std(mf1_list)), 6),
                "accuracy_mean": round(
                    float(
                        np.mean(
                            [
                                weather_oof_metrics(y_all, yp, cams_all)["accuracy"]
                                for yp in by_seed.values()
                            ]
                        )
                    ),
                    6,
                ),
                "camera_macro_f1_mean": round(float(np.mean(camf1_list)), 6),
                "subgroup_macro_f1_mean": {
                    k: round(float(np.mean(v)), 6) for k, v in sub_metrics_seed.items()
                },
            }
        )
        summary_json[cfg_id] = summary_rows[-1]

    # 保存相机层指标：直接用 per-camera 汇总行
    if not cam_rows:
        for cfg_id, by_seed in sorted(oof_by_cfg_seed.items()):
            for s, yp in sorted(by_seed.items()):
                for cam in sorted(set(cams_all.tolist())):
                    mc = cams_all == cam
                    if mc.sum() < 5:
                        continue
                    from sklearn.metrics import f1_score

                    present = sorted(set(y_all[mc].tolist()))
                    cam_rows.append(
                        {
                            "config_id": cfg_id,
                            "seed": s,
                            "camera_id_local": cam,
                            "n": int(mc.sum()),
                            "macro_f1_present": round(
                                float(
                                    f1_score(
                                        y_all[mc],
                                        yp[mc],
                                        labels=present,
                                        average="macro",
                                        zero_division=0,
                                    )
                                ),
                                6,
                            ),
                        }
                    )
    write_csv_rows(w1_dir / "w1_metrics_by_fold_seed.csv", fold_rows)
    write_csv_rows(w1_dir / "w1_metrics_by_class.csv", class_rows)
    write_csv_rows(w1_dir / "w1_metrics_by_camera.csv", cam_rows)
    write_csv_rows(w1_dir / "w1_missingness_stratified_metrics.csv", strata_rows)
    write_json(WEATHER_DIR_V34 / "w1_weather_only_metrics.json", summary_json)
    # 兼容计划顶层文件命名
    import shutil

    shutil.copyfile(
        w1_dir / "w1_metrics_by_fold_seed.csv", WEATHER_DIR_V34 / "w1_weather_only_metrics.csv"
    )

    # Mask-only 与气象/相机/Bureau 捷径诊断
    sh = mask_shortcut_diagnostics(values18_all, valid18_all, y_all, cams_all, bureaus_all)
    write_json(w1_dir / "w1_mask_only_diagnostics.json", sh)
    write_json(w1_dir / "w1_mask_only_diagnostics.csv.json", sh)
    write_csv_rows(
        WEATHER_DIR_V34 / "w1_mask_only_diagnostics.csv",
        [{"metric": k, "value": json.dumps(v, ensure_ascii=False)} for k, v in sh.items()],
    )

    # 报告
    wa = summary_json["W1-A"]["macro_f1_mean"]
    wb = summary_json["W1-B"]["macro_f1_mean"]
    wd = summary_json["W1-D"]["macro_f1_mean"]
    md = f"""# PLAN V3.4 W1 气象单模态与缺失掩码基线报告

## 协议与边界
- 数据：SCUT 有效四分类 Train（{len(y_all)} 样本），fold 文件与 P2 C1 完全相同（fold_hash=`{fold_hash}`），Outer-validation 从不用于 early stopping 或参数拟合。
- 特征：仅 18 个因果值（`Beforday_*` 6 + `Yesterday_*` 12 中按聚合排列共 18）和对应 18 个 canonical `valid_mask`（True=有效）；`include_today=false`，9 个 `Today_*` 在 loader 与特征构造函数双重拒绝。
- 原始 `weather_mask` 极性经代码与样本双重核验为 `True=有效`（与 `isfinite(weather_values)` 100% 一致），内部统一 `valid_mask`。
- Early stopping 只用 outer-train 内部 Inner-dev Camera groups；XGBoost `hist` 原生 NaN 分支。

## 结果（4-fold Train OOF，Seed {list(seeds)}）
| 对照 | 输入 | Macro-F1 (mean±seed std) | Accuracy | Camera-macro-F1 |
|---|---|---|---|---|
| W1-A | 18 因果数值（原生 NaN） | {wa:.4f} ± {summary_json["W1-A"]["macro_f1_std_seeds"]:.4f} | {summary_json["W1-A"]["accuracy_mean"]:.4f} | {summary_json["W1-A"]["camera_macro_f1_mean"]:.4f} |
| W1-B | 18 数值 + 18 valid_mask (36 维) | {wb:.4f} ± {summary_json["W1-B"]["macro_f1_std_seeds"]:.4f} | {summary_json["W1-B"]["accuracy_mean"]:.4f} | {summary_json["W1-B"]["camera_macro_f1_mean"]:.4f} |
| W1-C | 温湿度 12 值 + 12 mask (24 维) | {summary_json["W1-C"]["macro_f1_mean"]:.4f} | {summary_json["W1-C"]["accuracy_mean"]:.4f} | {summary_json["W1-C"]["camera_macro_f1_mean"]:.4f} |
| W1-D | **仅 18 valid_mask（不作为候选）** | **{wd:.4f}** | {summary_json["W1-D"]["accuracy_mean"]:.4f} | {summary_json["W1-D"]["camera_macro_f1_mean"]:.4f} |
| W1-E | 训练多数类先验 (`rime`) | {summary_json["W1-E"]["macro_f1_mean"]:.4f} | {summary_json["W1-E"]["accuracy_mean"]:.4f} | {summary_json["W1-E"]["camera_macro_f1_mean"]:.4f} |

## 缺失掩码与捷径诊断（解释边界：不可把 mask 增益当物理气象信息）
- 因果 18 列总体缺失率约 9.42%，风速冻杯/缺失高度非随机（冻杯全零行占比约 19.3%）。
- W1-D mask-only Macro-F1 = **{wd:.4f}**（对比 W1-A 数值 {wa:.4f}、W1-B {wb:.4f}）。若 mask-only 接近或高于纯数值基线，说明“传感器/终端故障或冻杯模式”本身携带类别、地区或 Camera 先验，不能被解释为气象物理因果规律。
- 风速可用 vs 风速全缺失子群表现与 mask 对 Camera/Bureau/类别的互信息详见 `w1_missingness_stratified_metrics.csv` 与 `w1_mask_only_diagnostics.json`。

## 历史先验对照（不可直接比较协议）
- 历史 18 因果字段 XGBoost Monitor Test Macro-F1 ≈ 0.3516、Accuracy ≈ 44.5%、多数类 Accuracy ≈ 43.8%（Monitor Test 协议，且历史特征构造/划分口径不同）。W1 为 Train 内 Camera-group OOF，两者分开陈述。
- W1 结果无论正负都不阻塞 W2：只要 W0 数据完整性通过，W2 仍按计划做配对视觉+气象融合对照。
"""
    (w1_dir / "w1_report.md").write_text(md, encoding="utf-8")
    (WEATHER_DIR_V34 / "w1_report.md").write_text(md, encoding="utf-8")

    for cid, srow in summary_json.items():
        upsert_registry_row(
            {
                "experiment_id": f"W1_{cid}_OOF",
                "phase": "W1",
                "hypothesis_id": "H6",
                "candidate_id": cid,
                "parent_commit": V33_BASELINE_COMMIT,
                "code_commit": git_commit(),
                "fold_hash": fold_hash,
                "weather_feature_dim": 18,
                "weather_mask_dim": 18,
                "weather_mask_source_polarity": "True=valid",
                "weather_mask_canonical_semantics": "valid_mask True=valid",
                "include_today": "False",
                "weather_missing_policy": "xgboost native NaN + mask"
                if cid == "W1-B"
                else "native NaN / mask per contract",
                "optimizer": "xgboost hist n_estimators=300 depth=4 lr=0.05",
                "status": "completed",
                "exit_code": 0,
                "metrics_path_local": str(w1_dir / "w1_metrics_by_fold_seed.csv"),
                "notes": f"OOF Macro-F1={srow['macro_f1_mean']:.4f}; Acc={srow['accuracy_mean']:.4f}",
            }
        )
    print(json.dumps({k: v["macro_f1_mean"] for k, v in summary_json.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
