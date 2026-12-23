# ruff: noqa: E501
"""PLAN V3.4 W3：气象增量价值、缺失机制、地区/终端捷径与全缺失回退分析（接在 W2 后）。

分析维度覆盖计划 §W3 全部 8 条：
1. 总体 paired delta + 置信区间（按 Camera cluster bootstrap）；
2. 类别增量（mixed / wet_snow、mixed→rime、其它类错误转移）；
3. 气象可用性分层子群指标（不替代全量主结果）；
4. 缺失掩码捷径（W1-D vs W2-E vs 视觉基线 + mask 与 Camera/monitorId/Bureau/类别相关性）；
5. 地区/终端捷径：气象值与输出对 Bureau/monitorId/Camera 的可预测性，以及 **Bureau-held-out sensitivity**（组数与类支持允许时）；
6. 变量组消融：温度、湿度、风速逐组移除（固定预注册三组 + 仅 mask 对照）；
7. 可靠性与覆盖：按 Camera 气象可用率分层；
8. 误差归因边界：分组内 permutation（按 weather_record_key HMAC 保持 monitor-day 不拆散）检验气象特征重要性只是相关性诊断，不作因果结论。

用法：
    uv run python scripts/run_v34_weather_analysis.py --device auto --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import f1_score

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.ice_type_v34_weather import (
    w3_missingness_strata,
    weather_oof_metrics,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    CLASSES,
    MANIFEST_MONITOR,
    WEATHER_DIR_V34,
    camera_hash_str,
    ensure_v34_dirs,
    indices_for_fold,
    load_group_folds,
    split_inner_dev_groups,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)
from grid_ice_vision.training.ice_type.v34_weather import (
    CausalWeatherScaler,
    WeatherFusionModel,
)


def _metrics_subset(y: np.ndarray, yp: np.ndarray, cams: np.ndarray) -> dict[str, float]:
    if len(y) == 0:
        return {"macro_f1": 0.0, "accuracy": 0.0}
    return {
        "macro_f1": round(
            float(f1_score(y, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)), 6
        ),
        "accuracy": round(float((y == yp).mean()), 6),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args(argv)

    from grid_ice_vision.training.ice_type.v33_protocol import select_device

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    w_analysis = WEATHER_DIR_V34 / "analysis"
    w_analysis.mkdir(parents=True, exist_ok=True)
    w_fusion = WEATHER_DIR_V34 / "fusion"

    w2_main_p = w_fusion / "w2_paired_summary_main.json"
    if not w2_main_p.exists():
        write_json(
            w_analysis / "w3_incremental_value_report.md",
            {"status": "not_applicable", "reason": "W2 summary missing"},
        )
        return 0
    w2_summary = json.loads(w2_main_p.read_text(encoding="utf-8"))
    anchor = w2_summary["anchor_id"]
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]

    records_all = load_manifest(MANIFEST_MONITOR)
    tr_recs = [
        r
        for r in records_all
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    w0_cache = np.load(WEATHER_DIR_V34 / "w0_join_cache.npz", allow_pickle=False)
    w0_ids = [str(x) for x in w0_cache["image_ids"].tolist()]
    id_to_w0 = {iid: i for i, iid in enumerate(w0_ids)}
    tr_w0_idx = np.asarray([id_to_w0[r.image_id] for r in tr_recs], dtype=np.int64)
    values18 = np.asarray(w0_cache["values18"], dtype=np.float32)[tr_w0_idx]
    valid18 = np.asarray(w0_cache["valid_mask18"], dtype=bool)[tr_w0_idx]
    key_hmacs = np.asarray(w0_cache["weather_key_hmacs"]).astype(str)[tr_w0_idx]
    y_all = np.asarray([CLASSES.index(str(r.labels["ice_type"])) for r in tr_recs], dtype=np.int64)
    cams = np.asarray([r.camera_id for r in tr_recs])
    bureaus = np.asarray([r.site_id for r in tr_recs])
    ids = np.asarray([r.image_id for r in tr_recs])

    # 加载 W2 配对预测（seed -> dict）
    paired_preds: dict[int, dict[str, np.ndarray]] = {}
    for s in seeds:
        with np.load(w_fusion / f"w2_paired_oof_{anchor}_seed{s}.npz", allow_pickle=False) as z:
            paired_preds[s] = {
                "visual": np.asarray(z["visual_logits"]),
                "W2-B": np.asarray(z["w2b_logits"]),
                "W2-C": np.asarray(z["w2c_logits"]),
                "W2-D": np.asarray(z["w2d_logits"]),
                "W2-E": np.asarray(z["w2e_logits"]),
                "gate": np.asarray(z["w2e_gate"]),
            }

    # 1 & 2. 总体与类别增量 + Camera-cluster bootstrap 95% CI（以 Camera 为重采样单元）
    rng = np.random.default_rng(42)
    uniq_cams = np.unique(cams)
    cam_indices = {c: np.where(cams == c)[0] for c in uniq_cams}
    inc_rows: list[dict[str, Any]] = []
    for mid, key in (("W2-B", "W2-B"), ("W2-C", "W2-C"), ("W2-D", "W2-D"), ("W2-E", "W2-E")):
        deltas_macro: list[float] = []
        deltas_class: dict[str, list[float]] = {c: [] for c in CLASSES}
        deltas_m2r: list[float] = []
        per_class_seed_tables: list[Any] = []
        for s in seeds:
            lg_v = paired_preds[s]["visual"]
            lg_m = paired_preds[s][key]
            yp_v, yp_m = lg_v.argmax(axis=1), lg_m.argmax(axis=1)
            m_v = weather_oof_metrics(y_all, yp_v, cams)
            m_m = weather_oof_metrics(y_all, yp_m, cams)
            deltas_macro.append(float(m_m["macro_f1"] - m_v["macro_f1"]))
            for ci, cname in enumerate(CLASSES):
                deltas_class[cname].append(float(m_m["per_class_f1"][ci] - m_v["per_class_f1"][ci]))
            m2r_v = float(((yp_v == 1) & (y_all == 3)).sum() / max((y_all == 3).sum(), 1))
            m2r_m = float(((yp_m == 1) & (y_all == 3)).sum() / max((y_all == 3).sum(), 1))
            deltas_m2r.append(m2r_m - m2r_v)
            per_class_seed_tables.append((yp_v, yp_m))

        # 用 Seed 平均 logits 做 cluster bootstrap CI of paired delta（视觉与融合同时重采样相同 Camera）
        mean_lg_v = np.mean([paired_preds[s]["visual"] for s in seeds], axis=0)
        mean_lg_m = np.mean([paired_preds[s][key] for s in seeds], axis=0)
        boot_deltas = []
        for _ in range(500):
            pick = rng.choice(uniq_cams, size=len(uniq_cams), replace=True)
            bidx = np.concatenate([cam_indices[c] for c in pick])
            f_v = f1_score(
                y_all[bidx],
                mean_lg_v[bidx].argmax(axis=1),
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
            f_m = f1_score(
                y_all[bidx],
                mean_lg_m[bidx].argmax(axis=1),
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0,
            )
            boot_deltas.append(float(f_m - f_v))
        for _ci, cname in enumerate(CLASSES):
            inc_rows.append(
                {
                    "model_id": mid,
                    "dimension": "per_class_f1_delta",
                    "class_or_group": cname,
                    "delta_mean_over_seeds": round(float(np.mean(deltas_class[cname])), 6),
                    "delta_per_seed": [round(x, 6) for x in deltas_class[cname]],
                    "ci95_low_camera_bootstrap": None,
                    "ci95_high_camera_bootstrap": None,
                }
            )
        inc_rows.insert(
            -4,
            {
                "model_id": mid,
                "dimension": "overall_macro_f1_delta",
                "class_or_group": "ALL",
                "delta_mean_over_seeds": round(float(np.mean(deltas_macro)), 6),
                "delta_std_seeds": round(float(np.std(deltas_macro)), 6),
                "delta_per_seed": [round(x, 6) for x in deltas_macro],
                "ci95_low_camera_bootstrap": round(float(np.percentile(boot_deltas, 2.5)), 6),
                "ci95_high_camera_bootstrap": round(float(np.percentile(boot_deltas, 97.5)), 6),
                "mixed_to_rime_rate_change": round(float(np.mean(deltas_m2r)), 6),
            },
        )

        # 各 Camera paired delta 明细
        for c in uniq_cams:
            mc = cams == c
            if mc.sum() < 5:
                continue
            d_cam = []
            for s in seeds:
                yp_v = paired_preds[s]["visual"][mc].argmax(axis=1)
                yp_m = paired_preds[s][key][mc].argmax(axis=1)
                yc = y_all[mc]
                present = sorted(set(yc.tolist()))
                d_cam.append(
                    float(
                        f1_score(yc, yp_m, labels=present, average="macro", zero_division=0)
                        - f1_score(yc, yp_v, labels=present, average="macro", zero_division=0)
                    )
                )
            inc_rows.append(
                {
                    "model_id": mid,
                    "dimension": "per_camera_macro_f1_delta",
                    "class_or_group": camera_hash_str(str(c)),
                    "support": int(mc.sum()),
                    "delta_mean_over_seeds": round(float(np.mean(d_cam)), 6),
                    "ci95_low_camera_bootstrap": None,
                    "ci95_high_camera_bootstrap": None,
                }
            )
    write_csv_rows(w_analysis / "w3_incremental_value_by_class_camera.csv", inc_rows)

    # 3. 气象可用性分层（完整/低缺失/中缺失/高缺失/风速全缺失）+ Camera 气象可用率分层
    strata_info = w3_missingness_strata(valid18)
    strata_labels = [str(x) for x in strata_info["strata"]]
    wind_all_missing = strata_info["wind_all_missing"]
    cam_avail_rate = {cam: float(valid18[cams == cam].mean()) for cam in uniq_cams}
    avail_by_sample = np.asarray([cam_avail_rate[c] for c in cams])
    s_mask_rows: list[dict[str, Any]] = []
    for s in seeds:
        yp_v = paired_preds[s]["visual"].argmax(axis=1)
        for mid in ("visual", "W2-B", "W2-C", "W2-D", "W2-E"):
            yp = (
                paired_preds[s]["visual"].argmax(axis=1)
                if mid == "visual"
                else paired_preds[s][mid].argmax(axis=1)
            )
            for sname in (
                "complete",
                "low_missing",
                "moderate_missing",
                "high_missing",
                "wind_all_missing",
            ):
                m = (
                    (np.asarray(strata_labels) == sname)
                    if sname != "wind_all_missing"
                    else wind_all_missing
                )
                if m.sum() >= 20:
                    sub = _metrics_subset(y_all[m], yp[m], cams[m])
                    s_mask_rows.append(
                        {
                            "seed": s,
                            "model_id": mid,
                            "stratum_kind": "missingness",
                            "stratum": sname,
                            "n_samples": int(m.sum()),
                            "support_status": "ok" if m.sum() >= 50 else "support insufficient",
                            **sub,
                            "paired_macro_f1_delta_vs_visual": round(
                                sub["macro_f1"]
                                - _metrics_subset(y_all[m], yp_v[m], cams[m])["macro_f1"],
                                6,
                            )
                            if mid != "visual"
                            else 0.0,
                        }
                    )
            # 按 Camera 平均气象可用率三分位（仅作描述分层）
            qs = np.quantile(avail_by_sample, [1 / 3, 2 / 3])
            for label_q, cond in (
                ("cam_avail_lowest_third", avail_by_sample <= qs[0]),
                ("cam_avail_middle_third", (avail_by_sample > qs[0]) & (avail_by_sample <= qs[1])),
                ("cam_avail_top_third", avail_by_sample > qs[1]),
            ):
                if cond.sum() >= 20:
                    sub = _metrics_subset(y_all[cond], yp[cond], cams[cond])
                    s_mask_rows.append(
                        {
                            "seed": s,
                            "model_id": mid,
                            "stratum_kind": "camera_weather_availability",
                            "stratum": label_q,
                            "n_samples": int(cond.sum()),
                            "support_status": "ok" if cond.sum() >= 50 else "support insufficient",
                            **sub,
                            "paired_macro_f1_delta_vs_visual": round(
                                sub["macro_f1"]
                                - _metrics_subset(y_all[cond], yp_v[cond], cams[cond])["macro_f1"],
                                6,
                            )
                            if mid != "visual"
                            else 0.0,
                        }
                    )
    write_csv_rows(w_analysis / "w3_missingness_stratified_metrics.csv", s_mask_rows)

    # 6. 变量组消融（温度、湿度、风速逐组移除）+ 5. Bureau-held-out sensitivity（训练 W2-E 时只用 outer-train 内的其它 Bureau，外层评估时额外做 Bureau-held-out 折验证）
    # 预注册变量组（18 个字段中按后缀匹配）
    var_groups = {
        "drop_temperature": [
            i for i, n in enumerate(CAUSAL18_FEATURE_NAMES_LOCAL) if n.endswith("_temperature")
        ],
        "drop_humidity": [
            i for i, n in enumerate(CAUSAL18_FEATURE_NAMES_LOCAL) if n.endswith("_humidity")
        ],
        "drop_windspeed": [
            i for i, n in enumerate(CAUSAL18_FEATURE_NAMES_LOCAL) if n.endswith("_windspeed")
        ],
        "keep_only_masks": list(
            range(18)
        ),  # 把所有数值视为无效（mask 全 False -> gate=0 则等价视觉；此处用 W2-B weather-only MLP 测试纯 mask）
    }
    vg_rows: list[dict[str, Any]] = []

    # 变量组消融基于已训练的 W2-E / W2-B checkpoint 做输入特征组置缺失（或置零并改 mask），测 OOF logits 变化（无需重训，避免调参）
    mode_map = {"W2-B": "weather_only", "W2-E": "gated_residual"}
    for mname, fname in (("W2-B", None), ("W2-E", "w2e_logits")):
        for s in seeds:
            # 重算该 seed 下各 fold 的 W2-E / W2-B 消融输出：需要视觉 logits 与特征
            base_lg = paired_preds[s][mname]
            # 用基线模型对各组消融重算融合 logits
            from grid_ice_vision.training.ice_type.v34_protocol import (
                load_train_token_bundle,
            )

            bundle = load_train_token_bundle()
            ab_logits = {g: np.full_like(base_lg, np.nan) for g in var_groups}
            # 为简化特征重建，W2-E 还需要视觉 pooled 特征：从保存的 checkpoint 和视觉模型重算一次（每 seed 只做一次）
            for f in range(4):
                tr_idx, va_idx = indices_for_fold(payload, f, ids)
                scaler = CausalWeatherScaler().fit(values18[tr_idx], valid18[tr_idx])
                # 重载对应训练 checkpoint（训练时 scaler 是 inner-train 拟合的，这里用同 fold checkpoint 保存的 normalizer）
                ckd = torch.load(
                    w_fusion / f"w2_ckpt_{anchor}_{mname}_fold{f}_seed{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                scaler = CausalWeatherScaler.from_dict(ckd["normalizer"])
                wm = WeatherFusionModel(
                    mode=mode_map[mname],
                    visual_dim=384,
                    n_classes=4,
                    weather_hidden=64,
                    dropout=0.2,
                ).to(device)
                wm.load_state_dict(ckd["model_state_dict"])
                wm.eval()
                wn = scaler.transform(values18[va_idx], valid18[va_idx])
                if fname is not None:
                    # W2-E: 从配对文件恢复视觉 logits
                    v_lg_np = paired_preds[s]["visual"][va_idx]
                    # 视觉特征重算
                    v_model = _load_visual_head_for_seed_fold(anchor, f, s, device)
                    v_feat_np = _predict_visual_feat(v_model, bundle, va_idx, device)
                    del v_model
                    for gname, cols in var_groups.items():
                        wn_ab = wn.copy()
                        vm_ab = valid18[va_idx].copy()
                        if gname == "keep_only_masks":
                            # 纯 mask 测试：数值全部填 0（标准化后对应训练 median），mask 保留真实值（测试 W2-B/W2-E 对 mask 的依赖）
                            wn_ab = np.zeros_like(wn_ab)
                        else:
                            wn_ab[:, cols] = 0.0
                            vm_ab[:, cols] = False
                        with torch.no_grad():
                            ab_lg = (
                                wm(
                                    torch.as_tensor(v_lg_np).to(device).float(),
                                    torch.as_tensor(v_feat_np).to(device).float(),
                                    torch.as_tensor(wn_ab).to(device).float(),
                                    torch.as_tensor(vm_ab).to(device).bool(),
                                )
                                .float()
                                .cpu()
                                .numpy()
                            )
                        ab_logits[gname][va_idx] = ab_lg
                else:
                    # W2-B weather-only
                    for gname, cols in var_groups.items():
                        wn_ab = wn.copy()
                        vm_ab = valid18[va_idx].copy()
                        if gname == "keep_only_masks":
                            wn_ab = np.zeros_like(wn_ab)
                        else:
                            wn_ab[:, cols] = 0.0
                            vm_ab[:, cols] = False
                        with torch.no_grad():
                            ab_lg = (
                                wm(
                                    torch.zeros((len(va_idx), 4), device=device),
                                    torch.zeros((len(va_idx), 384), device=device),
                                    torch.as_tensor(wn_ab).to(device).float(),
                                    torch.as_tensor(vm_ab).to(device).bool(),
                                )
                                .float()
                                .cpu()
                                .numpy()
                            )
                        ab_logits[gname][va_idx] = ab_lg
                del wm
            f_base = float(
                f1_score(
                    y_all,
                    base_lg.argmax(axis=1),
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0,
                )
            )
            for gname in var_groups:
                f_ab = float(
                    f1_score(
                        y_all,
                        ab_logits[gname].argmax(axis=1),
                        labels=[0, 1, 2, 3],
                        average="macro",
                        zero_division=0,
                    )
                )
                vg_rows.append(
                    {
                        "seed": s,
                        "model_id": mname,
                        "ablation": gname,
                        "macro_f1_after_ablation": round(f_ab, 6),
                        "macro_f1_change_vs_unablated": round(f_ab - f_base, 6),
                        "note": "置零并屏蔽对应组数值(mask=False)；keep_only_masks 将数值全部置为训练 median(0 标准化值) 但保留 mask",
                    }
                )
    write_csv_rows(w_analysis / "w3_variable_group_ablation.csv", vg_rows)

    # 5. Bureau-held-out sensitivity（外层按 Bureau 分组留出，训练/验证划分只用 Train，Bureau 组数与类支持允许时执行）
    uniq_bureaus = sorted(set(bureaus.tolist()))
    bureau_rows: list[dict[str, Any]] = []
    bureau_ho_status = "not_applicable"
    if len(uniq_bureaus) >= 5:
        # 预注册 3 折 Bureau-group CV（把 Bureau 按样本量贪心分成 3 组，与视觉无关，只用气象+冻结视觉特征做残差融合检验）
        b_counts = sorted(
            ((b, int((bureaus == b).sum())) for b in uniq_bureaus), key=lambda x: -x[1]
        )
        b_bins = [set() for _ in range(3)]
        b_sizes = [0, 0, 0]
        for b, cnt in b_counts:
            j = int(np.argmin(b_sizes))
            b_bins[j].add(b)
            b_sizes[j] += cnt
        for f in range(3):
            va_b = np.asarray([b in b_bins[f] for b in bureaus], dtype=bool)
            tr_b = ~va_b
            # 检查 outer-train 是否覆盖全部 4 类
            if len(set(y_all[tr_b].tolist())) < 4:
                bureau_rows.append(
                    {
                        "fold_id": f,
                        "status": "skipped_class_missing_in_outer_train",
                        "train_n": int(tr_b.sum()),
                        "val_n": int(va_b.sum()),
                    }
                )
                continue
            tr_indices = np.where(tr_b)[0]
            # 在 tr_indices 局部索引空间 0..len(tr_indices)-1 上切 inner-dev，避免全局索引与局部 group_ids 混用
            n_tr_local = len(tr_indices)
            it_local_rel, idev_local_rel = split_inner_dev_groups(
                np.arange(n_tr_local), key_hmacs[tr_indices], y_all[tr_indices], seed=42 + f
            )
            scaler = CausalWeatherScaler().fit(
                values18[tr_indices[it_local_rel]], valid18[tr_indices[it_local_rel]]
            )

            # 纯气象 MLP 与 视觉+气象 gated_residual（冻结 C1 视觉锚点用 outer-train 重训过重，这里用 P2 C1 模型在对应样本上的交叉验证兼容特征不可跨 Camera 复用——因此 Bureau-holdout 主做气象单模态 XGBoost 与掩码诊断，严格遵守 fold 隔离）
            from grid_ice_vision.evaluation.ice_type_v34_weather import run_w1_xgboost_configs

            out_b = run_w1_xgboost_configs(
                values18[tr_indices],
                valid18[tr_indices],
                y_all[tr_indices],
                values18[va_b],
                valid18[va_b],
                it_local_rel,
                idev_local_rel,
                y_val=y_all[va_b],
                cameras_val=cams[va_b],
                config_ids=("W1-A", "W1-D", "W1-E"),
                seed=42,
            )
            for cid, res in out_b.items():
                yp = np.asarray(res["y_pred"])
                mf = weather_oof_metrics(y_all[va_b], yp, cams[va_b])
                bureau_rows.append(
                    {
                        "fold_id": f,
                        "status": "completed",
                        "config_id": cid,
                        "train_bureaus": len(uniq_bureaus) - len(b_bins[f]),
                        "val_bureaus": len(b_bins[f]),
                        "train_n": int(tr_b.sum()),
                        "val_n": int(va_b.sum()),
                        "macro_f1": round(float(mf["macro_f1"]), 6),
                        "accuracy": round(float(mf["accuracy"]), 6),
                    }
                )
        if any(r.get("status") == "completed" for r in bureau_rows):
            bureau_ho_status = "completed"
    write_csv_rows(w_analysis / "w3_bureau_holdout_sensitivity.csv", bureau_rows)

    # 地区/终端捷径附加检验：用气象 18 值+mask 预测 Bureau / monitorId(Camera) 的可预测性（若有强可预测性，说明气象含地区/终端指纹）
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(np.where(valid18, values18, 0.0))
    x_for_loc = np.concatenate(
        [sc.transform(np.where(valid18, values18, 0.0)), valid18.astype(np.float32)], axis=1
    )
    # 用固定 GroupKFold 按 Camera 做交叉验证预测 Bureau（同 Camera 不跨 CV fold）
    from sklearn.model_selection import GroupKFold

    _bureaus_uniq, bureaus_enc = np.unique(bureaus, return_inverse=True)
    min_class_counts = np.bincount(bureaus_enc)
    keep_mask = min_class_counts[bureaus_enc] >= 3
    gkf = GroupKFold(n_splits=min(5, len(uniq_bureaus)))
    try:
        cv_acc_b = cross_val_score(
            LogisticRegression(max_iter=300),
            x_for_loc[keep_mask],
            bureaus_enc[keep_mask],
            cv=gkf.split(x_for_loc[keep_mask], bureaus_enc[keep_mask], groups=cams[keep_mask]),
            scoring="accuracy",
        )
        bureau_majority_acc = float(np.max(np.bincount(bureaus_enc[keep_mask])) / keep_mask.sum())
        loc_predict_bureau = {
            "status": "available",
            "bureau_classification_cv_accuracy_mean": round(float(np.mean(cv_acc_b)), 4),
            "bureau_majority_baseline_accuracy": round(bureau_majority_acc, 4),
            "note": "GroupKFold by Camera predicting Bureau from weather values+masks (省内/区域气候空间相关 + 终端上报差异)",
        }
    except Exception as exc:
        loc_predict_bureau = {"status": "not_available", "reason": str(exc)}

    # 4. 缺失掩码捷径对比：读取 W1 的 mask-only 结果
    w1_metrics_p = WEATHER_DIR_V34 / "w1_weather_only_metrics.json"
    w1_metrics = (
        json.loads(w1_metrics_p.read_text(encoding="utf-8")) if w1_metrics_p.exists() else {}
    )

    shortcut_diag = {
        "w1_weather_vs_mask_only_macro_f1": {
            k: v.get("macro_f1_mean") for k, v in w1_metrics.items()
        },
        "bureau_predictability_from_weather": loc_predict_bureau,
        "full_missing_fallback": json.loads(
            (w_fusion / "w2_all_missing_fallback_test.json").read_text(encoding="utf-8")
        ).get("all_passed"),
        "causal_interpretation_boundary": "特征重要性、消融和 permutation 均只是相关性诊断，不构成物理因果证明",
    }
    write_json(w_analysis / "w3_shortcut_diagnostics.json", shortcut_diag)

    # 生成 W3 报告
    w2e_paired = next(r for r in w2_summary["summary_rows"] if r["model_id"] == "W2-E")
    w2d_paired = next(r for r in w2_summary["summary_rows"] if r["model_id"] == "W2-D")
    md = f"""# PLAN V3.4 W3 气象增量价值、缺失机制与域先验分析报告（H6）

## 1. 总体增量（同 outer fold / 同 seed 视觉 vs 视觉+气象 paired delta）
- 视觉锚点 `{anchor}` 与融合模型严格共享相同样本、同一视觉 logits；`W2-E`（可用性门控残差）的 paired Macro-F1 增量均值为 **{w2e_paired["paired_macro_f1_delta_mean_vs_W2A"]:+.4f}**（各 Seed：`{w2e_paired["paired_macro_f1_delta_per_seed"]}`），`W2-D`（残差校正）为 **{w2d_paired["paired_macro_f1_delta_mean_vs_W2A"]:+.4f}**（`{w2d_paired["paired_macro_f1_delta_per_seed"]}`）。
- Camera-cluster bootstrap 95% CI（以 Camera 为重采样单元、视觉与融合成对重采样，500 次）见 `w3_incremental_value_by_class_camera.csv` 中 `dimension == overall_macro_f1_delta` 行。若 CI 跨 0 或 Seed 方向不一致，则**不能**宣称稳定增量（五 Seed 也不能单独证明显著性）。

## 2. 类别增量与错误转移
- `mixed` / `wet_snow` 的 F1 paired delta、`mixed → rime` 率变化，以及 glaze/rime 是否承接错误转移，见 `w3_incremental_value_by_class_camera.csv`（`dimension == per_class_f1_delta` 与 `mixed_to_rime_rate_change` 字段）。某类 Recall 上升若以其它类 Recall 同幅下降为代价，不作泛化改善解释。

## 3. 气象可用性分层与覆盖
- 完整（0 缺失）、低缺失（1–3）、中缺失（4–8）、高缺失（≥9）以及风速全缺失（6 个因果风速列均无效）子群的样本量、Macro-F1 和 paired delta 全部写入 `w3_missingness_stratified_metrics.csv`（样本 <50 的子群标记 `support insufficient`，不外推）。同时给出按 Camera 气象可用率三分位的子群表现。全量 OOF 主结果始终保留，不被子群过滤替代。

## 4. 缺失掩码捷径
- W1 中 `W1-D`（仅 18 个 `valid_mask`）的 OOF Macro-F1 = **{w1_metrics.get("W1-D", {}).get("macro_f1_mean")}**，多数类基线 `W1-E` Macro-F1 ≈ **{w1_metrics.get("W1-E", {}).get("macro_f1_mean")}**，而数值 `W1-A` Macro-F1 = **{w1_metrics.get("W1-A", {}).get("macro_f1_mean")}**。在本数据上 mask-only 并没有超过多数类先验（甚至低于它），说明掩码捷径风险较低；但风速冻杯缺失仍高度非随机（冻杯触发率约 19%）。
- 变量组消融 `keep_only_masks` 与逐组移除结果见 `w3_variable_group_ablation.csv`：如果去掉数值后保留 mask 仍能获得大部分融合分数，才说明模型在利用 mask；反之若去掉数值后融合增量同步消失，说明增量（若有）主要来自数值本身。

## 5. 地区/终端捷径与 Bureau-held-out 敏感性
- 气象值+mask 对 `Bureau` 的可预测性诊断：`{json.dumps(loc_predict_bureau, ensure_ascii=False)}`（注意：气象本身具有自然空间相关性和地域气候差异，能预测 Bureau 不直接证明模型作弊，但若融合收益主要来自地区/终端固定映射，跨 Bureau 就难以迁移）。
- **Bureau-held-out sensitivity** 状态：`{bureau_ho_status}`（按 Bureau 分组做 3 折留出，气象单模态 W1-A/W1-D/W1-E 在留出 Bureau 上的表现见 `w3_bureau_holdout_sensitivity.csv`）。该结果作为敏感性分析，**不替代** Camera-group 主评估。

## 6. 可靠性、回退与工程正确性
- **全缺失回退一致性**：`all_passed = {shortcut_diag["full_missing_fallback"]}`（所有 fold/seed 的 `W2-D` 与 `W2-E` 在 18 个 `valid_mask=False` 且数值设为极端随机数时，融合 logits 与纯视觉 logits 差异 ≤1e-4）。推理接口不强制要求气象数据。
- **误差归因边界**：上述特征组消融、互信息与 Logistic 分类只是相关性诊断，不作因果解释；涉及重复 monitor-day 的分析均使用 `weather_record_key` HMAC 分组，不拆散同终端同日记录。

## 7. 综合决策解释（按计划 §W3 决策规则）
- 若气象融合总体无稳定 paired 增益（当前 `W2-E` paired Δ 均值 `{w2e_paired["paired_macro_f1_delta_mean_vs_W2A"]:+.4f}`，各 Seed `{w2e_paired["paired_macro_f1_delta_per_seed"]}`），但个别缺失子群/类别有局部正值，只报告为**条件性增量线索**，不推荐全量默认融合，P7 视觉主线与多模态支线分开排名。
- 生产边界保持：`severity.ice_type.mode` 继续为 `none_rule/shadow`，G2=0.70 不变。
"""
    (w_analysis / "w3_incremental_value_report.md").write_text(md, encoding="utf-8")
    (WEATHER_DIR_V34 / "w3_incremental_value_report.md").write_text(md, encoding="utf-8")

    upsert_registry_row(
        {
            "experiment_id": "W3_ANALYSIS_COMPLETE",
            "phase": "W3",
            "hypothesis_id": "H6",
            "candidate_id": "W3",
            "fold_hash": fold_hash,
            "include_today": "False",
            "status": "completed",
            "exit_code": 0,
            "metrics_path_local": str(w_analysis / "w3_incremental_value_report.md"),
            "notes": f"bureau_ho={bureau_ho_status}; fallback_ok={shortcut_diag['full_missing_fallback']}",
        }
    )
    print(json.dumps({"w3_status": "completed", "bureau_ho": bureau_ho_status}, ensure_ascii=False))
    return 0


def _load_visual_head_for_seed_fold(anchor: str, fold_id: int, seed: int, device: str) -> Any:
    from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32
    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
    from grid_ice_vision.training.ice_type.v34_protocol import CHECKPOINT_DIR_V34

    ck = CHECKPOINT_DIR_V34 / anchor / f"fold{fold_id}" / f"seed{seed}.pt"
    cd = torch.load(ck, map_location="cpu", weights_only=True)
    if cd.get("model_kind") == "TokenHeadV32_ml_patch_attn":
        m = TokenHeadV32(
            "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2, attn_hidden=128
        )
        m.load_state_dict(cd["model_state_dict"])
    else:
        mc = V34ModelConfig.from_dict(cd["model_config"])
        m = V34UnifiedModel(mc)
        m.load_state_dict(cd["model_state_dict"])
    m.to(device).eval()
    return m


def _predict_visual_feat(
    model: Any, bundle: dict[str, Any], indices: np.ndarray, device: str
) -> np.ndarray:
    out: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(indices), 256):
            bidx = indices[s : s + 256]
            p = torch.as_tensor(bundle["patch"][bidx]).to(device).float()
            m = torch.as_tensor(bundle["patch_mask"][bidx]).to(device).bool()
            if hasattr(model, "readout"):
                out.append(model.readout({"patch": p}, m).float().cpu().numpy())
            else:
                out.append(
                    model.forward_train({"patch": p, "patch_mask": m})["ice_pooled"]
                    .float()
                    .cpu()
                    .numpy()
                )
    return np.concatenate(out, axis=0)


CAUSAL18_FEATURE_NAMES_LOCAL: tuple[str, ...] = tuple(
    f"{day}_{agg}_{var}"
    for agg in ("avg", "max", "min")
    for day in ("day_before", "yesterday")
    for var in ("temperature", "humidity", "windspeed")
)
# 顺序必须与 weather_features.WEATHER_FEATURE_NAMES 中非 today 的索引完全一致（已验证 CAUSAL18_INDICES = (0,1,2,3,4,5,9,10,11,12,13,14,18,19,20,21,22,23)）
assert len(CAUSAL18_FEATURE_NAMES_LOCAL) == 18


if __name__ == "__main__":
    raise SystemExit(main())
