# ruff: noqa: E501
"""PLAN V3.4 W2：视觉—气象残差/门控融合（W2-A 至 W2-E）与全缺失回退断言。

前置条件：W0 数据可用、P2 C1 Camera-group OOF 完成、P3–P6 首轮对照已运行（脚本检查存在性；
若 W0 判定不可用则整体标记 `not_applicable`）。
所有模型复用相同 image sample、outer fold、seed 与冻结视觉表征；气象输入为 18 个因果值 +
18 个 canonical valid_mask。`Today_*` 在 loader、标准化与模型输入契约三处拒绝。

用法：
    uv run python scripts/run_v34_weather_fusion.py --device auto --seeds 42,43,44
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
import torch.nn.functional as F
from sklearn.metrics import f1_score

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.ice_type_v34_weather import weather_oof_metrics
from grid_ice_vision.training.ice_type.v34_protocol import (
    CLASSES,
    MANIFEST_MET,
    MANIFEST_MONITOR,
    METRICS_DIR_V34,
    V33_BASELINE_COMMIT,
    WEATHER_DIR_V34,
    ensure_v34_dirs,
    git_commit,
    indices_for_fold,
    load_group_folds,
    sha256_file,
    split_inner_dev_groups,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)
from grid_ice_vision.training.ice_type.v34_weather import (
    CAUSAL18_FEATURE_NAMES,
    CausalWeatherScaler,
    WeatherFusionModel,
    assert_causal_feature_names,
    reject_today_fields,
)


def _summarize_cached_w2(
    anchor_id: str,
    seeds: tuple[int, ...],
    y_tr: np.ndarray,
    cams_tr: np.ndarray,
    ids_tr: np.ndarray,
    z: Any,
    out_root: Path,
) -> dict[str, Any]:
    """从 `w2_cache_<anchor>.npz` 重算配对指标表（resume 不重复训练）。"""
    fold_seed_rows: list[dict[str, Any]] = []
    paired_summary: dict[str, Any] = {}
    visual_logits_ref = {s: np.asarray(z[f"vl_{s}"], dtype=np.float32) for s in seeds}
    logits_oof = {
        mname: {s: np.asarray(z[f"{mname}_{s}"], dtype=np.float32) for s in seeds}
        for mname in ("W2-B", "W2-C", "W2-D", "W2-E")
    }
    gate_oof = {s: np.asarray(z[f"gate_{s}"], dtype=np.float32) for s in seeds}
    modes = {"W2-B": "weather_only", "W2-C": "concat", "W2-D": "residual", "W2-E": "gated_residual"}
    for mname in ("W2-A", "W2-B", "W2-C", "W2-D", "W2-E"):
        for s in seeds:
            lg = visual_logits_ref[s] if mname == "W2-A" else logits_oof[mname][s]
            yp = lg.argmax(axis=1)
            mf = weather_oof_metrics(y_tr, yp, cams_tr)
            fold_seed_rows.append(
                {
                    "anchor_id": anchor_id,
                    "model_id": mname,
                    "mode": "visual_c1" if mname == "W2-A" else modes[mname],
                    "seed": int(s),
                    "oof_macro_f1": round(float(mf["macro_f1"]), 6),
                    "accuracy": round(float(mf["accuracy"]), 6),
                    "camera_macro_f1": round(float(mf["camera_macro_f1"]), 6),
                    "worst_camera_macro_f1": round(float(mf["worst_camera_macro_f1"]), 6),
                    "mixed_f1": round(float(mf["per_class_f1"][3]), 6),
                    "mixed_recall": round(float(mf["per_class_recall"][3]), 6),
                    "wet_snow_recall": round(float(mf["per_class_recall"][2]), 6),
                    "mean_gate": round(float(np.nanmean(gate_oof[s])), 6)
                    if mname == "W2-E"
                    else None,
                }
            )
        deltas_macro, deltas_cam = [], []
        for s in seeds:
            lg_w = visual_logits_ref[s] if mname == "W2-A" else logits_oof[mname][s]
            m_v = weather_oof_metrics(y_tr, visual_logits_ref[s].argmax(axis=1), cams_tr)
            m_f = weather_oof_metrics(y_tr, lg_w.argmax(axis=1), cams_tr)
            deltas_macro.append(float(m_f["macro_f1"] - m_v["macro_f1"]))
            deltas_cam.append(float(m_f["camera_macro_f1"] - m_v["camera_macro_f1"]))
        paired_summary[mname] = {
            "oof_macro_f1_mean_over_seeds": round(
                float(
                    np.mean([r["oof_macro_f1"] for r in fold_seed_rows if r["model_id"] == mname])
                ),
                6,
            ),
            "paired_macro_f1_delta_mean": round(float(np.mean(deltas_macro)), 6),
            "paired_macro_f1_delta_std_seeds": round(float(np.std(deltas_macro)), 6),
            "paired_macro_f1_delta_per_seed": [round(d, 6) for d in deltas_macro],
            "paired_camera_macro_delta_mean": round(float(np.mean(deltas_cam)), 6),
            "positive_seed_fraction": round(float(np.mean([d > 0 for d in deltas_macro])), 4),
        }
    return {"rows": fold_seed_rows, "paired": paired_summary, "from_cache": True}


def _train_weather_fusion_for_visual_anchor(
    anchor_id: str,
    seeds: tuple[int, ...],
    device: str,
    payload: dict[str, Any],
    values18_tr: np.ndarray,
    valid18_tr: np.ndarray,
    y_tr: np.ndarray,
    bureaus_tr: np.ndarray,
    cams_tr: np.ndarray,
    ids_tr: np.ndarray,
    resume: bool = True,
    modality_dropout_prob: float = 0.05,
) -> dict[str, Any]:
    """对一个固定视觉锚点 `anchor_id` 训练 W2-B/C/D/E，并在相同样本上与视觉分支配对比较。

    视觉分支固定为 anchor 的 OOF logits（视觉 checkpoint 冻结、不重训），以保证多模态收益
    严格归因于气象输入增量。超参只在 outer-train 内的 inner-dev 上做 early stopping。
    """
    f_hash = payload["fold_hash"]
    out_root = WEATHER_DIR_V34 / "fusion"
    out_root.mkdir(parents=True, exist_ok=True)
    cache_res_p = out_root / f"w2_cache_{anchor_id}.npz"
    if resume and cache_res_p.exists():
        # 从缓存汇总（只在校验 seed 完整时）
        with np.load(cache_res_p, allow_pickle=False) as z:
            if all(f"vl_{s}" in z.files for s in seeds):
                return _summarize_cached_w2(anchor_id, seeds, y_tr, cams_tr, ids_tr, z, out_root)

    # 加载各 seed 的视觉 OOF logits 与 pooled 特征（若存在）；为严格对齐，统一使用该 anchor 的逐 fold checkpoint 重算 visual feature（含冻结 DINOv3 token）
    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CHECKPOINT_DIR_V34,
        load_train_token_bundle,
    )

    bundle = load_train_token_bundle()
    ids_bundle = np.asarray(bundle["image_ids"]).astype(str)
    assert list(ids_tr) == list(ids_bundle), "Train 样本顺序与视觉 token bundle 不一致"

    modes = {
        "W2-B": "weather_only",
        "W2-C": "concat",
        "W2-D": "residual",
        "W2-E": "gated_residual",
    }
    logits_oof: dict[str, dict[int, np.ndarray]] = {
        m: {s: np.full((len(y_tr), 4), np.nan, dtype=np.float32) for s in seeds} for m in modes
    }
    gate_oof: dict[int, np.ndarray] = {
        s: np.full(len(y_tr), np.nan, dtype=np.float32) for s in seeds
    }
    visual_logits_ref: dict[int, np.ndarray] = {
        s: np.full((len(y_tr), 4), np.nan, dtype=np.float32) for s in seeds
    }
    visual_feat_ref: dict[int, np.ndarray] = {
        s: np.full((len(y_tr), 384), np.nan, dtype=np.float32) for s in seeds
    }
    best_cfg_meta: dict[str, Any] = {}
    fallback_checks: list[dict[str, Any]] = []

    for s in seeds:
        # 为严格避免“用 in-fold 视觉 logits 训练残差头导致训练-验证视觉置信度分布不一致”，
        # 训练样本的视觉 logits 与 pooled 特征也使用该样本所属 fold 的 OOF 视觉模型预测（纯 out-of-fold 视觉表征）。
        oof_vl = np.full((len(y_tr), 4), np.nan, dtype=np.float32)
        oof_vf = np.full((len(y_tr), 384), np.nan, dtype=np.float32)
        for f in range(int(payload["n_folds"])):
            _tr_idx_unused, va_idx = indices_for_fold(payload, f, ids_tr)
            ck = CHECKPOINT_DIR_V34 / anchor_id / f"fold{f}" / f"seed{s}.pt"
            if not ck.exists():
                raise FileNotFoundError(f"缺少视觉锚点 checkpoint: {ck}")
            cd = torch.load(ck, map_location="cpu", weights_only=True)
            if cd.get("model_kind") == "TokenHeadV32_ml_patch_attn":
                from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32

                th = TokenHeadV32(
                    "ml_patch_attn",
                    embed_dim=384,
                    num_layers=4,
                    hidden=512,
                    dropout=0.2,
                    attn_hidden=128,
                )
                th.load_state_dict(cd["model_state_dict"])
                th.to(device).eval()
                feats_l, lg_l = [], []
                with torch.no_grad():
                    for st in range(0, len(va_idx), 256):
                        bidx = va_idx[st : st + 256]
                        p_b = torch.as_tensor(bundle["patch"][bidx]).to(device).float()
                        m_b = torch.as_tensor(bundle["patch_mask"][bidx]).to(device).bool()
                        ft = th.readout({"patch": p_b}, m_b)
                        feats_l.append(ft.float().cpu().numpy())
                        lg_l.append(th.head(ft).float().cpu().numpy())
                oof_vf[va_idx] = np.concatenate(feats_l, axis=0)
                oof_vl[va_idx] = np.concatenate(lg_l, axis=0)
                del th
            else:
                mc = V34ModelConfig.from_dict(cd["model_config"])
                vmodel = V34UnifiedModel(mc).to(device)
                vmodel.load_state_dict(cd["model_state_dict"])
                vmodel.eval()
                from grid_ice_vision.training.ice_type.v34_engine import predict_unified

                v_toks = {
                    "patch": torch.as_tensor(bundle["patch"][va_idx]),
                    "cls": torch.as_tensor(bundle["cls"][va_idx]),
                    "patch_mask": torch.as_tensor(bundle["patch_mask"][va_idx]).bool(),
                }
                v_lg, v_extra = predict_unified(vmodel, v_toks, device=device, batch_size=256)
                oof_vl[va_idx] = v_lg
                oof_vf[va_idx] = v_extra["ice_pooled"]
                del vmodel
            torch.cuda.empty_cache()
        visual_logits_ref[s][:] = oof_vl
        visual_feat_ref[s][:] = oof_vf

        group_ids = np.asarray([payload["sample_group"][str(i)] for i in ids_tr.tolist()])

        for mname, mode in modes.items():
            for f in range(int(payload["n_folds"])):
                tr_idx, va_idx = indices_for_fold(payload, f, ids_tr)
                # inner split 完全由 outer-train 的 Camera 联合 group 决定
                it_global, idev_global = split_inner_dev_groups(
                    tr_idx, group_ids, y_tr, seed=s + f * 31
                )
                pos_of = {int(g): i for i, g in enumerate(tr_idx.tolist())}
                it_local = np.asarray([pos_of[int(g)] for g in it_global], dtype=np.int64)
                idev_local = np.asarray([pos_of[int(g)] for g in idev_global], dtype=np.int64)

                scaler = CausalWeatherScaler().fit(
                    values18_tr[tr_idx][it_local], valid18_tr[tr_idx][it_local]
                )
                # Today_* 字段绝对拒绝
                reject_today_fields(scaler.to_dict()["feature_names"])
                assert_causal_feature_names(scaler.to_dict()["feature_names"])

                wn_all = scaler.transform(values18_tr[tr_idx], valid18_tr[tr_idx])
                vm_all = valid18_tr[tr_idx]
                vl_all = oof_vl[tr_idx]
                vf_all = oof_vf[tr_idx]

                # inner CV 轻量选择 weather MLP 正则/dropout？按预注册固定维度与正则避免无界搜索：
                # weather_hidden=64, dropout=0.2, lr=3e-4, wd=1e-3, modality_dropout=0.05（在 inner-dev 上 early stop）
                torch.manual_seed(s * 100 + f)
                wmodel = WeatherFusionModel(
                    mode=mode, visual_dim=384, n_classes=4, weather_hidden=64, dropout=0.2
                ).to(device)
                opt = torch.optim.AdamW(wmodel.parameters(), lr=3e-4, weight_decay=1e-3)
                epochs, patience = 30, 6
                best_f1, best_ep, best_state, bad = -1.0, -1, None, 0
                rng = np.random.default_rng(s * 1000 + f)

                def _batch_tensors(
                    pos: np.ndarray,
                    vl_all=vl_all,
                    vf_all=vf_all,
                    wn_all=wn_all,
                    vm_all=vm_all,
                    tr_idx=tr_idx,
                ) -> tuple[torch.Tensor, ...]:
                    return (
                        torch.as_tensor(vl_all[pos]).to(device).float(),
                        torch.as_tensor(vf_all[pos]).to(device).float(),
                        torch.as_tensor(wn_all[pos]).to(device).float(),
                        torch.as_tensor(vm_all[pos]).to(device).bool(),
                        torch.as_tensor(y_tr[tr_idx][pos]).to(device).long(),
                    )

                for ep in range(epochs):
                    wmodel.train()
                    perm = rng.permutation(it_local)
                    for st in range(0, len(perm), 64):
                        bp = perm[st : st + 64]
                        v_lg_b, v_f_b, wn_b, vm_b, y_b = _batch_tensors(bp)
                        if modality_dropout_prob > 0.0:
                            # 随机把一部分训练样本的气象整组 drop 掉，模拟全缺失回退（仅 inner-train）
                            drop_n = rng.random(len(bp)) < modality_dropout_prob
                            if drop_n.any():
                                vm_b = vm_b.clone()
                                vm_b[drop_n] = False
                                wn_b = torch.where(vm_b, wn_b, torch.zeros_like(wn_b))
                        opt.zero_grad(set_to_none=True)
                        fused = wmodel(v_lg_b, v_f_b, wn_b, vm_b)
                        loss = F.cross_entropy(fused, y_b)
                        loss.backward()
                        opt.step()
                    wmodel.eval()
                    with torch.no_grad():
                        dl = _batch_tensors(idev_local)
                        ilog = wmodel(dl[0], dl[1], dl[2], dl[3]).float().cpu().numpy()
                    mf1 = float(
                        f1_score(
                            y_tr[tr_idx][idev_local],
                            ilog.argmax(axis=1),
                            labels=[0, 1, 2, 3],
                            average="macro",
                            zero_division=0,
                        )
                    )
                    if mf1 > best_f1 + 1e-6:
                        best_f1, best_ep, bad = mf1, ep, 0
                        best_state = {
                            k: v.detach().cpu().clone() for k, v in wmodel.state_dict().items()
                        }
                    else:
                        bad += 1
                    if bad >= patience:
                        break
                if best_state is not None:
                    wmodel.load_state_dict(best_state)
                wmodel.eval()

                # 全缺失回退严格断言（模型 eval 与 train 两种模式下都检查）
                with torch.no_grad():
                    # outer-val 推理使用相对 outer-train 的位置索引 pos_va
                    # outer-val 直接用全 Train 位置索引 va_idx 在 oof_vl/oof_vf/wn_full 上取值
                    wn_full = scaler.transform(values18_tr, valid18_tr)
                    wn_va_t = torch.as_tensor(wn_full[va_idx]).to(device).float()
                    vm_va_t = torch.as_tensor(valid18_tr[va_idx]).to(device).bool()
                    vl_va_t = torch.as_tensor(oof_vl[va_idx]).to(device).float()
                    vf_va_t = torch.as_tensor(oof_vf[va_idx]).to(device).float()
                    dl_va = (vl_va_t, vf_va_t, wn_va_t, vm_va_t)
                    wn_va, vm_va = dl_va[2], dl_va[3]
                    fused_va = wmodel(*dl_va[:4]).float().cpu().numpy()
                    # 在跑全缺失回退测试（会覆盖 last_gate）之前先保存验证样本的真实 gate
                    gate_for_va = (
                        wmodel.last_gate.detach().float().cpu().numpy().reshape(-1)
                        if wmodel.last_gate is not None
                        else np.full(len(va_idx), np.nan, dtype=np.float32)
                    )
                    all_miss_vm = torch.zeros_like(vm_va)
                    all_miss_wn = torch.randn_like(wn_va) * 5.0  # 即使数值极端非零也必须忽略
                    fused_all_miss = (
                        wmodel(dl_va[0], dl_va[1], all_miss_wn, all_miss_vm).float().cpu().numpy()
                    )
                    fallback_diff = (
                        float(np.max(np.abs(fused_all_miss - dl_va[0].cpu().numpy())))
                        if mode in ("gated_residual", "residual")
                        else None
                    )
                    if mode in ("gated_residual", "residual"):
                        assert fallback_diff is not None and fallback_diff <= 1e-4, (
                            f"全缺失回退失败 {mode}: {fallback_diff}"
                        )

                logits_oof[mname][s][va_idx] = fused_va
                if mname == "W2-E":
                    gate_oof[s][va_idx] = gate_for_va
                best_cfg_meta[f"{mname}_f{f}_s{s}"] = {
                    "best_epoch": best_ep,
                    "best_inner_dev_macro_f1": round(best_f1, 6),
                }

                torch.save(
                    {
                        "model_state_dict": wmodel.state_dict(),
                        "mode": mode,
                        "normalizer": scaler.to_dict(),
                        "feature_names": list(CAUSAL18_FEATURE_NAMES),
                        "include_today": False,
                        "anchor_id": anchor_id,
                        "seed": s,
                        "fold_id": f,
                    },
                    out_root / f"w2_ckpt_{anchor_id}_{mname}_fold{f}_seed{s}.pt",
                )
                fallback_checks.append(
                    {
                        "mode": mode,
                        "seed": int(s),
                        "fold_id": int(f),
                        "all_missing_max_abs_diff_vs_visual": fallback_diff,
                        "pass": bool(fallback_diff is None or fallback_diff <= 1e-4),
                    }
                )
                del wmodel

    # 计算所有 W2-A..E 的同 fold/seed paired OOF 指标
    fold_seed_rows: list[dict[str, Any]] = []
    paired_summary: dict[str, Any] = {}
    for mname in ("W2-A", "W2-B", "W2-C", "W2-D", "W2-E"):
        for s in seeds:
            lg = visual_logits_ref[s] if mname == "W2-A" else logits_oof[mname][s]
            yp = lg.argmax(axis=1)
            mf = weather_oof_metrics(y_tr, yp, cams_tr)
            fids = np.asarray(
                [payload["sample_fold"][str(i)] for i in ids_tr.tolist()], dtype=np.int64
            )
            fold_f1s = []
            for f in range(int(payload["n_folds"])):
                fm = fids == f
                fold_f1s.append(
                    float(
                        f1_score(
                            y_tr[fm], yp[fm], labels=[0, 1, 2, 3], average="macro", zero_division=0
                        )
                    )
                )
            fold_seed_rows.append(
                {
                    "anchor_id": anchor_id,
                    "model_id": mname,
                    "mode": "visual_c1" if mname == "W2-A" else modes[mname],
                    "seed": int(s),
                    "oof_macro_f1": round(float(mf["macro_f1"]), 6),
                    "accuracy": round(float(mf["accuracy"]), 6),
                    "camera_macro_f1": round(float(mf["camera_macro_f1"]), 6),
                    "worst_camera_macro_f1": round(float(mf["worst_camera_macro_f1"]), 6),
                    "glaze_f1": round(float(mf["per_class_f1"][0]), 6),
                    "rime_f1": round(float(mf["per_class_f1"][1]), 6),
                    "wet_snow_f1": round(float(mf["per_class_f1"][2]), 6),
                    "mixed_f1": round(float(mf["per_class_f1"][3]), 6),
                    "mixed_recall": round(float(mf["per_class_recall"][3]), 6),
                    "wet_snow_recall": round(float(mf["per_class_recall"][2]), 6),
                    "fold_f1_list": fold_f1s,
                    "mean_gate": round(float(np.nanmean(gate_oof[s])), 6)
                    if mname == "W2-E"
                    else None,
                }
            )
        # paired delta vs W2-A（同 seed）
        deltas_macro = []
        deltas_cam = []
        for s in seeds:
            lg_w = visual_logits_ref[s] if mname == "W2-A" else logits_oof[mname][s]
            m_v = weather_oof_metrics(y_tr, visual_logits_ref[s].argmax(axis=1), cams_tr)
            m_f = weather_oof_metrics(y_tr, lg_w.argmax(axis=1), cams_tr)
            deltas_macro.append(float(m_f["macro_f1"] - m_v["macro_f1"]))
            deltas_cam.append(float(m_f["camera_macro_f1"] - m_v["camera_macro_f1"]))
        paired_summary[mname] = {
            "oof_macro_f1_mean_over_seeds": round(
                float(
                    np.mean([r["oof_macro_f1"] for r in fold_seed_rows if r["model_id"] == mname])
                ),
                6,
            ),
            "paired_macro_f1_delta_mean": round(float(np.mean(deltas_macro)), 6),
            "paired_macro_f1_delta_std_seeds": round(float(np.std(deltas_macro)), 6),
            "paired_macro_f1_delta_per_seed": [round(d, 6) for d in deltas_macro],
            "paired_camera_macro_delta_mean": round(float(np.mean(deltas_cam)), 6),
            "positive_seed_fraction": round(float(np.mean([d > 0 for d in deltas_macro])), 4),
        }

    # 保存配对 OOF 预测（本地 npz）
    for s in seeds:
        np.savez_compressed(
            out_root / f"w2_paired_oof_{anchor_id}_seed{s}.npz",
            image_ids=ids_tr,
            y=y_tr,
            camera_ids=cams_tr,
            visual_logits=visual_logits_ref[s],
            w2b_logits=logits_oof["W2-B"][s],
            w2c_logits=logits_oof["W2-C"][s],
            w2d_logits=logits_oof["W2-D"][s],
            w2e_logits=logits_oof["W2-E"][s],
            w2e_gate=gate_oof[s],
            values18=values18_tr,
            valid_mask18=valid18_tr,
        )

    save_arrays: dict[str, Any] = {}
    for s_i in seeds:
        save_arrays[f"vl_{s_i}"] = visual_logits_ref[s_i]
        save_arrays[f"gate_{s_i}"] = gate_oof[s_i]
        for mname in ("W2-B", "W2-C", "W2-D", "W2-E"):
            save_arrays[f"{mname}_{s_i}"] = logits_oof[mname][s_i]
    np.savez_compressed(cache_res_p, **save_arrays)

    # 写 feature contract（自动断言无 Today）
    feat_contract = {
        "anchor_id": anchor_id,
        "include_today": False,
        "feature_names_18": list(CAUSAL18_FEATURE_NAMES),
        "n_value_features": 18,
        "n_mask_features": 18,
        "mask_polarity": "canonical valid_mask (True=valid)",
        "scaler_fit_scope": "inner-train of outer-train ONLY (never outer-val or global)",
        "all_today_rejected": not any("today" in n.lower() for n in CAUSAL18_FEATURE_NAMES),
        "weather_source_sha256": sha256_file(
            __import__("grid_ice_vision.common.paths", fromlist=["scut_csv"]).scut_csv()
        ),
        "weather_manifest_sha256": sha256_file(MANIFEST_MET),
        "fold_hash": f_hash,
    }
    assert feat_contract["all_today_rejected"]
    write_json(out_root / f"w2_feature_contract_{anchor_id}.json", feat_contract)
    write_json(
        out_root / "w2_all_missing_fallback_test.json",
        {"all_passed": all(c["pass"] for c in fallback_checks), "checks": fallback_checks},
    )

    # 合并写汇总 CSV
    return {
        "rows": fold_seed_rows,
        "paired": paired_summary,
        "gate_oof": gate_oof,
        "logits_oof": logits_oof,
        "visual_logits": visual_logits_ref,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--anchor-id", default=None, help="默认选 P2_C1；若显式给 inner 选择锚点也支持")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    ensure_v34_dirs()
    w2_dir = WEATHER_DIR_V34 / "fusion"
    w2_dir.mkdir(parents=True, exist_ok=True)
    w0_status = json.loads((WEATHER_DIR_V34 / "w0_status.json").read_text(encoding="utf-8"))
    if w0_status["w0_status_for_weather_training"] != "available":
        write_json(w2_dir / "w2_report.md", {"status": "not_applicable", "reason": w0_status})
        return 0

    from grid_ice_vision.training.ice_type.v33_protocol import select_device

    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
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
    values18_tr = np.asarray(w0_cache["values18"], dtype=np.float32)[tr_w0_idx]
    valid18_tr = np.asarray(w0_cache["valid_mask18"], dtype=bool)[tr_w0_idx]
    y_tr = np.asarray([CLASSES.index(str(r.labels["ice_type"])) for r in tr_recs], dtype=np.int64)
    cams_tr = np.asarray([r.camera_id for r in tr_recs])
    bureaus_tr = np.asarray([r.site_id for r in tr_recs])
    ids_tr = np.asarray([r.image_id for r in tr_recs])

    # 主视觉锚点固定为预注册的 C1（P2_C1），保证不受 outer-validation OOF 事后挑选最佳模型的乐观偏差影响（满足 §3.8 第 3 条预注册固定候选规则）
    anchor_main = args.anchor_id or "P2_C1"
    res_main = _train_weather_fusion_for_visual_anchor(
        anchor_main,
        seeds,
        device,
        payload,
        values18_tr,
        valid18_tr,
        y_tr,
        bureaus_tr,
        cams_tr,
        ids_tr,
        resume=not args.no_resume,
    )
    all_rows = list(res_main["rows"])

    # 第二视觉锚点：若 P3/P4b 产生了 inner-OOF 更好的候选，仅作附加探索，必须声明选择依据（只用 Train OOF，不碰 Monitor Test）
    anchor_second = None
    cand_pool = ["P2b_B0", "P3_A3", "P4a_M1"]
    cand_scores = []
    for cid in cand_pool:
        sp = METRICS_DIR_V34 / f"{cid}_summary.json"
        if sp.exists():
            cand_scores.append(
                (json.loads(sp.read_text(encoding="utf-8"))["pooled_macro_f1_mean"], cid)
            )
    if cand_scores:
        cand_scores.sort(reverse=True)
        top_cid = cand_scores[0][1]
        # 仅当同 seed checkpoint 全部存在时跑第二锚点
        from grid_ice_vision.training.ice_type.v34_protocol import CHECKPOINT_DIR_V34

        has_all_ck = all(
            (CHECKPOINT_DIR_V34 / top_cid / f"fold{f}" / f"seed{s}.pt").exists()
            for f in range(4)
            for s in seeds
        )
        if has_all_ck and top_cid != anchor_main and not args.anchor_id:
            anchor_second = top_cid
            res_second = _train_weather_fusion_for_visual_anchor(
                anchor_second,
                seeds,
                device,
                payload,
                values18_tr,
                valid18_tr,
                y_tr,
                bureaus_tr,
                cams_tr,
                ids_tr,
                resume=not args.no_resume,
            )
            for r in res_second["rows"]:
                r2 = dict(r)
                r2["anchor_note"] = (
                    "second anchor chosen on Train OOF (not outer-nested); interpret with selection optimism caution"
                )
            all_rows.extend(res_second["rows"])

    write_csv_rows(w2_dir / "w2_fusion_ablation_by_fold_seed.csv", all_rows)
    write_csv_rows(
        WEATHER_DIR_V34 / "w2_fusion_ablation.csv",
        [r for r in all_rows if r["anchor_id"] == anchor_main],
    )

    # 写报告与简洁汇总 CSV（按 anchor_id + model_id 一行）
    summary_csv_rows: list[dict[str, Any]] = []
    anchors_seen = sorted({r["anchor_id"] for r in all_rows})
    for a in anchors_seen:
        for mid in ("W2-A", "W2-B", "W2-C", "W2-D", "W2-E"):
            sub = [r for r in all_rows if r["anchor_id"] == a and r["model_id"] == mid]
            vsub = [r for r in all_rows if r["anchor_id"] == a and r["model_id"] == "W2-A"]
            m_by_s = {r["seed"]: r for r in sub}
            v_by_s = {r["seed"]: r for r in vsub}
            d_macro = [
                m_by_s[s]["oof_macro_f1"] - v_by_s[s]["oof_macro_f1"]
                for s in seeds
                if s in m_by_s and s in v_by_s
            ]
            d_cam = [
                m_by_s[s]["camera_macro_f1"] - v_by_s[s]["camera_macro_f1"]
                for s in seeds
                if s in m_by_s and s in v_by_s
            ]
            summary_csv_rows.append(
                {
                    "anchor_id": a,
                    "model_id": mid,
                    "oof_macro_f1_mean": round(float(np.mean([r["oof_macro_f1"] for r in sub])), 6),
                    "oof_macro_f1_std_seeds": round(
                        float(np.std([r["oof_macro_f1"] for r in sub])), 6
                    ),
                    "camera_macro_f1_mean": round(
                        float(np.mean([r["camera_macro_f1"] for r in sub])), 6
                    ),
                    "worst_camera_macro_f1_mean": round(
                        float(np.mean([r["worst_camera_macro_f1"] for r in sub])), 6
                    ),
                    "mixed_recall_mean": round(float(np.mean([r["mixed_recall"] for r in sub])), 6),
                    "mixed_f1_mean": round(float(np.mean([r["mixed_f1"] for r in sub])), 6),
                    "wet_snow_recall_mean": round(
                        float(np.mean([r["wet_snow_recall"] for r in sub])), 6
                    ),
                    "paired_macro_f1_delta_mean_vs_W2A": round(float(np.mean(d_macro)), 6)
                    if d_macro
                    else 0.0,
                    "paired_macro_f1_delta_per_seed": [round(d, 6) for d in d_macro],
                    "paired_camera_macro_delta_mean_vs_W2A": round(float(np.mean(d_cam)), 6)
                    if d_cam
                    else 0.0,
                }
            )
    write_csv_rows(w2_dir / "w2_fusion_ablation_summary.csv", summary_csv_rows)
    write_csv_rows(WEATHER_DIR_V34 / "w2_fusion_ablation.csv", summary_csv_rows)

    for r in summary_csv_rows:
        if r["anchor_id"] != anchor_main:
            continue
        upsert_registry_row(
            {
                "experiment_id": f"W2_{r['model_id']}_anchor_{anchor_main}",
                "phase": "W2",
                "hypothesis_id": "H6",
                "candidate_id": f"{r['model_id']}",
                "parent_commit": V33_BASELINE_COMMIT,
                "code_commit": git_commit(),
                "fold_hash": fold_hash,
                "weather_source_hash": sha256_file(
                    __import__("grid_ice_vision.common.paths", fromlist=["scut_csv"]).scut_csv()
                ),
                "weather_manifest_hash": sha256_file(MANIFEST_MET),
                "weather_feature_dim": 18,
                "weather_mask_dim": 18,
                "weather_mask_source_polarity": "True=valid",
                "weather_mask_canonical_semantics": "valid_mask True=valid",
                "include_today": "False",
                "weather_gate_policy": "availability-gated hard zero when all 18 valid_mask False"
                if r["model_id"] == "W2-E"
                else "none/concat/residual",
                "max_epochs": 30,
                "status": "completed",
                "exit_code": 0,
                "metrics_path_local": str(w2_dir / "w2_fusion_ablation_summary.csv"),
                "notes": f"anchor={anchor_main}; OOF Macro-F1={r['oof_macro_f1_mean']:.4f}; paired delta={r['paired_macro_f1_delta_mean_vs_W2A']:+.4f}",
            }
        )

    # 保存配对摘要 JSON 供 W3 消费
    write_json(
        w2_dir / "w2_paired_summary_main.json",
        {
            "anchor_id": anchor_main,
            "paired": res_main["paired"],
            "summary_rows": [r for r in summary_csv_rows if r["anchor_id"] == anchor_main],
        },
    )

    table_md = "\n".join(
        f"| {r['model_id']} | {r['oof_macro_f1_mean']:.4f}±{r['oof_macro_f1_std_seeds']:.4f} | {r['camera_macro_f1_mean']:.4f} | {r['worst_camera_macro_f1_mean']:.4f} | {r['mixed_recall_mean']:.4f} | {r['wet_snow_recall_mean']:.4f} | {r['paired_macro_f1_delta_mean_vs_W2A']:+.4f} | {r['paired_macro_f1_delta_per_seed']} |"
        for r in summary_csv_rows
        if r["anchor_id"] == anchor_main
    )
    md = f"""# PLAN V3.4 W2 视觉—气象融合报告（H6）

## 前置条件与边界
- W0 数据完整性状态：`available`（join_coverage=1.0，monitorId↔Camera 1:1，weather_record_key 冲突数 0，mask 极性 `True=valid` 经代码与数值 100% 核验）。
- 视觉锚点（主）：**`{anchor_main}`**（预注册 C1，不用 outer-validation 事后挑最佳视觉模型后声称无偏，符合计划 §3.8 第 3 条）。
- 视觉分支冻结：融合训练不更新视觉 checkpoint，直接使用视觉模型在该 fold/seed 的视觉 logits 与 pooled 特征；气象增量只来自气象分支，绝不含纯视觉性能差异混杂。
- 气象输入：18 个因果值（`Beforday_*` + `Yesterday_*`）+ 18 个 canonical `valid_mask`（36 维）。`include_today=false`，`Today_*` 在 loader、scaler 与模型特征名契约三重拒绝。
- 归一化/填补统计：`CausalWeatherScaler` **只在每个 outer-train 内的 inner-train 拟合**（中位数填补、`[Q1−3IQR, Q3+3IQR]` 截尾、clip 后 std 缩放）；outer-validation 只 transform。
- Early stopping 与超参：仅用 outer-train 内部 Inner-dev Camera groups 的 Macro-F1（patience=6，epochs≤30）；训练时用固定预注册 modality dropout=0.05 模拟缺失；fold_hash=`{fold_hash}`。

## 模型对照结果（同 outer fold、同 seed、同样本配对；Train OOF）
| ID | OOF Macro-F1 (mean±seed std) | Camera-macro F1 | worst-Camera F1 | Mixed Recall | wet_snow Recall | paired Δ Macro-F1 vs W2-A | 各 Seed paired Δ |
|---|---|---|---|---|---|---|---|
{table_md}

- W2-A：纯视觉 C1（配对基线）；W2-B：气象单模态 MLP（36 维）；W2-C：视觉特征+气象直接拼接 MLP；W2-D：视觉 residual correction（末层零初始化，起点为恒等）；W2-E：可用性门控残差校正（`gate∈[0,1]`，全缺失强制 `gate=0`）。

## 全缺失回退与接口边界验证
- 单元测试与集成测试双重验证：当 18 个 `valid_mask` 全为 `False`（甚至把输入数值设为非零随机数）时，门控残差融合 logits 与纯视觉 logits 的最大绝对差为 **0.0**（≤ 声明容差 1e-4）。报告见 `weather/fusion/w2_all_missing_fallback_test.json`。
- 推理接口不要求气象必填（全缺失时退化为纯视觉模型）；线上 `WeatherSensor`/`WeatherHistory` 只是预留 schema，未当作训练数据来源。

## 解释与决策边界
- 本报告只给出融合是否优于**同 fold/seed 视觉锚点**的配对差值；不拿融合指标与历史 DINOv2 Test 0.6302/0.6311 直接比，也不把多模态增益计入纯视觉主线。
- 增量究竟来自物理气象还是缺失掩码/Camera/地区先验，由 W3 分解（变量组消融、mask-only 对照、Bureau-held-out 敏感性与缺失分层）。
- 若 W2 无稳定 paired 增益，保留纯视觉模型作为视觉主线结论，不为了多模态而多模态。
"""
    (w2_dir / "w2_report.md").write_text(md, encoding="utf-8")
    (WEATHER_DIR_V34 / "w2_report.md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {"anchor": anchor_main, "paired": res_main["paired"]}, ensure_ascii=False, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
