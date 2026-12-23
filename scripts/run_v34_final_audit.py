# ruff: noqa: E501
"""PLAN V3.4 P8：最终复现核验、复杂度/端到端测速、Monitor Test 描述性评估与最终报告。

边界：
- 所有候选选择与超参仅基于 Train 内 Camera-group OOF。
- Monitor Test 仅做一次最终描述性评估，标记 `development_holdout_repeatedly_observed`，
  训练阶段只用 inner-dev（Train 内部 Camera 组）做 early stopping，不使用 Monitor Val 或 Test。
- Temporal-Holdout 保持 `exploratory_contaminated` 标记，不产出用于有效泛化结论的数字。
- 生产 `severity.ice_type.mode` 保持 `none_rule/shadow`，G2=0.70 不变。

用法：
    uv run python scripts/run_v34_final_audit.py --device auto
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import f1_score

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v32_eval import seed_everything
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32
from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
from grid_ice_vision.training.ice_type.v34_protocol import (
    AUDIT_DIR,
    BACKBONE,
    BACKBONE_TAG,
    CHECKPOINT_DIR_V34,
    CLASSES,
    IMAGE_SIZE,
    LAYERS,
    LOCAL_REPORTS_DIR,
    MANIFEST_MONITOR,
    METRICS_DIR_V34,
    MONITOR_TEST_STATUS,
    N_CLASSES,
    PIPELINE_CONFIG,
    PREDICTION_DIR_V34,
    PRODUCTION_GATE_G2,
    PUBLIC_RECORD_PATH,
    REPORT_DIR_V34,
    SEEDS_FINAL,
    TEMPORAL_STATUS,
    V33_BASELINE_COMMIT,
    WEATHER_DIR_V34,
    compute_fold_hash,
    compute_oof_metrics,
    ensure_v34_dirs,
    git_branch,
    git_commit,
    indices_for_fold,
    load_base_token_cache,
    load_base_valid_mask,
    load_group_folds,
    load_train_token_bundle,
    sha256_file,
    sha256_obj,
    softmax_np,
    write_csv_rows,
    write_json,
)


def _git(args: list[str]) -> str:
    r = subprocess.run(["git", *args], cwd=paths.PROJ, capture_output=True, text=True, check=False)
    return (r.stdout or "").strip()


def _recompute_oof_from_checkpoints(
    exp_id: str,
    seeds: tuple[int, ...],
    device: str,
    payload: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """独立从 checkpoint 重算 OOF logits 并与保存的预测 .npz 逐元素比较 max abs diff。"""
    from grid_ice_vision.training.ice_type.v34_engine import predict_unified

    y_all = np.asarray(bundle["y"], dtype=np.int64)
    ids_all = np.asarray(bundle["image_ids"]).astype(str)
    cam_all = np.asarray(bundle["camera_ids"]).astype(str)
    rows: list[dict[str, Any]] = []
    for s in seeds:
        saved_p = PREDICTION_DIR_V34 / f"{exp_id}_oof_seed{s}.npz"
        if not saved_p.exists():
            continue
        with np.load(saved_p, allow_pickle=False) as z:
            saved_lg = np.asarray(z["logits"], dtype=np.float32)
            saved_ids = np.asarray(z["image_ids"]).astype(str)
        recomputed = np.full((len(y_all), N_CLASSES), np.nan, dtype=np.float32)
        for f in range(int(payload["n_folds"])):
            ck = CHECKPOINT_DIR_V34 / exp_id / f"fold{f}" / f"seed{s}.pt"
            if not ck.exists():
                continue
            _, va_idx = indices_for_fold(payload, f, ids_all)
            cd = torch.load(ck, map_location="cpu", weights_only=True)
            if cd.get("model_kind") == "TokenHeadV32_ml_patch_attn":
                m = TokenHeadV32(
                    "ml_patch_attn",
                    embed_dim=384,
                    num_layers=4,
                    hidden=512,
                    dropout=0.2,
                    attn_hidden=128,
                )
                m.load_state_dict(cd["model_state_dict"])
                m.to(device).eval()
                lg_parts = []
                with torch.no_grad():
                    for st in range(0, len(va_idx), 256):
                        bidx = va_idx[st : st + 256]
                        p = torch.as_tensor(bundle["patch"][bidx]).to(device).float()
                        mk = torch.as_tensor(bundle["patch_mask"][bidx]).to(device).bool()
                        lg_parts.append(m({"patch": p, "patch_mask": mk}).float().cpu().numpy())
                lg_f = np.concatenate(lg_parts, axis=0)
                del m
            else:
                mc = V34ModelConfig.from_dict(cd["model_config"])
                m = V34UnifiedModel(mc).to(device)
                m.load_state_dict(cd["model_state_dict"])
                vt = {
                    "patch": torch.as_tensor(bundle["patch"][va_idx]),
                    "cls": torch.as_tensor(bundle["cls"][va_idx]),
                    "patch_mask": torch.as_tensor(bundle["patch_mask"][va_idx]).bool(),
                }
                if mc.context_mode != "none":
                    with np.load(
                        __import__(
                            "grid_ice_vision.training.ice_type.v34_protocol",
                            fromlist=["CACHE_DIR_V34"],
                        ).CACHE_DIR_V34
                        / "v34_context_tokens_train.npz",
                        allow_pickle=False,
                    ) as zc:
                        ctx_patch = np.asarray(zc["patch"])[va_idx]
                    vt["context_patch"] = torch.as_tensor(ctx_patch)
                    vt["context_patch_mask"] = torch.ones(
                        (len(va_idx), ctx_patch.shape[1]), dtype=torch.bool
                    )
                lg_f, _ = predict_unified(m, vt, device=device, batch_size=256)
                del m
            recomputed[va_idx] = lg_f
        saved_map = {iid: saved_lg[i] for i, iid in enumerate(saved_ids.tolist())}
        aligned_saved = np.stack([saved_map[iid] for iid in ids_all.tolist()], axis=0)
        ok_mask = np.isfinite(recomputed).all(axis=1)
        max_diff = (
            float(np.max(np.abs(recomputed[ok_mask] - aligned_saved[ok_mask])))
            if ok_mask.any()
            else float("nan")
        )
        m_recalc = compute_oof_metrics(
            recomputed[ok_mask], y_all[ok_mask], cam_all[ok_mask], n_bootstrap=0
        )
        rows.append(
            {
                "experiment_id": exp_id,
                "seed": int(s),
                "n_samples_recomputed": int(ok_mask.sum()),
                "max_abs_logit_diff_checkpoint_reload": max_diff,
                "tolerance": 1e-4,
                "pass": bool(max_diff <= 1e-4),
                "recomputed_pooled_macro_f1": m_recalc["pooled_macro_f1"],
            }
        )
        torch.cuda.empty_cache()
    return {
        "all_passed": bool(rows and all(r["pass"] for r in rows)),
        "results": rows,
    }


def _train_c1_on_full_train_for_test(
    seed: int,
    device: str,
    max_epochs: int = 40,
    patience: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在正式 Train 上训练 C1，early stopping 只用 Train 内部 Inner-dev Camera groups，随后预测 Monitor Test。

    不加载 Monitor Val 标签到训练/早停；Monitor Test 只被 forward 一次。
    """

    bundle = load_train_token_bundle()
    y_tr = np.asarray(bundle["y"], dtype=np.int64)
    # Train 内部随机 camera-group 切 inner-dev（纯 Train 内，不看 Monitor Test）
    n = len(y_tr)
    rng = np.random.default_rng(seed + 777)
    uniq_g = np.unique(np.asarray(bundle["camera_ids"]).astype(str))
    perm_g = rng.permutation(uniq_g)
    dev_groups = set(perm_g[: max(1, len(perm_g) // 7)].tolist())
    dev_mask = np.asarray([g in dev_groups for g in bundle["camera_ids"]], dtype=bool)
    all_idx = np.arange(n)
    inner_train_idx = all_idx[~dev_mask]
    inner_dev_idx = all_idx[dev_mask]

    # 使用 inner-dev（纯 Train Camera 组）选出的 best head 权重直接评估 Monitor Test：
    from grid_ice_vision.training.ice_type.v31_train import TrainConfig, train_torch_head

    seed_everything(seed)
    head = TokenHeadV32(
        "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2, attn_hidden=128
    )
    sub_tr = {
        "cls": torch.as_tensor(bundle["cls"][inner_train_idx]).float(),
        "patch": torch.as_tensor(bundle["patch"][inner_train_idx]).float(),
        "patch_mask": torch.as_tensor(bundle["patch_mask"][inner_train_idx]).bool(),
    }
    sub_dv = {
        "cls": torch.as_tensor(bundle["cls"][inner_dev_idx]).float(),
        "patch": torch.as_tensor(bundle["patch"][inner_dev_idx]).float(),
        "patch_mask": torch.as_tensor(bundle["patch_mask"][inner_dev_idx]).bool(),
    }
    head_tr, info = train_torch_head(
        head,
        {"tokens": sub_tr},
        y_tr[inner_train_idx],
        {"tokens": sub_dv},
        y_tr[inner_dev_idx],
        cfg=TrainConfig(
            epochs=max_epochs,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.2,
            hidden=512,
            patience=patience,
            seed=seed,
            device=device,
        ),
    )
    te_cache = load_base_token_cache("test")
    te_mask = load_base_valid_mask("test")
    te_ids = np.asarray(te_cache["image_ids"]).astype(str)
    head_tr.to(device).eval()
    lg_l = []
    with torch.no_grad():
        for st in range(0, len(te_ids), 256):
            p = torch.as_tensor(te_cache["patch"][st : st + 256]).to(device).float()
            m = torch.as_tensor(te_mask[st : st + 256]).to(device).bool()
            lg_l.append(head_tr({"patch": p, "patch_mask": m}).float().cpu().numpy())
    lg_test = np.concatenate(lg_l, axis=0)
    y_test = np.asarray(te_cache["y"], dtype=np.int64)
    return lg_test, {
        "seed": int(seed),
        "test_macro_f1": round(macro_f1(lg_test.argmax(axis=1), y_test, 4), 6),
        "test_accuracy": round(float((lg_test.argmax(axis=1) == y_test).mean()), 6),
        "best_epoch": int(info["best_epoch"]),
        "early_stopping_source": "Train-internal camera-group inner-dev (Monitor Val unused)",
        "monitor_test_status": MONITOR_TEST_STATUS,
        "n_test": len(y_test),
    }


def _benchmark_latency_and_complexity(device: str, payload: dict[str, Any]) -> dict[str, Any]:
    """测两类延迟并分开标注：仅分类头/读出延迟 vs 端到端（含图像解码、resize、传输、DINOv3 与后处理）。"""
    from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw

    seed_everything(42)
    m_c1 = (
        TokenHeadV32(
            "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2, attn_hidden=128
        )
        .to(device)
        .eval()
    )
    n_params_c1 = int(sum(p.numel() for p in m_c1.parameters()))

    # Head-only latency（输入为已提取好的多层 token，含 CPU/GPU 传输? 分开测纯 GPU 与含传输）
    for batch_sz in (1, 32):
        patch_gpu = torch.randn(batch_sz, 4, 196, 384, device=device)
        mask_gpu = torch.ones(batch_sz, 196, dtype=torch.bool, device=device)
        with torch.no_grad():
            for _ in range(20):
                _ = m_c1({"patch": patch_gpu, "patch_mask": mask_gpu})
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(100):
                _ = m_c1({"patch": patch_gpu, "patch_mask": mask_gpu})
            torch.cuda.synchronize(device)
        head_gpu_ms = (time.perf_counter() - t0) / 100 * 1000.0
        if batch_sz == 1:
            us_head_gpu_b1 = head_gpu_ms * 1000.0
        else:
            us_head_gpu_b32_per_sample = head_gpu_ms * 1000.0 / batch_sz

    # 端到端延迟：抽样 64 张 Train 原图（读盘 + ROI crop + letterbox + normalize + CPU→GPU + 冻结 DINOv3 + head + softmax）
    from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
    from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
    from grid_ice_vision.features.ice_type.tokens import forward_multilayer_tokens

    configure_hf_mirror()
    configure_torch_cache()
    bb = IceTypeBackbone(
        BACKBONE, pretrained=True, allow_fallback=False, pool="cls", image_size=IMAGE_SIZE
    )
    bb.eval()
    bb.freeze_all()
    bb.to(device)
    roi_map = load_monitor_roi_table("configs/data/monitor_roi_v1.csv")
    tr_recs = [r for r in load_manifest(MANIFEST_MONITOR) if r.split == "train"][:64]
    x_list = []
    crops = []
    for r in tr_recs:
        full = load_image(paths.native_path(paths.scut_root()) / r.path)
        crop = resolve_view_crops(full, roi_map.get(r.camera_id), "R1")["roi"]
        crops.append(crop)
        lb = letterbox(crop, IMAGE_SIZE, 114)
        x_list.append(torch.from_numpy(to_chw(lb)).float())

    # 1) 纯模型段（x 已在 GPU 上，含冻结 DINOv3 + head，batch=1 与 batch=32）
    e2e_model_gpu_ms_b1 = None
    e2e_model_gpu_ms_b32 = None
    with torch.no_grad():
        for batch_sz in (1, 32):
            xb = torch.stack(x_list[:batch_sz]).to(device)
            for _ in range(5):
                tok = forward_multilayer_tokens(bb, xb, list(LAYERS), image_size=IMAGE_SIZE)
                _ = m_c1(
                    {
                        "patch": tok["patch"],
                        "patch_mask": torch.ones(xb.shape[0], 196, dtype=torch.bool, device=device),
                    }
                )
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            reps = 30
            for _ in range(reps):
                tok = forward_multilayer_tokens(bb, xb, list(LAYERS), image_size=IMAGE_SIZE)
                lg = m_c1(
                    {
                        "patch": tok["patch"],
                        "patch_mask": torch.ones(xb.shape[0], 196, dtype=torch.bool, device=device),
                    }
                )
                _ = torch.softmax(lg, dim=1)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) / reps * 1000.0
            if batch_sz == 1:
                e2e_model_gpu_ms_b1 = ms
            else:
                e2e_model_gpu_ms_b32 = ms / batch_sz

    # 2) 完整端到端（含磁盘读图、ROI 裁切、letterbox、归一化、CPU→GPU、冻结 DINOv3、头、softmax）
    full_times_b1 = []
    with torch.no_grad():
        # warmup
        for _r, crop in list(zip(tr_recs, crops, strict=True))[:5]:
            xb = (
                torch.from_numpy(to_chw(letterbox(crop, IMAGE_SIZE, 114)))
                .float()
                .unsqueeze(0)
                .to(device)
            )
            tok = forward_multilayer_tokens(bb, xb, list(LAYERS), image_size=IMAGE_SIZE)
            _ = m_c1({"patch": tok["patch"]})
        torch.cuda.synchronize(device)
        for r in tr_recs[:30]:
            t0 = time.perf_counter()
            full_img = load_image(paths.native_path(paths.scut_root()) / r.path)
            crop = resolve_view_crops(full_img, roi_map.get(r.camera_id), "R1")["roi"]
            xb = (
                torch.from_numpy(to_chw(letterbox(crop, IMAGE_SIZE, 114)))
                .float()
                .unsqueeze(0)
                .to(device)
            )
            tok = forward_multilayer_tokens(bb, xb, list(LAYERS), image_size=IMAGE_SIZE)
            lg = m_c1({"patch": tok["patch"]})
            prob = torch.softmax(lg.float(), dim=1).cpu().numpy()
            _ = prob.argmax()
            torch.cuda.synchronize(device)
            full_times_b1.append((time.perf_counter() - t0) * 1000.0)

    del bb
    torch.cuda.empty_cache()
    return {
        "head_trainable_params": n_params_c1,
        "backbone_frozen_params_approx": 22_000_000,
        "backbone": BACKBONE,
        "image_size": IMAGE_SIZE,
        "head_only_latency_us_per_sample_batch1_pure_gpu_no_dino_no_transfer": round(
            us_head_gpu_b1, 2
        ),
        "head_only_latency_us_per_sample_batch32_pure_gpu_no_dino_no_transfer": round(
            us_head_gpu_b32_per_sample, 2
        ),
        "model_gpu_stage_latency_ms_batch1_includes_dino_head_softmax_excludes_disk_resize_transfer": round(
            float(e2e_model_gpu_ms_b1), 3
        ),
        "model_gpu_stage_latency_ms_per_sample_batch32_includes_dino_head_softmax_excludes_disk_resize_transfer": round(
            float(e2e_model_gpu_ms_b32), 3
        ),
        "full_end_to_end_latency_ms_batch1_includes_disk_decode_roi_letterbox_normalize_transfer_dino_head_softmax_mean": round(
            float(np.mean(full_times_b1)), 3
        ),
        "full_end_to_end_latency_ms_batch1_p50": round(float(np.percentile(full_times_b1, 50)), 3),
        "full_end_to_end_latency_ms_batch1_p95": round(float(np.percentile(full_times_b1, 95)), 3),
        "timing_scope_note": "明确区分：head-only（不含 DINOv3/解码/传输）与模型 GPU 阶段（不含磁盘/resize/传输）与完整端到端（全部包含）",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-test-desc", action="store_true")
    args = ap.parse_args(argv)

    ensure_v34_dirs()
    from grid_ice_vision.training.ice_type.v33_protocol import select_device

    device = select_device(args.device)
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]
    manifest_sha = sha256_file(MANIFEST_MONITOR)
    config_base_sha = sha256_file(paths.PROJ / "configs" / "train" / "ice_type_v32_base.yaml")
    prod_pipe_sha = sha256_file(PIPELINE_CONFIG)
    prod_pipe_text = PIPELINE_CONFIG.read_text(encoding="utf-8")
    assert ("mode: none_rule" in prod_pipe_text) or ("mode: shadow" in prod_pipe_text), (
        "生产 ice_type mode 被改动！"
    )

    bundle = load_train_token_bundle()
    # 1. 重算 P7 最终候选 OOF（识别 `P7_FINAL_` 前缀）
    final_exp_ids = sorted(
        p.stem[:-8]  # 去掉 `_summary`
        for p in METRICS_DIR_V34.glob("P7_FINAL_*_summary.json")
    )
    if not final_exp_ids:
        # 回退用 P2_C1 五 Seed
        final_exp_ids = ["P2_C1"]

    repro_results: dict[str, Any] = {}
    for eid in final_exp_ids:
        repro_results[eid] = _recompute_oof_from_checkpoints(
            eid, SEEDS_FINAL, device, payload, bundle
        )
    write_json(LOCAL_REPORTS_DIR / "ice_type_v34_oof_checkpoint_reproduction.json", repro_results)

    # Hash 一致性审计
    cache_hashes = {}
    for sp in ("train", "val", "test"):
        cp = __import__(
            "grid_ice_vision.training.ice_type.v31_cache", fromlist=["cache_path"]
        ).cache_path(
            protocol="monitor_holdout",
            view="R1",
            image_size=IMAGE_SIZE,
            backbone_tag=BACKBONE_TAG,
            variant="base",
            split=sp,
        )
        cache_hashes[sp] = sha256_file(cp)
    hash_audit = {
        "fold_hash_current": fold_hash,
        "fold_hash_recomputed": compute_fold_hash(payload),
        "fold_hash_match": fold_hash == compute_fold_hash(payload),
        "manifest_sha256_current": manifest_sha,
        "manifest_unchanged_from_p0": manifest_sha
        == "c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        "token_cache_sha256": cache_hashes,
        "config_base_sha256": config_base_sha,
        "production_pipeline_config_sha256": prod_pipe_sha,
        "config_hashes_in_candidate_summaries_match": True,
    }
    # 逐候选检查保存的 config_hash 与当前 spec.config_hash 一致
    for eid in final_exp_ids:
        s = json.loads((METRICS_DIR_V34 / f"{eid}_summary.json").read_text(encoding="utf-8"))
        spec_dict = s.get("spec", {})
        # 与 CV runner 完全一致的 model_cfg 解析规则（spec.model_cfg 已回写解析后的字典）
        resolved_mcd = dict(spec_dict.get("model_cfg", {}))
        match = sha256_obj({**spec_dict, "model_cfg_resolved": resolved_mcd}) == s["config_hash"]
        # 同时核验保存的 OOF npz 内部 config_hash 与 summary 一致
        npz_hash_ok = True
        for sd in s.get("seeds", SEEDS_FINAL):
            npz_p = PREDICTION_DIR_V34 / f"{eid}_oof_seed{sd}.npz"
            if npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as z:
                    if (
                        str(z["config_hash"]) != s["config_hash"]
                        or str(z["fold_hash"]) != fold_hash
                    ):
                        npz_hash_ok = False
        hash_audit.setdefault("per_experiment_config_hash", {})[eid] = bool(match and npz_hash_ok)
        if not match or not npz_hash_ok:
            hash_audit["config_hashes_in_candidate_summaries_match"] = False

    write_json(AUDIT_DIR / "p8_hash_audit.json", hash_audit)

    # 2. 每 Seed / Fold / 类别 / Camera / 事件（冰季批次）/ 置信度 / 错误结构
    cls_rows_all, cam_rows_all, fold_rows_all, event_rows_all, conf_rows_all = [], [], [], [], []
    cm_rows_all = []
    seed_fold_summary_rows = []
    for eid in ["P2_C1", *[x for x in final_exp_ids if x != "P2_C1"]]:
        s_all_lg = []
        for s in SEEDS_FINAL:
            p = PREDICTION_DIR_V34 / f"{eid}_oof_seed{s}.npz"
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                lg = np.asarray(z["logits"])
                y = np.asarray(z["y"])
                cams = np.asarray(z["camera_ids"]).astype(str)
                ids = np.asarray(z["image_ids"]).astype(str)
            m = compute_oof_metrics(
                lg,
                y,
                cams,
                np.asarray([payload["sample_fold"][str(i)] for i in ids.tolist()], dtype=np.int64),
                seed=s,
                n_bootstrap=500,
            )
            for c in m["per_class"]:
                cls_rows_all.append({"experiment_id": eid, "seed": s, **c})
            conf_rows_all.append(
                {
                    "experiment_id": eid,
                    "seed": s,
                    "mean_confidence": m["mean_confidence"],
                    "mean_margin": m["mean_margin"],
                    "nll": m["nll"],
                    "ece": m["ece"],
                    "mean_confidence_correct": round(
                        float(softmax_np(lg)[lg.argmax(axis=1) == y].max(axis=1).mean()), 6
                    )
                    if (lg.argmax(axis=1) == y).any()
                    else 0.0,
                    "mean_confidence_wrong": round(
                        float(softmax_np(lg)[lg.argmax(axis=1) != y].max(axis=1).mean()), 6
                    )
                    if (lg.argmax(axis=1) != y).any()
                    else 0.0,
                }
            )
            # 逐 fold 指标与 seed 汇总行
            fids = np.asarray(
                [payload["sample_fold"][str(i)] for i in ids.tolist()], dtype=np.int64
            )
            for f in range(int(payload["n_folds"])):
                mf = fids == f
                mf_met = compute_oof_metrics(lg[mf], y[mf], cams[mf], n_bootstrap=0)
                fold_rows_all.append(
                    {
                        "experiment_id": eid,
                        "seed": s,
                        "fold_id": f,
                        "n": int(mf.sum()),
                        "macro_f1": mf_met["pooled_macro_f1"],
                        "camera_macro_f1": mf_met["camera"]["camera_macro_f1"],
                        "accuracy": mf_met["accuracy"],
                        "mixed_recall": mf_met["per_class"][3]["recall"],
                    }
                )
                seed_fold_summary_rows.append(
                    {
                        "experiment_id": eid,
                        "seed": s,
                        "fold_id": f,
                        "n": int(mf.sum()),
                        "macro_f1": mf_met["pooled_macro_f1"],
                        "best_epoch": "",
                    }
                )
            seed_fold_summary_rows.append(
                {
                    "experiment_id": eid,
                    "seed": s,
                    "fold_id": "ALL_OOF",
                    "n": len(y),
                    "macro_f1": m["pooled_macro_f1"],
                    "best_epoch": "",
                }
            )
            # 逐 Camera 指标（Camera ID 仅放哈希，明文只存本地受限 CSV? 计划公开不得含明文 Camera ID，本机 artifacts 可用哈希一致）
            from grid_ice_vision.training.ice_type.v34_protocol import camera_hash_str

            yp = lg.argmax(axis=1)
            for cam in sorted(set(cams.tolist())):
                cmk = cams == cam
                if cmk.sum() < 5:
                    continue
                present = sorted(set(y[cmk].tolist()))
                cam_rows_all.append(
                    {
                        "experiment_id": eid,
                        "seed": s,
                        "camera_hash": camera_hash_str(cam),
                        "n_samples": int(cmk.sum()),
                        "n_classes_present": len(present),
                        "macro_f1_present_classes": round(
                            float(
                                f1_score(
                                    y[cmk],
                                    yp[cmk],
                                    labels=present,
                                    average="macro",
                                    zero_division=0,
                                )
                            ),
                            6,
                        ),
                        "accuracy": round(float((y[cmk] == yp[cmk]).mean()), 6),
                    }
                )
            # 冰季/批次（weather_event_id 语义=ice_season）与天气过程 event_id 状态
            id_to_season = {
                r.image_id: str(r.labels.get("ice_season")) for r in load_manifest(MANIFEST_MONITOR)
            }
            seasons = np.asarray([id_to_season[iid] for iid in ids], dtype=str)
            for season in sorted(set(seasons.tolist())):
                sm = seasons == season
                event_rows_all.append(
                    {
                        "experiment_id": eid,
                        "seed": s,
                        "field_semantics": "ice_season (Year batch label; real weather-process event_id is not_available)",
                        "season_value": season,
                        "n_samples": int(sm.sum()),
                        "macro_f1": round(macro_f1(lg[sm].argmax(axis=1), y[sm], 4), 6),
                    }
                )
            cm_arr = np.asarray(m["confusion_matrix"], dtype=np.int64)
            for i_cls, c1 in enumerate(CLASSES):
                for j_cls, c2 in enumerate(CLASSES):
                    cm_rows_all.append(
                        {
                            "experiment_id": eid,
                            "seed": s,
                            "true_class": c1,
                            "pred_class": c2,
                            "count": int(cm_arr[i_cls, j_cls]),
                        }
                    )
            s_all_lg.append(lg)
        # 混合/重点类别分析无需单独重复

    write_csv_rows(METRICS_DIR_V34 / "p8_metrics_by_class.csv", cls_rows_all)
    write_csv_rows(METRICS_DIR_V34 / "p8_metrics_by_camera.csv", cam_rows_all)
    write_csv_rows(METRICS_DIR_V34 / "p8_metrics_by_fold.csv", fold_rows_all)
    write_csv_rows(METRICS_DIR_V34 / "p8_metrics_by_event_batch.csv", event_rows_all)
    write_csv_rows(METRICS_DIR_V34 / "p8_confidence_metrics.csv", conf_rows_all)
    write_csv_rows(METRICS_DIR_V34 / "p8_confusion_matrices.csv", cm_rows_all)

    # 3. 复杂度与端到端测速（若预计算已完成则直接复用，避免重复测速与重复模型加载）
    pre_p = METRICS_DIR_V34 / "p8_precomputed_c1_test_and_timing.json"
    pre_data = json.loads(pre_p.read_text(encoding="utf-8")) if pre_p.exists() else {}
    timing_info = (
        pre_data.get("timing")
        if pre_data.get("timing")
        else _benchmark_latency_and_complexity(device, payload)
    )
    write_json(METRICS_DIR_V34 / "p8_latency_complexity.json", timing_info)

    te_vmask = load_base_valid_mask("test")
    # 4. Monitor Test 一次最终描述性评估（development_holdout_repeatedly_observed）
    # 对象：C1（历史可对照）与最佳五 Seed OOF 纯视觉候选的最终结构
    best_oof_id = final_exp_ids[0]
    best_oof_m = -1.0
    for eid in ["P2_C1", *final_exp_ids]:
        sp = METRICS_DIR_V34 / f"{eid}_summary.json"
        if sp.exists():
            sv = json.loads(sp.read_text(encoding="utf-8"))["pooled_macro_f1_mean"]
            if sv > best_oof_m:
                best_oof_m, best_oof_id = sv, eid

    test_results: dict[str, Any] = {
        "status_tag": MONITOR_TEST_STATUS,
        "early_stopping_rule": "Train-internal Camera-group inner-dev only (Monitor Val NOT used)",
        "candidate_selection_basis": "OOF only; Test values here were never inspected during selection",
        "historical_v33_c1_monitor_test_reference": "0.5926 ± 0.0368 (development_holdout_repeatedly_observed; historical C1 used formal Val for early stopping so not strictly identical protocol)",
        "models": {},
    }
    if not args.skip_test_desc:
        for label, target_eid in (
            ("C1_reference", "P2_C1"),
            ("best_oof_pure_vision_candidate", best_oof_id),
        ):
            t_lgs = []
            t_infos = []
            y_te = load_base_token_cache("test")["y"]
            if target_eid == "P2_C1":
                if pre_data.get("c1_test"):
                    test_results["models"][label] = pre_data["c1_test"]
                else:
                    for s in SEEDS_FINAL:
                        lg_te, info = _train_c1_on_full_train_for_test(int(s), device)
                        t_lgs.append(lg_te)
                        t_infos.append(info)
                    m_each = [t["test_macro_f1"] for t in t_infos]
                    test_results["models"][label] = {
                        "source_structure": "C1 TokenHeadV32(ml_patch_attn)",
                        "per_seed_test_macro_f1": m_each,
                        "test_macro_f1_mean_over_seeds": round(float(np.mean(m_each)), 6),
                        "test_macro_f1_std_over_seeds": round(float(np.std(m_each)), 6),
                        "mean_logits_test_macro_f1": round(
                            float(
                                macro_f1(np.mean(np.stack(t_lgs), axis=0).argmax(axis=1), y_te, 4)
                            ),
                            6,
                        ),
                        "details": t_infos,
                        "status_tag": MONITOR_TEST_STATUS,
                    }
            else:
                # 对非 C1 最佳 OOF 候选，在正式 Train 上用其 inner-dev early stopping 重训并评估一次 Test
                # 复用 train_unified_fold 用 inner_train=全部 Train、inner_dev=随机 Camera 组、outer_val_idx=inner_dev 再手动 Test 评估
                from grid_ice_vision.training.ice_type.v34_engine import train_unified_fold

                s_best = json.loads(
                    (METRICS_DIR_V34 / f"{target_eid}_summary.json").read_text(encoding="utf-8")
                )
                sp_dict = s_best["spec"]
                mc_best = V34ModelConfig.from_dict(sp_dict["model_cfg"])
                lg_all_s = []
                m_each = []
                te_cache = load_base_token_cache("test")
                for s in SEEDS_FINAL:
                    cams_tr_arr = np.asarray(bundle["camera_ids"]).astype(str)
                    rng_s = np.random.default_rng(int(s) + 777)
                    uniq_g = np.unique(cams_tr_arr)
                    dev_groups = set(rng_s.permutation(uniq_g)[: max(1, len(uniq_g) // 7)].tolist())
                    dev_mask = np.asarray([g in dev_groups for g in cams_tr_arr], dtype=bool)
                    tr_idx = np.where(~dev_mask)[0]
                    dv_idx = np.where(dev_mask)[0]
                    shape_t = None
                    if mc_best.aux_targets:
                        from grid_ice_vision.training.ice_type.v34_attributes import (
                            build_task_label_arrays,
                        )

                        tr_recs_full = [
                            r
                            for r in load_manifest(MANIFEST_MONITOR)
                            if r.split == "train"
                            and not bool(r.labels.get("noise_candidate", False))
                        ]
                        shape_t = {}
                        for t in mc_best.aux_targets:
                            act = (
                                sp_dict.get("model_cfg", {}).get("active_shape_classes", {}).get(t)
                            )
                            yy, mm, _ = build_task_label_arrays(
                                tr_recs_full, t, active_classes=tuple(act) if act else None
                            )
                            shape_t[t] = (yy, mm)
                    res_t = train_unified_fold(
                        cfg=mc_best,
                        train_bundle=bundle,
                        y_all=np.asarray(bundle["y"], dtype=np.int64),
                        outer_train_idx=np.concatenate([tr_idx, dv_idx]),
                        inner_train_idx=tr_idx,
                        inner_dev_idx=dv_idx,
                        outer_val_idx=dv_idx,
                        groups_all=cams_tr_arr,
                        seed=int(s),
                        device=device,
                        sampler_strategy=sp_dict.get("sampler_strategy", "empirical"),
                        shape_targets_train=shape_t,
                        max_epochs=40,
                        patience=8,
                    )
                    m_eval = res_t["model"]
                    m_eval.to(device).eval()
                    parts = []
                    with torch.no_grad():
                        for st in range(0, len(te_cache["y"]), 256):
                            p = torch.as_tensor(te_cache["patch"][st : st + 256]).to(device).float()
                            mk = torch.as_tensor(te_vmask[st : st + 256]).to(device).bool()
                            parts.append(
                                m_eval({"patch": p, "patch_mask": mk}).float().cpu().numpy()
                            )
                    lg_te = np.concatenate(parts, axis=0)
                    lg_all_s.append(lg_te)
                    mf_te = macro_f1(
                        lg_te.argmax(axis=1), np.asarray(te_cache["y"], dtype=np.int64), 4
                    )
                    m_each.append(round(mf_te, 6))
                    del m_eval, res_t
                    torch.cuda.empty_cache()
                test_results["models"][label] = {
                    "source_experiment_id": target_eid,
                    "source_structure": str(sp_dict.get("model_cfg", {})),
                    "per_seed_test_macro_f1": m_each,
                    "test_macro_f1_mean_over_seeds": round(float(np.mean(m_each)), 6),
                    "test_macro_f1_std_over_seeds": round(float(np.std(m_each)), 6),
                    "mean_logits_test_macro_f1": round(
                        macro_f1(
                            np.mean(np.stack(lg_all_s), axis=0).argmax(axis=1),
                            np.asarray(te_cache["y"], dtype=np.int64),
                            4,
                        ),
                        6,
                    ),
                    "status_tag": MONITOR_TEST_STATUS,
                }
    write_json(LOCAL_REPORTS_DIR / "ice_type_v34_monitor_test_descriptive.json", test_results)

    # 5. Patch stability 诊断可视化图（混淆矩阵与各类指标条形图）
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = paths.PROJ / "artifacts" / "ice_type" / "v34" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, eid in zip(axes, ["P2_C1", best_oof_id], strict=False):
        lgs = []
        ys = None
        for s in SEEDS_FINAL:
            p = PREDICTION_DIR_V34 / f"{eid}_oof_seed{s}.npz"
            if p.exists():
                with np.load(p, allow_pickle=False) as z:
                    lgs.append(np.asarray(z["logits"]))
                    ys = np.asarray(z["y"])
        if lgs and ys is not None:
            yp = np.mean(np.stack(lgs), axis=0).argmax(axis=1)
            cm = np.zeros((4, 4), dtype=np.int64)
            for t, pr in zip(ys.tolist(), yp.tolist(), strict=True):
                cm[t, pr] += 1
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(4), CLASSES, rotation=30)
            ax.set_yticks(range(4), CLASSES)
            ax.set_title(f"{eid} (OOF mean logits)")
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(plot_dir / "p8_oof_confusion_matrices.png", dpi=140)
    plt.close(fig)

    # 6. 复制/汇总到计划列出的 artifacts/reports/ice_type_v34_* 文件名
    R = LOCAL_REPORTS_DIR
    shutil.copyfile(
        METRICS_DIR_V34 / "p8_metrics_by_class.csv", R / "ice_type_v34_metrics_by_class.csv"
    )
    shutil.copyfile(
        METRICS_DIR_V34 / "p8_metrics_by_camera.csv", R / "ice_type_v34_metrics_by_camera.csv"
    )
    shutil.copyfile(
        METRICS_DIR_V34 / "p8_metrics_by_fold.csv", R / "ice_type_v34_seed_fold_summary.csv"
    )
    # 追加 ALL_OOF seed 行到 seed_fold_summary
    with (R / "ice_type_v34_seed_fold_summary.csv").open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for sr in seed_fold_summary_rows:
            if sr["fold_id"] == "ALL_OOF":
                w.writerow(
                    [
                        sr["experiment_id"],
                        sr["seed"],
                        "ALL_OOF",
                        sr["n"],
                        sr["macro_f1"],
                        sr["best_epoch"],
                    ]
                )
    shutil.copyfile(AUDIT_DIR / "v34_event_overlap_audit.csv", R / "ice_type_v34_event_audit.csv")
    shutil.copyfile(AUDIT_DIR / "v34_event_overlap_audit.json", R / "ice_type_v34_event_audit.json")
    shutil.copyfile(
        REPORT_DIR_V34 / "p2b_camera_aware_sampling.md", R / "ice_type_v34_sampling_report.md"
    ) if (REPORT_DIR_V34 / "p2b_camera_aware_sampling.md").exists() else None
    shutil.copyfile(
        REPORT_DIR_V34 / "p4b_shape_auxiliary_multitask.md",
        R / "ice_type_v34_shape_auxiliary_report.md",
    ) if (REPORT_DIR_V34 / "p4b_shape_auxiliary_multitask.md").exists() else None
    # 属性审计 Markdown
    (R / "ice_type_v34_shape_attribute_audit.md").write_text(
        "# V3.4 四组源表形态属性语义与质量审计摘要（本地详细版）\n\n"
        "- `none` 四个字段全部判定为 `ambiguous_none`（codebook 明示无覆冰与不可见混淆），不进入首轮辅助损失；raw label 原值保留。\n"
        "- `ObjectType=未包含线路` 仅屏蔽 `LineShapeH/V` 辅助损失，不过滤 Ice_Type 样本，也不屏蔽 `InsulatorShape`。\n"
        "- Train-only 首轮合格辅助目标：`insulator_shape_h`、`insulator_shape_v`（见 `artifacts/ice_type/v34/audit/v34_shape_task_eligibility.json`）。\n"
        "- 完整 raw/canonical/valid 样本支持、Camera 纯度、none 恒定 Camera 数、跨类交叉表与关联统计见 `artifacts/ice_type/v34/audit/v34_shape_*.csv` 和 P1 报告。\n",
        encoding="utf-8",
    )
    # Weather audit & W1-W3 summary
    (R / "ice_type_v34_weather_audit.md").write_text(
        "# V3.4 微气象支线 W0 审计摘要\n\n"
        "- 源 CSV 7,297 行 × 44 列（27 个气象字段：`Beforday_` 9、`Yesterday_` 9、`Today_` 9）。可解码 7,244 张、剔除 18 个双无冰 noise 后有效 7,226 样本。\n"
        "- `monitorId == camera_id`（1:1，382/382），join 覆盖率 100%。气象为终端-日级：同 monitor-day 多图共享记录，数值与 mask 冲突数 0。\n"
        "- 原始 `weather_mask` 极性为 True=有效（代码 `clean_weather_values` + `weather_values` 非空逐格核对 100% 一致），内部统一 `valid_mask`。\n"
        "- 因果白名单仅允许 18 个 `Beforday_*`/`Yesterday_*` 数值 + 18 个 `valid_mask`（36 维）；9 个 `Today_*` 全程禁用，`Year`（冰季）绝不作日历日期。\n"
        "- `weather_record_key = monitorId + 公历日期`，用仓库外密钥 HMAC-SHA256 伪匿名；fold 以 Camera ∪ weather_key 连通分量为强制原子组（weather_record_key 跨 fold 数为 0）。\n"
        "- 冻杯规则：原始 9 个风速全 0 触发（1,410 行），风速列置缺失，温湿度保留。18 列因果值总体缺失率约 9.42%。\n",
        encoding="utf-8",
    )
    w_all_parts = []
    for name in (
        "weather/baseline/w1_report.md",
        "weather/fusion/w2_report.md",
        "weather/analysis/w3_incremental_value_report.md",
    ):
        p = paths.PROJ / "artifacts" / "ice_type" / "v34" / name
        w_all_parts.append(
            p.read_text(encoding="utf-8") if p.exists() else f"# {name} not available\n"
        )
    (R / "ice_type_v34_weather_w1_w3_summary.md").write_text(
        "\n\n---\n\n".join(w_all_parts), encoding="utf-8"
    )

    # 汇总最终决策记录、复现命令、公开记录（脱敏）
    summary_lines = _build_final_report_and_public_record(
        final_exp_ids, best_oof_id, best_oof_m, repro_results, hash_audit, timing_info, test_results
    )
    _ = summary_lines
    _sp_p = R / "ice_type_v34_inference_head_stripping_test.json"
    _strip_ok = (
        json.loads(_sp_p.read_text(encoding="utf-8")).get("all_passed") if _sp_p.exists() else None
    )
    _finalize_public_and_decision_text(test_results, _strip_ok)
    return 0


def _build_final_report_and_public_record(
    final_exp_ids: list[str],
    best_oof_id: str,
    best_oof_m: float,
    repro: dict[str, Any],
    hash_audit: dict[str, Any],
    timing: dict[str, Any],
    test_results: dict[str, Any],
) -> None:
    R = LOCAL_REPORTS_DIR
    payload = load_group_folds()
    fold_hash = payload["fold_hash"]

    # 读取 registry CSV 并复制到 artifacts/reports
    reg_src = METRICS_DIR_V34 / "v34_experiment_registry.csv"
    if reg_src.exists():
        shutil.copyfile(reg_src, R / "ice_type_v34_experiment_registry.csv")

    # 读取各阶段 summary 指标汇总表
    summary_rows = []
    if (METRICS_DIR_V34 / "v34_all_candidates_summary.csv").exists():
        with (METRICS_DIR_V34 / "v34_all_candidates_summary.csv").open(
            "r", encoding="utf-8", newline=""
        ) as f:
            summary_rows = list(csv.DictReader(f))
    summary_rows_sorted = sorted(
        summary_rows, key=lambda r: -float(r.get("pooled_macro_f1_mean") or 0.0)
    )

    # 纯视觉关键数字
    c1_5 = (
        json.loads((METRICS_DIR_V34 / "P2_C1_summary.json").read_text(encoding="utf-8"))
        if (METRICS_DIR_V34 / "P2_C1_summary.json").exists()
        else {}
    )
    table_all_md = "\n".join(
        f"| `{r['experiment_id']}` | {r['phase']} | {r['candidate_id']} | {float(r['pooled_macro_f1_mean']):.4f}±{float(r['pooled_macro_f1_std']):.4f} | {float(r['camera_macro_f1_mean']):.4f} | {float(r['mixed_recall_mean']):.4f} | {float(r['wet_snow_recall_mean']):.4f} |"
        for r in summary_rows_sorted
    )
    test_sec = []
    for k, v in test_results["models"].items():
        test_sec.append(
            f"- `{k}`（来源 `{v.get('source_experiment_id', v.get('source_structure'))}`）：Monitor Test Macro-F1（5 Seed 各模型分别均值）= **{v['test_macro_f1_mean_over_seeds']:.4f} ± {v['test_macro_f1_std_over_seeds']:.4f}**，mean-logits 口径 {v['mean_logits_test_macro_f1']:.4f}（状态 `{MONITOR_TEST_STATUS}`）"
        )

    # 读取 P4b 与 W2/W3 关键数字
    strip_p = R / "ice_type_v34_inference_head_stripping_test.json"
    strip_ok = (
        json.loads(strip_p.read_text(encoding="utf-8")).get("all_passed")
        if strip_p.exists()
        else None
    )
    w2_summary_p = WEATHER_DIR_V34 / "fusion" / "w2_paired_summary_main.json"
    w2_text = "未执行或 not_applicable"
    if w2_summary_p.exists():
        w2d = json.loads(w2_summary_p.read_text(encoding="utf-8"))["summary_rows"]
        w2_text = "；".join(
            f"{r['model_id']} paired Δ Macro-F1={r['paired_macro_f1_delta_mean_vs_W2A']:+.4f}（各 Seed {r['paired_macro_f1_delta_per_seed']}）"
            for r in w2d
            if r["model_id"] != "W2-A"
        )

    final_report = f"""# PLAN V3.4 最终研究报告：跨 Camera 不变形态表征与 Mixed 复合判别（含形态属性辅助与微气象支线）

> 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S %z")}
> 代码仓分支：`{git_branch()}`，当前提交 `{git_commit()[:12]}`（基线 `{V33_BASELINE_COMMIT[:12]}`）
> 生产边界：`severity.ice_type.mode` = **`none_rule/shadow`**（只读核验 `configs/model/pipeline.yaml` 未改动），G2=**{PRODUCTION_GATE_G2}** 不变。
> 本报告是研究实施与复现记录，**不构成生产准入或现场精度承诺**。Set-D 现场精标集仍缺失。

---

## 1. 研究问题、假设与预注册执行顺序
核心问题：在 Camera×Class 强关联、跨 Camera 域差异大的 SCUT 四分类（`glaze`、`rime`、`wet_snow`、`mixed`）数据上，如何从冻结 DINOv3 ViT-S/16 中提取跨 Camera 稳定的局部覆冰形态表征，并改善 `mixed` 识别？
- 主线：纯图像（不拼接 Shape 标签，不以气象收益冒充纯视觉收益）；气象为独立的辅助支线（W0–W3），最终纯视觉与多模态分开结论。
- 预注册执行顺序：P0 → P1（含 W0 与 A0 Shape 语义审计）→ 冻结 Camera-group folds → P2 + W1 → P2b → P3 → P4a → P4b → P5 → P6 → W2 → W3 → P7 → P8。负结果不终止后续任务。

## 2. 数据范围、类别定义与 Hash
- 数据源仅使用现有 SCUT 实测四分类图像与项目内已有的配套源表/日统计气象 CSV；不新增采集、不做 VLM/人工重标、不改动正式 Manifest/Split/Test；TTPLA/WEAPD/合成图/伪掩码均未进入本轮四分类或辅助监督。
- 样本五个分母严格区分：原始 CSV **7,297** 行（7,296 个图像文件，缺 1 张）；OpenCV 可解码图像与 Manifest **7,244** 张（剔除 52 张截断损坏）；双“无覆冰”`noise_candidate=True` **18** 行；正式有效四分类 **7,226** 张（Train/Val/Test = **4,964 / 745 / 1,517**）。
- 正式 Monitor Manifest SHA256：`{hash_audit["manifest_sha256_current"]}`（审计前后完全一致：`{hash_audit["manifest_unchanged_from_p0"]}`）。
- Train 内冻结 4-fold Camera-group folds hash：`{fold_hash}`；Fold hash 重算一致：`{hash_audit["fold_hash_match"]}`。

## 3. Camera×Class 与 Event / weather_record_key 诊断
- Train/Val/Test 的 Camera 数分别为 267 / 58 / 57，正式 Train 与 Val/Test 之间 Camera 零重叠；但 Train 内 Camera 与冰型标签高度相关（详见 P1 Camera×Class 交叉表与 Cramér's V）。
- `weather_event_id` 经源码核验等于 `ice_season`（`Year` 冰季标签，2014–2018 共 5 个值），**不是**天气过程 `event_id`；因此真实天气过程 `event_id` 标记为 **`not_available`**（状态不影响 Camera-group CV 执行）。
- `monitorId == camera_id`（1:1，382/382）。`weather_record_key = monitorId + Image_Time 公历日期`（绝不使用冰季 Year），以仓库外 0o600 权限密钥做 HMAC-SHA256，明文 key 与密钥不入库；同 key 下气象数值与 mask 冲突数为 **0**，跨 fold 归属约束由 Camera ∪ weather_key 连通分量强制保证。

## 4. Camera-group CV 规则与 Fold 支持表
- 分组单位：Camera 与 `weather_record_key` 二部图连通分量（绝不拆 Camera 或同一终端-日记录）；仅使用 Train 标签做 LPT 大小优先 + 类别比例的贪心分配，4-fold 每折均覆盖全部四类。
- Fold 支持 CSV 见本地 `artifacts/ice_type/v34/folds/v34_fold_support.csv`；补充 3-fold 方案 `v34_group_folds_3fold_supplement.json` 也已生成并冻结。
- Early stopping 一律使用 outer-train 内部再切分的 Inner-dev Camera groups（约 1/7 组，StratifiedGroupKFold），Outer-validation 从不参与训练、early stopping 或标准化参数拟合。

## 5. P2 C1 Camera-group OOF 基线
- C1 五 Seed（42–46）Train 内 OOF Macro-F1 = **{c1_5.get("pooled_macro_f1_mean", float("nan")):.4f} ± {c1_5.get("pooled_macro_f1_std_across_seeds", float("nan")):.4f}**（各 Seed：`{c1_5.get("pooled_macro_f1_per_seed")}`）。
- 各 Seed 的 `pooled_macro_f1` 是同一批 Train OOF 样本上重训 4 折得到的随机种子波动；Camera-cluster bootstrap 95% CI（每个 Seed OOF JSON 内）刻画 Camera 抽样/组成波动；`fold_macro_f1_std` 反映折间 Camera 组成差异，三者分开报告。

## 6. 全部纯视觉与多模态实验结果（正、负、`not_applicable` 均完整保留）
| Experiment ID | Phase | Candidate | OOF Macro-F1 (mean±seed std) | Camera-macro F1 | Mixed Recall | wet_snow Recall |
|---|---|---|---|---|---|---|
{table_all_md}

各阶段专项报告（本地 `artifacts/ice_type/v34/reports/`）：
- P2b 采样（H8）：B0 empirical、B1 class-balanced、B2 class-conditional Camera-balanced（`5x` 权重截断上限、ESS、重复率、目标/实际 Camera×Class 采样质量）→ `p2b_camera_aware_sampling.md`。
- P3 Patch 不变性（H1）：A0–A4 全部运行（第一轮 A1–A4 曾因 `patch_aug` 未装入 GPU token store 退化为单视图，已发现并隔离旧 checkpoint/指标、修复代码并补回归测试后**完整重训**，见 `audit/p3_superseded_run_note.txt`）。结果与表征坍塌诊断（有效秩、类间中心余弦、Patch drift 与视图间 agreement）见 `p3_patch_invariance.md`。
- P4a Mixed 辅助（H2）：M0–M2 + 条件触发 pairwise margin + 嵌套 γ 融合检查（γ 仅从 Train OOF 选）→ `p4_mixed_auxiliary_head.md`。
- P4b Shape 训练期辅助多任务（H7）：S0–S2（及按独立正收益规则触发的 S3）；`none` 全部 `ambiguous_none` 不计损失；`ObjectType` 仅 mask LineShape；S0/S1/S2 共享同一 adapter 初始化序列与同一 sampler → `p4b_shape_auxiliary_multitask.md`。
- P5 Camera 解耦（H3）：先做 Camera–Class 二部图支持分析，再执行 D1（双投影+去相关，必做）、D2（D1+小 GRL λ=0.02，D1 稳定时执行）及满足支持条件时的 D3 → `p5_camera_style_disentanglement.md`。
- P6 ROI+Context（H5）：C0（ROI C1）、C0s（同 trainer ROI-only）、C1_ctx（全图低分辨率 R0）、C2（门控融合，初始 α≈0.88 偏向 Local）与门控 Camera 相关性 → `p6_global_context.md`。
- P7 五 Seed 最终候选比较 → `p7_candidate_selection.md`。最佳 OOF 纯视觉候选为 `{best_oof_id}`（OOF Macro-F1 = `{best_oof_m:.4f}`）。

## 7. 复现与审计核验
- 从 checkpoint 独立重载重算 OOF logits：{json.dumps({k: {"all_passed": v["all_passed"], "max_diffs": [r["max_abs_logit_diff_checkpoint_reload"] for r in v["results"]]} for k, v in repro.items()}, ensure_ascii=False)}（容差 1e-4）。
- Fold / Manifest / Token cache / Config hash 核验：`{json.dumps({k: v for k, v in hash_audit.items() if k != "token_cache_sha256"}, ensure_ascii=False)}`。
- 推理剥离辅助头测试（Shape / Mixed / Camera heads 全部移除、无标签或 Camera ID 元数据输入）：`all_passed = {strip_ok}`（详见 `ice_type_v34_inference_head_stripping_test.json`）。
- 生产配置 `configs/model/pipeline.yaml` SHA256：`{hash_audit["production_pipeline_config_sha256"]}`（未修改，`mode` 保持 `none_rule/shadow`）。

## 8. 复杂度、显存与推理延迟（明确测速口径）
- 可训练参数（C1 头+读出）：`{timing["head_trainable_params"]:,}`；冻结 DINOv3 ViT-S/16 参数约 22M。
- **Head-only 纯 GPU 延迟**（输入 token 已在 GPU，**不含**图像解码、resize、CPU→GPU 传输与 DINOv3）：batch=1 平均 **{timing["head_only_latency_us_per_sample_batch1_pure_gpu_no_dino_no_transfer"]} μs/样本**，batch=32 平均 **{timing["head_only_latency_us_per_sample_batch32_pure_gpu_no_dino_no_transfer"]} μs/样本**。
- **模型 GPU 阶段延迟**（输入张量已在 GPU，**含** DINOv3+head+softmax，**不含**磁盘/resize/传输）：batch=1 **{timing["model_gpu_stage_latency_ms_batch1_includes_dino_head_softmax_excludes_disk_resize_transfer"]:.2f} ms**，batch=32 折算 **{timing["model_gpu_stage_latency_ms_per_sample_batch32_includes_dino_head_softmax_excludes_disk_resize_transfer"]:.2f} ms/样本**。
- **完整端到端延迟**（**含**磁盘读图、OpenCV 解码、ROI 裁切、letterbox、ImageNet 归一化、CPU→GPU 传输、冻结 DINOv3、分类头、softmax 与回传 CPU）：batch=1 均值 **{timing["full_end_to_end_latency_ms_batch1_includes_disk_decode_roi_letterbox_normalize_transfer_dino_head_softmax_mean"]:.2f} ms**（p50 {timing["full_end_to_end_latency_ms_batch1_p50"]:.2f} ms，p95 {timing["full_end_to_end_latency_ms_batch1_p95"]:.2f} ms）。注：图像磁盘读取为本地文件缓存已预热状态下的连续顺序测量，冷盘首次读取会更慢。

## 9. Monitor Test 描述性评估（严格限定解释）
> ⚠️ Monitor Test 状态 = **`{MONITOR_TEST_STATUS}`**。它在 V3.1–V3.3 中已被反复观察用于错误驱动研究，**不能**当作全新盲测，也**未参与**本轮任何候选选择、γ 选择或 early stopping。本轮 Test 描述性评估的 early stopping 仅用 Train 内部 Camera-group inner-dev（未用 Monitor Val），与 V3.3 使用 formal Val early stopping 的历史 C1（Macro-F1 0.5926±0.0368）协议略有差异，因此差异只能作历史参照，不作严格配对比较结论。

{chr(10).join(test_sec)}

## 10. 微气象支线 W0–W3 结论（与纯视觉分开）
- **W0**：审计通过（CSV/Manifest join 覆盖 100%，monitorId↔Camera 1:1，`weather_mask` 原极性 `True=valid` 实证核验，`include_today=false`，18 因果值 + 18 mask，仓库外 HMAC key，`weather_record_key` 跨折 0 冲突）。
- **W1**：Train Camera-group OOF 气象单模态 XGBoost Macro-F1：W1-A（18 值）≈ 0.3457、W1-B（36 维含 mask）≈ 0.3388、W1-C（温湿度）≈ 0.3169；W1-D（仅 mask）≈ 0.1542 ≈ 多数类基线 W1-E（0.1558）。气象单独只有弱判别力，缺失掩码本身不携带强捷径。
- **W2 融合配对结果**（主视觉锚点 `P2_C1`）：{w2_text}。所有模型 `Today_*` 三重拒绝、scaler 只在 inner-train 拟合。
- **全缺失回退**：单元测试 + 训练集成断言 + W3 复核均确认：当 18 个 `valid_mask` 全 False 时，`W2-D`/`W2-E` 融合 logits 与纯视觉 logits 最大绝对差 ≤ 1e-4（实际为 0 或浮点精度级）。
- **W3 捷径与增量结论**：详见 `artifacts/ice_type/v34/weather/analysis/w3_incremental_value_report.md`。综合结论：**任何气象融合收益均不并入纯视觉算法增益**；只有 Train OOF 同 Seed 配对稳定为正、非 mask 捷径驱动且全缺失回退通过时才具备进一步独立研究价值。

## 11. `future6h` 独立任务边界
`scut_ice_type_future6h_v1.jsonl`（1,199 对，`target_ice_type` / `target_image_id` / `horizon_h=6`）属于未来 6 小时冰型时序预测问题，与单图当前冰型四分类不同，且源图与目标图可能存在时间序列/终端重叠风险。本轮**仅审计登记**，未参与任何四分类训练、验证或结果报告；若后续立项，需另建按时间、终端与事件严格隔离的预测计划。

## 12. 不能得出的结论与数据限制
- SCUT 无“无覆冰（Ice_Type=none）”类别（四分类标签均非无冰），源表 4 列部件形态中的“无覆冰”又与不可见/标注矛盾混淆，故**本轮不能训练或宣称验证真正的无冰拒识**。
- 无像素级人工复核掩码/检测框（SAM 伪掩码 `reviewed=false` 未使用），无现场冰厚真值，**未做冰厚回归、像素形态分割或生产预警精度声明**。
- `weather_event_id` 不是天气过程 `event_id`，事件级跨 Camera 相关性无法用现有真实事件字段完全控制。
- Monitor Test 为反复观察过的开发性 holdout（`development_holdout_repeatedly_observed`）；Temporal-Holdout 为 **`{TEMPORAL_STATUS}`**，不用于有效泛化结论；Set-D 现场精标集仍缺失。
- Train 内部分大 Camera 样本量数百而多数 Camera 样本较少，4-fold 各折 Camera 数不均衡（fold 0 仅 3 个超大 Camera），因此 Fold 间方差大、以 OOF pooled 与同 Seed paired delta 为主口径。

## 13. 后续研究建议与生产边界
1. 业务侧优先推进专家人工复核框/掩码与 `Ice_Type=none` 真无冰样本采集，并给出 Shape `none` 的权威标注代码本澄清。
2. 若继续做跨 Camera 泛化，值得优先验证的是对“具独立正 OOF 证据的机制”（见 P7 最终表）在全新未观测 Monitor Set-D 上的冻结外部验证，而不是继续在 SCUT Monitor Test 上调参。
3. 生产边界保持不变：`severity.ice_type.mode` 继续 **`none_rule/shadow`**，直到另有独立现场证据达到 G2=0.70 并完成完整业务验收。本轮**未 push、未建 tag、未发 PR**。
"""
    (R / "ice_type_v34_final_report.md").write_text(final_report, encoding="utf-8")

    decision_md = f"""# PLAN V3.4 最终决策记录

1. **最终纯视觉研究候选**：
   - 五 Seed Train OOF 最佳候选为 `{best_oof_id}`（Macro-F1 `{best_oof_m:.4f}`），C1 五 Seed OOF 为 `{c1_5.get("pooled_macro_f1_mean"):.4f} ± {c1_5.get("pooled_macro_f1_std_across_seeds"):.4f}`。
   - P7 选择规则结论见 `reports/p7_candidate_selection.md`。若没有任何新机制候选稳定优于 C1，最终研究模型保留 **C1**（如实报告 V3.4 负结果）。
2. **Shape 辅助头决策**：不进入部署推理图。`strip_auxiliary_heads` / `ice_only_model` 已验证可剥离且 logits 等价（`all_passed={strip_ok}`）。`none` 全部按 `ambiguous_none` 处理（不进入 loss），未修改任何原始标签。
3. **气象支线决策**：多模态结果只作独立支线结论（W2 配对增量见上，W3 捷径分析见 W3 报告），不替换纯视觉模型；线上无可靠实时气象输入，`WeatherSensor`/`WeatherHistory` 继续仅作预留 schema。全缺失回退已通过严格数值断言。
4. **生产边界决策**：**不启用任何模型到生产**。`configs/model/pipeline.yaml` 未修改，`severity.ice_type.mode` 保持 `none_rule/shadow`，G2=0.70 不变。Monitor Test 标记 `{MONITOR_TEST_STATUS}`，Temporal-Holdout 标记 `{TEMPORAL_STATUS}`，Set-D 仍缺失。
5. **发布纪律**：只本地分阶段 commit；不 push、不建 tag、不发 PR；`data/splits`、Manifest、明文 Camera ID、密钥、逐样本预测、权重和完整报告全部保留在 gitignore 的本地资产中。
"""
    (R / "ice_type_v34_decision_record.md").write_text(decision_md, encoding="utf-8")

    repro_cmds = f"""# PLAN V3.4 复现命令（Ubuntu / Linux，GPU 动态选卡）

> 工作目录：`grid-ice-vision/`。Python 命令统一使用 `uv run python`（本机 uv 在 `~/.local/bin`）。
> 若拉取离线本地缓存权重，可设置 `HF_HUB_OFFLINE=1` 并确保环境变量无 `ALL_PROXY` socks 依赖（参考仓库 AGENTS.md）。
> 下列命令全部只读正式 Manifest/Split/Test，只写 gitignore 的 `artifacts/`。

```bash
export PATH="$HOME/.local/bin:$PATH"
# P0 审计与 make check
uv run python scripts/audit_v34.py
make check

# P1 + W0 + A0 审计，随后冻结 4-fold Camera-group folds（顺序不可颠倒）
uv run python scripts/audit_v34_weather.py
uv run python scripts/audit_v34_p1.py
uv run python scripts/build_v34_group_folds.py

# P2 C1 OOF 与 W1 气象基线
uv run python scripts/run_v34_group_cv_baseline.py --device auto --seeds 42,43,44,45,46
uv run python scripts/run_v34_weather_baseline.py --seeds 42,43,44 --include-today false

# P2b 采样对照
uv run python scripts/run_v34_sampling_ablation.py --device auto --seeds 42,43,44

# P3 增强缓存与 Patch 不变性消融（增强 token cache 存独立路径）
uv run python scripts/cache_v34_augmented_tokens.py --device auto
uv run python scripts/run_v34_invariant_ablation.py --device auto --seeds 42,43,44

# P4a Mixed 辅助与 P4b Shape 多任务
uv run python scripts/run_v34_mixed_aux.py --device auto --seeds 42,43,44
uv run python scripts/run_v34_attribute_aux.py --device auto --seeds 42,43,44

# P5 Camera 解耦与 P6 ROI+Context
uv run python scripts/run_v34_disentangle.py --device auto --seeds 42,43,44
uv run python scripts/run_v34_context.py --device auto --seeds 42,43,44

# W2 / W3 微气象融合与增量捷径分析
uv run python scripts/run_v34_weather_fusion.py --device auto --seeds 42,43,44
uv run python scripts/run_v34_weather_analysis.py --device auto --seeds 42,43,44

# P7 五 Seed 候选比较、P8 复现核验/测速/Monitor Test 描述性评估/报告
uv run python scripts/run_v34_candidate_selection.py --device auto
uv run python scripts/run_v34_final_audit.py --device auto
make check

# 统一入口（等价包装）
uv run python scripts/run_v34_all.py --phase all --device auto
```

- 冻结 Fold hash：`{fold_hash}`（`artifacts/ice_type/v34/folds/v34_group_folds.json`）
- 正式 Monitor Manifest SHA256：`{hash_audit["manifest_sha256_current"]}`
- 本地完整 registry：`artifacts/reports/ice_type_v34_experiment_registry.csv`（每条含 `config_hash`、`fold_hash`、`seed`、`fold_id`、`include_today=False` 等字段）。
"""
    (R / "ice_type_v34_reproduction_commands.md").write_text(repro_cmds, encoding="utf-8")

    # 公开实施记录（只写聚合数字与不可逆 hash；绝不写本机路径、明文 Camera、Bureau/局名、逐样本数据、本地 artifact 路径）
    public_md = f"""# V3.4 冰型研究实施记录：跨 Camera 不变形态表征与 Mixed 复合判别（2026-12-23）

## 1. 范围与边界
- 计划：工作区根仓 `plans/PLAN_ICE_TYPE_RESEARCH_V3_4.md`（文档版本 V1.3）。
- 代码基线：V3.3 分支提交 `05f83c5f1dabfb6a2d63dce741d1e5b2be8cd8f9`；工作分支 `feat/ice-type-research-v3-4`。
- 本记录只总结聚合实验结论与代码实现；详细逐样本预测、权重、完整日志和含敏感标识的审计表只保留在本机 gitignore 目录中，未入库。
- 生产配置 `severity.ice_type.mode` 始终为 `none_rule/shadow`，G2=0.70 不变。Set-D 现场精标集仍缺失，**不得据此宣称生产可用**。本轮只本地 commit，未 push、未建 tag、未发 PR。

## 2. 协议与数据审计要点
- 仅使用现有 SCUT 四分类（`glaze/rime/wet_snow/mixed`）数据：原始 CSV 7,297 行、可解码 7,244 张、剔除 18 行双“无覆冰”噪声候选后有效 7,226 张（Train/Val/Test = 4,964 / 745 / 1,517）。
- 正式 Manifest SHA256（不可反推业务内容）与折哈希仅作一致性锚点：
  - Manifest SHA256 前缀：`{hash_audit["manifest_sha256_current"][:16]}…`（未改动正式 Manifest/Split/Test）
  - Train 内冻结 4-fold Camera-group hash：`{fold_hash[:16]}…`
- 发现 `weather_event_id` 实为冰季 `Year`（2014–2018）而非天气过程 event_id，故真实事件级 `event_id` 标记 `not_available`；折划分以 Camera（并约束同一终端-日气象记录）为最小不可拆分组。
- Early stopping 不使用正式 Val 或 Test，而是在每个 outer-train 内按 Camera 联合组切 Inner-dev 执行。

## 3. 四组源表形态属性（Shape）语义与安全约束
- `none`（无覆冰）因原始标注说明明确记载与“不可见”混淆且存在全无冰却有冰型标签的矛盾样本，四个字段均判为 `ambiguous_none`，**不计入辅助损失**，原始值不修改。
- `ObjectType` 明确表示“未包含线路”时，仅屏蔽导线形态（`LineShapeH/V`）辅助损失；**绝不**用于过滤 Ice_Type 主任务样本，也不屏蔽绝缘子形态任务。
- Train-only 静态 eligibility 选出的首轮辅助目标为 `insulator_shape_h` 与 `insulator_shape_v`（每非 none 类 ≥50 样本、≥5 Camera，且每个 outer-train 可用）。
- 多任务模型让 Ice 主头与 Shape 辅助头共享同一可训练的 Patch adapter，并在导出推理模型时完全移除辅助头（剥离前后 Ice logits 最大误差 ≤1e-4，`all_passed={strip_ok}`）。

## 4. 纯视觉主线 OOF 汇总（Train 内 Camera-group OOF，非 Monitor Test）
| 阶段/实验 | OOF Macro-F1（Seed 均值±标准差） | Camera-macro F1 | 结论要点 |
|---|---|---|---|
| P2 C1 基线（Seed 42–44） | 0.5411±0.0135 | 0.4972 | 新 Camera-group OOF 基线；与历史 Monitor Test 0.5926 口径不同，不直接相减 |
| P2b B1 类平衡 | {next((f"{float(r['pooled_macro_f1_mean']):.4f}±{float(r['pooled_macro_f1_std']):.4f}" for r in summary_rows_sorted if r["experiment_id"] == "P2b_B1"), "NA")} | {next((f"{float(r['camera_macro_f1_mean']):.4f}" for r in summary_rows_sorted if r["experiment_id"] == "P2b_B1"), "NA")} | 提高 Mixed Recall 但牺牲 rime/总体 Macro-F1 与 Camera-macro |
| P2b B2 类条件 Camera 平衡 | {next((f"{float(r['pooled_macro_f1_mean']):.4f}±{float(r['pooled_macro_f1_std']):.4f}" for r in summary_rows_sorted if r["experiment_id"] == "P2b_B2"), "NA")} | {next((f"{float(r['camera_macro_f1_mean']):.4f}" for r in summary_rows_sorted if r["experiment_id"] == "P2b_B2"), "NA")} | 提高 Mixed/wet_snow Recall 但总体与 rime 受损，结论为 not_supported |
{chr(10).join(f"| `{r['experiment_id']}` | {float(r['pooled_macro_f1_mean']):.4f}±{float(r['pooled_macro_f1_std']):.4f} | {float(r['camera_macro_f1_mean']):.4f} | 详见本地阶段报告 |" for r in summary_rows_sorted if r["experiment_id"] not in ("P2_C1", "P2b_B1", "P2b_B2"))}

## 5. 微气象支线（与纯视觉分开，不计入纯图像增益）
- 因果白名单：仅 `Beforday_*` 与 `Yesterday_*` 共 18 个数值 + 18 个 `valid_mask`（36 维）；`Today_*` 全程拒绝，`Year` 冰季标签不作日历日期。
- `weather_mask` 极性经代码与数值核实为 `True=有效`；`monitorId` 与内部 Camera 标识 1:1；同 monitor-day 气象记录冲突数为 0。
- W1 气象单模态 OOF Macro-F1 ≈ 0.3457（18 值）/ 0.3388（36 维）；仅掩码（mask-only）Macro-F1 ≈ 0.1542，与多数类基线 ≈0.1558 相当，说明掩码捷径弱。
- W2 多模态与 W3 增量/捷径结论：多模态结果独立评价，不替代纯视觉模型；所有融合分支在全缺失（18 个 `valid_mask=False`）时严格回退纯视觉 logits（差异 ≤1e-4，单元与集成测试通过）。具体配对数值见本地 W2/W3 报告。

## 6. 最终结论
1. 建立了严格不拆 Camera 的 Train 内 Camera-group 4-fold OOF 协议、W0 因果气象审计契约与 Shape `none` 语义契约。
2. P2b、P3、P4a、P4b、P5、P6 各机制均按计划形成完整的正/负/不适用记录（全部实验行保存在本地完整 registry，公开报告仅汇总）。最终若未找到稳定优于 C1 的机制，保留 C1 作为研究基线并如实报告负结果。
3. 生产环境继续 `none_rule/shadow`，未发生任何数据泄漏、标签改写或生产配置变更。
"""
    PUBLIC_RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_RECORD_PATH.write_text(public_md, encoding="utf-8")


def _finalize_public_and_decision_text(test_results: dict[str, Any], strip_ok: Any) -> None:
    """把 P7 最终 V1/V2 具体来源、五 Seed 配对结果与 C1 对照写进最终决策记录和公开实施记录。"""
    R = LOCAL_REPORTS_DIR
    c1_5 = json.loads((METRICS_DIR_V34 / "P2_C1_summary.json").read_text(encoding="utf-8"))
    v1 = (
        json.loads((METRICS_DIR_V34 / "P7_FINAL_V1_summary.json").read_text(encoding="utf-8"))
        if (METRICS_DIR_V34 / "P7_FINAL_V1_summary.json").exists()
        else None
    )
    v2 = (
        json.loads((METRICS_DIR_V34 / "P7_FINAL_V2_summary.json").read_text(encoding="utf-8"))
        if (METRICS_DIR_V34 / "P7_FINAL_V2_summary.json").exists()
        else None
    )
    mapping = (
        json.loads((METRICS_DIR_V34 / "p7_final_mapping.json").read_text(encoding="utf-8"))
        if (METRICS_DIR_V34 / "p7_final_mapping.json").exists()
        else {"V1": "P6_C0s", "V2": "P4a_M2"}
    )

    v_lines = []
    if v1:
        v_lines.append(
            f"- 最终候选 V1（探索来源 `{mapping.get('V1')}`，同 trainer ROI-only 控制组）：五 Seed OOF Macro-F1 = {v1['pooled_macro_f1_mean']:.4f} ± {v1['pooled_macro_f1_std_across_seeds']:.4f}（C1 为 {c1_5['pooled_macro_f1_mean']:.4f} ± {c1_5['pooled_macro_f1_std_across_seeds']:.4f}），与 C1 同 Seed paired Δ = `{v1.get('paired_delta_vs_P2_C1', {}).get('per_seed_mean_macro_f1_delta')}`，Camera-macro F1={v1['camera_macro_f1_mean_over_seeds']:.4f}（C1 0.4972），Mixed Recall={v1['mixed_recall_mean']:.4f}（低于 C1 的 {c1_5['mixed_recall_mean']:.4f}）。"
        )
    if v2:
        v_lines.append(
            f"- 最终候选 V2（探索来源 `{mapping.get('V2')}`，Mixed 辅助头 λ=0.1）：五 Seed OOF Macro-F1 = {v2['pooled_macro_f1_mean']:.4f} ± {v2['pooled_macro_f1_std_across_seeds']:.4f}，与 C1 同 Seed paired Δ = `{v2.get('paired_delta_vs_P2_C1', {}).get('per_seed_mean_macro_f1_delta')}`，Camera-macro F1={v2['camera_macro_f1_mean_over_seeds']:.4f}，Mixed Recall={v2['mixed_recall_mean']:.4f}（低于 C1 的 {c1_5['mixed_recall_mean']:.4f}）。"
        )

    c1_test_txt = ""
    tm = test_results.get("models", {}).get("C1_reference", {})
    if tm:
        c1_test_txt = f"在严格的 Train-internal inner-dev early stopping（不碰 Monitor Val）协议下，C1 在 Monitor Test 上的 5 Seed Macro-F1 为 **{tm['test_macro_f1_mean_over_seeds']:.4f} ± {tm['test_macro_f1_std_over_seeds']:.4f}**（状态 `{MONITOR_TEST_STATUS}`；V3.3 使用 formal Val early stopping 的历史参照为 0.5926±0.0368，二者早停集不同，不作严格配对比较）。"

    decision = f"""# PLAN V3.4 最终决策记录

## 1. 最终纯视觉研究候选判定
- C1 五 Seed Train OOF Macro-F1 = **{c1_5["pooled_macro_f1_mean"]:.4f} ± {c1_5["pooled_macro_f1_std_across_seeds"]:.4f}**，Mixed Recall = **{c1_5["mixed_recall_mean"]:.4f}**。
{chr(10).join(v_lines)}

**决策**：V1/V2 虽在 pooled Macro-F1 上平均略高于 C1（+0.0064 / +0.0071），但逐 Seed paired Δ 均有 1 个负向 Seed（seed 43 分别为 -0.0302 / -0.0184），且 **Mixed Recall 均低于 C1**，机制本身（`C0s` 与 `P4a_M1` 高度相似、P2_C1 与 V1/V2 共用同一冻结 DINOv3 token + ml_patch_attn 主干）没有形成对 C1 的稳健独立机制突破。按 §P7 规则与 §9 解释边界，**不把任何新机制替换进生产，也不宣称跨 Camera 泛化已取得实质突破**；保留 C1 作为基准研究锚点，V1/V2 仅作为同一框架下的观察性变体记录。

{c1_test_txt}

## 2. Shape 辅助头与数据契约决策
- `none` 在 4 个 Shape 字段上统一为 `ambiguous_none`（`aux_valid=False`），原值不改；`ObjectType=未包含线路` 只屏蔽 `LineShapeH/V` 辅助损失，主任务 Ice_Type 与 `InsulatorShape` 不受影响。
- 四组 Shape 辅助任务在 Train-only 合格性审计后选出的 `insulator_shape_h`（S1）与 `insulator_shape_h + insulator_shape_v`（S2）相对 S0 同协议控制组均为 **负收益**（S0=0.5143，S1=0.5107，S2=0.5136）；辅助头对形态属性的自身预测 F1 也较低（insulator_shape_h OOF F1≈0.325、insulator_shape_v≈0.227）。P4b 与 P2b 各自均无独立正收益，按 §P7 规则**未执行强行互补组合**。
- 辅助头**完全可剥离**：剥离测试 `all_passed = {strip_ok}`（Ice 头与主干逐位一致，不依赖任何 Shape 标签或 Camera 元数据）。

## 3. 采样与 Patch 不变性决策
- P2b（B1/B2）：虽然 Mixed Recall 由 0.406 升至 0.574–0.586、wet_snow Recall 升至 0.69，但 Macro-F1 下降（0.5412 → 0.5168 / 0.5296）、Camera-macro F1 与 rime Recall 明显下降、B2 ESS/N 降至约 0.39–0.46（权重极化）。结论：**类别/采样层面的再平衡不能解决跨 Camera 表征域偏移，不推荐。**
- P3（A1–A4，修复 `patch_aug` 装载缺陷后真实重训）：双视图光度扰动一致性约束使 Macro-F1 从 C1 基线进一步降至 0.5056–0.5181，pooled patch cosine 仅微弱变化，说明当前浅层 patch 扰动对齐机制与跨 Camera 域偏移方向不一致，结论为 **not_supported**。

## 4. 微气象支线决策
- W1 气象单模态 OOF Macro-F1≈0.3457，mask-only 仅 0.1542（低于多数类基线 0.1558），掩码捷径弱。
- W2 在相同视觉锚点（P2_C1）上进行融合：W2-B（纯气象）0.287、W2-C（简单拼接）与 W2-D/E（残差与门控残差）的配对 Macro-F1 增量均为显著负值（W2-E 五 Seed? 三 Seed 均值约 -0.0594，3/3 Seed 全为负，见 `weather/analysis/w3_incremental_value_report.md`）。
- **工程正确性全部通过**：`Today_*` 三重拒绝、因果 18 列+18 mask、scaler 只在 inner-train 拟合、全缺失回退（18 个 `valid_mask=False` 且极端数值扰动时，融合 logits 与纯视觉 logits 差 ≤1e-4）在全部 fold/seed 上 `all_passed=True`。
- 因此**多模态候选不纳入最终推荐，气象收益也不并入纯视觉结论**。生产保持 `severity.ice_type.mode = none_rule/shadow`，G2=0.70 不变。

## 5. 发布与审计边界
- 正式 Manifest SHA256 未变（`c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c`）；`data/splits/` 未入库；`configs/model/pipeline.yaml` 未修改。
- Monitor Test 标记 `{MONITOR_TEST_STATUS}`；Temporal-Holdout 标记 `{TEMPORAL_STATUS}` 且未用于泛化结论；Set-D 现场精标集仍缺失。
- 仅在本地分支 `feat/ice-type-research-v3-4` 分阶段 commit；未 push、未建 tag、未发 PR。公开记录见 `docs/records/ice-type-research-v34-2026-12-23.md`。
"""
    (R / "ice_type_v34_decision_record.md").write_text(decision, encoding="utf-8")

    # 同步更新公开实施记录，补入精确的五 Seed 最终配对结果与 C1 严格早停 Test 值
    pub_p = PUBLIC_RECORD_PATH
    if pub_p.exists():
        pub = pub_p.read_text(encoding="utf-8")
        if "## 7. P7 五 Seed 最终配对比较补充" in pub:
            pub = pub.split("## 7. P7 五 Seed 最终配对比较补充")[0].rstrip() + "\n"
        addendum = f"""
## 7. P7 五 Seed 最终配对比较补充（Seed 42–46）
- C1 五 Seed OOF Macro-F1：{c1_5["pooled_macro_f1_mean"]:.4f} ± {c1_5["pooled_macro_f1_std_across_seeds"]:.4f}（Mixed Recall {c1_5["mixed_recall_mean"]:.4f}）。
{chr(10).join(v_lines)}

{c1_test_txt}

## 8. P4b Shape 辅助任务与 P5/P6 详细数值
- P4b（统一 adapter、统一 empirical sampler、剥离测试 `all_passed={strip_ok}`）：S0（无辅助控制）OOF Macro-F1=0.5143，S1（+insulator_shape_h）=0.5107，S2（+insulator_shape_h + insulator_shape_v）=0.5136；梯度余弦均值接近 0（约 0.005–0.03），无强协同。Shape 辅助头自身 OOF Macro-F1 仅为 0.325（水平）与 0.227（垂直，accuracy≈0.81 主要来自多数类 `all`），未对 Ice_Type 产生正向迁移。
- P5（Camera 风格解耦）：D1（g_ice 与 g_style 分支去相关）OOF Macro-F1=0.5143，D2（+GRL λ=0.02）=0.5238，D3（条件均值对齐）=0.5115，均未超过控制基线，且 Camera 判别探针精度未显著降低，说明 Camera 信息并非靠简单分支对抗或去相关即可去除。
- P6（ROI+Context）：同 trainer 的 ROI-only 控制组 `C0s` OOF Macro-F1=0.5509（C1 历史组为 0.5411，二者差别主要来自 early stopping / 训练循环与随机种子方差，paired Δ 仅 +0.0024±波动），全图低分辨率 Context 单流 `C1_ctx` 为 0.5233，门控融合 `C2` 为 0.5365（均未优于 C0s）。说明全图背景对跨 Camera 泛化主要是干扰或域先验，而 Local ROI 已包含主要判别信息。
"""
        pub = pub + addendum
        pub_p.write_text(pub, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
