# ruff: noqa: E501
"""PLAN V3.4 统一的 Camera-group OOF 运行、落盘、指标汇总与 paired 比较工具。"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grid_ice_vision.training.ice_type.v34_engine import (
    train_c1_baseline_exact,
    train_unified_fold,
)
from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig
from grid_ice_vision.training.ice_type.v34_protocol import (
    CACHE_DIR_V34,
    CHECKPOINT_DIR_V34,
    CLASSES,
    LOG_DIR_V34,
    METRICS_DIR_V34,
    N_CLASSES,
    PREDICTION_DIR_V34,
    SEEDS_EXPLORE,
    V33_BASELINE_COMMIT,
    compute_oof_metrics,
    ensure_v34_dirs,
    git_commit,
    indices_for_fold,
    load_group_folds,
    load_train_token_bundle,
    metrics_by_camera_rows,
    paired_delta_summary,
    sha256_obj,
    split_inner_dev_groups,
    upsert_registry_row,
    write_csv_rows,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    file_sha256 as sha256_file,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    save_json as write_json,
)

RUN_PRED_DIR: Path = PREDICTION_DIR_V34 / "runs"


@dataclass
class CVExperimentSpec:
    experiment_id: str
    phase: str
    hypothesis_id: str
    candidate_id: str
    model_cfg: dict[str, Any] = field(default_factory=dict)
    sampler_strategy: str = "empirical"
    seeds: tuple[int, ...] = SEEDS_EXPLORE
    use_c1_exact: bool = False
    use_augmented_tokens: bool = False
    aux_targets: tuple[str, ...] = ()
    lambda_shape: float = 0.10
    lambda_mixed: float = 0.25
    mixed_gamma: float = 0.0
    pairwise_margin_weight: float = 0.0
    context_view_mode: str = "none"  # none | roi_only | context_only | fusion
    notes: str = ""
    max_epochs: int = 40
    patience: int = 8

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["seeds"] = list(self.seeds)
        d["aux_targets"] = list(self.aux_targets)
        d["model_cfg"] = dict(self.model_cfg)
        return d

    def config_hash(self) -> str:
        return sha256_obj(self.to_dict())


def effective_rank(features: np.ndarray) -> float:
    x = np.asarray(features, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    if x.shape[0] < 2:
        return 0.0
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    s = np.linalg.svd(x, compute_uv=False)
    sv2 = (s**2) / max(float((s**2).sum()), 1e-12)
    nz = sv2[sv2 > 1e-12]
    return float(math.exp(float(-(nz * np.log(nz)).sum())))


def feature_geometry_diagnostics(features: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    x = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    xn = x / norms
    centers = []
    for c in range(N_CLASSES):
        xc = xn[y == c]
        centers.append(xc.mean(axis=0) if len(xc) else np.zeros(x.shape[1]))
    centers_arr = np.stack(centers, axis=0)
    cos_mat = centers_arr @ centers_arr.T
    off_diag = [float(cos_mat[i, j]) for i in range(N_CLASSES) for j in range(N_CLASSES) if i < j]
    # 类内平均余弦距离与类间平均余弦距离
    same_cos: list[float] = []
    diff_cos: list[float] = []
    rng = np.random.default_rng(0)
    for _ in range(4000):
        i, j = rng.integers(0, len(xn), size=2).tolist()
        if y[i] == y[j]:
            same_cos.append(float(xn[i] @ xn[j]))
        else:
            diff_cos.append(float(xn[i] @ xn[j]))
    return {
        "effective_rank": round(effective_rank(x), 3),
        "feature_dim_std_mean": round(float(x.std(axis=0).mean()), 6),
        "inter_class_center_cosine_mean": round(float(np.mean(off_diag)), 6),
        "inter_class_center_cosine_min": round(float(np.min(off_diag)), 6),
        "same_class_pair_cosine": round(float(np.mean(same_cos)), 6) if same_cos else 0.0,
        "different_class_pair_cosine": round(float(np.mean(diff_cos)), 6) if diff_cos else 0.0,
    }


def load_augmented_train_tokens(view_seed: int = 42) -> dict[str, np.ndarray]:

    p = CACHE_DIR_V34 / f"v34_aug_tokens_vseed{view_seed}_train.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"增强 token cache 不存在：{p}，请先运行 scripts/cache_v34_augmented_tokens.py"
        )
    with np.load(p, allow_pickle=False) as z:
        return {"patch": z["patch"], "cls": z["cls"], "image_ids": z["image_ids"].astype(str)}


def load_context_train_tokens() -> dict[str, np.ndarray]:

    p = CACHE_DIR_V34 / "v34_context_tokens_train.npz"
    if not p.exists():
        raise FileNotFoundError(f"Context token cache 不存在：{p}")
    with np.load(p, allow_pickle=False) as z:
        return {"patch": z["patch"], "cls": z["cls"], "image_ids": z["image_ids"]}


def run_cv_experiment(
    spec: CVExperimentSpec,
    *,
    device: str,
    folds_payload: dict[str, Any] | None = None,
    resume: bool = True,
    folds_to_run: Sequence[int] | None = None,
    compare_to: str | None = None,
) -> dict[str, Any]:
    ensure_v34_dirs()
    RUN_PRED_DIR.mkdir(parents=True, exist_ok=True)
    payload = folds_payload or load_group_folds()
    fold_hash = payload["fold_hash"]
    all_folds = list(range(int(payload["n_folds"])))
    run_folds = [int(f) for f in folds_to_run] if folds_to_run is not None else all_folds

    train_bundle = load_train_token_bundle()
    n_train = int(train_bundle["y"].shape[0])
    y_all = np.asarray(train_bundle["y"], dtype=np.int64)
    cameras_all = np.asarray(train_bundle["camera_ids"]).astype(str)
    image_ids = np.asarray(train_bundle["image_ids"]).astype(str)
    manifest_hash = sha256_file(
        __import__(
            "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["MANIFEST_MONITOR"]
        ).MANIFEST_MONITOR
    )

    # 若 Context 开启，按同一 image_ids 对齐 context token
    train_input: Mapping[str, Any] = dict(train_bundle)
    if spec.context_view_mode != "none":
        ctx = load_context_train_tokens()
        if list(ctx.get("image_ids", [])) and list(ctx["image_ids"]) != list(image_ids):
            raise ValueError("context token image_ids 与 Train 不一致")
        tb = dict(train_bundle)
        tb["context_patch"] = ctx["patch"]
        cm_p = (
            CACHE_DIR_V34 / "v34_context_valid_mask_train.npz"
            if False
            else __import__(
                "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["CACHE_DIR_V34"]
            ).CACHE_DIR_V34
            / "v34_context_valid_mask_train.npz"
        )
        if cm_p.exists():
            with np.load(cm_p, allow_pickle=False) as zcm:
                tb["context_patch_mask"] = np.asarray(zcm["valid_mask"], dtype=bool)
        else:
            tb["context_patch_mask"] = np.ones((n_train, ctx["patch"].shape[1]), dtype=bool)
        train_input = tb

    # Shape 辅助标签（训练期 targets）与契约校验
    shape_targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if spec.aux_targets:
        from grid_ice_vision.data.manifest import load_manifest
        from grid_ice_vision.training.ice_type.v34_protocol import MANIFEST_MONITOR

        records_all = load_manifest(MANIFEST_MONITOR)
        tr_recs = [
            r
            for r in records_all
            if r.split == "train"
            and not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in CLASSES
        ]
        elig_path = (
            __import__(
                "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["AUDIT_DIR"]
            ).AUDIT_DIR
            / "v34_shape_task_eligibility.json"
        )
        if elig_path.exists():
            elig_payload = json.loads(elig_path.read_text(encoding="utf-8"))
            frozen_eligible = set(elig_payload.get("selected_round1_targets", [])) | set(
                elig_payload.get("eligible_targets_all", [])
            )
            for t in spec.aux_targets:
                if t not in frozen_eligible:
                    raise ValueError(f"辅助 target {t!r} 不在 P1 冻结 Train-only eligible 列表中")

        from grid_ice_vision.training.ice_type.v34_attributes import (
            build_task_label_arrays,
            task_head_classes,
        )

        # 只在本地临时变量里组装，不修改调用方传入的 spec 或改变 config_hash（保证 resume 匹配）
        _ = tr_recs
        from grid_ice_vision.data.manifest import load_manifest as _lm
        from grid_ice_vision.training.ice_type.v34_protocol import MANIFEST_MONITOR as _MM

        tr_recs_local = [
            r
            for r in _lm(_MM)
            if r.split == "train"
            and not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in CLASSES
        ]
        m_cfg_shape: dict[str, int] = dict(spec.model_cfg.get("shape_num_classes", {}))
        local_shape_meta = dict(spec.model_cfg)
        local_shape_meta.setdefault("active_shape_classes", {})
        for t in spec.aux_targets:
            active_classes = spec.model_cfg.get("active_shape_classes", {}).get(t)
            act_t = tuple(active_classes) if active_classes else task_head_classes(t)
            yy, mm, _statuses = build_task_label_arrays(tr_recs_local, t, active_classes=act_t)
            shape_targets[t] = (yy, mm)
            local_shape_meta["active_shape_classes"][t] = list(act_t)
            m_cfg_shape[t] = len(act_t)
        local_shape_meta["shape_num_classes"] = m_cfg_shape

    model_cfg_dict = dict(locals().get("local_shape_meta", spec.model_cfg))
    if spec.aux_targets:
        model_cfg_dict["aux_targets"] = list(spec.aux_targets)
        model_cfg_dict["lambda_shape"] = spec.lambda_shape
    if spec.lambda_mixed > 0:
        model_cfg_dict["lambda_mixed"] = spec.lambda_mixed
    if spec.pairwise_margin_weight > 0:
        model_cfg_dict["pairwise_margin_weight"] = spec.pairwise_margin_weight
    if spec.context_view_mode != "none":
        model_cfg_dict["context_mode"] = spec.context_view_mode
    model_cfg_dict["candidate_id"] = spec.candidate_id
    mc = V34ModelConfig.from_dict(model_cfg_dict)
    spec.model_cfg = dict(model_cfg_dict)
    cfg_hash = sha256_obj({**spec.to_dict(), "model_cfg_resolved": model_cfg_dict})
    commit = git_commit()

    # 预测总矩阵：每个 seed 一行矩阵
    oof_logits_by_seed: dict[int, np.ndarray] = {}
    oof_pred_indices_by_seed: dict[int, np.ndarray] = {}
    fold_metrics_rows: list[dict[str, Any]] = []
    seed_fold_rows: list[dict[str, Any]] = []
    ess_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    attr_metrics_rows: list[dict[str, Any]] = []
    train_infos_all: list[dict[str, Any]] = []
    exit_code = 0

    for seed in spec.seeds:
        full_logits = np.full((n_train, N_CLASSES), np.nan, dtype=np.float32)
        full_mixed = np.full(n_train, np.nan, dtype=np.float32)
        full_pooled = np.full((n_train, mc.embed_dim), np.nan, dtype=np.float32)
        full_gate = np.full(n_train, np.nan, dtype=np.float32)

        for fold_id in run_folds:
            fold_file = RUN_PRED_DIR / f"{spec.experiment_id}_seed{seed}_fold{fold_id}.npz"
            if resume and fold_file.exists():
                with np.load(fold_file, allow_pickle=False) as z:
                    if str(z["fold_hash"]) == fold_hash and str(z["config_hash"]) == cfg_hash:
                        idx = np.asarray(z["indices"], dtype=np.int64)
                        lg = np.asarray(z["logits"], dtype=np.float32)
                        full_logits[idx] = lg
                        if "mixed_logit" in z.files:
                            full_mixed[idx] = np.asarray(z["mixed_logit"], dtype=np.float32)
                        if "ice_pooled" in z.files:
                            full_pooled[idx] = np.asarray(z["ice_pooled"], dtype=np.float32)
                        if "gate_alpha" in z.files:
                            full_gate[idx] = np.asarray(z["gate_alpha"], dtype=np.float32)
                        seed_fold_rows.append(
                            {
                                "experiment_id": spec.experiment_id,
                                "seed": seed,
                                "fold_id": fold_id,
                                "macro_f1": compute_oof_metrics(
                                    lg, y_all[idx], cameras_all[idx], n_bootstrap=0
                                )["pooled_macro_f1"],
                                "from_cache": True,
                            }
                        )
                        continue

            tr_idx, va_idx = indices_for_fold(payload, fold_id, image_ids)
            # group 键：fold 契约中的联合 group（Camera + weather key 连通分量）
            group_ids = np.asarray(
                [payload["sample_group"][str(i)] for i in image_ids.tolist()], dtype=str
            )
            inner_train_idx, inner_dev_idx = split_inner_dev_groups(
                tr_idx, group_ids, y_all, dev_fraction=0.15, seed=seed + fold_id * 101
            )
            ckpt_path = (
                CHECKPOINT_DIR_V34 / spec.experiment_id / f"fold{fold_id}" / f"seed{seed}.pt"
            )
            log_path = LOG_DIR_V34 / spec.experiment_id / f"fold{fold_id}_seed{seed}.jsonl"
            if log_path.exists():
                log_path.unlink()

            print(
                f"[{spec.experiment_id}] fold={fold_id} seed={seed} "
                f"outer_tr={len(tr_idx)} inner_tr={len(inner_train_idx)} inner_dev={len(inner_dev_idx)} va={len(va_idx)}",
                flush=True,
            )
            extra_val: dict[str, np.ndarray] = {}
            if spec.use_c1_exact:
                res = train_c1_baseline_exact(
                    train_bundle=train_input,
                    y_all=y_all,
                    outer_train_idx=tr_idx,
                    inner_train_idx=inner_train_idx,
                    inner_dev_idx=inner_dev_idx,
                    outer_val_idx=va_idx,
                    seed=seed,
                    device=device,
                    max_epochs=spec.max_epochs,
                    patience=spec.patience,
                    checkpoint_path=ckpt_path,
                )
                logits_va = np.asarray(res["logits_val"], dtype=np.float32)
                extra_val = dict(res.get("extra_val", {}))
                info = res["train_info"]
            else:
                train_b = dict(train_input)
                if spec.use_augmented_tokens:
                    aug_tok = load_augmented_train_tokens(view_seed=42)
                    train_b["patch_aug"] = aug_tok["patch"]
                res = train_unified_fold(
                    cfg=mc,
                    train_bundle=train_b,
                    y_all=y_all,
                    outer_train_idx=tr_idx,
                    inner_train_idx=inner_train_idx,
                    inner_dev_idx=inner_dev_idx,
                    outer_val_idx=va_idx,
                    groups_all=group_ids,
                    seed=seed,
                    device=device,
                    sampler_strategy=spec.sampler_strategy,
                    shape_targets_train=shape_targets if shape_targets else None,
                    max_epochs=spec.max_epochs,
                    patience=spec.patience,
                    cam_to_train_idx=_camera_index_map(payload, tr_idx, cameras_all),
                    checkpoint_path=ckpt_path,
                    log_path=log_path,
                )
                logits_va = np.asarray(res["logits_val"], dtype=np.float32)
                extra_val = dict(res["extra_val"])
                info = res["train_info"]
                for g_row in res.get("history_grad_rows", []) if isinstance(res, dict) else []:
                    grad_rows.append(
                        {
                            "experiment_id": spec.experiment_id,
                            "seed": seed,
                            "fold_id": fold_id,
                            **g_row,
                        }
                    )

            if spec.mixed_gamma != 0.0 and "mixed_logit" in extra_val:
                logits_eval = logits_va.copy()
                logits_eval[:, 3] += float(spec.mixed_gamma) * extra_val["mixed_logit"]
            else:
                logits_eval = logits_va

            full_logits[va_idx] = logits_eval
            if "mixed_logit" in extra_val:
                full_mixed[va_idx] = extra_val["mixed_logit"]
            if "ice_pooled" in extra_val:
                full_pooled[va_idx] = extra_val["ice_pooled"]
            if "gate_alpha" in extra_val:
                full_gate[va_idx] = extra_val["gate_alpha"]

            # 清理 log 文件已在训练内追加；梯度冲突 epoch 数据从日志读取汇总
            if log_path.exists():
                for line in log_path.read_text(encoding="utf-8").splitlines():
                    try:
                        g = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    grad_rows.append(
                        {"experiment_id": spec.experiment_id, "seed": seed, "fold_id": fold_id, **g}
                    )

            info_pub = {k: v for k, v in info.items() if k not in ("sampler",)}
            info_pub.update({"fold_id": fold_id, "seed": seed, "experiment_id": spec.experiment_id})
            train_infos_all.append(info_pub)
            if "sampler" in info:
                st = dict(info["sampler"])
                st.pop("camera_mass_target_vs_actual", None)
                st.pop("class_mass_target_vs_actual", None)
                ess_rows.append(
                    {"experiment_id": spec.experiment_id, "seed": seed, "fold_id": fold_id, **st}
                )

            m_fold = compute_oof_metrics(
                logits_eval, y_all[va_idx], cameras_all[va_idx], n_bootstrap=0
            )
            fold_metrics_rows.append(
                {
                    "experiment_id": spec.experiment_id,
                    "seed": seed,
                    "fold_id": fold_id,
                    "pooled_macro_f1": m_fold["pooled_macro_f1"],
                    "accuracy": m_fold["accuracy"],
                    "mixed_recall": m_fold["per_class"][3]["recall"],
                    "mixed_f1": m_fold["per_class"][3]["f1"],
                    "wet_snow_recall": m_fold["per_class"][2]["recall"],
                    "camera_macro_f1": m_fold["camera"]["camera_macro_f1"],
                    "worst_camera_macro_f1": m_fold["camera"].get("worst_camera_macro_f1"),
                    "best_epoch": info["best_epoch"],
                    "best_inner_dev_macro_f1": info["best_inner_dev_macro_f1"],
                }
            )
            seed_fold_rows.append(
                {
                    "experiment_id": spec.experiment_id,
                    "seed": seed,
                    "fold_id": fold_id,
                    "macro_f1": m_fold["pooled_macro_f1"],
                    "camera_macro_f1": m_fold["camera"]["camera_macro_f1"],
                    "mixed_recall": m_fold["per_class"][3]["recall"],
                    "best_epoch": info["best_epoch"],
                    "from_cache": False,
                }
            )
            np.savez_compressed(
                fold_file,
                indices=va_idx,
                logits=logits_va,
                y=y_all[va_idx],
                image_ids=image_ids[va_idx],
                mixed_logit=extra_val.get("mixed_logit", np.zeros(len(va_idx), dtype=np.float32)),
                ice_pooled=extra_val.get(
                    "ice_pooled", np.zeros((len(va_idx), mc.embed_dim), dtype=np.float32)
                ),
                gate_alpha=extra_val.get(
                    "gate_alpha", np.full(len(va_idx), np.nan, dtype=np.float32)
                ),
                fold_hash=np.asarray(fold_hash),
                config_hash=np.asarray(cfg_hash),
            )
            upsert_registry_row(
                {
                    "experiment_id": f"{spec.experiment_id}_s{seed}_f{fold_id}",
                    "phase": spec.phase,
                    "hypothesis_id": spec.hypothesis_id,
                    "candidate_id": spec.candidate_id,
                    "parent_commit": V33_BASELINE_COMMIT,
                    "code_commit": commit,
                    "config_hash": cfg_hash,
                    "manifest_hash": manifest_hash,
                    "fold_hash": fold_hash,
                    "cache_hash": sha256_obj(info["best_epoch"]),
                    "seed": seed,
                    "fold_id": fold_id,
                    "backbone": "vit_small_patch16_dinov3.lvd1689m",
                    "view": "R1",
                    "image_size": 224,
                    "layers": "[3, 6, 9, 12]",
                    "readout": "ml_patch_attn",
                    "augmentation_policy": "v34_photometric_mild_v1"
                    if spec.use_augmented_tokens
                    else "none",
                    "sampler_strategy": spec.sampler_strategy,
                    "sampler_weight_hash": info.get("sampler_weight_hash", ""),
                    "sampler_effective_sample_size": info.get("sampler_ess", ""),
                    "auxiliary_targets": json.dumps(list(spec.aux_targets)),
                    "auxiliary_loss_weights": json.dumps(
                        {"lambda_shape": spec.lambda_shape, "lambda_mixed": spec.lambda_mixed}
                    ),
                    "loss_components": "cross_entropy",
                    "loss_weights": "{}",
                    "include_today": "False",
                    "optimizer": "AdamW(lr=1e-3,wd=1e-4)",
                    "max_epochs": spec.max_epochs,
                    "early_stopping_rule": f"inner-dev group macro_f1, patience={spec.patience}",
                    "train_camera_count": info.get("train_cameras", ""),
                    "val_camera_count": info.get("outer_val_cameras", ""),
                    "train_sample_count": len(tr_idx),
                    "val_sample_count": len(va_idx),
                    "status": "completed",
                    "exit_code": 0,
                    "checkpoint_path_local": info.get("checkpoint_path_local", ""),
                    "prediction_path_local": str(fold_file),
                    "notes": spec.notes,
                }
            )

        # 若只跑了部分 fold，仅在已有预测的非空行上计算指标（用于 smoke/dry-run）
        present_rows = np.isfinite(full_logits).all(axis=1)
        oof_logits_by_seed[seed] = full_logits
        oof_pred_indices_by_seed[seed] = np.where(present_rows)[0]

        metrics_all = compute_oof_metrics(
            full_logits[present_rows], y_all[present_rows], cameras_all[present_rows], seed=seed
        )
        metrics_all["present_coverage"] = round(float(present_rows.mean()), 6)
        metrics_all["is_complete_oof"] = bool(present_rows.all())
        write_json(
            METRICS_DIR_V34 / f"{spec.experiment_id}_oof_metrics_seed{seed}.json", metrics_all
        )

        # 保存合并的预测 npz（本地，绝不提交 Git）
        pred_npz = PREDICTION_DIR_V34 / f"{spec.experiment_id}_oof_seed{seed}.npz"
        np.savez_compressed(
            pred_npz,
            image_ids=image_ids[present_rows],
            y=y_all[present_rows],
            logits=full_logits[present_rows],
            camera_ids=cameras_all[present_rows],
            mixed_logit=full_mixed[present_rows],
            ice_pooled=full_pooled[present_rows],
            gate_alpha=full_gate[present_rows],
            seed=np.asarray([seed], dtype=np.int64),
            fold_hash=np.asarray(fold_hash),
            config_hash=np.asarray(cfg_hash),
        )
        # 逐样本 CSV 仅保存在本地（计划允许本地 CSV，禁止 parquet 依赖）
        from grid_ice_vision.training.ice_type.v34_protocol import softmax_np

        probs = softmax_np(full_logits[present_rows])
        conf = probs.max(axis=1)
        s_lg = np.sort(full_logits[present_rows], axis=1)
        margin = s_lg[:, -1] - s_lg[:, -2]
        pred_rows: list[dict[str, Any]] = []
        idx_valid = np.where(present_rows)[0]
        from grid_ice_vision.training.ice_type.v34_protocol import camera_hash_str

        for i in range(len(idx_valid)):
            r: dict[str, Any] = {
                "image_id": str(image_ids[idx_valid[i]]),
                "fold_id": int(payload["sample_fold"][str(image_ids[idx_valid[i]])]),
                "camera_hash": camera_hash_str(str(cameras_all[idx_valid[i]])),
                "y_true": CLASSES[int(y_all[idx_valid[i]])],
                "y_pred": CLASSES[int(full_logits[idx_valid[i]].argmax())],
                "correct": int(full_logits[idx_valid[i]].argmax() == y_all[idx_valid[i]]),
                "confidence": round(float(conf[i]), 6),
                "margin": round(float(margin[i]), 6),
                "seed": int(seed),
            }
            pred_rows.append(r)
        write_csv_rows(
            PREDICTION_DIR_V34 / f"{spec.experiment_id}_oof_predictions_seed{seed}.csv", pred_rows
        )

        # 辅助任务离线指标（只作诊断，不作模型选择主指标）
        if shape_targets:
            from grid_ice_vision.training.ice_type.v34_models import V34UnifiedModel

            # 重新加载各 fold checkpoint 进行辅助 head OOF 评估（无需重训）
            shape_logits_accum: dict[str, np.ndarray] = {}
            for fold_id in run_folds:
                ck = CHECKPOINT_DIR_V34 / spec.experiment_id / f"fold{fold_id}" / f"seed{seed}.pt"
                if not ck.exists():
                    continue
                m_fold_obj = V34UnifiedModel(mc).to(device)
                state = torch.load(ck, map_location="cpu", weights_only=True)["model_state_dict"]
                m_fold_obj.load_state_dict(state)
                m_fold_obj.eval()
                _, v_idx = indices_for_fold(payload, fold_id, image_ids)
                toks = {
                    "patch": torch.as_tensor(train_bundle["patch"][v_idx]).to(device).float(),
                    "patch_mask": torch.as_tensor(train_bundle["patch_mask"][v_idx])
                    .to(device)
                    .bool(),
                }
                with torch.no_grad():
                    out = m_fold_obj.forward_train(toks)
                for t, sl in out.get("shape_logits", {}).items():
                    if t not in shape_logits_accum:
                        shape_logits_accum[t] = np.full(
                            (n_train, sl.shape[1]), np.nan, dtype=np.float32
                        )
                    shape_logits_accum[t][v_idx] = sl.float().cpu().numpy()
                del m_fold_obj
            from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

            for t, sl_mat in shape_logits_accum.items():
                y_t, m_t = shape_targets[t]
                valid = m_t & np.isfinite(sl_mat).all(axis=1)
                pred_t = sl_mat[valid].argmax(axis=1)
                names = list(
                    model_cfg_dict.get("active_shape_classes", {}).get(
                        t, [str(i) for i in range(sl_mat.shape[1])]
                    )
                )
                n_k = sl_mat.shape[1]
                labels_k = list(range(n_k))
                attr_metrics_rows.append(
                    {
                        "experiment_id": spec.experiment_id,
                        "seed": seed,
                        "target": t,
                        "n_valid_oof": int(valid.sum()),
                        "n_head_classes": n_k,
                        "macro_f1": round(
                            float(
                                f1_score(
                                    y_t[valid],
                                    pred_t,
                                    labels=labels_k,
                                    average="macro",
                                    zero_division=0,
                                )
                            ),
                            6,
                        ),
                        "balanced_accuracy": round(
                            float(balanced_accuracy_score(y_t[valid], pred_t)), 6
                        ),
                        "accuracy": round(float((y_t[valid] == pred_t).mean()), 6),
                        "per_class_recall": {
                            names[k] if k < len(names) else str(k): round(
                                float(
                                    f1_score(
                                        y_t[valid] == k,
                                        pred_t == k,
                                        average="binary",
                                        zero_division=0,
                                    )
                                ),
                                6,
                            )
                            for k in labels_k
                        },
                        "confusion_matrix": confusion_matrix(
                            y_t[valid], pred_t, labels=labels_k
                        ).tolist(),
                    }
                )
            # 清理形状 head 缓存用对象：m_fold_obj 已释放

        # 主任务 per-class / per-camera CSV
        cls_rows = [
            {"experiment_id": spec.experiment_id, "seed": seed, **c}
            for c in metrics_all["per_class"]
        ]
        write_csv_rows(
            METRICS_DIR_V34 / f"{spec.experiment_id}_metrics_by_class_seed{seed}.csv", cls_rows
        )
        write_csv_rows(
            METRICS_DIR_V34 / f"{spec.experiment_id}_metrics_by_camera_seed{seed}.csv",
            [
                {"experiment_id": spec.experiment_id, "seed": seed, **r}
                for r in metrics_by_camera_rows(
                    full_logits[present_rows], y_all[present_rows], cameras_all[present_rows]
                )
            ],
        )

    # 汇总多个 Seed 的 OOF 指标
    present_common = oof_pred_indices_by_seed[spec.seeds[0]]
    seed_summary = []
    class_metric_seed_means: dict[str, list[float]] = {c: [] for c in CLASSES}
    class_recall_seed_means: dict[str, list[float]] = {c: [] for c in CLASSES}
    camera_macro_list = []
    for s in spec.seeds:
        lg = oof_logits_by_seed[s][present_common]
        m = compute_oof_metrics(
            lg,
            y_all[present_common],
            cameras_all[present_common],
            np.asarray(
                [payload["sample_fold"][str(i)] for i in image_ids[present_common].tolist()],
                dtype=np.int64,
            ),
            seed=s,
        )
        camera_macro_list.append(m["camera"]["camera_macro_f1"])
        seed_summary.append(
            {
                "seed": s,
                "pooled_macro_f1": m["pooled_macro_f1"],
                "accuracy": m["accuracy"],
                "camera_macro_f1": m["camera"]["camera_macro_f1"],
                "worst_camera_macro_f1": m["camera"].get("worst_camera_macro_f1"),
                "mixed_recall": m["per_class"][3]["recall"],
                "mixed_f1": m["per_class"][3]["f1"],
                "wet_snow_recall": m["per_class"][2]["recall"],
            }
        )
        for c_info in m["per_class"]:
            class_metric_seed_means[c_info["class"]].append(c_info["f1"])
            class_recall_seed_means[c_info["class"]].append(c_info["recall"])
        if np.isfinite(oof_logits_by_seed[s][present_common]).all():
            pooled_ok = True
            _ = pooled_ok

    # 表征几何：取 seed 均值 OOF pooled 特征（诊断用）
    geom = feature_geometry_diagnostics(
        np.nanmean(
            np.stack(
                [np.nan_to_num(oof_logits_by_seed[s][present_common], nan=0.0) for s in spec.seeds],
                axis=0,
            ),
            axis=0,
        ),
        y_all[present_common],
    )
    # 若候选是统一模型，用保存的 ice_pooled 特征做表征诊断
    pooled_per_seed = []
    for s in spec.seeds:
        p = PREDICTION_DIR_V34 / f"{spec.experiment_id}_oof_seed{s}.npz"
        with np.load(p, allow_pickle=False) as z:
            pooled_per_seed.append(np.asarray(z["ice_pooled"], dtype=np.float64))
    mean_pooled_raw = np.stack(pooled_per_seed, axis=0)
    if np.isfinite(mean_pooled_raw).any():
        # 若某 seed 部分行是 NaN（如只跑部分 fold 或 C1 exact 未记录 pooled），只保留所有 seed 有限且非零的行
        valid_rows = np.isfinite(mean_pooled_raw).all(axis=(0, 2)) & (
            np.abs(mean_pooled_raw).sum(axis=(0, 2)) > 0
        )
        mean_pooled = (
            mean_pooled_raw[:, valid_rows, :].mean(axis=0)
            if valid_rows.any()
            else np.zeros((int(present_common.sum()), 4))
        )
        y_pooled = (
            y_all[present_common][valid_rows]
            if valid_rows.any()
            else np.zeros(int(present_common.sum()), dtype=np.int64)
        )
        pooled_geom = (
            feature_geometry_diagnostics(mean_pooled, y_pooled)
            if valid_rows.any()
            else {"note": "no pooled features recorded"}
        )
    else:
        pooled_geom = {"note": "no pooled features recorded"}

    macro_vals = np.asarray([r["pooled_macro_f1"] for r in seed_summary], dtype=np.float64)
    summary = {
        "experiment_id": spec.experiment_id,
        "phase": spec.phase,
        "candidate_id": spec.candidate_id,
        "hypothesis_id": spec.hypothesis_id,
        "fold_hash": fold_hash,
        "config_hash": cfg_hash,
        "code_commit": commit,
        "seeds": list(spec.seeds),
        "n_seeds": len(spec.seeds),
        "pooled_macro_f1_mean": round(float(macro_vals.mean()), 6),
        "pooled_macro_f1_std_across_seeds": round(float(macro_vals.std()), 6),
        "pooled_macro_f1_per_seed": [round(float(v), 6) for v in macro_vals],
        "camera_macro_f1_mean_over_seeds": round(float(np.mean(camera_macro_list)), 6),
        "mixed_recall_mean": round(float(np.mean([r["mixed_recall"] for r in seed_summary])), 6),
        "mixed_f1_mean": round(float(np.mean([r["mixed_f1"] for r in seed_summary])), 6),
        "wet_snow_recall_mean": round(
            float(np.mean([r["wet_snow_recall"] for r in seed_summary])), 6
        ),
        "per_class_f1_mean_over_seeds": {
            k: round(float(np.mean(v)), 6) for k, v in class_metric_seed_means.items()
        },
        "per_class_recall_mean_over_seeds": {
            k: round(float(np.mean(v)), 6) for k, v in class_recall_seed_means.items()
        },
        "seed_summary": seed_summary,
        "feature_geometry_from_pooled": pooled_geom,
        "logit_space_geometry": geom,
        "spec": spec.to_dict(),
        "train_infos": train_infos_all,
        "attr_metrics_summary": _mean_attr_metrics(attr_metrics_rows),
        "sampler_ess_mean": float(np.mean([r["ess"] for r in ess_rows])) if ess_rows else None,
    }

    # 合并多个 seed 的 OOF 概率（mean logits）作为一个汇总口径
    mean_oof_logits = np.mean(
        np.stack([oof_logits_by_seed[s][present_common] for s in spec.seeds], axis=0), axis=0
    )
    summary["mean_logits_macro_f1"] = compute_oof_metrics(
        mean_oof_logits, y_all[present_common], cameras_all[present_common], n_bootstrap=0
    )["pooled_macro_f1"]
    summary["confusion_matrix_mean_logits"] = compute_oof_metrics(
        mean_oof_logits, y_all[present_common], cameras_all[present_common], n_bootstrap=0
    )["confusion_matrix"]

    # 与指定基线做 paired delta（相同 seed / 相同 fold）
    compare_id = compare_to or ("P2_C1" if spec.experiment_id != "P2_C1" else None)
    if compare_id:
        paired: dict[int, dict[str, Any]] = {}
        for s in spec.seeds:
            base_p = PREDICTION_DIR_V34 / f"{compare_id}_oof_seed{s}.npz"
            if not base_p.exists():
                continue
            with np.load(base_p, allow_pickle=False) as z:
                base_lg_all = np.full((n_train, N_CLASSES), np.nan, dtype=np.float32)
                base_ids = np.asarray(z["image_ids"]).astype(str)
                base_lg = np.asarray(z["logits"], dtype=np.float32)
            id_to_lg = {bid: base_lg[i] for i, bid in enumerate(base_ids.tolist())}
            for row_i in present_common.tolist():
                bid = str(image_ids[row_i])
                if bid in id_to_lg:
                    base_lg_all[row_i] = id_to_lg[bid]
            ok = np.isfinite(base_lg_all[present_common]).all(axis=1)
            paired.setdefault(s, {})[compare_id] = paired_delta_summary(
                {s: base_lg_all[present_common][ok]},
                {s: oof_logits_by_seed[s][present_common][ok]},
                y_all[present_common][ok],
                cameras_all[present_common][ok],
                np.asarray(
                    [
                        int(payload["sample_fold"][str(image_ids[present_common][j])])
                        for j in np.where(ok)[0]
                    ]
                ),
            )
        summary["paired_delta_vs_" + compare_id] = {
            "per_seed_mean_macro_f1_delta": [
                paired[s][compare_id]["mean_macro_f1_delta"] for s in sorted(paired)
            ]
            if paired
            else [],
        }

    # 写入标准化汇总 CSV（跨候选汇总用）
    _upsert_phase_summary_row(summary)
    write_json(METRICS_DIR_V34 / f"{spec.experiment_id}_summary.json", summary)
    write_csv_rows(METRICS_DIR_V34 / f"{spec.experiment_id}_seed_fold_metrics.csv", seed_fold_rows)
    write_csv_rows(METRICS_DIR_V34 / f"{spec.experiment_id}_fold_metrics.csv", fold_metrics_rows)
    if ess_rows:
        write_csv_rows(METRICS_DIR_V34 / f"{spec.experiment_id}_sampling_ess.csv", ess_rows)
    if grad_rows:
        write_csv_rows(METRICS_DIR_V34 / f"{spec.experiment_id}_gradient_conflict.csv", grad_rows)
    if attr_metrics_rows:
        write_json(
            METRICS_DIR_V34 / f"{spec.experiment_id}_attribute_metrics.json", attr_metrics_rows
        )

    # 聚合级 registry 行
    upsert_registry_row(
        {
            "experiment_id": f"{spec.experiment_id}_summary",
            "phase": spec.phase,
            "hypothesis_id": spec.hypothesis_id,
            "candidate_id": spec.candidate_id,
            "parent_commit": V33_BASELINE_COMMIT,
            "code_commit": commit,
            "config_hash": cfg_hash,
            "manifest_hash": manifest_hash,
            "fold_hash": fold_hash,
            "seed": "all:" + ",".join(str(s) for s in spec.seeds),
            "fold_id": "all",
            "sampler_strategy": spec.sampler_strategy,
            "sampler_effective_sample_size": summary.get("sampler_ess_mean", ""),
            "auxiliary_targets": json.dumps(list(spec.aux_targets)),
            "auxiliary_loss_weights": json.dumps(
                {"lambda_shape": spec.lambda_shape, "lambda_mixed": spec.lambda_mixed}
            ),
            "include_today": "False",
            "max_epochs": spec.max_epochs,
            "status": "completed",
            "exit_code": exit_code,
            "metrics_path_local": str(METRICS_DIR_V34 / f"{spec.experiment_id}_summary.json"),
            "notes": f"OOF Macro-F1={summary['pooled_macro_f1_mean']:.4f}±{summary['pooled_macro_f1_std_across_seeds']:.4f} (seeds std)",
        }
    )
    return summary


def active_ok(spec: CVExperimentSpec, t: str) -> bool:
    return t in spec.model_cfg.get("active_shape_classes", {})


def task_active_class_names_for_spec(spec: CVExperimentSpec, t: str) -> list[str]:
    return list(spec.model_cfg.get("active_shape_classes", {}).get(t, []))


def _mean_attr_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_t: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_t.setdefault(r["target"], []).append(r)
    out: list[dict[str, Any]] = []
    for t, items in by_t.items():
        out.append(
            {
                "target": t,
                "macro_f1_mean": round(float(np.mean([i["macro_f1"] for i in items])), 6),
                "balanced_accuracy_mean": round(
                    float(np.mean([i["balanced_accuracy"] for i in items])), 6
                ),
                "accuracy_mean": round(float(np.mean([i["accuracy"] for i in items])), 6),
                "n_valid_oof_mean": round(float(np.mean([i["n_valid_oof"] for i in items]))),
            }
        )
    return out


def _upsert_phase_summary_row(summary: dict[str, Any]) -> Path:
    path = METRICS_DIR_V34 / "v34_all_candidates_summary.csv"
    rows: list[dict[str, Any]] = []
    if path.exists():
        import csv

        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    flat = {
        "experiment_id": summary["experiment_id"],
        "phase": summary["phase"],
        "hypothesis_id": summary["hypothesis_id"],
        "candidate_id": summary["candidate_id"],
        "seeds": ",".join(str(s) for s in summary["seeds"]),
        "n_seeds": summary["n_seeds"],
        "pooled_macro_f1_mean": summary["pooled_macro_f1_mean"],
        "pooled_macro_f1_std": summary["pooled_macro_f1_std_across_seeds"],
        "mean_logits_macro_f1": summary["mean_logits_macro_f1"],
        "camera_macro_f1_mean": summary["camera_macro_f1_mean_over_seeds"],
        "mixed_recall_mean": summary["mixed_recall_mean"],
        "mixed_f1_mean": summary["mixed_f1_mean"],
        "wet_snow_recall_mean": summary["wet_snow_recall_mean"],
        "glaze_f1_mean": summary["per_class_f1_mean_over_seeds"]["glaze"],
        "rime_f1_mean": summary["per_class_f1_mean_over_seeds"]["rime"],
        "glaze_recall_mean": summary["per_class_recall_mean_over_seeds"]["glaze"],
        "rime_recall_mean": summary["per_class_recall_mean_over_seeds"]["rime"],
        "fold_hash": summary["fold_hash"],
        "config_hash": summary["config_hash"],
    }
    replaced = False
    for i, r in enumerate(rows):
        if r.get("experiment_id") == flat["experiment_id"]:
            rows[i] = {**r, **flat}
            replaced = True
            break
    if not replaced:
        rows.append(flat)
    return write_csv_rows(path, rows)


def _camera_index_map(
    payload: Mapping[str, Any], tr_idx: np.ndarray, cameras_all: np.ndarray
) -> dict[str, int]:
    return _camera_to_int_map(payload, tr_idx, cameras_all)


def _camera_to_int_map(
    payload: Mapping[str, Any], tr_idx: np.ndarray, cameras_all: np.ndarray
) -> dict[str, int]:
    uniq_cams = sorted({str(cameras_all[i]) for i in tr_idx.tolist()})
    return {c: i for i, c in enumerate(uniq_cams)}


def _keep_imports() -> tuple[Any, ...]:
    return (sha256_file, torch)


_ = _keep_imports()


__all__ = [
    "CVExperimentSpec",
    "effective_rank",
    "feature_geometry_diagnostics",
    "run_cv_experiment",
]
