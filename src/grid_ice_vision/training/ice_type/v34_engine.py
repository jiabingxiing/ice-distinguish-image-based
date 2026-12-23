"""PLAN V3.4 训练引擎：GPU 常驻冻结 token + Inner-dev early stopping + 统一诊断记录。

所有 token 在训练开始前一次性搬到选定 GPU（fp16 存储，batch 内转 float/bf16），
Outer-validation 样本从不出现在训练或 early stopping 中。
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v32_eval import seed_everything
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32
from grid_ice_vision.training.ice_type.v34_attributes import masked_cross_entropy
from grid_ice_vision.training.ice_type.v34_invariant import (
    class_conditional_mean_alignment_loss,
    cross_branch_decorrelation_loss,
    masked_patch_cosine_loss,
    pairwise_mixed_rime_margin_loss,
    symmetric_kl_loss,
)
from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
from grid_ice_vision.training.ice_type.v34_sampling import (
    compute_sampler_weights,
    sample_epoch_indices,
    sampling_realization_stats,
)


def gpu_token_store(
    bundle: Mapping[str, Any], indices: np.ndarray, device: str
) -> dict[str, Tensor]:
    idx = torch.as_tensor(np.asarray(indices, dtype=np.int64), dtype=torch.long)
    out: dict[str, Tensor] = {}
    for k in ("cls", "patch", "patch_mask", "patch_aug", "context_patch", "context_patch_mask"):
        if k not in bundle or bundle[k] is None:
            continue
        v = bundle[k]
        t = v[idx] if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v)[idx])
        out[k] = t.to(device)
    return out


def slice_gpu_tokens(store: Mapping[str, Tensor], idx: Tensor, device: str) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k, v in store.items():
        b = v[idx.to(v.device)]
        is_mask = k.endswith("mask") or k == "patch_mask"
        out[k] = b.bool() if is_mask else b.to(device=device, dtype=torch.float32)
    return out


def _flatten_adapter_grads(grads: list[Tensor | None]) -> Tensor:
    flat: list[Tensor] = []
    for g in grads:
        if g is not None:
            flat.append(g.detach().float().reshape(-1))
    if not flat:
        return torch.zeros(1, dtype=torch.float32)
    return torch.cat(flat, dim=0)


def adapter_grad_metrics(loss: Tensor, params: list[nn.Parameter]) -> tuple[Tensor, Tensor]:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    vec = _flatten_adapter_grads(list(grads))
    return vec, torch.linalg.vector_norm(vec)


@torch.no_grad()
def predict_unified(
    model: V34UnifiedModel,
    tokens: Mapping[str, Tensor],
    *,
    device: str = "cpu",
    batch_size: int = 256,
    mixed_gamma: float = 0.0,
    return_aux: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model.to(device).eval()
    n = int(tokens["patch"].shape[0])
    lg_parts: list[np.ndarray] = []
    agree_accum: list[np.ndarray] = []
    mixed_parts: list[np.ndarray] = []
    shape_parts: dict[str, list[np.ndarray]] = {}
    pooled_parts: list[np.ndarray] = []
    gate_parts: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub = {
            k: (
                v[start:end].to(device).bool()
                if k.endswith("mask") or k == "patch_mask"
                else v[start:end].to(device).float()
            )
            for k, v in tokens.items()
        }
        if "context_patch_mask" in tokens:
            sub["context_patch_mask"] = tokens["context_patch_mask"][start:end].to(device).bool()
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
        ):
            out = model.forward_train(sub)
        lg = model.ice_logits_from_outputs(out, mixed_gamma=mixed_gamma).float().cpu().numpy()
        lg_parts.append(lg)
        if "aug_ice_logits" in out:
            extra_aug = out["aug_ice_logits"].float().cpu().numpy().argmax(axis=1)
            lg_pred = lg.argmax(axis=1)
            agree_accum.append((extra_aug == lg_pred).astype(np.float32))
        if "mixed_logits" in out:
            mixed_parts.append(out["mixed_logits"].float().cpu().numpy().reshape(-1))
        if "shape_logits" in out:
            for t, sl in out["shape_logits"].items():
                shape_parts.setdefault(t, []).append(sl.float().cpu().numpy())
        if "ice_pooled" in out:
            pooled_parts.append(out["ice_pooled"].float().cpu().numpy())
        if "gate_alpha" in out:
            gate_parts.append(out["gate_alpha"].float().cpu().numpy().reshape(-1))
    extra: dict[str, np.ndarray] = {}
    if mixed_parts:
        extra["mixed_logit"] = np.concatenate(mixed_parts, axis=0)
    if pooled_parts:
        extra["ice_pooled"] = np.concatenate(pooled_parts, axis=0)
    if gate_parts:
        extra["gate_alpha"] = np.concatenate(gate_parts, axis=0)
    for t, parts in shape_parts.items():
        extra[f"shape_logits_{t}"] = np.concatenate(parts, axis=0)
    if agree_accum:
        extra["dual_view_agreement_mean"] = np.asarray(
            [np.mean(np.concatenate(agree_accum))], dtype=np.float32
        )
    _ = return_aux
    return np.concatenate(lg_parts, axis=0), extra


@torch.no_grad()
def evaluate_view_agreement_and_drift(
    model: V34UnifiedModel,
    orig_tokens: Mapping[str, Tensor],
    aug_tokens: Mapping[str, Tensor],
    *,
    device: str = "cpu",
    batch_size: int = 256,
) -> dict[str, float]:
    from grid_ice_vision.training.ice_type.v34_invariant import patch_layer_cosine_drift

    model.to(device).eval()
    n = int(orig_tokens["patch"].shape[0])
    drifts: list[float] = []
    agreements: list[float] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b1 = {
            k: v[start:end].to(device).bool()
            if k == "patch_mask"
            else v[start:end].to(device).float()
            for k, v in orig_tokens.items()
        }
        b2 = {
            k: v[start:end].to(device).bool()
            if k == "patch_mask"
            else v[start:end].to(device).float()
            for k, v in aug_tokens.items()
        }
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
        ):
            o1 = model.forward_train(b1)
            o2 = model.forward_train(b2)
        l1 = model.ice_logits_from_outputs(o1).float()
        l2 = model.ice_logits_from_outputs(o2).float()
        agreements.extend((l1.argmax(dim=1) == l2.argmax(dim=1)).float().cpu().numpy().tolist())
        drifts.extend(
            patch_layer_cosine_drift(o1["patch_H"], o2["patch_H"], b1["patch_mask"])
            .cpu()
            .numpy()
            .tolist()
        )
    return {
        "prediction_agreement": round(float(np.mean(agreements)), 6),
        "mean_patch_cosine_drift": round(float(np.mean(drifts)), 6),
    }


def train_unified_fold(
    *,
    cfg: V34ModelConfig,
    train_bundle: Mapping[str, Any],
    y_all: np.ndarray,
    outer_train_idx: np.ndarray,
    inner_train_idx: np.ndarray,
    inner_dev_idx: np.ndarray,
    outer_val_idx: np.ndarray,
    groups_all: np.ndarray,
    seed: int,
    device: str,
    sampler_strategy: str = "empirical",
    shape_targets_train: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    max_epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    cam_to_train_idx: Mapping[str, int] | None = None,
    checkpoint_path: Path | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """在单个 outer fold 内训练一个候选并评估 outer-val。

    `shape_targets_train`：{target: (y_compact_all, aux_valid_mask_all)}，只读取
    inner-train 索引的标签与 mask，验证/OOF 标签只用于最终离线指标。
    """
    seed_everything(seed)
    t0 = time.perf_counter()
    model = V34UnifiedModel(cfg, layers_1based=(3, 6, 9, 12)).to(device)

    # 预置整个 outer-train 所需的 token 到 GPU（增强视图也只按 outer-train 索引装载）
    ot_gpu = gpu_token_store(train_bundle, outer_train_idx, device)
    # inner_train_idx / inner_dev_idx 是 train_bundle 的全局索引，转为相对 ot_gpu 的位置
    pos_of_global = np.full(len(y_all), -1, dtype=np.int64)
    pos_of_global[outer_train_idx] = np.arange(len(outer_train_idx))
    itr_pos = torch.from_numpy(pos_of_global[inner_train_idx]).long()
    idev_pos = torch.from_numpy(pos_of_global[inner_dev_idx]).long()

    local_itr = np.asarray(inner_train_idx, dtype=np.int64)
    y_local = np.asarray(y_all, dtype=np.int64)[local_itr]
    cams_local = np.asarray(train_bundle["camera_ids"], dtype=str)[local_itr]

    # Sampler：B0 empirical 用与 V3.3 一致的 epoch 内无放回 permutation；B1/B2 用有放回加权抽样
    sampler_info = compute_sampler_weights(y_local, cams_local, sampler_strategy)
    w_local = sampler_info["weights"]
    stats = sampler_info["stats"]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(max_epochs, 1))
    gen = torch.Generator().manual_seed(seed)

    # 辅助目标数组切片（只索引 inner-train 子集）
    y_shape_local: dict[str, np.ndarray] = {}
    m_shape_local: dict[str, np.ndarray] = {}
    if shape_targets_train:
        for t in cfg.aux_targets:
            if t in shape_targets_train:
                yy_s, mm_s = shape_targets_train[t]
                y_shape_local[t] = np.asarray(yy_s, dtype=np.int64)[local_itr]
                m_shape_local[t] = np.asarray(mm_s, dtype=bool)[local_itr]

    # 训练 Camera 类别标签（仅 P5 disentangle 训练 target）
    cam_label_local = np.zeros(len(local_itr), dtype=np.int64)
    if cfg.disentangle in ("d1", "d2", "d3") and cam_to_train_idx is not None:
        cam_label_local = np.asarray(
            [cam_to_train_idx.get(str(c), 0) for c in cams_local], dtype=np.int64
        )

    adapter_params = [p for p in model.adapter.parameters() if p.requires_grad]
    history: list[dict[str, Any]] = []
    grad_log_rows: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, Tensor] | None = None
    bad = 0

    def eval_loss_and_f1(positions: Tensor) -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        logits_all: list[np.ndarray] = []
        n = len(positions)
        with torch.no_grad():
            for s in range(0, n, 256):
                p_idx = positions[s : s + 256].to(device)
                sub = slice_gpu_tokens(ot_gpu, p_idx, device)
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
                ):
                    out = model.forward_train(sub)
                lg = out["ice_logits"].float()
                yb = torch.as_tensor(
                    y_all[inner_dev_idx[s : s + 256]], dtype=torch.long, device=device
                )
                loss_b = F.cross_entropy(lg, yb)
                total_loss += float(loss_b.item()) * len(p_idx)
                logits_all.append(lg.cpu().numpy())
        all_lg = np.concatenate(logits_all, axis=0)
        return total_loss / max(n, 1), macro_f1(all_lg.argmax(axis=1), y_all[inner_dev_idx], 4)

    for epoch in range(max_epochs):
        model.train()
        if sampler_strategy == "empirical":
            perm = torch.randperm(len(local_itr), generator=gen).numpy()
        else:
            perm = sample_epoch_indices(w_local, len(local_itr), gen)
        draw_stats = (
            sampling_realization_stats(perm, len(local_itr))
            if sampler_strategy != "empirical"
            else {
                "n_draws": len(perm),
                "n_unique_drawn": len(set(perm.tolist())),
                "repeat_fraction": 0.0,
                "max_draws_for_single_sample": 1,
            }
        )
        train_loss_sum = 0.0
        ice_loss_sum = 0.0
        patch_loss_sum = 0.0
        cons_loss_sum = 0.0
        shape_loss_sum = 0.0
        n_steps = 0
        ep_cosines: dict[str, list[float]] = {t: [] for t in cfg.aux_targets}
        ep_ice_gnorm: list[float] = []
        ep_shape_gnorm: dict[str, list[float]] = {t: [] for t in cfg.aux_targets}
        ep_valid_counts: dict[str, list[int]] = {t: [] for t in cfg.aux_targets}

        for start in range(0, len(perm), batch_size):
            batch_local = perm[start : start + batch_size]
            pos_t = itr_pos[torch.from_numpy(batch_local)].to(device)
            sub = slice_gpu_tokens(ot_gpu, pos_t, device)
            yb = torch.as_tensor(y_local[batch_local], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ):
                out = model.forward_train(sub)
            ice_logits = out["ice_logits"].float()
            loss_ice = F.cross_entropy(ice_logits, yb)
            loss = loss_ice
            patch_loss = torch.zeros((), device=device)
            cons_loss = torch.zeros((), device=device)
            if cfg.dual_view and "aug_ice_logits" in out:
                loss_aug = F.cross_entropy(out["aug_ice_logits"].float(), yb)
                loss_cls = 0.5 * (loss_ice + loss_aug)
                lp = masked_patch_cosine_loss(
                    out["patch_H"], out["patch_H_aug"], sub["patch_mask"], sub["patch_mask"]
                )
                lc = symmetric_kl_loss(out["ice_logits"].float(), out["aug_ice_logits"].float())
                loss = loss_cls + cfg.lambda_patch * lp + cfg.lambda_cons * lc
                patch_loss = lp.detach()
                cons_loss = lc.detach()
            else:
                loss_cls = loss_ice

            # P4a Mixed 辅助 BCE
            if "mixed_logits" in out and cfg.lambda_mixed > 0:
                y_mix = (yb == 3).float()
                pw = torch.tensor([cfg.mixed_class_weight_pos], device=device)
                loss_m = F.binary_cross_entropy_with_logits(
                    out["mixed_logits"].float().squeeze(-1), y_mix, pos_weight=pw
                )
                loss = loss + cfg.lambda_mixed * loss_m

            # Pairwise margin（仅可选）
            if cfg.pairwise_margin_weight > 0:
                loss = loss + cfg.pairwise_margin_weight * pairwise_mixed_rime_margin_loss(
                    ice_logits, yb, cfg.pairwise_margin
                )

            # P4b Shape 辅助 masked CE + 梯度诊断
            shape_losses: dict[str, Tensor] = {}
            if cfg.aux_targets and cfg.lambda_shape > 0:
                shape_logits_map = out.get("shape_logits", {})
                per_loss_list: list[Tensor] = []
                for t in cfg.aux_targets:
                    if t not in shape_logits_map:
                        continue
                    yt = torch.as_tensor(
                        y_shape_local[t][batch_local], dtype=torch.long, device=device
                    )
                    mt = torch.as_tensor(
                        m_shape_local[t][batch_local], dtype=torch.bool, device=device
                    )
                    l_t = masked_cross_entropy(shape_logits_map[t].float(), yt, mt)
                    shape_losses[t] = l_t
                    per_loss_list.append(l_t)
                    ep_valid_counts[t].append(int(mt.sum().item()))
                if per_loss_list:
                    mean_shape_loss = torch.stack(per_loss_list).mean()
                    loss = loss + cfg.lambda_shape * mean_shape_loss
                    shape_loss_sum += float(mean_shape_loss.detach().item())

            # P5 解耦辅助损失
            if cfg.disentangle in ("d1", "d2", "d3") and "style_cam_logits" in out:
                y_cam = torch.as_tensor(
                    cam_label_local[batch_local], dtype=torch.long, device=device
                )
                loss_style_cam = F.cross_entropy(out["style_cam_logits"].float(), y_cam)
                loss_adv_cam = F.cross_entropy(out["adv_cam_logits"].float(), y_cam)
                loss_decorr = cross_branch_decorrelation_loss(out["z_ice_vec"], out["z_style_vec"])
                loss = (
                    loss
                    + cfg.lambda_style * loss_style_cam
                    + cfg.lambda_style * loss_adv_cam
                    + cfg.lambda_decorr * loss_decorr
                )
                if cfg.disentangle == "d3":
                    loss_align, _ = class_conditional_mean_alignment_loss(
                        out["z_ice_vec"].float(), yb, y_cam, min_per_group=2
                    )
                    loss = loss + cfg.lambda_align * loss_align

            # 梯度诊断：采样前 4 个 batch 计算 Ice 与 Shape 在 adapter 上的 cosine
            do_grad_diag = bool(adapter_params) and len(cfg.aux_targets) > 0 and n_steps < 4
            if do_grad_diag:
                vec_ice, norm_ice = adapter_grad_metrics(loss_ice, adapter_params)
                ep_ice_gnorm.append(float(norm_ice.item()))
                for t, lt in shape_losses.items():
                    vec_s, norm_s = adapter_grad_metrics(lt, adapter_params)
                    denom = float(norm_ice.item() * norm_s.item())
                    cos = float(torch.dot(vec_ice, vec_s).item() / denom) if denom > 0 else 0.0
                    ep_cosines[t].append(cos)
                    ep_shape_gnorm[t].append(float(norm_s.item()))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss_sum += float(loss.detach().item())
            ice_loss_sum += float(loss_ice.detach().item())
            patch_loss_sum += float(patch_loss.item()) if isinstance(patch_loss, Tensor) else 0.0
            cons_loss_sum += float(cons_loss.item()) if isinstance(cons_loss, Tensor) else 0.0
            n_steps += 1

        sched.step()
        val_loss, val_f1 = eval_loss_and_f1(idev_pos)
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss_sum / max(n_steps, 1), 6),
            "train_ice_loss": round(ice_loss_sum / max(n_steps, 1), 6),
            "train_patch_loss": round(patch_loss_sum / max(n_steps, 1), 6),
            "train_cons_loss": round(cons_loss_sum / max(n_steps, 1), 6),
            "train_shape_loss": round(shape_loss_sum / max(n_steps, 1), 6),
            "inner_dev_loss": round(val_loss, 6),
            "inner_dev_macro_f1": round(float(val_f1), 6),
            "lr": float(opt.param_groups[0]["lr"]),
            "mean_adapter_ice_grad_norm": round(float(np.mean(ep_ice_gnorm)), 6)
            if ep_ice_gnorm
            else None,
        }
        for t in cfg.aux_targets:
            cs = ep_cosines.get(t, [])
            row[f"grad_cos_{t}_mean"] = round(float(np.mean(cs)), 6) if cs else None
            row[f"grad_cos_{t}_neg_frac"] = (
                round(float(np.mean([c < 0 for c in cs])), 6) if cs else None
            )
            row[f"grad_shape_norm_{t}"] = (
                round(float(np.mean(ep_shape_gnorm[t])), 6) if ep_shape_gnorm[t] else None
            )
            row[f"aux_valid_batch_mean_{t}"] = (
                round(float(np.mean(ep_valid_counts[t])), 4) if ep_valid_counts[t] else None
            )
        if grad_log_rows is not None:
            grad_log_rows.append(
                {
                    "epoch": epoch,
                    "sampler_repeat_fraction": draw_stats["repeat_fraction"],
                    **{
                        k: v
                        for k, v in row.items()
                        if k.startswith("grad_")
                        or k.startswith("mean_adapter")
                        or k.startswith("aux_valid")
                    },
                }
            )
        history.append(row)
        if log_path is not None:
            import json

            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"seed": seed, **row}, ensure_ascii=False) + "\n")

        if val_f1 > best_score + 1e-6:
            best_score = float(val_f1)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.cpu()

    # 直接对 train_bundle 的 outer_val_idx 切片推理（Context 实验同时切 context_* 张量）
    val_bundle: dict[str, Any] = {}
    for k in ("cls", "patch", "patch_mask", "patch_aug", "context_patch", "context_patch_mask"):
        if k in train_bundle and train_bundle[k] is not None:
            v = train_bundle[k]
            val_bundle[k] = torch.as_tensor(v[outer_val_idx])
    logits_val, extra_val = predict_unified(model, val_bundle, device=device, batch_size=256)

    ckpt_path_str = ""
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": cfg.to_dict(),
                "best_epoch": best_epoch,
                "best_inner_dev_macro_f1": best_score,
                "seed": seed,
                "sampler_strategy": sampler_strategy,
            },
            checkpoint_path,
        )
        ckpt_path_str = str(checkpoint_path)

    train_info = {
        "best_epoch": int(best_epoch),
        "best_inner_dev_macro_f1": round(best_score, 6),
        "epochs_ran": len(history),
        "train_seconds": round(time.perf_counter() - t0, 3),
        "n_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "sampler": stats,
        "sampler_repeat_fraction": draw_stats["repeat_fraction"],
        "sampler_ess": stats["ess"],
        "sampler_weight_hash": stats["sampler_weight_hash"],
        "checkpoint_path_local": ckpt_path_str,
        "grad_diagnostics_summary": _summarize_grad_history(history, cfg.aux_targets),
        "train_cameras": len(
            {str(c) for c in np.asarray(train_bundle["camera_ids"])[inner_train_idx].tolist()}
        ),
        "inner_dev_cameras": len(
            {str(c) for c in np.asarray(train_bundle["camera_ids"])[inner_dev_idx].tolist()}
        ),
        "outer_val_cameras": len(
            {str(c) for c in np.asarray(train_bundle["camera_ids"])[outer_val_idx].tolist()}
        ),
    }
    return {
        "model": model,
        "logits_val": logits_val,
        "extra_val": extra_val,
        "train_info": train_info,
    }


def _summarize_grad_history(
    history: list[dict[str, Any]], targets: tuple[str, ...]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in targets:
        cos_vals = [
            float(r[f"grad_cos_{t}_mean"])
            for r in history
            if r.get(f"grad_cos_{t}_mean") is not None
        ]
        neg_vals = [
            float(r[f"grad_cos_{t}_neg_frac"])
            for r in history
            if r.get(f"grad_cos_{t}_neg_frac") is not None
        ]
        out[t] = {
            "mean_grad_cosine": round(float(np.mean(cos_vals)), 6) if cos_vals else None,
            "min_grad_cosine_epoch_mean": round(float(np.min(cos_vals)), 6) if cos_vals else None,
            "mean_negative_cosine_fraction": round(float(np.mean(neg_vals)), 6)
            if neg_vals
            else None,
        }
    return out


def train_c1_baseline_exact(
    *,
    train_bundle: Mapping[str, Any],
    y_all: np.ndarray,
    outer_train_idx: np.ndarray,
    inner_train_idx: np.ndarray,
    inner_dev_idx: np.ndarray,
    outer_val_idx: np.ndarray,
    seed: int,
    device: str,
    max_epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """严格复用 `TokenHeadV32(ml_patch_attn)` + `train_torch_head` 的 C1 基线。

    Early stopping 仅在 `inner_dev`（outer-train 内的 Inner-dev Camera groups）上执行。
    """
    from grid_ice_vision.training.ice_type.v31_train import TrainConfig, train_torch_head

    t0 = time.perf_counter()
    seed_everything(seed)
    head = TokenHeadV32(
        "ml_patch_attn", embed_dim=384, num_layers=4, hidden=512, dropout=0.2, attn_hidden=128
    )
    # train_torch_head 按索引取 batch；把 inner-train 与 inner-dev 预先组装为连续子缓存
    sub_train = _bundle_slice_tensors(train_bundle, inner_train_idx)
    sub_dev = _bundle_slice_tensors(train_bundle, inner_dev_idx)
    cfg = TrainConfig(
        epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        dropout=0.2,
        hidden=512,
        patience=patience,
        seed=seed,
        device=device,
    )
    # train_torch_head 使用子集内部索引 0..N-1，标签对应传入子集
    head_trained, info = train_torch_head(
        head,
        {"tokens": sub_train},
        np.asarray(y_all)[inner_train_idx],
        {"tokens": sub_dev},
        np.asarray(y_all)[inner_dev_idx],
        cfg=cfg,
    )
    assert isinstance(head_trained, TokenHeadV32)
    val_bundle = _bundle_slice_tensors(train_bundle, outer_val_idx)
    val_bundle_f = {
        k: (v.bool() if k == "patch_mask" else v.to(device).float()) for k, v in val_bundle.items()
    }
    head_trained.to(device).eval()
    lg_parts = []
    feat_parts = []
    with torch.no_grad():
        for s in range(0, len(outer_val_idx), 256):
            batch = {k: v[s : s + 256].to(device) for k, v in val_bundle_f.items()}
            assert isinstance(head_trained, TokenHeadV32)
            feat = head_trained.readout(batch, batch["patch_mask"].bool())
            lg_parts.append(head_trained.head(feat).float().cpu().numpy())
            feat_parts.append(feat.float().cpu().numpy())
    logits_val = np.concatenate(lg_parts, axis=0)
    extra_c1: dict[str, np.ndarray] = {"ice_pooled": np.concatenate(feat_parts, axis=0)}
    ckpt_str = ""
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": head_trained.state_dict(),
                "best_epoch": info["best_epoch"],
                "seed": seed,
                "model_kind": "TokenHeadV32_ml_patch_attn",
            },
            checkpoint_path,
        )
        ckpt_str = str(checkpoint_path)
    return {
        "logits_val": logits_val,
        "extra_val": extra_c1,
        "train_info": {
            "best_epoch": int(info["best_epoch"]),
            "best_inner_dev_macro_f1": round(float(info["best_val_macro_f1"]), 6),
            "epochs_ran": len(info["history"]),
            "train_seconds": round(time.perf_counter() - t0, 3),
            "checkpoint_path_local": ckpt_str,
            "n_trainable_params": int(
                sum(p.numel() for p in head_trained.parameters() if p.requires_grad)
            ),
            "train_cameras": len(
                {str(c) for c in np.asarray(train_bundle["camera_ids"])[inner_train_idx].tolist()}
            ),
            "inner_dev_cameras": len(
                {str(c) for c in np.asarray(train_bundle["camera_ids"])[inner_dev_idx].tolist()}
            ),
            "outer_val_cameras": len(
                {str(c) for c in np.asarray(train_bundle["camera_ids"])[outer_val_idx].tolist()}
            ),
        },
    }


def _bundle_slice_tensors(bundle: Mapping[str, Any], indices: np.ndarray) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k in ("cls", "patch", "patch_mask"):
        v = bundle[k]
        t = v[indices] if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v)[indices])
        out[k] = t if k == "patch_mask" else t.float()
    return out
