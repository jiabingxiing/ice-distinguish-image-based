# ruff: noqa: E501
"""PLAN V3.3 P6.2：在 Train 内做 Camera-group 4-fold OOF，生成真正独立的 calibration logits。

为什么不用 Val：C1 训练时 `val`（745）参与了 early-stopping 的模型选择，因此它不是
与 C1 独立的 calibration split。这里在 Train（4964）内部按 Camera（group_key 含
site_id|camera_id|weather_event_id 与 camera_id，均只在 Train 内）做 4-fold Group-OOF：
每一折用与 V3.2 C1 完全相同的 `TokenHeadV32(ml_patch_attn)` 结构、优化器、epoch budget
与 early-stopping 规则在 3 折 Train 上训练（early stopping 用内部再切出的一小份 Train 子集，
不碰正式 Val），在留出 Camera 折上预测，拼出全部 Train 样本的 OOF logits。

这些 OOF logits 对 Train 样本而言是 out-of-fold 预测，用于拟合 Temperature / 拒识阈值 /
conformal 分位数；Val 与 Test 只用于报告（Test 不拟合任何参数）。

产出（本地 artifacts/ice_type/v33/oof/）：
- c1_train_oof_logits.npz（OOF logits + fold index + y + camera_ids）

用法：
    python scripts/run_v33_oof_calibration.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.training.ice_type.v31_train import (
    TrainConfig,
    predict_torch_head,
    train_torch_head,
)
from grid_ice_vision.training.ice_type.v32_eval import seed_everything
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32
from grid_ice_vision.training.ice_type.v33_protocol import (
    C1_HEAD_KWARGS,
    C1_READOUT,
    CHECKPOINT_DIR,
    EMBED_DIM,
    LAYERS,
    V33_DIR,
    ensure_v33_dirs,
    load_v33_caches,
    load_v33_masks,
)

OOF_DIR = V33_DIR / "oof"


def _make_folds(groups: np.ndarray, n_folds: int = 4, seed: int = 42) -> np.ndarray:
    """把 group 均衡分配到 n_folds 折（按组大小贪心装箱，固定 Seed）。"""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    rng = np.random.default_rng(seed)
    # 同大小打乱顺序
    keys = [(int(counts[i]), float(rng.random()), str(uniq[i])) for i in order]
    keys.sort(key=lambda t: (-t[0], t[1]))
    bins: list[list[str]] = [[] for _ in range(n_folds)]
    sizes = [0] * n_folds
    for cnt, _, g in keys:
        j = int(np.argmin(sizes))
        bins[j].append(g)
        sizes[j] += cnt
    fold_map = {g: j for j, gs in enumerate(bins) for g in gs}
    return np.asarray([fold_map[str(g)] for g in groups.tolist()], dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="跳过已完成且落盘的折")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()

    caches = load_v33_caches(("train",))
    masks = load_v33_masks(("train",))
    tr = caches["train"]
    y_all = np.asarray(tr["y"], dtype=np.int64)
    cams_all = np.asarray(tr["monitor_ids"]).astype(str)
    ids_all = np.asarray(tr["image_ids"]).astype(str)
    # 分组单位：camera_id（比 image_id 严格，保证同一 Camera 不跨折）
    folds = _make_folds(cams_all, n_folds=args.n_folds, seed=args.seed)
    oof_logits = np.full((len(y_all), 4), np.nan, dtype=np.float32)
    per_fold: list[dict[str, Any]] = []
    # 统一 tensor（float16 存储，前向转 float；patch_mask 存 float 0/1，TokenHeadV32 内部转 bool）
    toks_all = {
        "cls": torch.from_numpy(np.asarray(tr["cls"], dtype=np.float16)),
        "patch": torch.from_numpy(np.asarray(tr["patch"], dtype=np.float16)),
        "patch_mask": torch.from_numpy(np.asarray(masks["train"], dtype=np.float16)),
    }

    for fold in range(args.n_folds):
        fold_path = OOF_DIR / f"c1_oof_fold{fold}_seed{args.seed}.npz"
        if args.resume and fold_path.exists():
            with np.load(fold_path, allow_pickle=False) as z:
                idx = np.asarray(z["indices"], dtype=np.int64)
                lg = np.asarray(z["logits"], dtype=np.float32)
            oof_logits[idx] = lg
            print(f"[OOF] fold {fold} loaded from {fold_path} (n={len(idx)})", flush=True)
            continue
        t_fold = time.perf_counter()
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        seed_everything(args.seed + fold)
        # 内部再切出 Train 内 holdout 作 early stopping（按 Camera 分组的 1/8）
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        inner_groups = np.unique(cams_all[tr_idx])
        rng = np.random.default_rng(args.seed + 100 + fold)
        es_cams = set(
            rng.choice(inner_groups, size=max(1, len(inner_groups) // 8), replace=False).tolist()
        )
        es_mask = np.asarray([str(c) in es_cams for c in cams_all[tr_idx].tolist()])
        fit_idx = tr_idx[~es_mask]
        es_idx = tr_idx[es_mask]

        def _sub(indices: np.ndarray) -> dict[str, torch.Tensor]:
            return {k: v[indices] for k, v in toks_all.items()}

        head = TokenHeadV32(
            C1_READOUT,
            embed_dim=EMBED_DIM,
            num_layers=len(LAYERS),
            hidden=int(C1_HEAD_KWARGS["hidden"]),
            dropout=float(C1_HEAD_KWARGS["dropout"]),
            attn_hidden=int(C1_HEAD_KWARGS["attn_hidden"]),
        )
        cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=float(C1_HEAD_KWARGS["dropout"]),
            hidden=int(C1_HEAD_KWARGS["hidden"]),
            patience=args.patience,
            seed=args.seed + fold,
            device=args.device,
        )
        # 先在 train+es 上构造 head 以固定 seed；训练只在 fit_idx 上、early stop 在 es_idx 上
        # 注：train_torch_head 会再次 torch.manual_seed(cfg.seed)，与 V3.2 时机一致。
        head, info = train_torch_head(
            head,
            {"tokens": _sub(fit_idx)},
            y_all[fit_idx],
            {"tokens": _sub(es_idx)},
            y_all[es_idx],
            cfg=cfg,
        )
        ckpt = CHECKPOINT_DIR / f"oof_fold{fold}_seed{args.seed}.pt"
        ckpt_tmp = ckpt.with_suffix(".tmp.pt")
        torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, ckpt_tmp)
        ckpt_tmp.replace(ckpt)
        lg = np.asarray(
            predict_torch_head(head, {"tokens": _sub(va_idx)}, device=args.device), dtype=np.float32
        )
        oof_logits[va_idx] = lg
        tmp = fold_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, indices=va_idx, logits=lg, y=y_all[va_idx])
        tmp.replace(fold_path)
        peak_mb = (
            round(torch.cuda.max_memory_allocated(args.device) / (1024**2), 1)
            if args.device.startswith("cuda")
            else None
        )
        per_fold.append(
            {
                "fold": fold,
                "n_fit": len(fit_idx),
                "n_es": len(es_idx),
                "n_oof": len(va_idx),
                "oof_macro_f1": round(float(macro_f1(lg.argmax(1), y_all[va_idx], 4)), 4),
                "best_epoch": info.get("best_epoch"),
                "train_seconds": info.get("train_seconds"),
                "fold_wall_seconds": round(time.perf_counter() - t_fold, 1),
                "peak_gpu_memory_mb": peak_mb,
            }
        )
        print(
            f"[OOF] fold {fold} done: n_oof={len(va_idx)} macro_f1={per_fold[-1]['oof_macro_f1']}",
            flush=True,
        )

    if not np.isfinite(oof_logits).all():
        raise RuntimeError("OOF logits 存在未填充/非有限值")
    out = OOF_DIR / f"c1_train_oof_logits_seed{args.seed}.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        logits=oof_logits,
        y=y_all,
        image_ids=ids_all,
        camera_ids=cams_all,
        folds=folds,
        seed=np.asarray([args.seed]),
    )
    tmp.replace(out)
    overall = round(float(macro_f1(oof_logits.argmax(1), y_all, 4)), 4)
    print(
        f"[OOF] all folds done in {time.perf_counter() - t0:.1f}s: Train OOF Macro-F1={overall} -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
