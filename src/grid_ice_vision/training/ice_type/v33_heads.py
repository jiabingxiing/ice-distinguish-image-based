"""PLAN V3.3 P5：冻结 C1 表征上的轻量分类头、损失与原型分类器。

模块提供：
- 头：Linear、Cosine（L2 归一化 + 可学习温度/权重）、MLP（复用 V3.2 `FeatureHead`）；
- 损失：标准 CE、mild class-weighted CE、effective-number CE、Focal、Logit Adjustment、
  Label Smoothing（逐项单独使用，不叠加）；
- 统一训练循环（AdamW + cosine + early stopping on val Macro-F1，固定 Seed）；
- 原型分类器（单原型 / 少量类内原型，原型数在 Train 内 Group-CV 选择）。

只依赖传入的冻结特征数组，不读文件、不写文件、不使用全局隐式 GPU 状态。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.training.ice_type.v31_train import FeatureHead

#: 类别顺序固定（与 ICE_TYPE_FOUR_CLASSES 一致）
N_CLASSES = 4


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ heads


class LinearHead(nn.Module):
    """LayerNorm + Dropout + 单层线性分类器。"""

    def __init__(self, in_dim: int, num_classes: int = N_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(self.drop(self.norm(x)))


class CosineHead(nn.Module):
    """L2 归一化特征 + L2 归一化类权重 + 可学习温度（初始 10）。"""

    def __init__(self, in_dim: int, num_classes: int = N_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim) * 0.01)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, x: Tensor) -> Tensor:
        z = F.normalize(self.norm(x), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.drop(self.scale * (z @ w.t()))


class MLPHead(nn.Module):
    """V3.2 同结构轻量 MLP 头（LayerNorm + 512 隐层 + GELU）。"""

    def __init__(
        self, in_dim: int, num_classes: int = N_CLASSES, hidden: int = 512, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.head = FeatureHead(in_dim, num_classes, hidden, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(x)


def build_head(kind: str, in_dim: int, *, hidden: int = 512, dropout: float = 0.2) -> nn.Module:
    if kind == "linear":
        return LinearHead(in_dim, N_CLASSES, dropout)
    if kind == "cosine":
        return CosineHead(in_dim, N_CLASSES, dropout)
    if kind == "mlp":
        return MLPHead(in_dim, N_CLASSES, hidden, dropout)
    raise ValueError(f"未知 head kind={kind!r}")


# ------------------------------------------------------------------ losses


@dataclass(frozen=True)
class LossSpec:
    """一个损失配置（逐项单独使用，不叠加）。"""

    name: str
    kind: str  # ce | mild_ce | effective_ce | focal | logit_adjust | label_smoothing
    alpha: float = 0.5  # mild_ce 的幂次
    beta: float = 0.999  # effective_ce 的 beta
    gamma: float = 2.0  # focal 的 gamma
    tau: float = 1.0  # logit_adjust 的温度
    smoothing: float = 0.1  # label_smoothing
    description: str = ""


def class_weights(
    kind: str, y_train: np.ndarray, *, alpha: float = 0.5, beta: float = 0.999
) -> np.ndarray:
    """按训练集计数计算类别权重（归一化到均值 1）。"""
    yy = np.asarray(y_train, dtype=np.int64)
    counts = np.bincount(yy, minlength=N_CLASSES).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if kind == "mild_ce":
        w = (counts.sum() / counts) ** alpha
    elif kind == "effective_ce":
        w = (1.0 - beta) / (1.0 - beta**counts)
    else:
        w = np.ones(N_CLASSES, dtype=np.float64)
    w = w / w.mean()
    return w.astype(np.float32)


def focal_loss(
    logits: Tensor, target: Tensor, *, gamma: float = 2.0, weight: Tensor | None = None
) -> Tensor:
    """多分类 Focal Loss：CE 的 (1 - p_t)^gamma 加权。"""
    ce = F.cross_entropy(logits, target, reduction="none", weight=weight)
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def log_prior_from_counts(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=N_CLASSES).astype(
        np.float64
    )
    counts = np.maximum(counts, 1.0)
    return np.log(counts / counts.sum()).astype(np.float32)


def compute_loss(
    logits: Tensor,
    target: Tensor,
    spec: LossSpec,
    *,
    class_weight: Tensor | None = None,
    log_prior: Tensor | None = None,
) -> Tensor:
    """按 LossSpec 计算训练损失（逐项单独）。"""
    if spec.kind == "ce":
        return F.cross_entropy(logits, target)
    if spec.kind in ("mild_ce", "effective_ce"):
        return F.cross_entropy(logits, target, weight=class_weight)
    if spec.kind == "focal":
        return focal_loss(logits, target, gamma=spec.gamma, weight=class_weight)
    if spec.kind == "logit_adjust":
        if log_prior is None:
            raise ValueError("logit_adjust 需要 log_prior")
        return F.cross_entropy(logits + spec.tau * log_prior.unsqueeze(0), target)
    if spec.kind == "label_smoothing":
        return F.cross_entropy(logits, target, label_smoothing=spec.smoothing)
    raise ValueError(f"未知 loss kind={spec.kind!r}")


# ------------------------------------------------------------------ training


@torch.no_grad()
def predict_head(
    head: nn.Module, x: np.ndarray, *, device: str = "cpu", batch_size: int = 512
) -> np.ndarray:
    head.eval().to(device)
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
    parts: list[np.ndarray] = []
    for start in range(0, len(xt), batch_size):
        lg = head(xt[start : start + batch_size].to(device))
        parts.append(lg.float().cpu().numpy())
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, N_CLASSES), dtype=np.float32)


def macro_f1_np(pred: np.ndarray, y: np.ndarray, n_classes: int = N_CLASSES) -> float:
    from grid_ice_vision.evaluation.classification import macro_f1

    return float(macro_f1(pred, y, n_classes))


@dataclass
class HeadTrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    hidden: int = 512
    patience: int = 8
    seed: int = 42
    device: str = "cuda:0"


def train_head(
    head: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    loss_spec: LossSpec,
    cfg: HeadTrainConfig,
    logit_adjust_post: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """统一训练循环：AdamW + CosineAnnealingLR + early stopping（按 val Macro-F1）。"""
    seed_everything(cfg.seed)
    ytr = np.asarray(y_train, dtype=np.int64)
    yva = np.asarray(y_val, dtype=np.int64)
    xtr = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    xva = torch.from_numpy(np.asarray(x_val, dtype=np.float32))
    ytr_t = torch.from_numpy(ytr)
    torch.from_numpy(yva)
    head = head.to(cfg.device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    gen = torch.Generator().manual_seed(cfg.seed)
    class_weight = None
    if loss_spec.kind in ("mild_ce", "effective_ce", "focal"):
        cw = class_weights(
            loss_spec.kind if loss_spec.kind != "focal" else "mild_ce",
            ytr,
            alpha=loss_spec.alpha,
            beta=loss_spec.beta,
        )
        class_weight = torch.from_numpy(cw).to(cfg.device)
    log_prior = None
    if loss_spec.kind == "logit_adjust":
        log_prior = torch.from_numpy(log_prior_from_counts(ytr)).to(cfg.device)
    best_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    best_epoch = -1
    bad = 0
    history: list[dict[str, Any]] = []
    n = len(xtr)

    @torch.no_grad()
    def _eval() -> tuple[np.ndarray, float]:
        head.eval()
        parts = []
        for s in range(0, len(xva), 512):
            lg = head(xva[s : s + 512].to(cfg.device))
            if logit_adjust_post and log_prior is not None:
                lg = lg + loss_spec.tau * log_prior.unsqueeze(0)
            parts.append(lg.float().cpu().numpy())
        lg = np.concatenate(parts, axis=0)
        return lg, macro_f1_np(lg.argmax(1), yva)

    for epoch in range(cfg.epochs):
        head.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            lg = head(xtr[idx].to(cfg.device))
            loss = compute_loss(
                lg,
                ytr_t[idx].to(cfg.device),
                loss_spec,
                class_weight=class_weight,
                log_prior=log_prior,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        _lg_val, val_f1 = _eval()
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total / max(n, 1), 5),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_run": len(history),
        "history": history,
    }


# ------------------------------------------------------------------ prototypes


def _l2(z: np.ndarray) -> np.ndarray:
    a = np.asarray(z, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def fit_prototypes(
    z_train: np.ndarray, y_train: np.ndarray, k: int = 1, *, seed: int = 42
) -> np.ndarray:
    """每类 k 个原型（L2 归一化特征）；k=1 时即类均值。返回 (C*k, D)。"""
    from sklearn.cluster import KMeans

    z = _l2(z_train)
    yy = np.asarray(y_train, dtype=np.int64)
    protos: list[np.ndarray] = []
    for c in range(N_CLASSES):
        zc = z[yy == c]
        if zc.shape[0] == 0:
            protos.append(np.zeros((k, z.shape[1]), dtype=np.float32))
            continue
        if k <= 1 or zc.shape[0] <= k:
            mu = zc.mean(axis=0)
            mu = mu / max(float(np.linalg.norm(mu)), 1e-12)
            protos.append(np.repeat(mu[None, :], k, axis=0))
            continue
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        km.fit(zc)
        centers = _l2(km.cluster_centers_)
        protos.append(centers.astype(np.float32))
    return np.concatenate(protos, axis=0)  # (C*k, D)


def predict_prototypes(z: np.ndarray, prototypes: np.ndarray, k: int = 1) -> np.ndarray:
    """余弦相似度最大原型所属类别（每类 k 个原型连续排列）。"""
    zz = _l2(z)
    sim = zz @ prototypes.T  # (N, C*k)
    cls = np.arange(sim.shape[1]) // max(k, 1)
    # 每类取该样本与 k 个原型的最大相似度
    scores = np.stack([sim[:, cls == c].max(axis=1) for c in range(N_CLASSES)], axis=1)
    return scores


def select_prototype_k_groupcv(
    z_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    *,
    k_values: tuple[int, ...] = (1, 2, 3),
    n_folds: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """在 Train 内按 near_dup_group 分组做 CV，选择每类原型数 k。"""
    z = _l2(z_train)
    yy = np.asarray(y_train, dtype=np.int64)
    g = np.asarray([str(v) for v in groups])
    uniq = sorted(set(g.tolist()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    fold_of = {uniq[int(i)]: j % n_folds for j, i in enumerate(order)}
    folds = np.asarray([fold_of[v] for v in g.tolist()], dtype=np.int64)
    scores: dict[int, list[float]] = {k: [] for k in k_values}
    for fold in range(n_folds):
        tr = folds != fold
        va = folds == fold
        if not tr.any() or not va.any():
            continue
        for k in k_values:
            protos = fit_prototypes(z[tr], yy[tr], k=k, seed=seed)
            pred = predict_prototypes(z[va], protos, k=k).argmax(axis=1)
            scores[k].append(macro_f1_np(pred, yy[va]))
    means = {k: (round(float(np.mean(v)), 4) if v else None) for k, v in scores.items()}
    valid = {k: v for k, v in means.items() if v is not None}
    best_k = max(valid, key=lambda k: valid[k]) if valid else 1
    return {
        "k_values": list(k_values),
        "n_folds": n_folds,
        "group_key": "near_dup_group",
        "fold_macro_f1": {str(k): [round(float(x), 4) for x in v] for k, v in scores.items()},
        "mean_macro_f1": {str(k): v for k, v in means.items()},
        "best_k": int(best_k),
        "selection_data": "Train 内 Group-CV（near_dup_group 分组），不使用 Val/Test",
    }


# ------------------------------------------------------------------ token head training


def train_token_head_with_loss(
    head: nn.Module,
    train_tokens: dict[str, Tensor],
    y_train: np.ndarray,
    val_tokens: dict[str, Tensor],
    y_val: np.ndarray,
    *,
    loss_spec: LossSpec,
    cfg: HeadTrainConfig,
) -> tuple[nn.Module, dict[str, Any]]:
    """在 TokenHeadV32 上按 LossSpec 训练（训练循环与 V3.2 `train_torch_head` 同式）。

    与 `train_torch_head` 的唯一差别是损失函数：标准 CE → LossSpec（如温和类权重 CE）。
    其余（AdamW / cosine / early stopping on val Macro-F1 / 梯度裁剪 / 随机种子时机）保持一致。
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg.seed)
    head = head.to(cfg.device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    ytr = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    yva = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64))
    n_train = len(ytr)
    gen = torch.Generator().manual_seed(cfg.seed)
    class_weight = None
    if loss_spec.kind in ("mild_ce", "effective_ce", "focal"):
        cw = class_weights(
            loss_spec.kind if loss_spec.kind != "focal" else "mild_ce",
            y_train,
            alpha=loss_spec.alpha,
            beta=loss_spec.beta,
        )
        class_weight = torch.from_numpy(cw).to(cfg.device)
    log_prior = None
    if loss_spec.kind == "logit_adjust":
        log_prior = torch.from_numpy(log_prior_from_counts(y_train)).to(cfg.device)

    def _batch_logits(inputs: dict[str, Tensor], idx: Tensor) -> Tensor:
        toks = {
            k: v[idx].to(cfg.device).float() if k != "patch_mask" else v[idx].to(cfg.device).bool()
            for k, v in inputs.items()
            if k != "layers"
        }
        return head(toks)

    @torch.no_grad()
    def _eval() -> tuple[np.ndarray, float]:
        head.eval()
        parts: list[np.ndarray] = []
        n = len(yva)
        for start in range(0, n, 256):
            idx = torch.arange(start, min(start + 256, n))
            batch_lg = _batch_logits(val_tokens, idx)
            parts.append(batch_lg.float().cpu().numpy())
        out_lg = (
            np.concatenate(parts, axis=0) if parts else np.zeros((0, N_CLASSES), dtype=np.float32)
        )
        return out_lg, macro_f1_np(out_lg.argmax(1), y_val)

    best_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    best_epoch = -1
    bad = 0
    history: list[dict[str, Any]] = []
    for epoch in range(cfg.epochs):
        head.train()
        perm = torch.randperm(n_train, generator=gen)
        total = 0.0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            lg = _batch_logits(train_tokens, idx)
            loss = compute_loss(
                lg,
                ytr[idx].to(cfg.device),
                loss_spec,
                class_weight=class_weight,
                log_prior=log_prior,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        _, val_f1 = _eval()
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total / max(n_train, 1), 5),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_run": len(history),
        "history": history,
    }
