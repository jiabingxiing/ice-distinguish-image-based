"""折外自置信度（v2.2 T14）：标签噪声审计的核心计算。只做数组计算，不读写文件。

借 Confident Learning 的思路：用「没见过这张图所属终端」的模型，看它给清单标签多大概率。
概率越低，标签越可疑。按终端分组是为了不让同一终端的背景同时出现在训练侧与预测侧。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def heldout_self_confidence(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_pred: np.ndarray,
    y_pred: np.ndarray,
    *,
    c: float = 1.0,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """只用 `fit` 行的标签拟合，返回 `pred` 行的自置信度与预测标签。

    `n_classes` 固定概率列顺序；拟合侧缺少某个类别时，该类别的概率为 0。
    """
    feats = np.asarray(X_fit, dtype=np.float32)
    labels = np.asarray(y_fit, dtype=np.int64).ravel()
    pred_feats = np.asarray(X_pred, dtype=np.float32)
    pred_labels = np.asarray(y_pred, dtype=np.int64).ravel()
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        raise ValueError("拟合侧至少需要两个类别")
    scaler = StandardScaler().fit(feats)
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    clf.fit(scaler.transform(feats), labels)
    proba = np.zeros((len(pred_labels), n_classes), dtype=np.float64)
    proba[:, clf.classes_] = clf.predict_proba(scaler.transform(pred_feats))
    return proba[np.arange(len(pred_labels)), pred_labels], proba.argmax(axis=1)


def out_of_fold_self_confidence(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    c: float = 1.0,
    n_classes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (自置信度, 折外预测标签, 折号)，三者也按输入顺序对齐。

    `groups` 是每张图的终端编号：同一终端的图只进同一折。折数超过终端数时按终端数收缩。
    训练侧缺某个类别时，该类别的折外概率记 0。
    """
    feats = np.asarray(X, dtype=np.float32)
    labels = np.asarray(y, dtype=np.int64).ravel()
    grp = np.asarray(groups).ravel()
    n = len(labels)
    k = int(labels.max()) + 1 if n_classes is None and n else int(n_classes or 0)
    if k <= 0 or (labels.size and (labels.min() < 0 or labels.max() >= k)):
        raise ValueError("标签下标超出类别范围")
    confidence = np.full(n, np.nan)
    pred = np.full(n, -1, dtype=np.int64)
    fold_id = np.full(n, -1, dtype=np.int64)

    n_folds = max(2, min(n_splits, len(np.unique(grp))))
    for fold, (train_idx, held_idx) in enumerate(
        GroupKFold(n_splits=n_folds).split(feats, labels, grp)
    ):
        confidence[held_idx], pred[held_idx] = heldout_self_confidence(
            feats[train_idx],
            labels[train_idx],
            feats[held_idx],
            labels[held_idx],
            c=c,
            n_classes=k,
        )
        fold_id[held_idx] = fold
    return confidence, pred, fold_id
