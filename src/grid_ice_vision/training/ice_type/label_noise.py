"""折外自置信度（v2.2 T14）：标签噪声审计的核心计算。只做数组计算，不读写文件。

借 Confident Learning 的思路：用「没见过这张图所属终端」的模型，看它给清单标签多大概率。
概率越低，标签越可疑。按终端分组是为了不让同一终端的背景同时出现在训练侧与预测侧。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def out_of_fold_self_confidence(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    c: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (自置信度, 折外预测标签, 折号)，三者也按输入顺序对齐。

    `groups` 是每张图的终端编号：同一终端的图只进同一折。折数超过终端数时按终端数收缩。
    训练侧缺某个类别时，该类别的折外概率记 0。
    """
    feats = np.asarray(X, dtype=np.float32)
    labels = np.asarray(y, dtype=np.int64).ravel()
    grp = np.asarray(groups).ravel()
    n = len(labels)
    n_classes = int(labels.max()) + 1 if n else 0
    confidence = np.full(n, np.nan)
    pred = np.full(n, -1, dtype=np.int64)
    fold_id = np.full(n, -1, dtype=np.int64)

    n_folds = max(2, min(n_splits, len(np.unique(grp))))
    for fold, (train_idx, held_idx) in enumerate(
        GroupKFold(n_splits=n_folds).split(feats, labels, grp)
    ):
        scaler = StandardScaler().fit(feats[train_idx])
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        clf.fit(scaler.transform(feats[train_idx]), labels[train_idx])
        proba = np.zeros((len(held_idx), n_classes))
        proba[:, clf.classes_] = clf.predict_proba(scaler.transform(feats[held_idx]))
        confidence[held_idx] = proba[np.arange(len(held_idx)), labels[held_idx]]
        pred[held_idx] = proba.argmax(axis=1)
        fold_id[held_idx] = fold
    return confidence, pred, fold_id
