"""T14（v2.2）：标注一致性统计与折外自置信度。"""

from __future__ import annotations

import numpy as np
import pytest
from scripts.audit_label_noise import confidence_by_split
from scripts.label_agreement import (
    between_reviewers,
    encode_labels,
    read_review_rows,
)

from grid_ice_vision.evaluation.label_agreement import (
    NONE_LABEL,
    UNCERTAIN,
    agreement_report,
    cohen_kappa,
    quadratic_kappa,
)
from grid_ice_vision.training.ice_type.label_noise import out_of_fold_self_confidence

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def test_identical_labels_give_kappa_one_and_zero_noise() -> None:
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    report = agreement_report(y, y.copy(), CLASSES)
    assert report["cohen_kappa"] == 1.0
    assert report["quadratic_kappa"] == 1.0
    assert report["noise_rate"] == 0.0
    assert report["agreement"] == 1.0
    assert all(v["changed_rate"] == 0.0 for v in report["per_class"].values())


def test_disjoint_labels_give_kappa_not_above_zero() -> None:
    original = np.array([0, 1, 0, 1])
    reviewed = np.array([2, 3, 2, 3])
    assert cohen_kappa(original, reviewed) <= 0.0


def test_half_changed_matches_hand_count() -> None:
    original = np.array([0, 0, 1, 1])
    reviewed = np.array([0, 1, 1, 2])
    report = agreement_report(original, reviewed, CLASSES)
    assert report["noise_rate"] == 0.5
    assert report["n_changed"] == 2
    assert report["agreement"] + report["noise_rate"] == 1.0, "一致率与噪声率互补，分母都是可比行数"
    assert report["n_compared"] == 4
    assert report["per_class"]["glaze"] == {
        "n": 2,
        "changed_rate": 0.5,
        "most_changed_to": "rime",
    }
    assert report["confusion"][0] == [1, 1, 0, 0]


def test_uncertain_reviews_are_counted_but_excluded_from_kappa() -> None:
    original = np.array([0, 1, 2])
    reviewed = np.array([0, UNCERTAIN, 2])
    report = agreement_report(original, reviewed, CLASSES)
    assert report["n_uncertain"] == 1
    assert report["n_compared"] == 2
    assert report["cohen_kappa"] == 1.0
    # 分母是可比的 2 张，不是全部 3 张
    assert report["agreement"] == 1.0


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError, match="长度不一致"):
        agreement_report(np.zeros(3, dtype=int), np.zeros(2, dtype=int), CLASSES)
    with pytest.raises(ValueError, match="未知类别"):
        agreement_report(np.array([0, 9]), np.array([0, 0]), CLASSES)


def test_quadratic_kappa_penalises_far_errors_more() -> None:
    original = np.array([0, 1, 2, 3])
    near = np.array([1, 0, 3, 2])
    far = np.array([3, 2, 1, 0])
    assert quadratic_kappa(original, near) > quadratic_kappa(original, far)


def _clustered(n_per_class: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """四簇线性可分特征：每类 40 张，分布在 8 个终端（每终端 20 张）。"""
    rng = np.random.default_rng(seed)
    centers = np.eye(4, dtype=np.float32) * 6.0
    y = np.repeat(np.arange(4), n_per_class)
    X = centers[y] + rng.normal(0.0, 0.5, size=(len(y), 4)).astype(np.float32)
    groups = np.repeat(np.arange(8), len(y) // 8)
    return X, y, groups


def test_clean_labels_get_higher_confidence_than_flipped_labels() -> None:
    X, y, groups = _clustered()
    clean_conf, clean_pred, folds = out_of_fold_self_confidence(X, y, groups)
    rng = np.random.default_rng(1)
    flipped_idx = rng.choice(len(y), size=len(y) // 4, replace=False)
    flipped = y.copy()
    flipped[flipped_idx] = (flipped[flipped_idx] + 1) % 4  # 四分之一的图被标成相邻类
    noisy_conf, _noisy_pred, _folds = out_of_fold_self_confidence(X, flipped, groups)

    assert (folds >= 0).all() and len(np.unique(folds)) == 5
    assert (clean_pred == y).mean() > 0.9
    # 被改错的图应当排在最可疑的一端：它们的自置信度远低于干净图
    assert noisy_conf[flipped_idx].mean() < 0.5
    assert noisy_conf[flipped_idx].mean() < clean_conf.mean()
    assert ((clean_conf >= 0) & (clean_conf <= 1)).all()


def test_train_confidence_is_invariant_to_eval_label_flips() -> None:
    n_per_class = 40
    centers = np.eye(4, dtype=np.float32) * 6.0
    y = np.repeat(np.arange(4), n_per_class)
    X = centers[y] + np.random.default_rng(0).normal(0.0, 0.5, (len(y), 4)).astype(np.float32)
    groups = np.tile(np.arange(8), len(y) // 8)
    rng = np.random.default_rng(3)
    rng.shuffle(groups)
    split_of = np.array(["train", "val", "test"])[np.arange(len(y)) % 3]
    train = split_of == "train"
    baseline, _, fold = confidence_by_split(
        X, y, groups, split_of, n_splits=5, n_classes=4
    )
    changed = y.copy()
    changed[~train] = (changed[~train] + 1) % 4
    after, _, after_fold = confidence_by_split(
        X, changed, groups, split_of, n_splits=5, n_classes=4
    )
    np.testing.assert_allclose(after[train], baseline[train])
    np.testing.assert_array_equal(after_fold[train], fold[train])
    assert (fold[~train] == -1).all()
    assert np.isfinite(after).all()


def test_self_confidence_never_leaks_a_group_across_folds() -> None:
    X, y, groups = _clustered()
    _conf, _pred, folds = out_of_fold_self_confidence(X, y, groups)
    # 同一终端的所有图必须在同一折
    for g in np.unique(groups):
        assert len(np.unique(folds[groups == g])) == 1


def test_review_csv_helpers(tmp_path) -> None:
    csv_path = tmp_path / "review.csv"
    csv_path.write_text(
        "image_id,reviewed_label,reviewer\n"
        "a,glaze,e1\nb,uncertain,e1\nc,rime,e1\n"
        "a,glaze,e2\nb,wet_snow,e2\nc,rime,e2\n",
        encoding="utf-8",
    )
    rows = read_review_rows(csv_path)
    assert encode_labels([r["reviewed_label"] for r in rows], CLASSES).tolist() == [
        0,
        UNCERTAIN,
        1,
        0,
        2,
        1,
    ]
    with pytest.raises(ValueError, match="未知类别名"):
        encode_labels(["frost"], CLASSES)
    with pytest.raises(ValueError, match="未知类别名"):
        encode_labels([""], CLASSES)  # 空白 = 还没标，不能当成「拿不准」

    image_ids = [r["image_id"] for r in rows]
    reviewers = [r["reviewer"] for r in rows]
    reviewed = encode_labels([r["reviewed_label"] for r in rows], CLASSES)
    assert between_reviewers(image_ids, reviewers, reviewed) == {
        "e1|e2": {
            "n_common": 3,
            "n_compared": 2,
            "agreement": 1.0,
            "cohen_kappa": 1.0,
        }
    }


def test_between_reviewers_excludes_none_answers() -> None:
    got = between_reviewers(
        ["a", "b", "c", "a", "b", "c"],
        ["e1", "e1", "e1", "e2", "e2", "e2"],
        np.array([0, NONE_LABEL, UNCERTAIN, 0, 1, 1]),
    )
    assert got == {"e1|e2": {"n_common": 3, "n_compared": 1, "agreement": 1.0, "cohen_kappa": 0.0}}
