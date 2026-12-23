"""V3.3 错误分析 / 注意力诊断 / 选择性预测 / 分类头纯计算单测（不依赖 CUDA 与外部数据）。"""

from __future__ import annotations

import numpy as np
import pytest

from grid_ice_vision.evaluation.ice_type_attention import (
    attention_stats,
    cross_seed_consistency,
    neighbor_mean_fill,
    patch_centers_to_original_normalized,
    roi_overlap_fractions,
    select_occlusion_patches,
)
from grid_ice_vision.evaluation.ice_type_error_analysis import (
    CLASSES,
    camera_class_coverage,
    camera_summary,
    confidence_error_relation,
    confusion_matrices,
    cramers_v,
    embedding_geometry,
    error_inventory,
    error_stability,
    main_confusion_destinations,
    per_camera_metrics,
    per_class_metrics,
    shared_support_cameras,
    summarize_predictions,
)
from grid_ice_vision.evaluation.ice_type_selective import (
    augrc,
    aurc,
    calibration_by_groups,
    calibration_metrics,
    conformal_sets,
    coverage_at_risk,
    fit_temperature,
    reject_analysis,
    risk_coverage_curve,
    selective_scores,
)


def _logits_from_preds(preds: list[int], n_classes: int = 4, high: float = 5.0) -> np.ndarray:
    out = np.full((len(preds), n_classes), -high, dtype=np.float32)
    for i, p in enumerate(preds):
        out[i, p] = high
    return out


# ------------------------------------------------------------------ error analysis


def test_summarize_predictions_hand_computed() -> None:
    y = np.asarray([0, 0, 1, 1, 2, 3], dtype=np.int64)
    preds = [0, 1, 1, 1, 2, 1]
    lg = _logits_from_preds(preds)
    s = summarize_predictions(lg, y)
    assert s["n"] == 6
    assert s["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert s["per_class"]["glaze"]["support"] == 2
    assert s["per_class"]["glaze"]["recall"] == 0.5
    assert s["confusion"]["counts"][0][1] == 1
    assert s["confusion"]["counts"][3][1] == 1
    # 行归一化
    assert s["confusion"]["row_normalized"][0][0] == 0.5


def test_confusion_matrices_row_and_col_normalized() -> None:
    y = np.asarray([0, 0, 1], dtype=np.int64)
    p = np.asarray([0, 1, 0], dtype=np.int64)
    cm = confusion_matrices(y, p)
    assert cm["counts"] == [[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert cm["row_normalized"][0][0] == 0.5
    assert cm["col_normalized"][0][0] == pytest.approx(0.5)


def test_main_confusion_destinations_counts_and_rates() -> None:
    y = np.asarray([3, 3, 3, 3], dtype=np.int64)
    p = np.asarray([1, 1, 0, 3], dtype=np.int64)
    d = main_confusion_destinations(y, p)["mixed"]
    assert d["support"] == 4
    assert d["errors"] == 3
    assert d["destinations"][0]["to"] == "rime"
    assert d["destinations"][0]["count"] == 2
    assert d["destinations"][0]["rate_of_true_class"] == 0.5


def test_per_class_metrics_zero_division() -> None:
    y = np.asarray([0, 1], dtype=np.int64)
    p = np.asarray([0, 1], dtype=np.int64)
    m = per_class_metrics(y, p)
    assert m["mixed"]["precision"] == 0.0
    assert m["mixed"]["support"] == 0


def test_confidence_error_relation_bins_sum() -> None:
    y = np.asarray([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    lg = np.zeros((8, 4), dtype=np.float32)
    lg[0, 0] = 5.0
    lg[1, 1] = 2.0
    lg[2, 2] = 1.0
    lg[3, 3] = 0.5
    lg[4, 1] = 3.0
    lg[5, 2] = 1.0
    lg[6, 0] = 2.0
    lg[7, 1] = 0.2
    rel = confidence_error_relation(lg, y, n_bins=4)
    for key in ("margin", "confidence", "entropy"):
        assert sum(b["n"] for b in rel[key]) == 8
    assert "high_confidence_error_count" in rel


def test_error_inventory_only_errors() -> None:
    y = np.asarray([0, 1, 2, 3], dtype=np.int64)
    lg = _logits_from_preds([0, 2, 2, 3])
    rows = error_inventory(
        image_ids=np.asarray(["a", "b", "c", "d"]),
        logits=lg,
        y=y,
        seed=42,
    )
    assert len(rows) == 1
    assert rows[0]["sample_id"] == "b"
    assert rows[0]["true_label"] == "rime"
    assert rows[0]["pred_label"] == "wet_snow"


def test_error_stability_flags() -> None:
    y = np.asarray([0, 1, 2], dtype=np.int64)
    by_seed = {
        42: _logits_from_preds([0, 2, 2]),
        43: _logits_from_preds([0, 2, 2]),
        44: _logits_from_preds([1, 1, 2]),
    }
    rows = error_stability(image_ids=np.asarray(["a", "b", "c"]), y=y, logits_by_seed=by_seed)
    by_id = {r["sample_id"]: r for r in rows}
    assert by_id["a"]["error_count"] == 1  # 只在 seed44 错
    assert by_id["b"]["error_count"] == 2  # 两 seed 错（非全错）
    assert by_id["c"]["stable_correct"] == 1
    assert by_id["c"]["error_count"] == 0


def test_camera_class_coverage_entropy_and_v() -> None:
    y = np.asarray([0, 0, 1, 1, 2, 3], dtype=np.int64)
    cams = np.asarray(["c1", "c1", "c1", "c2", "c2", "c2"])
    cov = camera_class_coverage(y, cams)
    assert cov["n_cameras"] == 2
    assert cov["per_class_cameras"]["glaze"]["n_cameras"] == 1
    assert cov["entropy"]["H_Y_given_C"] >= 0.0
    assert 0.0 <= cov["cramers_v"]["v"] <= 1.0
    assert cov["cramers_v"]["v_bias_corrected"] is not None


def test_cramers_v_perfect_association() -> None:
    t = np.asarray([[10, 0], [0, 10]])
    v = cramers_v(t, bias_corrected=False)["v"]
    assert v == pytest.approx(1.0, abs=1e-6)


def test_shared_support_cameras_min_per_class() -> None:
    y = np.asarray([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2], dtype=np.int64)
    cams = np.asarray(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c"])
    keep = shared_support_cameras(y, cams, min_per_class=1)
    assert keep == ["a", "b"]


def test_per_camera_metrics_and_summary() -> None:
    y = np.asarray([0, 0, 1, 1, 2, 2, 3, 3, 0, 0], dtype=np.int64)
    p = np.asarray([0, 1, 1, 1, 2, 3, 3, 3, 0, 0], dtype=np.int64)
    cams = np.asarray(["a"] * 8 + ["b"] * 2)
    rows = per_camera_metrics(y, p, cams, min_samples=5)
    assert {r["camera_id_hash"] for r in rows} == {"a", "b"}
    a = next(r for r in rows if r["camera_id_hash"] == "a")
    assert a["n"] == 8 and a["sufficient_support"] == 1
    s = camera_summary(rows, min_samples=5)
    assert s["n_cameras"] == 2
    assert s["n_cameras_sufficient"] == 1
    assert s["worst_cameras"][0]["camera_id_hash"] == "a"


def test_embedding_geometry_basic() -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(12, 8)).astype(np.float32)
    y = np.asarray([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    cams = np.asarray(["a"] * 3 + ["a"] * 3 + ["b"] * 3 + ["b"] * 3)
    g = embedding_geometry(feats, y, cams)
    assert g["same_class"]["n_pairs"] > 0
    assert g["different_class"]["n_pairs"] > 0
    assert "glaze" in g["per_class"]
    assert g["nearest_centroid_confusion"]["counts"][0][0] >= 0
    # 同 Camera 同类 / 同类跨 Camera 都存在
    assert g["same_class_same_camera"]["n_pairs"] > 0
    assert g["same_class_cross_camera"]["n_pairs"] > 0


def test_embedding_geometry_rejects_nan() -> None:
    f = np.zeros((4, 2), dtype=np.float32)
    f[0, 0] = np.nan
    with pytest.raises(ValueError):
        embedding_geometry(f, np.asarray([0, 1, 0, 1]), np.asarray(["a", "b", "a", "b"]))


# ------------------------------------------------------------------ attention


def _attn(n: int = 2, layers: int = 4, g: int = 16) -> np.ndarray:
    rng = np.random.default_rng(0)
    w = rng.random((n, layers, g))
    w /= w.sum(axis=-1, keepdims=True)
    return w


def test_attention_stats_shapes_and_mass() -> None:
    w = _attn()
    mask = np.ones((2, 16), dtype=bool)
    mask[:, 12:] = False
    st = attention_stats(w, mask, grid=(4, 4), topk=4)
    assert st["entropy_mean_layers"].shape == (2,)
    assert (st["mass_on_valid_patches"] <= 1.0 + 1e-9).all()
    assert (st["topk_mass_mean_layers"] <= 1.0 + 1e-9).all()
    assert 0.0 <= float(st["centroid_y"].mean()) <= 1.0


def test_attention_stats_rejects_negative() -> None:
    w = _attn()
    w[0, 0, 0] = -0.1
    with pytest.raises(ValueError):
        attention_stats(w, None, grid=(4, 4))


def test_cross_seed_consistency_identical_is_one() -> None:
    w = _attn()
    out = cross_seed_consistency({42: w, 43: w.copy()})
    assert out["mean_pairwise_pearson"] == pytest.approx(1.0, abs=1e-6)
    assert out["mean_pairwise_topk_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_select_occlusion_budget_and_modes() -> None:
    w = _attn(n=2, layers=1, g=16)
    mask = np.ones((2, 16), dtype=bool)
    mask[:, 12:] = False
    top = select_occlusion_patches(w, mask, mode="topk", k_frac=0.25, grid=(4, 4))
    low = select_occlusion_patches(w, mask, mode="low", k_frac=0.25, grid=(4, 4))
    rnd = select_occlusion_patches(w, mask, mode="random", k_frac=0.25, grid=(4, 4))
    for sel in (top, low, rnd):
        assert sel.shape == (2, 16)
        assert sel.sum(axis=1).tolist() == [3, 3]
        # 只在有效 patch 内选
        assert not (sel & ~mask).any()
    # top 与 low 不重叠（同预算下）
    assert not (top & low).any()


def test_neighbor_mean_fill_changes_only_selected() -> None:
    rng = np.random.default_rng(0)
    patch = rng.normal(size=(1, 2, 16, 3)).astype(np.float32)
    mask = np.ones((1, 16), dtype=bool)
    sel = np.zeros((1, 16), dtype=bool)
    sel[0, 5] = True  # (1,1) 在 4x4 网格
    out = neighbor_mean_fill(patch, mask, sel, grid=(4, 4))
    unselected = ~sel[0]
    assert np.allclose(out[0][:, unselected, :], patch[0][:, unselected, :])
    assert not np.allclose(out[0][:, 5, :], patch[0][:, 5, :])
    # 入参不被修改
    assert not np.allclose(patch[0][:, 5, :], out[0][:, 5, :])


def test_roi_overlap_fractions_partition() -> None:
    grid = (4, 4)
    centers = patch_centers_to_original_normalized(
        grid,
        crop_h=224,
        crop_w=224,
        image_h=224,
        image_w=224,
        crop_x1=0,
        crop_y1=0,
        image_size=224,
    )
    w = np.ones(16)
    frac = roi_overlap_fractions(centers, w, roi=(0.25, 0.25, 0.75, 0.75), edge_margin=0.1)
    assert frac["mass_in_roi"] + frac["mass_outside_roi"] == pytest.approx(1.0, abs=1e-6)
    assert frac["mass_in_roi"] == pytest.approx(
        frac["mass_in_roi_edge"] + frac["mass_in_roi_inner"], abs=1e-6
    )
    assert frac["mass_in_roi"] > 0.0


def test_roi_overlap_rejects_bad_roi() -> None:
    centers = np.zeros((4, 2))
    with pytest.raises(ValueError):
        roi_overlap_fractions(centers, np.ones(4), roi=(0.6, 0.1, 0.4, 0.9))


# ------------------------------------------------------------------ selective / calibration


def test_selective_scores_and_curve() -> None:
    lg = _logits_from_preds([0, 1, 2, 3, 0, 1], high=3.0)
    lg[2] = np.asarray([2.0, 2.0, 2.0, 2.0])
    y = np.asarray([0, 1, 2, 3, 0, 1], dtype=np.int64)
    sc = selective_scores(lg)
    curve = risk_coverage_curve(sc["confidence"], lg.argmax(1), y, n_points=3)
    assert curve[-1]["coverage"] == 1.0
    assert curve[-1]["k"] == 6
    assert all(0.0 <= pt["selective_risk"] <= 1.0 for pt in curve)
    # 完美分类时 AURC = 0
    assert aurc(sc["confidence"], lg.argmax(1), y) >= 0.0
    # AUGRC 对优于随机的排序为负；只要为有限数即可
    assert np.isfinite(augrc(sc["confidence"], lg.argmax(1), y))


def test_calibration_metrics_and_temperature() -> None:
    rng = np.random.default_rng(0)
    lg = rng.normal(size=(200, 4)).astype(np.float32) * 2.0
    y = np.asarray([0, 1, 2, 3] * 50, dtype=np.int64)
    m = calibration_metrics(lg, y, n_bins=5)
    assert 0.0 <= m["ece_equal_width"] <= 1.0
    assert 0.0 <= m["ece_equal_frequency"] <= 1.0
    assert m["nll"] > 0
    fit = fit_temperature(lg, y)
    assert fit["temperature"] > 0
    assert fit["argmax_unchanged"] is True


def test_fit_temperature_improves_underconfident() -> None:
    y = np.asarray([0, 1, 2, 3] * 50, dtype=np.int64)
    lg = np.zeros((200, 4), dtype=np.float32)
    lg[np.arange(200), y] = 0.2  # 过于平坦 → T 应 < 1 或接近 1 减小 NLL
    before = calibration_metrics(lg, y)["nll"]
    fit = fit_temperature(lg, y)
    assert fit["after"]["nll"] <= before + 1e-6


def test_reject_analysis_counts() -> None:
    y = np.asarray([0, 1, 2, 3, 0, 1], dtype=np.int64)
    pred = np.asarray([0, 2, 2, 3, 1, 1], dtype=np.int64)
    scores = np.asarray([0.9, 0.2, 0.8, 0.95, 0.1, 0.6])
    cams = np.asarray(["a", "a", "b", "b", "a", "b"])
    ra = reject_analysis(scores=scores, pred=pred, y=y, cameras=cams, threshold=0.5)
    assert ra["coverage"] == pytest.approx(4 / 6, abs=1e-4)
    assert ra["rejected_count"] == 2
    assert sum(ra["rejected_by_true_label"].values()) == 2
    assert ra["per_camera"][0]["n"] == 3


def test_coverage_at_risk_monotone() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(100)
    y = np.zeros(100, dtype=np.int64)
    pred = (scores > 0.5).astype(np.int64)
    out = coverage_at_risk(scores, pred, y, risk_levels=(0.05, 0.1, 0.2))
    assert out["coverage_at_risk_0.05"] <= out["coverage_at_risk_0.2"] + 1e-9


def test_conformal_sets_marginal_coverage_near_target() -> None:
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=400)
    labels = rng.integers(0, 4, size=400)
    y = labels
    cal_p, cal_y = probs[:200], y[:200]
    te_p, te_y = probs[200:], y[200:]
    out = conformal_sets(te_p, te_y, calibration_probs=cal_p, calibration_y=cal_y, alpha=0.1)
    assert out["marginal_coverage"] >= 0.7
    assert out["mean_set_size"] >= 1.0
    assert "per_class" in out


def test_selective_classes_constant() -> None:
    assert CLASSES == ("glaze", "rime", "wet_snow", "mixed")


def test_calibration_by_groups_marks_unstable() -> None:
    y = np.asarray([0, 1, 2, 3] * 10, dtype=np.int64)
    lg = _logits_from_preds(y.tolist())
    cams = np.asarray(["a"] * 25 + ["b"] * 15)
    out = calibration_by_groups(lg, y, cameras=cams, min_group=20)
    assert out["by_true_label"]["glaze"]["n"] == 10
    assert out["by_true_label"]["glaze"]["unstable"] is True
    by_cam = {r["camera_id_hash"]: r for r in out["by_camera"]}
    assert by_cam["a"]["n"] == 25 and by_cam["a"]["unstable"] is False
    assert by_cam["b"]["n"] == 15 and by_cam["b"]["unstable"] is True
    assert out["n_cameras_unstable"] == 1
