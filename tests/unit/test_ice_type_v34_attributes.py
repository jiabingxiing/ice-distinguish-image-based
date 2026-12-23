"""Unit tests for PLAN V3.4 Shape attribute / multi-task auxiliary modules."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from grid_ice_vision.evaluation.ice_type_v34_attributes import (
    compute_attribute_metrics,
    compute_shape_audits,
    conditional_mutual_information,
    linear_shape_probe_oof,
    mutual_information,
)
from grid_ice_vision.training.ice_type.v34_attributes import (
    INVALID_LABEL,
    NONE_CANONICAL,
    OBJECT_TYPE_LINE_ABSENT,
    SHAPE_FIELD_SPECS,
    SHAPE_TASK_NAMES,
    IceOnlyModelV34,
    ShapeAuxMultiTaskModel,
    SharedPatchAdapter,
    build_aux_valid_contract,
    build_task_label_arrays,
    compute_gradient_conflicts,
    evaluate_task_eligibility,
    map_shape_label,
    masked_cross_entropy,
    primary_ice_mask,
    semantics_from_labels,
    task_head_classes,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data/manifests/scut_ice_type_v1.jsonl"


def _load_script_shape_fields() -> tuple[tuple[str, str, dict[str, str]], ...]:
    script = ROOT / "scripts/build_scut_manifest.py"
    spec = importlib.util.spec_from_file_location("_scut_build_manifest_for_v34_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return tuple(mod.SHAPE_FIELDS)


def _load_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        pytest.skip("manifest data/manifests/scut_ice_type_v1.jsonl 不存在")
    return [
        json.loads(line)
        for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _synthetic_labels(
    raw: str,
    task: str,
    object_type: str = "两者均包含",
    canon: str | None = None,
    ice_type: str = "glaze",
) -> dict[str, Any]:
    spec = SHAPE_FIELD_SPECS[task]
    c = canon if canon is not None else spec.raw_to_canonical.get(raw, "bad_canon")
    return {
        f"{task}_raw": raw,
        task: c,
        "object_type": object_type,
        "ice_type": ice_type,
    }


# --------------------------------------------------------------------- mapping


def test_shape_specs_match_build_script_exactly() -> None:
    script_fields = _load_script_shape_fields()
    assert len(script_fields) == len(SHAPE_TASK_NAMES)
    assert tuple(f for f, _, _ in script_fields) == SHAPE_TASK_NAMES
    for field, csv_col, mapping in script_fields:
        spec = SHAPE_FIELD_SPECS[field]
        assert spec.field == field
        assert spec.csv_column == csv_col
        assert spec.raw_to_canonical == mapping
        assert tuple(spec.raw_to_canonical.values()) == spec.canonical_classes_all
        # none 在 canonical 元组中保留，且 canonical -> raw 是单射逆映射
        assert NONE_CANONICAL in spec.canonical_classes_all
        assert spec.canonical_to_raw == {v: k for k, v in mapping.items()}
        assert len(set(mapping.values())) == len(mapping), f"{field} 映射非单射"


def test_reversible_mapping_and_raw_preservation() -> None:
    for task, spec in SHAPE_FIELD_SPECS.items():
        for raw, canon in spec.raw_to_canonical.items():
            labels = _synthetic_labels(raw, task)
            before = copy.deepcopy(labels)
            sem = semantics_from_labels(labels, task)
            assert labels == before, "semantics_from_labels 不得修改原始 labels"
            assert labels[f"{task}_raw"] == raw
            assert sem.canonical_name == canon
            assert sem.canonical == spec.canonical_classes_all.index(canon)
            assert spec.canonical_to_raw[sem.canonical_name] == raw

            # 直接 map_shape_label（含仅传 raw、仅传 canonical）均可解析
            sem_raw_only = map_shape_label(raw, None, task, "两者均包含")
            assert sem_raw_only.canonical_name == canon
            sem_canon_only = map_shape_label(None, canon, task, "两者均包含")
            assert sem_canon_only.canonical_name == canon

    # 未知 raw、空 raw、raw/canonical 不一致 -> unknown_or_missing 且 canonical=-1
    for bad in (
        _synthetic_labels("未知值", "line_shape_h"),
        {"line_shape_h": "not_a_class"},
        {"line_shape_h_raw": ""},
    ):
        sem = semantics_from_labels(bad, "line_shape_h")
        assert sem.status == "unknown_or_missing"
        assert sem.aux_valid is False
        assert sem.canonical == INVALID_LABEL
        assert sem.canonical_name == "__invalid__"

    disagree = _synthetic_labels("扇形", "line_shape_h", canon="near_circular")
    sem_dis = semantics_from_labels(disagree, "line_shape_h")
    assert sem_dis.status == "unknown_or_missing" and not sem_dis.aux_valid


# ------------------------------------------------------------------ semantics


def test_ambiguous_none_and_object_type_rules() -> None:
    for task, spec in SHAPE_FIELD_SPECS.items():
        none_raw = spec.canonical_to_raw[NONE_CANONICAL]
        for ot in ("两者均包含", OBJECT_TYPE_LINE_ABSENT):
            sem = semantics_from_labels(_synthetic_labels(none_raw, task, ot), task)
            assert sem.status in ("ambiguous_none", "not_in_frame")
            assert sem.aux_valid is False
            if task in ("line_shape_h", "line_shape_v") and ot == OBJECT_TYPE_LINE_ABSENT:
                assert sem.status == "not_in_frame"
            else:
                assert sem.status == "ambiguous_none"

        # Insulator 任务不受 ObjectType 影响；Line 任务非 none 在 not-in-frame 时被屏蔽
        non_none = [c for c in spec.canonical_classes_all if c != NONE_CANONICAL]
        for c in non_none:
            raw = spec.canonical_to_raw[c]
            ot_none_line = _synthetic_labels(raw, task, OBJECT_TYPE_LINE_ABSENT)
            sem_ot = semantics_from_labels(ot_none_line, task)
            if task.startswith("insulator_"):
                assert sem_ot.status == "valid_category" and sem_ot.aux_valid is True
            else:
                assert sem_ot.status == "not_in_frame" and sem_ot.aux_valid is False
                assert sem_ot.canonical_name == c  # 保留已知 canonical 下标
                assert sem_ot.canonical == spec.canonical_classes_all.index(c)

            sem_normal = semantics_from_labels(_synthetic_labels(raw, task, "两者均包含"), task)
            assert sem_normal.status == "valid_category" and sem_normal.aux_valid is True


def test_primary_ice_mask_never_affected_by_object_type_or_shape() -> None:
    for ice in ("glaze", "rime", "wet_snow", "mixed"):
        for ot in ("两者均包含", OBJECT_TYPE_LINE_ABSENT, "", "未知"):
            lab = {
                "ice_type": ice,
                "object_type": ot,
                "line_shape_h": "none",
                "insulator_shape_h": "none",
                "noise_candidate": True,
            }
            assert primary_ice_mask(lab) is True
    assert primary_ice_mask({"ice_type": "none", "object_type": "两者均包含"}) is False
    assert primary_ice_mask({"object_type": "两者均包含"}) is False


def test_build_task_label_arrays_compact_indices() -> None:
    task = "line_shape_h"
    recs = [
        {"labels": _synthetic_labels("扇形", task), "camera_id": "c1"},
        {"labels": _synthetic_labels("无覆冰", task), "camera_id": "c2"},
        {
            "labels": _synthetic_labels("扇形", task, OBJECT_TYPE_LINE_ABSENT),
            "camera_id": "c3",
        },
        {"labels": _synthetic_labels("近圆形", task), "camera_id": "c4"},
    ]
    y, mask, statuses = build_task_label_arrays(recs, task)
    classes = task_head_classes(task)
    assert mask.tolist() == [True, False, False, True]
    assert y.tolist() == [classes.index("fan"), -1, -1, classes.index("near_circular")]
    assert statuses == ["valid_category", "ambiguous_none", "not_in_frame", "valid_category"]
    assert np.all(y[mask] >= 0) and np.all(y[~mask] == INVALID_LABEL)

    # 当 head 只保留 active_classes 子集时，被排除类行 y=-1（同时 aux_valid 语义仍为 True）
    y_sub, mask_sub, _ = build_task_label_arrays(
        recs, task, active_classes=("near_circular", "polygonal")
    )
    assert mask_sub.tolist() == [True, False, False, True]
    assert y_sub.tolist() == [INVALID_LABEL, -1, -1, 0]
    # masked_cross_entropy 用 m = mask & (y >= 0) 会把被排除类也正确屏蔽

    # ManifestRecord 风格对象（带 .labels / .camera_id 属性）
    class _Obj:
        def __init__(self, labels: dict[str, Any], cam: str) -> None:
            self.labels = labels
            self.camera_id = cam

    objs = [_Obj(r["labels"], r["camera_id"]) for r in recs]
    y_o, m_o, s_o = build_task_label_arrays(objs, task)
    assert y_o.tolist() == y.tolist() and m_o.tolist() == mask.tolist() and s_o == statuses


# ------------------------------------------------------------- masked CE loss


def test_masked_cross_entropy_all_masked_and_partial() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 3, requires_grad=True)
    targets = torch.tensor([0, 1, -1, 2, -1], dtype=torch.long)
    mask = torch.zeros(5, dtype=torch.bool)
    loss = masked_cross_entropy(logits, targets, mask)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad == 0)

    # 部分 mask：与手工挑选的有效样本 CE 均值完全一致
    logits2 = torch.randn(5, 3, requires_grad=True)
    mask2 = torch.tensor([True, True, False, True, False])
    tgt2 = torch.tensor([0, 1, -1, 2, -1], dtype=torch.long)
    l2 = masked_cross_entropy(logits2, tgt2, mask2)
    expected = torch.nn.functional.cross_entropy(logits2[[0, 1, 3]], tgt2[[0, 1, 3]])
    assert torch.allclose(l2, expected, atol=1e-6)

    # 即使 aux_valid=True 但 target=-1（例如类别被 active_classes 排除），也不计入分母
    tgt3 = torch.tensor([0, -1, -1, -1, -1], dtype=torch.long)
    mask3 = torch.ones(5, dtype=torch.bool)
    l3 = masked_cross_entropy(logits2, tgt3, mask3)
    expected3 = torch.nn.functional.cross_entropy(logits2[[0]], tgt3[[0]])
    assert torch.allclose(l3, expected3, atol=1e-6)


# ---------------------------------------------------------------- eligibility


def _make_elig_synthetic(n_per_class: int = 60) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 让 insulator 两类任务远多于 line 类，方便测试
    spec_h = SHAPE_FIELD_SPECS["insulator_shape_h"]
    raw_h = spec_h.canonical_to_raw["uniform"]
    for i in range(n_per_class):
        lab = _synthetic_labels(raw_h, "insulator_shape_h")
        lab["line_shape_h_raw"] = "扇形"
        lab["line_shape_h"] = "fan"
        rows.append({"labels": lab, "camera_id": f"cam_{i % 12}"})
    # line_shape_h 加一个 elliptical 小样本（40 < 50，尽管相机数足够）
    for i in range(40):
        lab = _synthetic_labels("椭圆形", "line_shape_h")
        rows.append({"labels": lab, "camera_id": f"cam_ell_{i % 10}"})
    return rows


def test_evaluate_task_eligibility_synthetic_rules() -> None:
    # 构造 elliptical 只有 40 个样本（相机充足） -> below_min_samples 且 full codebook=False
    # 为了让 line_shape_h 本身 eligible，其它类给足样本
    rows: list[dict[str, Any]] = []
    big_classes = ["近圆形", "多棱形", "片状形", "多棱针状形", "扇形"]
    for i, raw in enumerate(big_classes):
        for j in range(120):
            rows.append(
                {
                    "labels": _synthetic_labels(raw, "line_shape_h"),
                    "camera_id": f"cam_{i}_{j % 15}",
                }
            )
    for j in range(40):
        rows.append(
            {
                "labels": _synthetic_labels("椭圆形", "line_shape_h"),
                "camera_id": f"cam_ell_{j % 12}",
            }
        )
    # 绝缘子 H/V 也给足样本，验证 top-2 清晰度排序
    for task, raws in (
        ("insulator_shape_h", ["两侧覆冰较均匀", "覆冰左侧重右侧轻", "覆冰左侧轻右侧重"]),
        ("insulator_shape_v", ["上端覆冰", "下端覆冰", "中部覆冰", "全部覆冰"]),
    ):
        for k, raw in enumerate(raws):
            n_cams = 25 if task == "insulator_shape_h" else 20
            for j in range(200):
                rows.append(
                    {
                        "labels": _synthetic_labels(raw, task),
                        "camera_id": f"ins_{task}_{k}_{j % n_cams}",
                    }
                )

    res = evaluate_task_eligibility(rows)
    lh = res["tasks"]["line_shape_h"]
    assert "elliptical" not in lh["active_classes"]
    assert lh["excluded_classes"]["elliptical"]["reason"] == "below_min_samples"
    assert lh["represents_full_original_codebook"] is False
    # 非 none 全保留的任务 -> represents_full_original_codebook=True（none 歧义单独说明）
    assert res["tasks"]["insulator_shape_h"]["represents_full_original_codebook"] is True
    assert res["ranked_eligible_tasks"][:2] == ["insulator_shape_h", "insulator_shape_v"]

    # 构造某个类在某个 outer-train 子集中只出现在 1 个相机（< 2） -> outer-train 检查失败
    sub_rows2: list[dict[str, Any]] = []
    for i in range(40):
        sub_rows2.append(
            {
                "labels": _synthetic_labels("覆冰左侧重右侧轻", "insulator_shape_h"),
                "camera_id": f"camA_{i % 10}",
            }
        )
    for _ in range(40):
        # 这 40 个样本只属于一个相机 camB_only，进入 outer fold 0 的 outer-train
        sub_rows2.append(
            {
                "labels": _synthetic_labels("覆冰左侧重右侧轻", "insulator_shape_h"),
                "camera_id": "camB_only",
            }
        )
    for i in range(200):
        sub_rows2.append(
            {
                "labels": _synthetic_labels("两侧覆冰较均匀", "insulator_shape_h"),
                "camera_id": f"camU_{i % 25}",
            }
        )
    outer0 = list(range(40, len(sub_rows2)))  # 40..end 中 left_heavy 只有 camB_only
    outer1 = list(range(0, 40)) + list(range(80, len(sub_rows2)))  # left_heavy 有 10 个 camA_*
    res_f = evaluate_task_eligibility(
        sub_rows2, outer_train_index_lists=[np.array(outer0), outer1], min_valid_samples=50
    )
    ish = res_f["tasks"]["insulator_shape_h"]
    assert "left_heavy" in ish["active_classes"]
    assert ish["eligible"] is False
    assert "outer_train_camera_support_below_threshold" in ish["ineligible_reasons"]
    assert ish["fold_check"]["failing_class_folds"][0]["class"] == "left_heavy"


def test_real_train_eligibility_top2_and_elliptical() -> None:
    recs = _load_manifest()
    train = [r for r in recs if r.get("split") == "train"]
    res = evaluate_task_eligibility(train)
    assert res["ranked_eligible_tasks"][:2] == ["insulator_shape_h", "insulator_shape_v"]
    assert res["round1_targets"] == ["insulator_shape_h", "insulator_shape_v"]
    assert "elliptical" in res["tasks"]["line_shape_h"]["excluded_classes"]
    assert res["tasks"]["line_shape_h"]["represents_full_original_codebook"] is False
    assert res["tasks"]["insulator_shape_h"]["represents_full_original_codebook"] is True
    assert res["tasks"]["insulator_shape_v"]["represents_full_original_codebook"] is True


def test_aux_valid_contract_json_and_hash() -> None:
    recs = [
        {"labels": _synthetic_labels("扇形", "line_shape_h"), "camera_id": "c1"},
        {"labels": _synthetic_labels("无覆冰", "line_shape_h"), "camera_id": "c2"},
    ]
    c1 = build_aux_valid_contract(recs)
    c2 = build_aux_valid_contract(list(reversed(recs)))
    text = json.dumps(c1, ensure_ascii=False)
    assert "version_hash" in c1 and len(c1["version_hash"]) == 64
    assert c1["version_hash"] == c2["version_hash"]
    assert text
    lh = c1["tasks"]["line_shape_h"]
    assert lh["object_type_rule"] == "line_tasks_not_in_frame_mask_only"
    ish = c1["tasks"]["insulator_shape_h"]
    assert ish["object_type_rule"] == "insulator_tasks_unaffected"
    assert lh["none_semantics"]["status"] == "ambiguous_none"
    assert (
        "3.6" in lh["none_semantics"]["evidence"]["codebook_quote_3_6"]
        or (lh["none_semantics"]["evidence"]["codebook_quote_3_6"])
    )
    # raw_to_canonical 与 canonical_to_raw 互逆
    assert {v: k for k, v in lh["raw_to_canonical"].items()} == lh["canonical_to_raw"]


# -------------------------------------------------------------------- models


def test_forward_signature_and_no_metadata_needed() -> None:
    model = ShapeAuxMultiTaskModel(embed_dim=32, num_layers=4, hidden=64, dropout=0.0)
    sig = inspect.signature(model.forward)
    assert list(sig.parameters) == ["tokens"]
    model.eval()
    b, nl, n, c = 3, 4, 11, 32
    tokens = {
        "patch": torch.randn(b, nl, n, c),
        "cls": torch.randn(b, nl, c),
        "patch_mask": torch.ones(b, n, dtype=torch.bool),
    }
    ice_logits, shape_logits = model(tokens)
    assert ice_logits.shape == (b, 4)
    for t in SHAPE_TASK_NAMES:
        assert shape_logits[t].shape == (b, len(task_head_classes(t)))
    # 不带 patch_mask 也可运行
    ice2, _ = model({"patch": tokens["patch"], "cls": tokens["cls"]})
    assert torch.allclose(ice_logits, ice2, atol=1e-5)


def test_shared_adapter_init_identity_and_gradient_reachability() -> None:
    adapter = SharedPatchAdapter(16)
    x = torch.randn(2, 3, 4, 16)
    assert torch.allclose(adapter(x), x)
    adapter_half = SharedPatchAdapter(16)
    adapter_half(x[:, 0])  # (B, N, C) 3D 输入也可用

    model = ShapeAuxMultiTaskModel(
        embed_dim=16, num_layers=4, hidden=32, dropout=0.0, shape_classes={"insulator_shape_h": 3}
    )
    model.train()
    tokens = {
        "patch": torch.randn(5, 4, 9, 16),
        "cls": torch.randn(5, 4, 16),
        "patch_mask": torch.ones(5, 9, dtype=torch.bool),
    }
    _, shape_logits = model(tokens)
    y_shape = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)
    mask = torch.ones(5, dtype=torch.bool)
    loss_s = masked_cross_entropy(shape_logits["insulator_shape_h"], y_shape, mask)
    model.zero_grad()
    loss_s.backward()
    adapter_grad_norm = sum(
        float(p.grad.norm()) for p in model.adapter.parameters() if p.grad is not None
    )
    assert adapter_grad_norm > 0.0, "辅助损失梯度必须到达共享 adapter"

    # 修改 adapter 权重会改变 Ice_Type 输出 -> 证明 Ice_Type 使用 adapter 后的特征
    model.eval()
    with torch.no_grad():
        ice_before, _ = model(tokens)
        for p in model.adapter.net[2].parameters():
            nn.init.normal_(p, mean=0.0, std=0.5)
        ice_after, _ = model(tokens)
    assert not torch.allclose(ice_before, ice_after)


def test_strip_auxiliary_heads_matches_and_is_independent() -> None:
    torch.manual_seed(7)
    model = ShapeAuxMultiTaskModel(
        embed_dim=16,
        num_layers=4,
        hidden=32,
        dropout=0.0,
        shape_classes={"insulator_shape_h": 3, "line_shape_v": 2},
    )
    model.eval()
    tokens = {
        "patch": torch.randn(4, 4, 10, 16),
        "cls": torch.randn(4, 4, 16),
        "patch_mask": torch.tensor([[1] * 8 + [0, 0]] * 4, dtype=torch.bool),
    }
    ice_ref, _ = model(tokens)
    stripped = model.strip_auxiliary_heads()
    assert isinstance(stripped, IceOnlyModelV34)
    assert not hasattr(stripped, "shape_heads")
    assert not hasattr(stripped, "shape_classes")
    ice_only = stripped(tokens)
    assert ice_only.shape == (4, 4)
    assert torch.allclose(ice_ref, ice_only, atol=1e-5)

    # 深拷贝独立性：修改 stripped 不影响原 model
    with torch.no_grad():
        stripped.ice_head.net[0].weight.add_(1.0)  # type: ignore[index]
    ice_ref_again, _ = model(tokens)
    assert torch.allclose(ice_ref, ice_ref_again, atol=1e-6)

    # 不带 cls 只有 patch 也能工作（回退 CLS）
    ice_min = stripped({"patch": tokens["patch"], "patch_mask": tokens["patch_mask"]})
    assert ice_min.shape == (4, 4)


def test_gradient_conflicts_finite_and_norms_in_range() -> None:
    torch.manual_seed(11)
    model = ShapeAuxMultiTaskModel(embed_dim=16, num_layers=4, hidden=32, dropout=0.0)
    model.train()
    # 先把 adapter 末层非零化，模拟训练 1 步后的状态
    for p in model.adapter.net[2].parameters():
        nn.init.normal_(p, mean=0.0, std=0.05)
    tokens = {"patch": torch.randn(6, 4, 8, 16), "cls": torch.randn(6, 4, 16)}
    ice_logits, shape_logits = model(tokens)
    y_ice = torch.tensor([0, 1, 2, 3, 0, 1])
    y_shape = {t: torch.zeros(6, dtype=torch.long) for t in shape_logits}
    aux_masks = {t: torch.ones(6, dtype=torch.bool) for t in shape_logits}
    weights = {t: 0.3 for t in shape_logits}
    out = compute_gradient_conflicts(
        model, ice_logits, y_ice, shape_logits, y_shape, aux_masks, weights
    )
    assert out["norm_ice"] > 0
    for t, ct in out["cosine"].items():
        assert np.isfinite(ct) and -1.0 <= ct <= 1.0
        assert out["shape_grad_norms"][t] > 0
        assert isinstance(out["negative_cosine"][t], bool)


# -------------------------------------------------------------- stats & probe


def test_within_camera_conditional_mi_zero_when_shape_is_camera_only() -> None:
    # Shape 完全由 Camera 决定（camA 恒为 near_circular，camB 恒为 fan），而 Ice_Type
    # 分布因相机而异（camA 偏 glaze、camB 偏 rime）：
    # 给定 Camera 后 Shape 是常量 => I(Shape; Ice_Type | Camera) = 0；
    # 但跨相机合并池化后 Shape 与 Ice_Type 通过 Camera 混杂产生正相关 => pooled MI > 0。
    shapes: list[str] = []
    ices: list[str] = []
    cameras: list[str] = []
    for j in range(200):
        shapes.append("near_circular")
        cameras.append("camA")
        ices.append("glaze" if j < 160 else "rime")
        shapes.append("fan")
        cameras.append("camB")
        ices.append("glaze" if j < 40 else "rime")
    pooled = mutual_information(shapes, ices)
    cond = conditional_mutual_information(shapes, ices, cameras)
    assert pooled > 0.2
    assert abs(cond) < 1e-12


def test_compute_shape_audits_structure_and_purity() -> None:
    records_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for i in range(60):
        sp = "train" if i < 36 else ("val" if i < 48 else "test")
        cam = f"cam_{i % 4}"
        raw_choice = "无覆冰" if cam == "cam_3" else ("扇形" if cam == "cam_0" else "近圆形")
        lab = _synthetic_labels(raw_choice, "line_shape_h")
        lab["ice_type"] = "glaze" if (i // 4) % 2 == 0 else "rime"
        if i % 7 == 0:
            lab = _synthetic_labels("无覆冰", "line_shape_h", OBJECT_TYPE_LINE_ABSENT)
            lab["ice_type"] = "glaze" if (i // 4) % 2 == 0 else "rime"
        records_by_split[sp].append({"labels": lab, "camera_id": cam})

    out = compute_shape_audits(records_by_split, n_resamples=20, seed=42)
    assert set(out["tasks"]) == set(SHAPE_TASK_NAMES)
    lh_train = out["tasks"]["line_shape_h"]["splits"]["train"]
    assert lh_train["n_samples"] == 36
    assert sum(lh_train["status_counts"].values()) == 36
    assert "ice_type_cross_canonical" in lh_train
    assert "within_camera_conditional_mi_bits" in lh_train["association_pooled_all_rows"]
    assert isinstance(out["camera_support_rows"], list) and len(out["camera_support_rows"]) > 0
    row0 = out["camera_support_rows"][0]
    for k in ("task", "split", "sample_count", "distinct_cameras"):
        assert k in row0
    assert out["camera_none_constant_line_shape_h"]["all"] >= 1


def test_linear_probe_and_attribute_metrics() -> None:
    rng = np.random.default_rng(3)
    n, d = 160, 12
    y = rng.integers(0, 3, size=n)
    feats = rng.normal(size=(n, d)) + 2.5 * np.eye(d)[y]  # 线性可分信号
    mask = np.ones(n, dtype=bool)
    mask[:5] = False
    cams = np.array([f"cam_{i % 16}" for i in range(n)])
    folds = np.array([i % 4 for i in range(n)])
    out = linear_shape_probe_oof(feats, y, mask, cams, folds, class_names=("a", "b", "c"))
    assert out["macro_f1"] > 0.8
    assert "majority_class_accuracy" in out and "camera_macro_macro_f1" in out
    assert len(out["confusion_matrix"]) == 3

    m = compute_attribute_metrics(y[5:], y[5:], cams[5:], 3, ["a", "b", "c"])
    assert m["macro_f1"] == 1.0 and m["balanced_accuracy"] == 1.0
    assert m["per_class"]["a"]["support"] >= 0


def test_real_manifest_audit_quick_subset() -> None:
    recs = _load_manifest()
    subset = {s: [r for r in recs if r.get("split") == s][:150] for s in ("train", "val", "test")}
    out = compute_shape_audits(subset, n_resamples=10)
    assert set(out["tasks"]) == set(SHAPE_TASK_NAMES)
    # 验证 full manifest 的 `none` 全为 ambiguous_none（对 line 且未包含线路的记 not_in_frame）
    all_sem = [semantics_from_labels(r["labels"], t) for r in recs[:300] for t in SHAPE_TASK_NAMES]
    for sem in all_sem:
        if sem.canonical_name == NONE_CANONICAL and sem.status != "not_in_frame":
            assert sem.status == "ambiguous_none" and not sem.aux_valid


def test_unified_model_shape_logits_are_bk() -> None:
    import torch

    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel

    cfg = V34ModelConfig(
        use_adapter=True,
        aux_targets=("insulator_shape_h",),
        shape_num_classes={"insulator_shape_h": 3},
    )
    model = V34UnifiedModel(cfg)
    out = model.forward_train(
        {"patch": torch.randn(5, 4, 196, 384), "patch_mask": torch.ones(5, 196, dtype=torch.bool)}
    )
    assert out["shape_logits"]["insulator_shape_h"].shape == (5, 3)
    assert out["ice_logits"].shape == (5, 4)
