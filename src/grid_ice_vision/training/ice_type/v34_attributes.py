"""PLAN V3.4：Shape 属性辅助任务的多任务模块、语义契约与 Train-only 结构可训性审计。

语义红线（与 SCUT 标注说明 `数据标注说明.md` §3 第 6、7 条对齐）：
- 非 `none` 的 canonical 值才是 `valid_category`（`aux_valid=True`）；
- `none`（`无覆冰`）在四个任务上统一判为 `ambiguous_none`（`aux_valid=False`），因为码本
  明确把「无覆冰」与「不可见」混淆，且全 `none` 噪声行仍带非 `none` 的 `Ice_Type`；
- `ObjectType == "未包含线路"` 只屏蔽 `LineShapeH` / `LineShapeV`（`not_in_frame`），
  绝不影响 `InsulatorShapeH/V`，也绝不影响主任务 `Ice_Type` 的 mask/loss；
- 原始中文标签只读不改写。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.features.ice_type.patch_readout_v32 import PatchReadoutV32
from grid_ice_vision.training.ice_type.v31_train import FeatureHead

SHAPE_TASK_NAMES: tuple[str, ...] = (
    "insulator_shape_h",
    "insulator_shape_v",
    "line_shape_h",
    "line_shape_v",
)
LINE_SHAPE_TASK_NAMES: tuple[str, ...] = ("line_shape_h", "line_shape_v")
OBJECT_TYPE_LINE_ABSENT = "未包含线路"
INVALID_LABEL = -1
NONE_CANONICAL = "none"
INVALID_CANONICAL_NAME = "__invalid__"

STATUS_VALID = "valid_category"
STATUS_NOT_IN_FRAME = "not_in_frame"
STATUS_AMBIGUOUS_NONE = "ambiguous_none"
STATUS_UNKNOWN = "unknown_or_missing"
ALL_STATUSES: tuple[str, ...] = (
    STATUS_VALID,
    STATUS_NOT_IN_FRAME,
    STATUS_AMBIGUOUS_NONE,
    STATUS_UNKNOWN,
)

# 码本逐字证据（数据标注说明.md §3「数据质量事实」第 6、7 条；计划记作 §3.6 / §3.7）
CODEBOOK_QUOTE_NONE_VS_INVISIBLE = (
    "「无覆冰」与「不可见」混淆。ObjectType=未包含线路 的 632 行里 621 行标 "
    "LineShapeH=无覆冰。做负样本时必须先用 ObjectType 过滤。"
)
CODEBOOK_QUOTE_ALL_NONE_NOISE = (
    "双无冰噪声候选 18 行。四列全「无覆冰」但 Ice_Type 有值。需人工复检。"
)
CODEBOOK_REF = "数据标注说明.md §3 第6、7条（计划引用记作 §3.6 / §3.7）"


@dataclass(frozen=True)
class ShapeFieldSpec:
    """单个 Shape 字段的词表规格。"""

    field: str
    csv_column: str
    raw_to_canonical: dict[str, str]
    canonical_classes_all: tuple[str, ...]

    @property
    def canonical_to_raw(self) -> dict[str, str]:
        inv = {v: k for k, v in self.raw_to_canonical.items()}
        if len(inv) != len(self.raw_to_canonical):
            raise ValueError(f"{self.field} 的 raw_to_canonical 不是单射")
        return inv


def _make_spec(field: str, csv_column: str, raw_to_canonical: dict[str, str]) -> ShapeFieldSpec:
    classes = tuple(dict.fromkeys(raw_to_canonical.values()))
    return ShapeFieldSpec(
        field=field,
        csv_column=csv_column,
        raw_to_canonical=dict(raw_to_canonical),
        canonical_classes_all=classes,
    )


INSULATOR_H_RAW_TO_CANONICAL: dict[str, str] = {
    "两侧覆冰较均匀": "uniform",
    "覆冰左侧重右侧轻": "left_heavy",
    "覆冰左侧轻右侧重": "right_heavy",
    "无覆冰": "none",
}
INSULATOR_V_RAW_TO_CANONICAL: dict[str, str] = {
    "无覆冰": "none",
    "上端覆冰": "top",
    "下端覆冰": "bottom",
    "中部覆冰": "middle",
    "全部覆冰": "all",
}
LINE_H_RAW_TO_CANONICAL: dict[str, str] = {
    "近圆形": "near_circular",
    "多棱形": "polygonal",
    "片状形": "flake",
    "多棱针状形": "polygonal_needle",
    "扇形": "fan",
    "椭圆形": "elliptical",
    "无覆冰": "none",
}
LINE_V_RAW_TO_CANONICAL: dict[str, str] = {
    "锯齿状": "serrated",
    "锯形": "saw_shaped",
    "无覆冰": "none",
}

SHAPE_FIELD_SPECS: dict[str, ShapeFieldSpec] = {
    "insulator_shape_h": _make_spec(
        "insulator_shape_h", "InsulatorShapeH", INSULATOR_H_RAW_TO_CANONICAL
    ),
    "insulator_shape_v": _make_spec(
        "insulator_shape_v", "InsulatorShapeV", INSULATOR_V_RAW_TO_CANONICAL
    ),
    "line_shape_h": _make_spec("line_shape_h", "LineShapeH", LINE_H_RAW_TO_CANONICAL),
    "line_shape_v": _make_spec("line_shape_v", "LineShapeV", LINE_V_RAW_TO_CANONICAL),
}


@dataclass(frozen=True)
class SemanticsResult:
    """单条标签的语义判定结果。

    `canonical` 是完整 canonical 元组 `spec.canonical_classes_all` 的下标
    （含 `none`），非法时为 `INVALID_LABEL`；紧凑的辅助头下标由
    `build_task_label_arrays` 按 `active_classes` 重映射。
    """

    canonical: int
    canonical_name: str
    status: str
    aux_valid: bool


def task_canonical_classes(task: str) -> tuple[str, ...]:
    """该任务的完整 canonical 类元组（含 `none`，固定顺序）。"""
    _check_task(task)
    return SHAPE_FIELD_SPECS[task].canonical_classes_all


def task_head_classes(
    task: str, eligible_classes: tuple[str, ...] | None = None
) -> tuple[str, ...]:
    """辅助分类头的紧凑类别顺序（下标 0..K-1）。

    默认只含非 `none` 类别（因为 `none` 恒为 `ambiguous_none` 不参与监督）；
    若传入 `evaluate_task_eligibility` 的 `eligible_classes`，则按该元组顺序排列。
    """
    _check_task(task)
    all_cls = SHAPE_FIELD_SPECS[task].canonical_classes_all
    if eligible_classes is None:
        return tuple(c for c in all_cls if c != NONE_CANONICAL)
    unknown = [c for c in eligible_classes if c not in all_cls or c == NONE_CANONICAL]
    if unknown:
        raise ValueError(f"{task} eligible_classes 含非法类别: {unknown}")
    return tuple(eligible_classes)


def _check_task(task: str) -> None:
    if task not in SHAPE_FIELD_SPECS:
        raise ValueError(f"未知 shape 任务 {task!r}，可选 {SHAPE_TASK_NAMES}")


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    s = str(value).strip()
    return s if s else None


def map_shape_label(
    raw_value: Any, canonical_value: str | None, task: str, object_type: str
) -> SemanticsResult:
    """把单条 Shape 标签映射为语义状态。

    - raw 与 canonical 同时存在但互相矛盾 -> `unknown_or_missing`；
    - raw 缺失时可回退到已知 canonical 值；
    - 导线任务在 `ObjectType=未包含线路` 时返回 `not_in_frame`（若 canonical 已知则保留其下标）；
    - `none` 一律 `ambiguous_none`；其余已知非 `none` 值为 `valid_category`。
    """
    _check_task(task)
    spec = SHAPE_FIELD_SPECS[task]
    raw_s = _clean_str(raw_value)
    canon_s = _clean_str(canonical_value)
    classes = spec.canonical_classes_all

    resolved: str | None = None
    conflict = False
    if raw_s is not None:
        mapped = spec.raw_to_canonical.get(raw_s)
        if mapped is None:
            conflict = True
        else:
            resolved = mapped
            if canon_s is not None and canon_s != mapped:
                conflict = True
    elif canon_s is not None and canon_s in classes:
        resolved = canon_s

    if conflict or resolved is None or resolved not in classes:
        return SemanticsResult(INVALID_LABEL, INVALID_CANONICAL_NAME, STATUS_UNKNOWN, False)

    idx = classes.index(resolved)
    if task in LINE_SHAPE_TASK_NAMES and object_type == OBJECT_TYPE_LINE_ABSENT:
        return SemanticsResult(idx, resolved, STATUS_NOT_IN_FRAME, False)
    if resolved == NONE_CANONICAL:
        return SemanticsResult(idx, resolved, STATUS_AMBIGUOUS_NONE, False)
    return SemanticsResult(idx, resolved, STATUS_VALID, True)


def semantics_from_labels(labels: Mapping[str, Any], task: str) -> SemanticsResult:
    """从 manifest `labels`（或等价 mapping）读取 `*_raw` 与 canonical 并校验一致性。

    只读取、不修改传入的 `labels`。
    """
    _check_task(task)
    object_type = _clean_str(labels.get("object_type")) or ""
    raw_val = labels.get(f"{task}_raw")
    canon_val = labels.get(task)
    canon_s = _clean_str(canon_val)
    return map_shape_label(raw_val, canon_s, task, object_type)


def primary_ice_mask(labels: Mapping[str, Any]) -> bool:
    """主任务 `Ice_Type` 是否有效：只看是否属于 4 类冰型，与 ObjectType / Shape 无关。"""
    return _clean_str(labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES


def _labels_of(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        inner = record.get("labels")
        if isinstance(inner, Mapping):
            return inner
        return record
    labels = getattr(record, "labels", None)
    if isinstance(labels, Mapping):
        return labels
    raise TypeError(f"无法从记录提取 labels: {type(record)!r}")


def _camera_of(record: Any) -> str:
    if isinstance(record, Mapping):
        cam = record.get("camera_id")
        if cam is None and isinstance(record.get("labels"), Mapping):
            cam = record["labels"].get("camera_id")
    else:
        cam = getattr(record, "camera_id", None)
    return str(cam) if cam is not None else "__unknown_camera__"


def build_task_label_arrays(
    records: list[Any],
    task: str,
    active_classes: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """生成辅助任务标签数组。

    返回 `(y_compact, aux_valid_mask, statuses)`：
    - `aux_valid_mask` 严格等于语义层的 `semantics.aux_valid`；
    - `y_compact` 只在 `semantics.aux_valid` 且类别属于 `active_classes`（默认全部非
      `none` 类）时等于该紧凑类下标（0..K-1），否则为 `INVALID_LABEL`（-1）。
    因此当 `active_classes` 是全部有效类的子集时，被排除类的样本虽然语义上
    `aux_valid=True`，但 `y_compact=-1`，在 `masked_cross_entropy` 中同样被屏蔽。
    """
    classes = task_head_classes(task, active_classes)
    n = len(records)
    y = np.full(n, INVALID_LABEL, dtype=np.int64)
    mask = np.zeros(n, dtype=bool)
    statuses: list[str] = []
    for i, rec in enumerate(records):
        sem = semantics_from_labels(_labels_of(rec), task)
        statuses.append(sem.status)
        mask[i] = bool(sem.aux_valid)
        if sem.aux_valid and sem.canonical_name in classes:
            y[i] = classes.index(sem.canonical_name)
    return y, mask, statuses


def masked_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    aux_valid_mask: Tensor,
    class_weights: Tensor | None = None,
) -> Tensor:
    """只在 `aux_valid_mask & (targets >= 0)` 上求平均的交叉熵。

    全部样本被屏蔽时返回有限标量 `0.0`（`requires_grad` 与 `logits` 一致，梯度全 0）。
    """
    if logits.dim() != 2:
        raise ValueError(f"logits 需为 (B, K)，得到 {tuple(logits.shape)}")
    m = aux_valid_mask.to(device=logits.device).bool() & (targets.to(device=logits.device) >= 0)
    tgt = targets.to(device=logits.device).long().clamp(min=0)
    weights = class_weights.to(device=logits.device) if class_weights is not None else None
    ce = F.cross_entropy(logits, tgt, reduction="none", weight=weights)
    m_f = m.to(dtype=ce.dtype)
    denom = m_f.sum().clamp(min=1.0)
    return (ce * m_f).sum() / denom


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _none_evidence(records: list[Any]) -> dict[str, Any]:
    obj_none: Counter[str] = Counter()
    ice_none: Counter[str] = Counter()
    noise_all_none_ice: Counter[str] = Counter()
    for rec in records:
        lab = _labels_of(rec)
        ot = str(lab.get("object_type", ""))
        ice = str(lab.get("ice_type", ""))
        if any(lab.get(t) == NONE_CANONICAL for t in SHAPE_TASK_NAMES):
            obj_none[ot] += 1
        if lab.get("insulator_shape_h") == NONE_CANONICAL:
            ice_none[ice] += 1
        if all(lab.get(t) == NONE_CANONICAL for t in SHAPE_TASK_NAMES) and lab.get(
            "noise_candidate"
        ):
            noise_all_none_ice[ice] += 1
    return {
        "codebook_reference": CODEBOOK_REF,
        "codebook_quote_3_6": CODEBOOK_QUOTE_NONE_VS_INVISIBLE,
        "codebook_quote_3_7": CODEBOOK_QUOTE_ALL_NONE_NOISE,
        "why_not_known_none": (
            "码本明确将「无覆冰」与「不可见」混淆，且全 none 噪声候选行仍带非 none 的 Ice_Type；"
            "InsulatorShape=none 也无法区分裸绝缘子、绝缘子不可见或标注冲突，"
            "码本未认证 none 表示『部件存在且可观察且确实无覆冰』，故不设 known_none。"
        ),
        "records_considered": len(records),
        "any_shape_none_by_object_type": dict(sorted(obj_none.items())),
        "insulator_shape_h_none_by_ice_type": dict(sorted(ice_none.items())),
        "all_none_noise_candidate_by_ice_type": dict(sorted(noise_all_none_ice.items())),
    }


def build_aux_valid_contract(
    records_train: list[Any], folds: dict[str, Any] | None = None
) -> dict[str, Any]:
    """构建可 JSON 序列化的辅助监督语义契约（含 sha256 `version_hash`）。"""
    evidence = _none_evidence(records_train)
    tasks_payload: dict[str, Any] = {}
    for task in SHAPE_TASK_NAMES:
        spec = SHAPE_FIELD_SPECS[task]
        mapping = dict(spec.raw_to_canonical)
        inv = {v: k for k, v in mapping.items()}
        if len(inv) != len(mapping):
            raise ValueError(f"{task} raw_to_canonical 非单射，无法建立 canonical_to_raw")
        raw_types: Counter[str] = Counter()
        statuses: Counter[str] = Counter()
        raw_dist: Counter[str] = Counter()
        for rec in records_train:
            lab = _labels_of(rec)
            rv = lab.get(f"{task}_raw")
            raw_types[type(rv).__name__] += 1
            raw_dist[str(rv) if _clean_str(rv) is not None else "<missing>"] += 1
            statuses[semantics_from_labels(lab, task).status] += 1
        is_line = task in LINE_SHAPE_TASK_NAMES
        tasks_payload[task] = {
            "raw_dtype": raw_types.most_common(1)[0][0] if raw_types else "str",
            "raw_dtype_counts": dict(sorted(raw_types.items())),
            "csv_column": spec.csv_column,
            "raw_to_canonical": mapping,
            "canonical_to_raw": inv,
            "canonical_class_map": list(spec.canonical_classes_all),
            "canonical_classes_all": list(spec.canonical_classes_all),
            "head_classes_default": list(task_head_classes(task)),
            "none_semantics": {
                "status": STATUS_AMBIGUOUS_NONE,
                "aux_valid": False,
                "evidence": evidence,
            },
            "object_type_rule": (
                "line_tasks_not_in_frame_mask_only" if is_line else "insulator_tasks_unaffected"
            ),
            "aux_valid_mask_rule": (
                "aux_valid=True iff status=='valid_category' (canonical known and != 'none' "
                "and for LineShape object_type != '未包含线路'); InsulatorShape and Ice_Type "
                "never masked by ObjectType"
            ),
            "train_status_counts": {s: int(statuses.get(s, 0)) for s in ALL_STATUSES},
            "train_raw_distribution": dict(sorted(raw_dist.items())),
        }
    payload: dict[str, Any] = {
        "contract_name": "v34_shape_aux_valid_contract",
        "shape_task_names": list(SHAPE_TASK_NAMES),
        "object_type_line_absent": OBJECT_TYPE_LINE_ABSENT,
        "invalid_label": INVALID_LABEL,
        "statuses": list(ALL_STATUSES),
        "primary_ice_type_unaffected_by_object_type": True,
        "tasks": tasks_payload,
    }
    if folds is not None:
        payload["folds_summary"] = _to_jsonable(
            {
                k: (len(v) if isinstance(v, (list, tuple, np.ndarray)) else str(v))
                for k, v in folds.items()
            }
        )
    canonical_json = json.dumps(
        _to_jsonable(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload["version_hash"] = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return _to_jsonable(payload)


# 语义清晰度先验分（纯结构/码本先验，不使用任何模型表现）：
# - insulator_shape_h = 3.0：水平偏冰分布（均匀 / 左重右轻 / 左轻右重），方向定义清晰、
#   Train 三类样本与相机覆盖较均衡（min 相机数 >100）；
# - insulator_shape_v = 2.8：竖直位置（上/中/下/全部），物理语义清晰但 `all` 占绝对多数、
#   竖向位置类不均衡（bottom/middle 相机覆盖中等）；
# - line_shape_h = 2.3：6 个非 none 截面形状（圆形/多棱/片状/针状/扇形/椭圆），存在长尾
#   （如 elliptical 远低于 50 样本门槛）且依赖导线可见性过滤；
# - line_shape_v = 2.0：仅 `锯齿状` 与 `锯形` 两个非 none 类，码本未给出二者形态区分标准
#   （措辞近乎同义），且同样依赖导线可见性。
SEMANTIC_CLARITY_SCORES: dict[str, float] = {
    "insulator_shape_h": 3.0,
    "insulator_shape_v": 2.8,
    "line_shape_h": 2.3,
    "line_shape_v": 2.0,
}
SEMANTIC_CLARITY_RATIONALE: dict[str, str] = {
    "insulator_shape_h": "水平偏冰方向定义清晰，3 个非 none 类样本与相机覆盖均衡（先验分 3.0）",
    "insulator_shape_v": "竖直覆冰位置语义明确，但 all 占多数、位置类不均衡（先验分 2.8）",
    "line_shape_h": "6 个截面形状存在长尾小类，且受导线不在画面影响（先验分 2.3）",
    "line_shape_v": "仅锯齿状/锯形两类且码本无明确区分措辞，并受导线可见性影响（先验分 2.0）",
}


def evaluate_task_eligibility(
    train_labels: list[Mapping[str, Any]],
    outer_train_index_lists: list[np.ndarray] | list[list[int]] | None = None,
    min_class_samples: int = 50,
    min_class_cameras: int = 5,
    min_outer_train_cameras: int = 2,
    min_valid_samples: int = 500,
) -> dict[str, Any]:
    """纯 Train 静态结构可训性评估（不使用任何模型训练/验证结果）。

    `train_labels` 元素可以是 labels dict 本身，也可以是带 `labels`/`camera_id` 的记录。
    `outer_train_index_lists` 为位置下标列表（索引到 `train_labels`）。
    """
    per_task: dict[str, Any] = {}
    eligible_ranked: list[tuple[tuple[float, int, int], str]] = []

    for task in SHAPE_TASK_NAMES:
        all_classes = task_canonical_classes(task)
        non_none_classes = tuple(c for c in all_classes if c != NONE_CANONICAL)
        status_counts: Counter[str] = Counter()
        raw_dist: Counter[str] = Counter()
        class_counts: Counter[str] = Counter()
        total_class_counts: Counter[str] = Counter()
        class_cameras: dict[str, set[str]] = {c: set() for c in non_none_classes}

        rows_info: list[tuple[str | None, bool, str, str]] = []
        for rec in train_labels:
            lab = _labels_of(rec)
            cam = _camera_of(rec)
            sem = semantics_from_labels(lab, task)
            status_counts[sem.status] += 1
            rv = _clean_str(lab.get(f"{task}_raw")) or "<missing>"
            raw_dist[rv] += 1
            if sem.canonical_name != INVALID_CANONICAL_NAME:
                total_class_counts[sem.canonical_name] += 1
            rows_info.append((sem.canonical_name, sem.aux_valid, cam, str(lab.get("ice_type", ""))))
            if sem.aux_valid and sem.canonical_name in non_none_classes:
                class_counts[sem.canonical_name] += 1
                class_cameras[sem.canonical_name].add(cam)

        active_classes: list[str] = []
        excluded_classes: dict[str, dict[str, Any]] = {}
        for c in non_none_classes:
            cnt = int(class_counts[c])
            n_cam = len(class_cameras[c])
            if cnt >= min_class_samples and n_cam >= min_class_cameras:
                active_classes.append(c)
            else:
                reason = "below_min_samples" if cnt < min_class_samples else "below_min_cameras"
                excluded_classes[c] = {
                    "reason": reason,
                    "valid_count": cnt,
                    "distinct_cameras": n_cam,
                    "total_count_all_rows": int(total_class_counts[c]),
                }

        active_valid_samples = sum(int(class_counts[c]) for c in active_classes)
        fold_check_ok = True
        fold_notes: dict[str, Any] = {}
        if outer_train_index_lists is None:
            fold_notes["note"] = "outer_train_index_lists is None: skipped outer-train camera check"
        else:
            per_class_min: dict[str, int] = {}
            failing: list[dict[str, Any]] = []
            for c in active_classes:
                counts_per_fold: list[int] = []
                for fi, idxs in enumerate(outer_train_index_lists):
                    idx_list: list[int] = [int(v) for v in cast(Iterable[Any], idxs)]
                    cams = {
                        rows_info[i][2]
                        for i in idx_list
                        if 0 <= int(i) < len(rows_info) and rows_info[i][1] and rows_info[i][0] == c
                    }
                    counts_per_fold.append(len(cams))
                    if len(cams) < min_outer_train_cameras:
                        fold_check_ok = False
                        failing.append({"class": c, "outer_fold": fi, "cameras": len(cams)})
                mc = min(counts_per_fold) if counts_per_fold else 0
                per_class_min[c] = mc
            fold_notes = {
                "min_cameras_per_class_in_outer_train": per_class_min,
                "failing_class_folds": failing,
            }

        reasons: list[str] = []
        if len(active_classes) < 2:
            reasons.append("fewer_than_2_active_classes")
        if active_valid_samples < min_valid_samples:
            reasons.append("below_min_valid_samples")
        if not fold_check_ok:
            reasons.append("outer_train_camera_support_below_threshold")
        eligible = not reasons

        min_active_cameras = (
            min(len(class_cameras[c]) for c in active_classes) if active_classes else 0
        )
        min_active_samples = (
            min(int(class_counts[c]) for c in active_classes) if active_classes else 0
        )
        clarity = SEMANTIC_CLARITY_SCORES[task]
        sort_key = (clarity, min_active_cameras, min_active_samples)
        if eligible:
            eligible_ranked.append((sort_key, task))

        per_task[task] = {
            "status_counts": {s: int(status_counts.get(s, 0)) for s in ALL_STATUSES},
            "raw_distribution": dict(sorted(raw_dist.items())),
            "class_valid_counts": {c: int(class_counts[c]) for c in non_none_classes},
            "class_total_counts": {c: int(total_class_counts[c]) for c in non_none_classes},
            "class_distinct_cameras": {c: len(class_cameras[c]) for c in non_none_classes},
            "active_classes": active_classes,
            "excluded_classes": excluded_classes,
            "represents_full_original_codebook": len(excluded_classes) == 0,
            "none_semantics_note": (
                "none 为 ambiguous_none（不参与 active_classes，单独屏蔽，不计为排除非 none 类）"
            ),
            "total_active_valid_samples": active_valid_samples,
            "fold_check": fold_notes,
            "eligible": eligible,
            "ineligible_reasons": reasons,
            "semantic_clarity_score": clarity,
            "semantic_clarity_rationale": SEMANTIC_CLARITY_RATIONALE[task],
            "tie_break": {
                "min_active_class_cameras": min_active_cameras,
                "min_active_class_samples": min_active_samples,
            },
        }

    eligible_ranked.sort(key=lambda item: item[0], reverse=True)
    ranked_tasks = [t for _, t in eligible_ranked]
    return {
        "thresholds": {
            "min_class_samples": min_class_samples,
            "min_class_cameras": min_class_cameras,
            "min_outer_train_cameras": min_outer_train_cameras,
            "min_valid_samples": min_valid_samples,
        },
        "tasks": per_task,
        "ranked_eligible_tasks": ranked_tasks,
        "round1_targets": ranked_tasks[:2],
        "ineligible_tasks": {
            t: per_task[t]["ineligible_reasons"]
            for t in SHAPE_TASK_NAMES
            if not per_task[t]["eligible"]
        },
    }


class SharedPatchAdapter(nn.Module):
    """残差 MLP Patch 适配器：零初始化末层使初始输出恒等于输入 `x + net(norm(x))`。"""

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        last = self.net[2]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, patch: Tensor) -> Tensor:
        return patch + self.net(self.norm(patch))


def _masked_mean_pool_layer(h_layer: Tensor, patch_mask: Tensor | None) -> Tensor:
    if patch_mask is None:
        m = torch.ones(
            (h_layer.shape[0], h_layer.shape[1]), dtype=h_layer.dtype, device=h_layer.device
        )
    else:
        m = patch_mask.to(device=h_layer.device, dtype=h_layer.dtype)
    num = (h_layer * m.unsqueeze(-1)).sum(dim=1)
    den = m.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
    return num / den


def _readout_input(h_adapted: Tensor, tokens: Mapping[str, Tensor]) -> dict[str, Tensor]:
    cls = tokens["cls"] if "cls" in tokens else h_adapted.mean(dim=2)
    return {"patch": h_adapted, "cls": cls}


class IceOnlyModelV34(nn.Module):
    """剥离所有辅助头后的独立 Ice_Type 4 类模型（只含 adapter + readout + ice_head）。"""

    def __init__(self, adapter: nn.Module, readout: nn.Module, ice_head: nn.Module) -> None:
        super().__init__()
        self.adapter = copy.deepcopy(adapter)
        self.readout = copy.deepcopy(readout)
        self.ice_head = copy.deepcopy(ice_head)

    def forward(self, tokens: Mapping[str, Tensor]) -> Tensor:
        h = self.adapter(tokens["patch"])
        mask = tokens.get("patch_mask")
        return self.ice_head(self.readout(_readout_input(h, tokens), mask))


class ShapeAuxMultiTaskModel(nn.Module):
    """共享 Patch 适配器 + C1 主头 + 4 个 Shape 辅助线性头（只吃视觉 tokens）。"""

    def __init__(
        self,
        embed_dim: int = 384,
        num_layers: int = 4,
        hidden: int = 512,
        dropout: float = 0.2,
        attn_hidden: int = 128,
        shape_classes: Mapping[str, int] | None = None,
        shape_layer_1based: int = 6,
        layers_1based: tuple[int, ...] = (3, 6, 9, 12),
    ) -> None:
        super().__init__()
        if shape_layer_1based not in layers_1based:
            raise ValueError(
                f"shape_layer_1based={shape_layer_1based} 不在 layers_1based={layers_1based} 中"
            )
        self.num_layers = int(num_layers)
        self.layers_1based = tuple(layers_1based)
        self.shape_layer_index = self.layers_1based.index(shape_layer_1based)
        if not 0 <= self.shape_layer_index < self.num_layers:
            raise ValueError("shape_layer_index 超出 num_layers 范围")

        if shape_classes is None:
            cls_map = {t: len(task_head_classes(t)) for t in SHAPE_TASK_NAMES}
        else:
            unknown = [k for k in shape_classes if k not in SHAPE_TASK_NAMES]
            if unknown:
                raise ValueError(f"shape_classes 含未知任务 {unknown}")
            cls_map = {str(k): int(v) for k, v in shape_classes.items()}
        self.shape_classes: dict[str, int] = cls_map

        self.adapter = SharedPatchAdapter(embed_dim)
        self.readout = PatchReadoutV32(
            "ml_patch_attn",
            embed_dim=embed_dim,
            num_layers=num_layers,
            attn_hidden=attn_hidden,
            dropout=dropout,
        )
        self.ice_head = FeatureHead(embed_dim, 4, hidden, dropout)
        self.shape_heads = nn.ModuleDict(
            {name: nn.Linear(embed_dim, n_cls) for name, n_cls in cls_map.items()}
        )

    def forward(self, tokens: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        h = self.adapter(tokens["patch"])
        mask = tokens.get("patch_mask")
        ice_logits = self.ice_head(self.readout(_readout_input(h, tokens), mask))
        pooled_h6 = _masked_mean_pool_layer(h[:, self.shape_layer_index], mask)
        shape_logits = {name: head(pooled_h6) for name, head in self.shape_heads.items()}
        return ice_logits, shape_logits

    def strip_auxiliary_heads(self) -> IceOnlyModelV34:
        """深拷贝主链路为独立 `IceOnlyModelV34`（不含任何 shape_heads 或 shape 属性）。"""
        return IceOnlyModelV34(self.adapter, self.readout, self.ice_head)


def _flat_grads(loss: Tensor, params: list[nn.Parameter]) -> Tensor:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [
        g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
        for g, p in zip(grads, params, strict=True)
    ]
    flat = torch.cat(parts)
    if flat.numel() == 0:
        raise RuntimeError("adapter 参数列表为空，无法计算梯度冲突")
    return flat


def compute_gradient_conflicts(
    model: ShapeAuxMultiTaskModel,
    ice_logits: Tensor,
    y_ice: Tensor,
    shape_logits: Mapping[str, Tensor],
    y_shape: Mapping[str, Tensor],
    aux_masks: Mapping[str, Tensor],
    shape_weights: Mapping[str, float],
) -> dict[str, Any]:
    """计算主任务与各辅助任务在共享 `model.adapter` 参数上的梯度冲突（余弦）。"""
    params = [p for p in model.adapter.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model.adapter 无可训练参数")
    device = ice_logits.device
    ice_loss = F.cross_entropy(ice_logits, y_ice.to(device=device).long())
    g_ice = _flat_grads(ice_loss, params)
    norm_ice = float(g_ice.norm().item())

    per_task: dict[str, Any] = {}
    cosines: list[float] = []
    for task, s_logits in shape_logits.items():
        target = y_shape[task].to(device=s_logits.device).long()
        am = aux_masks.get(task)
        mask_t = (
            am.to(device=s_logits.device).bool()
            if am is not None
            else torch.ones(target.shape, dtype=torch.bool, device=s_logits.device)
        )
        w = float(shape_weights.get(task, 1.0))
        loss_s = masked_cross_entropy(s_logits, target, mask_t) * w
        g_s = _flat_grads(loss_s, params)
        norm_s = float(g_s.norm().item())
        denom = max(norm_ice * norm_s, 1.0e-12)
        cosine = float(torch.dot(g_ice, g_s).item() / denom)
        cosine = max(-1.0, min(1.0, cosine))
        cosines.append(cosine)
        per_task[task] = {
            "loss": float(loss_s.detach().item()),
            "norm_ice": norm_ice,
            "norm_shape": norm_s,
            "shape_grad_norm": norm_s,
            "cosine": cosine,
            "negative_cosine": bool(cosine < 0.0),
        }
    return {
        "norm_ice": norm_ice,
        "ice_grad_norm": norm_ice,
        "per_task": per_task,
        "shape_grad_norms": {t: v["norm_shape"] for t, v in per_task.items()},
        "cosine": {t: v["cosine"] for t, v in per_task.items()},
        "negative_cosine": {t: v["negative_cosine"] for t, v in per_task.items()},
        "mean_cosine": float(sum(cosines) / len(cosines)) if cosines else 0.0,
    }
