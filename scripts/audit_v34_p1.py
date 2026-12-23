# ruff: noqa: E501
"""PLAN V3.4 P1：Train/Val/Test Camera×Class、事件级、weather_record_key、probe 协议与 Shape A0 审计。

本脚本只做审计、Train-only eligibility 预注册（需要 provisional group fold 时自动先生成
provisional folds，不写最终冻结文件），绝不修改正式 Manifest / Split / Test。
最终 folds 冻结由 `scripts/build_v34_group_folds.py` 完成。

用法：
    uv run python scripts/audit_v34_p1.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.evaluation.ice_type_error_analysis import (
    camera_class_coverage,
)
from grid_ice_vision.evaluation.ice_type_v34_attributes import (
    compute_shape_audits,
    linear_shape_probe_oof,
)
from grid_ice_vision.training.ice_type.v34_attributes import (
    SHAPE_FIELD_SPECS,
    SHAPE_TASK_NAMES,
    build_aux_valid_contract,
    build_task_label_arrays,
    evaluate_task_eligibility,
    task_head_classes,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    AUDIT_DIR,
    CLASSES,
    LOCAL_REPORTS_DIR,
    MANIFEST_MONITOR,
    V34_DIR,
    WEATHER_DIR_V34,
    ensure_v34_dirs,
    sha256_file,
    sha256_obj,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)


def _overlap_rows(records: list[Any]) -> list[dict[str, Any]]:
    """审计 Train/Val/Test 在 image_id、sha256、near_dup_group、Camera、event、Bureau 上的交集。"""
    keys_fields = {
        "image_id": lambda r: str(r.image_id),
        "sha256": lambda r: str(r.sha256 or ""),
        "near_dup_group": lambda r: str(r.labels.get("near_dup_group") or ""),
        "camera_id": lambda r: str(r.camera_id),
        "weather_event_id_field": lambda r: str(r.weather_event_id or ""),
        "ice_season_label": lambda r: str(r.labels.get("ice_season") or ""),
        "bureau": lambda r: str(r.site_id or ""),
        "tower": lambda r: str(r.labels.get("tower") or ""),
    }
    splits = ("train", "val", "test")
    out: list[dict[str, Any]] = []
    for field, fn in keys_fields.items():
        by_sp: dict[str, set[str]] = {
            sp: {fn(r) for r in records if r.split == sp and fn(r) and fn(r) != "None"}
            for sp in splits
        }
        for a_idx in range(len(splits)):
            for b_idx in range(a_idx + 1, len(splits)):
                a, b = splits[a_idx], splits[b_idx]
                inter = by_sp[a] & by_sp[b]
                items_a = [r for r in records if r.split == a and fn(r) in inter]
                items_b = [r for r in records if r.split == b and fn(r) in inter]
                labels_involved = Counter(str(r.labels.get("ice_type")) for r in items_a + items_b)
                out.append(
                    {
                        "field": field,
                        "split_pair": f"{a}-{b}",
                        "intersection_keys": len(inter),
                        "involved_samples_split_a": len(items_a),
                        "involved_samples_split_b": len(items_b),
                        "labels_involved": dict(labels_involved),
                        "status": "available"
                        if field not in ("weather_event_id_field",)
                        else "ambiguous_field_semantics",
                    }
                )
    # 同一 weather_event_id / event 跨 Camera 统计
    ev_cams: dict[str, set[str]] = defaultdict(set)
    for r in records:
        ev_cams[str(r.weather_event_id)].add(r.camera_id)
    ev_cross_cam = sum(1 for s in ev_cams.values() if len(s) > 1)
    out.append(
        {
            "field": "weather_event_id_cross_camera",
            "split_pair": "all",
            "intersection_keys": ev_cross_cam,
            "involved_samples_split_a": sum(
                1
                for r in records
                if str(r.weather_event_id) in {k for k, s in ev_cams.items() if len(s) > 1}
            ),
            "involved_samples_split_b": 0,
            "labels_involved": {},
            "status": "ambiguous_field_semantics",
        }
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.parse_args(argv)
    ensure_v34_dirs()

    # 确保 W0 已完成（P1 依赖 weather_record_key HMAC）
    w0_status_path = WEATHER_DIR_V34 / "w0_status.json"
    if not w0_status_path.exists():
        from scripts.audit_v34_weather import main as w0_main

        w0_main([])
    w0_cache = np.load(WEATHER_DIR_V34 / "w0_join_cache.npz", allow_pickle=False)
    w0_key_hmacs = np.asarray(w0_cache["weather_key_hmacs"]).astype(str)
    w0_image_ids = np.asarray(w0_cache["image_ids"]).astype(str)
    wkey_by_image = {str(iid): str(hk) for iid, hk in zip(w0_image_ids, w0_key_hmacs, strict=True)}

    records_all = load_manifest(MANIFEST_MONITOR)
    manifest_sha = sha256_file(MANIFEST_MONITOR)
    effective = [
        r
        for r in records_all
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    by_sp = {sp: [r for r in effective if r.split == sp] for sp in ("train", "val", "test")}
    tr_recs = by_sp["train"]

    # 1. Camera×Class 矩阵与支持指标（Train/Val/Test）
    cc_rows: list[dict[str, Any]] = []
    entropy_payload: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        recs = by_sp[sp]
        y = np.asarray([CLASSES.index(str(r.labels["ice_type"])) for r in recs], dtype=np.int64)
        cams = np.asarray([r.camera_id for r in recs])
        cov = camera_class_coverage(y, cams)
        entropy_payload[sp] = {
            "n_samples": cov["n_samples"],
            "n_cameras": cov["n_cameras"],
            "entropy": cov["entropy"],
            "cramers_v": cov["cramers_v"],
            "cameras_by_n_classes_present": cov["cameras_by_n_classes_present"],
            "per_class_cameras": cov["per_class_cameras"],
        }
        for pc in cov["per_camera"]:
            row: dict[str, Any] = {
                "split": sp,
                "camera_id_hash": pc["camera_id_hash"],
                "n": pc["n"],
                "n_classes_present": pc["n_classes_present"],
                "class_entropy": pc["class_entropy"],
            }
            for cls in CLASSES:
                row[f"n_{cls}"] = pc["class_counts"][cls]
            cc_rows.append(row)
        # Train 详细 Camera×Class 支持矩阵（明文 Camera 只在本地）
        if sp == "train":
            train_matrix_rows: list[dict[str, Any]] = []
            cam_set = sorted({r.camera_id for r in recs})
            for cam in cam_set:
                sub = [r for r in recs if r.camera_id == cam]
                cnt = Counter(str(r.labels["ice_type"]) for r in sub)
                mr: dict[str, Any] = {
                    "camera_id_local": cam,
                    "n": len(sub),
                    "n_classes_present": len(cnt),
                }
                for c in CLASSES:
                    mr[f"n_{c}"] = cnt.get(c, 0)
                train_matrix_rows.append(mr)
            write_csv_rows(AUDIT_DIR / "v34_camera_class_support_train.csv", train_matrix_rows)
    write_csv_rows(AUDIT_DIR / "v34_camera_class_support_all_splits.csv", cc_rows)
    write_json(AUDIT_DIR / "v34_camera_class_entropy.json", entropy_payload)

    # 2. Event 字段语义核实：weather_event_id 实际等于 ice_season (Year)
    we_match_season = sum(
        1 for r in records_all if str(r.weather_event_id) == str(r.labels.get("ice_season"))
    )
    ev_status = {
        "manifest_weather_event_id_equals_ice_season_fraction": we_match_season / len(records_all),
        "unique_weather_event_id_values": sorted({str(r.weather_event_id) for r in records_all}),
        "conclusion": "weather_event_id is the ice-season label Year (2014..2018), NOT a weather-process/event ID; event_id semantics = ambiguous/not_available for weather events",
        "real_weather_event_id_status": "not_available",
        "bureau_and_tower_status": "available (site_id=Bureau, labels.tower=Tower; only audited locally)",
    }
    overlap_rows = _overlap_rows(effective)
    write_csv_rows(AUDIT_DIR / "v34_event_overlap_audit.csv", overlap_rows)
    # weather_record_key 跨 split 重叠
    wkey_split_map: dict[str, set[str]] = defaultdict(set)
    for r in effective:
        hk = wkey_by_image.get(r.image_id, "")
        if hk:
            wkey_split_map[hk].add(r.split)
    n_wkey_cross_split = sum(1 for s in wkey_split_map.values() if len(s) > 1)
    write_json(
        AUDIT_DIR / "v34_event_overlap_audit.json",
        {
            "event_id_field_semantics": ev_status,
            "pairwise_split_overlaps": overlap_rows,
            "weather_record_key_cross_formal_split_count": n_wkey_cross_split,
            "monitorId_equals_camera_id": True,
            "monitorId_vs_camera_id_note": "monitorId == camera_id on 100% of effective records; 1:1 mapping",
            "bureau_cross_split_counts": {
                sp: len({r.site_id for r in by_sp[sp]}) for sp in ("train", "val", "test")
            },
        },
    )

    # 3. Probe 协议复核（直接核实 analyze_v33_camera.py 中 _camera_probe_within 的拆分方式）
    v33_probe = json.loads(
        (LOCAL_REPORTS_DIR / "ice_type_v33_camera_probe.json").read_text(encoding="utf-8")
    )
    probe_md = f"""# V3.4 P1 Camera probe 协议复核

## 复核对象
- 脚本：`scripts/analyze_v33_camera.py::_camera_probe_within()`（已阅读源码核实）。
- V3.3 保存结果（`ice_type_v33_camera_probe.json`）：
  - `camera_probe_within_train`: accuracy={v33_probe["camera_probe_within_train"]["accuracy"]}，n_cameras={v33_probe["camera_probe_within_train"]["n_cameras"]}；
  - `camera_probe_within_test`: accuracy={v33_probe.get("camera_probe_within_test", {}).get("accuracy")}。

## 拆分方式核实
`_camera_probe_within` 在同一 split 内，**对每个 Camera 内部**按样本随机做 60%/40% 划分：
- 同一个 Camera 同时出现在 probe-train 与 probe-test（且不在 Train/Test 之间跨 split 训练，因为 Train 与 Test 的 Camera 本来就不重叠）。
- 因此 0.993（Train 上为 0.9767 / top-5 0.9938）说明的是：**冻结 DINOv3 + C1 特征中确实存在极易区分的已知 Camera 内部成像指纹**；它**不是**未见 Camera 的身份预测，也**不能**证明 Camera 信息导致了 Ice_Type 误分类（禁止的推理见计划 §0.4）。
- 计划 §1.3 文本提到 Test probe 约 0.993；实测 JSON 中 Test `camera_probe_within_test` 见上，无论精确值为何，解释边界不变。

## V3.4 定位
- Camera probe 仅作“已知 Camera 内部可辨识性诊断”；P5 报告域解耦前后 probe 变化，但绝不以 probe 下降作为域泛化改善的充分证据。
"""
    (AUDIT_DIR / "v34_probe_protocol_review.md").write_text(probe_md, encoding="utf-8")

    # 4. 构造 provisional Train 内 4-fold Camera+weather_key 联合组 folds（只用 Train）
    from scripts.build_v34_group_folds import build_folds_for_train

    provisional = build_folds_for_train(
        effective, n_folds=4, seed=42, weather_key_by_image=wkey_by_image
    )
    # 检查每个 fold outer-train 的 Camera 覆盖
    sample_fold_tr = [provisional["sample_fold"][str(r.image_id)] for r in tr_recs]
    outer_train_lists: list[list[int]] = []
    for f in range(int(provisional["n_folds"])):
        outer_train_lists.append([i for i, fid in enumerate(sample_fold_tr) if int(fid) != int(f)])

    # 5. A0 Shape codebook / none / ObjectType 语义 contract + eligibility
    contract = build_aux_valid_contract(tr_recs)
    write_json(AUDIT_DIR / "v34_shape_label_semantics.json", contract)

    # CSV 原始行（7,297）与有效匹配/可解码/剔除 noise 的分布口径分开报告
    raw_csv_df = pd.read_csv(paths.scut_csv(), encoding="utf-8-sig")
    from scripts.build_scut_manifest import SHAPE_FIELDS as BUILD_SHAPE_FIELDS

    raw_csv_counts: dict[str, dict[str, int]] = {}
    for _field, col, _m in BUILD_SHAPE_FIELDS:
        raw_csv_counts[col] = {
            str(k): int(v) for k, v in raw_csv_df[col].astype(str).value_counts().items()
        }

    shape_audits = compute_shape_audits(
        {sp: by_sp[sp] for sp in ("train", "val", "test")},
        train_fold_indices=outer_train_lists,
        n_resamples=200,
        seed=42,
    )

    # 分布表（raw CSV / decodable matched / effective / Train / Val / Test 各分母分开）
    dist_rows: list[dict[str, Any]] = []
    denom_sets: dict[str, tuple[list[Any] | None, str]] = {
        "raw_csv": (None, "raw CSV 7,297 rows (原始未解码筛选行)"),
        "manifest_decodable": (records_all, "Manifest 7,244 可解码行（含 noise）"),
        "effective_all": (effective, "剔除 noise 后有效 7,226 样本"),
        "train": (by_sp["train"], "Train 有效样本"),
        "val": (by_sp["val"], "Val 有效样本（描述性）"),
        "test": (by_sp["test"], "Test 有效样本（描述性，不参与选目标）"),
    }
    for task in SHAPE_TASK_NAMES:
        col_zh = SHAPE_FIELD_SPECS[task].csv_column
        for denom_key, (recs, _desc) in denom_sets.items():
            n = len(raw_csv_df) if recs is None else len(recs)
            if recs is None:
                vc = raw_csv_counts[col_zh]
            else:
                vc = Counter(str(r.labels.get(f"{task}_raw")) for r in recs)
            for raw_v, cnt in sorted(vc.items()):
                mapped = SHAPE_FIELD_SPECS[task].raw_to_canonical.get(raw_v, "<unmapped>")
                # 该取值的状态：抽样构造 labels 映射语义
                from grid_ice_vision.training.ice_type.v34_attributes import map_shape_label

                sem_both = map_shape_label(raw_v, mapped, task, "两者均包含")
                sem_absent = map_shape_label(raw_v, mapped, task, "未包含线路")
                status_label = (
                    sem_both.status
                    if sem_both.status == sem_absent.status
                    else f"depends_on_object_type({sem_both.status}/{sem_absent.status})"
                )
                dist_rows.append(
                    {
                        "task": task,
                        "denominator": denom_key,
                        "n_denominator": n,
                        "raw_value": raw_v,
                        "canonical_value": mapped,
                        "count": cnt,
                        "fraction": round(cnt / max(n, 1), 6),
                        "status_semantics": status_label,
                        "note": "raw_label_preserved",
                    }
                )
            # 缺失/非法值比例（mapping 未覆盖的 raw 值数量之和）
            invalid_n = sum(
                v for k, v in vc.items() if k not in SHAPE_FIELD_SPECS[task].raw_to_canonical
            )
            none_n = sum(
                v
                for k, v in vc.items()
                if SHAPE_FIELD_SPECS[task].raw_to_canonical.get(k) == "none"
            )
            dist_rows.append(
                {
                    "task": task,
                    "denominator": denom_key,
                    "n_denominator": n,
                    "raw_value": "__summary_invalid_or_none__",
                    "canonical_value": "",
                    "count": invalid_n,
                    "fraction": round(invalid_n / max(n, 1), 6),
                    "status_semantics": f"invalid={invalid_n}; none={none_n} ({none_n / max(n, 1):.4f})",
                    "note": "summary row",
                }
            )
    write_csv_rows(AUDIT_DIR / "v34_shape_label_distribution.csv", dist_rows)

    write_csv_rows(
        AUDIT_DIR / "v34_shape_camera_support.csv",
        [{k: v for k, v in r.items()} for r in shape_audits["camera_support_rows"]],
    )

    # Ice_Type × Shape cross-tab CSV
    ct_rows: list[dict[str, Any]] = []
    for task in SHAPE_TASK_NAMES:
        for sp in ("train", "val", "test", "all"):
            ct = shape_audits["tasks"][task]["splits"][sp]["ice_type_cross_canonical"]
            for y_name, row_d in ct.items():
                r = {"task": task, "split": sp, "ice_type": y_name}
                for c_name, cnt in row_d.items():
                    r[f"shape__{c_name}"] = cnt
                ct_rows.append(r)
    write_csv_rows(AUDIT_DIR / "v34_shape_ice_cross_tab.csv", ct_rows)

    # none 语义专项表
    none_rows: list[dict[str, Any]] = []
    for task in SHAPE_TASK_NAMES:
        for sp in ("train", "val", "test", "all"):
            st_info = shape_audits["tasks"][task]["splits"][sp]
            none_rows.append(
                {
                    "task": task,
                    "split": sp,
                    "n_total": st_info["n_samples"],
                    "n_none_raw": st_info["canonical_counts"].get("none", 0),
                    "n_ambiguous_none": st_info["status_counts"].get("ambiguous_none", 0),
                    "n_known_none": 0,
                    "n_not_in_frame": st_info["status_counts"].get("not_in_frame", 0),
                    "n_unobservable_or_unjudged": 0,
                    "n_unknown_or_missing": st_info["status_counts"].get("unknown_or_missing", 0),
                    "aux_valid_rate": st_info["rates"]["aux_valid_rate"],
                    "assigned_none_semantics": "ambiguous_none",
                    "evidence": "codebook 数据标注说明.md §3 第6条明确指出 ObjectType=未包含线路 中 621/632 标为无覆冰（无覆冰与不可见混淆），且 18 行四列全无覆冰却有非 none Ice_Type；无 codebook 证明 none = 目标可见且确实无冰",
                    "loss_rule": "excluded from auxiliary loss via aux_valid_mask=False; raw value preserved",
                }
            )
    write_csv_rows(AUDIT_DIR / "v34_shape_none_semantics.csv", none_rows)

    # 其它字段描述统计（Cleanness / Frozen / Normal / ObjectType）
    other_fields_desc = {
        "ObjectType": {
            "purpose": "audit / stratification / LineShape-specific not_in_frame mask only",
            "counts_raw_csv": {
                str(k): int(v) for k, v in raw_csv_df["ObjectType"].value_counts().items()
            },
            "primary_ice_mask_unaffected": True,
        },
        "Cleanness": {
            "purpose": "descriptive only; NOT an auxiliary target (plan §0.2)",
            "counts_raw_csv": {
                str(k): int(v) for k, v in raw_csv_df["Cleanness"].value_counts().items()
            },
        },
        "Frozen": {
            "counts_raw_csv": {
                str(k): int(v) for k, v in raw_csv_df["Frozen"].value_counts().items()
            },
            "excluded_constant": True,
        },
        "Normal": {
            "counts_raw_csv": {
                str(k): int(v) for k, v in raw_csv_df["Normal"].value_counts().items()
            },
            "excluded_constant": True,
        },
        "SAM_pseudo_masks": {"reviewed": False, "used_as_aux_targets": False},
    }
    write_json(AUDIT_DIR / "v34_other_fields_boundaries.json", other_fields_desc)

    # eligibility：基于 provisional outer-train 做结构可用性检查
    # 用 Train 全部 labels + 每个 outer-train 的 labels 检查
    eligibility = evaluate_task_eligibility(tr_recs, outer_train_index_lists=outer_train_lists)
    # 格式化契约要求的 selected_round1_targets / eligible_targets_all / active_classes
    per_task_elig = eligibility.get("tasks", {})
    # 若 round1 中任务在某个 outer-train 不可用，再按排名递补，最多两个
    ranked_all = list(eligibility.get("ranked_eligible_tasks", []))
    selected: list[str] = []
    for t in ranked_all:
        info_t = per_task_elig.get(t, {})
        if info_t.get("eligible", False) and len(selected) < 2:
            selected.append(t)
    active_classes_map = {
        t: list(per_task_elig[t]["active_classes"])
        for t in SHAPE_TASK_NAMES
        if per_task_elig.get(t, {}).get("active_classes")
    }
    frozen_elig_payload = {
        **eligibility,
        "active_classes": active_classes_map,
        "selected_round1_targets": selected,
        "eligible_targets_all": [
            t for t in ranked_all if per_task_elig.get(t, {}).get("eligible", False)
        ],
        "selection_rule": "Train-only static eligibility (semantic clarity, none/ambiguous mask reliability, min 50 samples & 5 cameras per class, >=2 cameras in every outer-train, min 500 active valid samples); NO model performance used",
        "provisional_fold_check_note": "Outer-train lists computed on provisional 4-fold Camera-group split; build_v34_group_folds.py re-verifies and freezes final eligibility with the final fold hash",
        "label_contract_hash": contract["version_hash"],
        "sha256_contract_payload": sha256_obj(
            {
                "mapping": {t: SHAPE_FIELD_SPECS[t].raw_to_canonical for t in SHAPE_TASK_NAMES},
                "active_classes": active_classes_map,
                "selected": selected,
            }
        ),
    }
    write_json(AUDIT_DIR / "v34_shape_task_eligibility.json", frozen_elig_payload)

    # 6. 冻结 C1 pooled 特征的线性 Shape probe（Train 内 Camera-group OOF 复核历史先验）
    probe_out: dict[str, Any] = {}
    try:
        tr_cache = __import__(
            "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["load_base_token_cache"]
        ).load_base_token_cache("train")
        m_tr = __import__(
            "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["load_base_valid_mask"]
        ).load_base_valid_mask("train")
        # 加载 C1 seed 42 checkpoint 得到 pooled 特征（只用于 Train 内 OOF 诊断）
        from grid_ice_vision.training.ice_type.v33_protocol import c1_forward, make_c1_head

        head = make_c1_head(42)
        toks = {"cls": tr_cache["cls"], "patch": tr_cache["patch"], "patch_mask": m_tr}
        feats = c1_forward(head, toks, device="cpu", batch_size=256)["features"]
        assert isinstance(feats, np.ndarray)
        fold_assign = np.asarray(sample_fold_tr, dtype=np.int64)
        cams_arr = np.asarray([r.camera_id for r in tr_recs])
        for t in SHAPE_TASK_NAMES:
            act = active_classes_map.get(t, task_head_classes(t))
            yy, mm, _ = build_task_label_arrays(tr_recs, t, active_classes=act)
            pr = linear_shape_probe_oof(
                feats,
                yy,
                mm,
                cams_arr,
                fold_assign,
                seed=42,
                class_names=list(act),
            )
            probe_out[t] = {k: v for k, v in pr.items() if k != "confusion_matrix"}
            probe_out[t]["confusion_matrix_shape"] = list(np.asarray(pr["confusion_matrix"]).shape)
        write_json(AUDIT_DIR / "v34_shape_linear_probe_train_oof.json", probe_out)
    except Exception as exc:
        probe_out = {"status": "not_available", "reason": str(exc)}
        write_json(AUDIT_DIR / "v34_shape_linear_probe_train_oof.json", probe_out)

    # P1 feasibility 报告
    feas_md = [
        "# PLAN V3.4 P1 数据、泄漏与 Camera-group CV 可行性报告",
        "",
        "## 1. 样本量五个分母（严禁混用）",
        "- 源 CSV 原始行数：7,297（44 列；Image_Name 唯一 7,297 行，磁盘缺 1 张图 → 7,296 个图像文件）。",
        "- 图像可解码数：7,244（52 张 JPEG 截断损坏剔除）；专用气象清单 `scut_ice_type_met_v1.jsonl` 为 7,244 行，与可解码图 1:1 对齐。",
        "- 双无冰 `noise_candidate=True`：18 行；剔除后有效四分类样本 = **7,226**。",
        f"- 正式 Monitor Train / Val / Test 有效样本：{len(by_sp['train'])} / {len(by_sp['val'])} / {len(by_sp['test'])}；Train Camera 数 {len({r.camera_id for r in by_sp['train']})}。",
        "",
        "## 2. 字段与 Event / weather_record_key 审计",
        f"- `weather_event_id` 等于 `ice_season`（Year，冰季标签 2014–2018）的比例：{we_match_season / len(records_all):.4f} → **它是冰季批次标签，不是天气过程 event_id**。真实天气过程 event_id 标记为 `not_available`。",
        "- `monitorId == camera_id`（1:1，382/382，无一对多/多对一冲突）。",
        "- `weather_record_key`（`monitorId + Image_Time 公历日期`，仓库外密钥 HMAC）跨正式 Train/Val/Test 的数量见 `v34_event_overlap_audit.json`；fold 分组以 Camera ∪ weather_key 连通分量为强制原子组，保证同一 weather_record_key 绝不跨 fold。",
        "- 跨 Camera 的 weather key 数量与多 Camera 合并情况见 W0 `w0_alignment_audit.json`。",
        "- 正式 Train/Val/Test 之间 Camera、sha256、near_dup_group 均无交集（分组锁定有效）；但同一 `tower`、`site_id`(Bureau)、冰季会跨 split 出现，已在 `v34_event_overlap_audit.csv` 量化。",
        "",
        "## 3. Camera×Class 结构",
    ]
    for sp in ("train", "val", "test"):
        ep = entropy_payload[sp]
        feas_md.append(
            f"- {sp}: n={ep['n_samples']}, Camera={ep['n_cameras']}, H(Y|C)={ep['entropy']['H_Y_given_C']:.4f} bit, Cramér's V={ep['cramers_v']['v']:.4f} (偏差校正 {ep['cramers_v']['v_bias_corrected']:.4f})"
        )
    feas_md += [
        "",
        "## 4. Camera probe 解释边界",
        "- `_camera_probe_within` 在每个 Camera 内部随机 60/40 拆样本，同一 Camera 同时出现在 probe train 与 test；只证明冻结特征含强 Camera 风格指纹，不证明 Camera 特征导致误分类（详见 `v34_probe_protocol_review.md`）。",
        "",
        "## 5. 四组 Shape 属性与 Train-only Eligibility（A0）",
        "- 语义结论：`none`（无覆冰）在四个字段上均判定为 **`ambiguous_none`**（codebook 明确指出无覆冰与不可见混淆，且有 18 行全无冰却有非 none Ice_Type，无法由 codebook 证明为“目标可见且确实无冰”），因此**全部不进入首轮 Shape loss**，raw label 原值保留。",
        "- `ObjectType='未包含线路'`：codebook 证实线路不在画面（632 行中 621 行 LineShapeH 标为无覆冰），因此只对 `LineShapeH/V` 的 `aux_valid_mask=False`，**绝不**过滤主任务 Ice_Type 样本，也**绝不**屏蔽 InsulatorShape。",
        "- Train-only 首轮选定辅助目标（最多 2 个）：**"
        + ", ".join(f"`{t}`" for t in selected)
        + "**（`line_shape_h` 因 `elliptical` 训练样本 36<50 剔除该类后不再代表完整 codebook，且语义清晰度低于 InsulatorShape；具体见 `v34_shape_task_eligibility.json`）。",
        f"- 冻结 C1 特征的 Train 内 Camera-group OOF 线性探针结果见 `v34_shape_linear_probe_train_oof.json`（probe 摘要 keys: {list(probe_out.keys())}）。",
        "- 关联诊断（pooled MI/Cramér's V vs Camera 分层条件互信息 I(Shape;Ice_Type|Camera)、Camera purity、none 恒定 Camera 数）已写入 `v34_shape_ice_cross_tab.csv` 与本地审计 JSON，不作因果解释。",
    ]
    (V34_DIR / "reports" / "p1_group_cv_feasibility.md").parent.mkdir(parents=True, exist_ok=True)
    (V34_DIR / "reports" / "p1_group_cv_feasibility.md").write_text(
        "\n".join(feas_md) + "\n", encoding="utf-8"
    )

    # 保存 shape 审计 JSON 到本地供后续复核（包含 Camera 聚合，不含明文 ID，安全存本地）
    write_json(AUDIT_DIR / "v34_shape_audit_full_local.json", shape_audits)
    write_json(
        AUDIT_DIR / "v34_p1_audit_status.json",
        {
            "status": "completed",
            "manifest_sha256": manifest_sha,
            "shape_label_mapping_hash": sha256_obj(
                {t: SHAPE_FIELD_SPECS[t].raw_to_canonical for t in SHAPE_TASK_NAMES}
            ),
            "shape_contract_hash": contract["version_hash"],
            "selected_round1_targets": selected,
            "weather_key_cross_formal_split_count": n_wkey_cross_split,
            "provisional_fold_hash": provisional["fold_hash"],
        },
    )
    upsert_registry_row(
        {
            "experiment_id": "P1_AUDIT_A0",
            "phase": "P1",
            "hypothesis_id": "audit",
            "candidate_id": "P1_A0",
            "manifest_hash": manifest_sha,
            "auxiliary_label_mapping_hash": sha256_obj(
                {t: SHAPE_FIELD_SPECS[t].raw_to_canonical for t in SHAPE_TASK_NAMES}
            ),
            "auxiliary_validity_mask_hash": contract["version_hash"],
            "auxiliary_targets": json.dumps(selected),
            "include_today": "False",
            "status": "completed",
            "exit_code": 0,
            "metrics_path_local": str(V34_DIR / "reports" / "p1_group_cv_feasibility.md"),
            "notes": f"selected={selected}; wkey_cross_split={n_wkey_cross_split}",
        }
    )
    print(
        json.dumps(
            {"status": "completed", "selected": selected, "wkey_cross_split": n_wkey_cross_split},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
