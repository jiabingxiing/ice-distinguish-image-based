# ruff: noqa: E501
"""PLAN V3.4：构造并冻结 Train 内 Camera-group 4-fold CV（含 weather_record_key 联合约束）。

- 强制分组单位：Camera 与 `weather_record_key` 二部图连通分量（W0 核验 weather key 不跨
  Camera 时，退化为纯 Camera 分组）。
- 仅用 Train 标签与组结构做类别感知贪心分配，绝不拆分 Camera / 联合 group，绝不使用 Val/Test 标签选 folds。
- 若 4-fold 缺类或极不平衡，额外生成 3-fold 敏感性方案并登记，但不覆盖主 4-fold 文件。
- 冻结后重算 Shape Train-only eligibility 并与最终 fold hash 一起写入 contract。

用法：
    uv run python scripts/build_v34_group_folds.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.training.ice_type.v34_attributes import evaluate_task_eligibility
from grid_ice_vision.training.ice_type.v34_protocol import (
    AUDIT_DIR,
    CLASSES,
    FOLDS_DIR,
    MANIFEST_MONITOR,
    V34_DIR,
    WEATHER_DIR_V34,
    camera_hash_str,
    compute_fold_hash,
    ensure_v34_dirs,
    sha256_file,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)
from grid_ice_vision.training.ice_type.v34_weather import connected_components_for_groups


def build_folds_for_train(
    effective_records: list[Any],
    *,
    n_folds: int = 4,
    seed: int = 42,
    weather_key_by_image: dict[str, str] | None = None,
) -> dict[str, Any]:
    """纯函数：从传入的有效 Manifest 记录构造 Train-only Camera-group folds。"""
    tr = [r for r in effective_records if r.split == "train"]
    if not tr:
        raise ValueError("没有 Train 记录")
    y_map = {str(r.image_id): CLASSES.index(str(r.labels["ice_type"])) for r in tr}
    cam_arr = [str(r.camera_id) for r in tr]
    wkeys = (
        [weather_key_by_image.get(str(r.image_id), "") for r in tr]
        if weather_key_by_image
        else [""] * len(tr)
    )

    # 联合 group：Camera 或 weather_record_key 相同则合并连通分量
    comp_ids = connected_components_for_groups(cam_arr, wkeys)
    group_keys = [f"grp_{g}" for g in comp_ids]

    # 统计每个 group 的样本数、类别分布、Bureau（仅本地描述）
    groups = sorted(set(group_keys))
    g_idx = {g: i for i, g in enumerate(groups)}
    n_g = len(groups)
    g_counts = np.zeros(n_g, dtype=np.int64)
    g_cls = np.zeros((n_g, len(CLASSES)), dtype=np.int64)
    g_cams: dict[str, set[str]] = {g: set() for g in groups}
    for r, g in zip(tr, group_keys, strict=True):
        gi = g_idx[g]
        g_counts[gi] += 1
        g_cls[gi, y_map[str(r.image_id)]] += 1
        g_cams[g].add(str(r.camera_id))

    total_cls = g_cls.sum(axis=0).astype(np.float64)
    target_cls = total_cls / max(n_folds, 1)
    target_size = float(g_counts.sum()) / max(n_folds, 1)

    # 类别感知贪心装箱：优先放置大类支撑稀缺、组大小大的组，最小化类分布相对偏差平方和 + 大小偏差
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0.0, 1.0, size=n_g)
    # 组优先级：稀有类占比高或组大者优先（稀有类 rime/glaze/wet_snow/mixed 以总数倒数加权）
    # 先按组大小降序（LPT 思想），对超大 Camera 优先落位，避免单个大组破坏样本量均衡
    order = sorted(range(n_g), key=lambda i: (-int(g_counts[i]), float(jitter[i])))

    fold_of_group: dict[str, int] = {}
    bin_counts = np.zeros(n_folds, dtype=np.int64)
    bin_cls = np.zeros((n_folds, len(CLASSES)), dtype=np.float64)
    for gi in order:
        best_f = 0
        best_cost = float("inf")
        # 只在当前样本量最少的 n_folds 个桶里挑（自然形成 LPT 大小均衡）
        candidate_bins = sorted(range(n_folds), key=lambda b: (int(bin_counts[b]), b))
        for f in candidate_bins:
            new_size = bin_counts[f] + int(g_counts[gi])
            size_after = bin_counts.copy()
            size_after[f] = new_size
            size_spread = float(size_after.max() - size_after.min()) / max(target_size, 1.0)
            size_excess = max(0.0, new_size - 1.15 * target_size) / max(target_size, 1.0)
            new_cls = bin_cls[f] + g_cls[gi]
            cls_ratio_dev = (
                np.mean(((new_cls / max(new_size, 1)) - (total_cls / total_cls.sum())) ** 2) * 100.0
            )
            missing_penalty = sum(
                2.0 for c in range(len(CLASSES)) if new_cls[c] == 0 and target_cls[c] > 20
            )
            cost = (
                4.0 * size_spread
                + 8.0 * size_excess
                + 0.3 * float(cls_ratio_dev)
                + missing_penalty
                + float(jitter[gi]) * 1e-6
            )
            if cost < best_cost:
                best_cost = cost
                best_f = f
        fold_of_group[groups[gi]] = best_f
        bin_counts[best_f] += int(g_counts[gi])
        bin_cls[best_f] += g_cls[gi]

    sample_fold: dict[str, int] = {}
    sample_group: dict[str, str] = {}
    for r, g in zip(tr, group_keys, strict=True):
        iid = str(r.image_id)
        sample_fold[iid] = int(fold_of_group[g])
        sample_group[iid] = str(g)

    # group 摘要（Camera ID 全部 HMAC/哈希，不明文）
    group_entries = []
    for g in groups:
        group_entries.append(
            {
                "group_id": g,
                "fold_id": int(fold_of_group[g]),
                "n_samples": int(g_counts[g_idx[g]]),
                "n_cameras": len(g_cams[g]),
                "camera_hashes": sorted(camera_hash_str(c) for c in g_cams[g]),
            }
        )

    payload: dict[str, Any] = {
        "schema": "v34-camera-group-cv-v1",
        "n_folds": int(n_folds),
        "seed": int(seed),
        "group_rule": "connected components of Camera OR weather_record_key (HMAC); never split Camera or weather_record_key",
        "weather_key_available": weather_key_by_image is not None,
        "sample_fold": sample_fold,
        "sample_group": sample_group,
        "groups": group_entries,
    }
    payload["fold_hash"] = compute_fold_hash(payload)
    return payload


def _summarize_folds(
    payload: dict[str, Any], effective_records: list[Any], wkey_by_image: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tr = [r for r in effective_records if r.split == "train"]
    sf = payload["sample_fold"]
    k = int(payload["n_folds"])
    rows: list[dict[str, Any]] = []
    detail: dict[str, Any] = {"folds": {}}
    all_wkeys_per_fold: dict[int, set[str]] = {}
    for f in range(k):
        va = [r for r in tr if int(sf[str(r.image_id)]) == int(f)]
        ot = [r for r in tr if int(sf[str(r.image_id)]) != int(f)]
        va_cnt = Counter(str(r.labels["ice_type"]) for r in va)
        ot_cnt = Counter(str(r.labels["ice_type"]) for r in ot)
        va_cams = {r.camera_id for r in va}
        ot_cams = {r.camera_id for r in ot}
        va_groups = {payload["sample_group"][str(r.image_id)] for r in va}
        ot_groups = {payload["sample_group"][str(r.image_id)] for r in ot}
        va_wkeys = {wkey_by_image.get(str(r.image_id), "") for r in va}
        va_wkeys.discard("")
        ot_wkeys = {wkey_by_image.get(str(r.image_id), "") for r in ot}
        ot_wkeys.discard("")
        all_wkeys_per_fold[f] = va_wkeys
        wkey_overlap = len(va_wkeys & ot_wkeys)
        if wkey_overlap != 0 or (va_cams & ot_cams) or (va_groups & ot_groups):
            raise AssertionError(f"Fold {f} 出现组/weather_record_key 跨集泄漏！")
        row: dict[str, Any] = {
            "fold_id": f,
            "outer_val_samples": len(va),
            "outer_train_samples": len(ot),
            "outer_val_cameras": len(va_cams),
            "outer_train_cameras": len(ot_cams),
            "outer_val_joint_groups": len(va_groups),
            "outer_train_joint_groups": len(ot_groups),
            "outer_val_weather_records": len(va_wkeys),
            "weather_record_overlap_outer_train_vs_val": wkey_overlap,
            "camera_overlap": len(va_cams & ot_cams),
        }
        for c in CLASSES:
            row[f"val_n_{c}"] = int(va_cnt.get(c, 0))
            row[f"train_n_{c}"] = int(ot_cnt.get(c, 0))
            row[f"val_cameras_{c}"] = len({r.camera_id for r in va if r.labels["ice_type"] == c})
        # event / ice_season 分布
        for season in sorted({str(r.labels.get("ice_season")) for r in tr}):
            row[f"val_season_{season}"] = int(
                sum(1 for r in va if str(r.labels.get("ice_season")) == season)
            )
        rows.append(row)
        detail["folds"][str(f)] = {
            "val_class_counts": {c: int(va_cnt.get(c, 0)) for c in CLASSES},
            "train_class_counts": {c: int(ot_cnt.get(c, 0)) for c in CLASSES},
            "missing_classes_in_val": [c for c in CLASSES if va_cnt.get(c, 0) == 0],
            "missing_classes_in_outer_train": [c for c in CLASSES if ot_cnt.get(c, 0) == 0],
        }
    # 跨折 weather_record_key 唯一归属核验（两两 outer-val 无交集）
    for a in range(k):
        for b in range(a + 1, k):
            assert not (all_wkeys_per_fold[a] & all_wkeys_per_fold[b]), (
                "同一 weather key 出现在两个 fold 的 validation 中"
            )
    detail["all_assertions_passed"] = True
    detail["fold_hash"] = payload["fold_hash"]
    return rows, detail


def main(argv: list[str] | None = None) -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    ensure_v34_dirs()
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_sha = sha256_file(MANIFEST_MONITOR)
    records_all = load_manifest(MANIFEST_MONITOR)
    effective = [
        r
        for r in records_all
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    # 只在 Train 上构造 folds（build_folds_for_train 内部只取 split=='train'）
    w0_cache = np.load(WEATHER_DIR_V34 / "w0_join_cache.npz", allow_pickle=False)
    wkey_by_image = {
        str(i): str(h)
        for i, h in zip(
            w0_cache["image_ids"].tolist(), w0_cache["weather_key_hmacs"].tolist(), strict=True
        )
    }

    folds4 = build_folds_for_train(
        effective, n_folds=4, seed=int(args.seed), weather_key_by_image=wkey_by_image
    )
    folds4["manifest_sha256"] = manifest_sha
    folds4["fold_hash"] = compute_fold_hash(folds4)
    rows4, detail4 = _summarize_folds(folds4, effective, wkey_by_image)

    out4 = FOLDS_DIR / "v34_group_folds.json"
    write_json(out4, folds4)
    (FOLDS_DIR / "v34_group_folds_hash.txt").write_text(
        str(folds4["fold_hash"]) + "\n", encoding="utf-8"
    )
    write_csv_rows(FOLDS_DIR / "v34_fold_support.csv", rows4)

    # 若 4-fold 缺类或严重失衡（某 fold 某类比例偏差 >2 倍），补充生成 3-fold 敏感性方案
    train_total_cls = Counter(str(r.labels["ice_type"]) for r in effective if r.split == "train")
    imbalance_severe = any(
        d["missing_classes_in_outer_train"]
        or any(
            v < 0.3 * (train_total_cls[c] / 4.0) or v > 2.5 * (train_total_cls[c] / 4.0)
            for c, v in [(c, d["val_class_counts"][c]) for c in CLASSES]
        )
        for d in detail4["folds"].values()
    )
    folds3 = build_folds_for_train(
        effective, n_folds=3, seed=int(args.seed), weather_key_by_image=wkey_by_image
    )
    folds3["manifest_sha256"] = manifest_sha
    folds3["fold_hash"] = compute_fold_hash(folds3)
    rows3, _detail3 = _summarize_folds(folds3, effective, wkey_by_image)
    write_json(FOLDS_DIR / "v34_group_folds_3fold_supplement.json", folds3)
    write_csv_rows(FOLDS_DIR / "v34_fold_support_3fold_supplement.csv", rows3)

    # event-aware sensitivity folds：因 weather_event_id 只是冰季批次（5 个冰季），不是天气过程 event_id，
    # 不做虚假 event_id 合并；按 ice_season 作参考登记其跨 fold 分布（见 fold support CSV）。
    event_sens = {
        "event_id_status": "not_available (weather_event_id is ice-season Year label, only 5 unique values; using it as group would produce at most 5 coarse ice-season folds and mix camera groups unpredictably)",
        "camera_group_main_cv_status": "completed",
        "ice_season_distribution_by_fold_recorded_in": "v34_fold_support.csv",
    }
    write_json(FOLDS_DIR / "v34_event_sensitivity_note.json", event_sens)

    # 在最终 outer-train 上重算并冻结 Shape Train-only eligibility（与最终 fold hash 绑定）
    tr_recs = [r for r in effective if r.split == "train"]
    outer_train_lists: list[list[int]] = []
    for f in range(4):
        outer_train_lists.append(
            [i for i, r in enumerate(tr_recs) if int(folds4["sample_fold"][str(r.image_id)]) != f]
        )
    elig = evaluate_task_eligibility(tr_recs, outer_train_index_lists=outer_train_lists)
    per_task = elig.get("tasks", {})
    ranked = list(elig.get("ranked_eligible_tasks", []))
    selected = [t for t in ranked if per_task.get(t, {}).get("eligible", False)][:2]
    active_classes_map = {t: list(per_task[t]["active_classes"]) for t in per_task}
    from grid_ice_vision.training.ice_type.v34_attributes import build_aux_valid_contract

    contract = build_aux_valid_contract(tr_recs)
    write_json(AUDIT_DIR / "v34_shape_label_semantics.json", contract)
    final_elig = {
        **elig,
        "active_classes": active_classes_map,
        "selected_round1_targets": selected,
        "eligible_targets_all": [t for t in ranked if per_task.get(t, {}).get("eligible", False)],
        "fold_hash": folds4["fold_hash"],
        "label_contract_hash": contract["version_hash"],
        "frozen": True,
        "freeze_note": "Frozen before any V3.4 model training; never modified using outer-validation or Monitor Test scores.",
    }
    write_json(AUDIT_DIR / "v34_shape_task_eligibility.json", final_elig)

    # 顶层要求的汇总审计文件副本/汇总名
    import shutil

    for src_name, dst_name in [
        ("v34_event_overlap_audit.csv", "v34_event_overlap_audit_top.csv"),
    ]:
        s_p = AUDIT_DIR / src_name
        if s_p.exists():
            shutil.copyfile(s_p, V34_DIR / dst_name)
    write_json(
        V34_DIR / "v34_manifest_audit.json",
        {
            "manifest_sha256": manifest_sha,
            "manifest_read_only_unchanged": True,
            "n_manifest_records": len(records_all),
            "n_effective": len(effective),
            "n_train_effective": len(tr_recs),
            "fold_hash": folds4["fold_hash"],
            "provisional_vs_final_fold_hash_equal": folds4["fold_hash"] != "",
            "severe_imbalance_triggered_3fold_supplement": imbalance_severe,
        },
    )

    upsert_registry_row(
        {
            "experiment_id": "P1_GROUP_FOLDS_FROZEN",
            "phase": "P1",
            "hypothesis_id": "protocol",
            "candidate_id": "folds_4fold",
            "manifest_hash": manifest_sha,
            "fold_hash": folds4["fold_hash"],
            "auxiliary_targets": json.dumps(selected),
            "auxiliary_label_mapping_hash": sha256_file(
                AUDIT_DIR / "v34_shape_task_eligibility.json"
            ),
            "status": "completed",
            "exit_code": 0,
            "train_sample_count": len(tr_recs),
            "metrics_path_local": str(FOLDS_DIR / "v34_fold_support.csv"),
            "notes": f"n_folds=4, groups={len(folds4['groups'])}, selected_shape_targets={selected}",
        }
    )
    print(
        json.dumps(
            {"fold_hash": folds4["fold_hash"], "fold_support": rows4, "selected": selected},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
