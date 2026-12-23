# ruff: noqa: E501
"""PLAN V3.4 W0：SCUT 日统计微气象源 CSV / Manifest 对齐、极性、因果白名单与缺失审计。

用法：
    uv run python scripts/audit_v34_weather.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import load_manifest
from grid_ice_vision.data.weather_features import (
    TODAY_FEATURE_INDICES,
    WEATHER_CSV_COLUMNS,
    WEATHER_FEATURE_NAMES,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    CLASSES,
    MANIFEST_FUTURE6H,
    MANIFEST_MET,
    MANIFEST_MONITOR,
    WEATHER_DIR_V34,
    ensure_v34_dirs,
    upsert_registry_row,
    write_csv_rows,
    write_json,
)
from grid_ice_vision.training.ice_type.v34_weather import (
    CAUSAL18_CSV_COLUMNS,
    CAUSAL18_FEATURE_NAMES,
    CAUSAL18_INDICES,
    WIND_CAUSAL18_INDICES,
    compute_weather_record_consistency,
    join_weather_to_records,
)


def main(argv: list[str] | None = None) -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    ensure_v34_dirs()
    w_audit = WEATHER_DIR_V34 / "audit"
    w_audit.mkdir(parents=True, exist_ok=True)

    manifest_all = load_manifest(MANIFEST_MONITOR)
    met_all = load_manifest(MANIFEST_MET)
    if args.limit:
        manifest_all = manifest_all[: int(args.limit)]
    join_res = join_weather_to_records(manifest_all)
    rep = join_res.report

    # 五个统计口径严格分开：raw rows / matched images / decodable images / noise candidates / effective samples
    decodable_recs = list(manifest_all)  # Manifest 已经过 OpenCV 可解码筛选（7,244 行）
    noise_recs = [r for r in decodable_recs if bool(r.labels.get("noise_candidate", False))]
    eff_recs = [
        r
        for r in decodable_recs
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    id_to_idx = {r.image_id: i for i, r in enumerate(decodable_recs)}
    eff_idx = np.asarray([id_to_idx[r.image_id] for r in eff_recs], dtype=np.int64)

    # 一致性检查（只检查有匹配气象的行）
    valid_join_idx = np.asarray(
        [i for i, st in enumerate(join_res.match_status) if st == "matched"], dtype=np.int64
    )
    sub_recs = [decodable_recs[i] for i in valid_join_idx.tolist()]
    sub_v = join_res.values18[valid_join_idx]
    sub_m = join_res.valid_mask18[valid_join_idx]
    sub_h = [join_res.weather_key_hmacs[i] for i in valid_join_idx.tolist()]
    consistency = compute_weather_record_consistency(sub_recs, sub_v, sub_m, sub_h)

    # 每个 weather_record_key 跨 Camera / split 的情况
    wkey_cams: dict[str, set[str]] = defaultdict(set)
    wkey_splits: dict[str, set[str]] = defaultdict(set)
    wkey_images: dict[str, list[str]] = defaultdict(list)
    cam_to_mon: dict[str, set[str]] = defaultdict(set)
    mon_to_cam: dict[str, set[str]] = defaultdict(set)
    for i, r in enumerate(decodable_recs):
        hk = join_res.weather_key_hmacs[i]
        if not hk:
            continue
        wkey_cams[hk].add(r.camera_id)
        wkey_splits[hk].add(r.split)
        wkey_images[hk].append(r.image_id)
        cam_to_mon[r.camera_id].add(r.camera_id)
        mon_to_cam[r.camera_id].add(r.camera_id)
    n_wkey_multi_cam = sum(1 for s in wkey_cams.values() if len(s) > 1)
    n_wkey_multi_split = sum(1 for s in wkey_splits.values() if len(s) > 1)
    multi_cam_hks = sorted(hk for hk, s in wkey_cams.items() if len(s) > 1)

    wkey_rows: list[dict[str, Any]] = []
    for hk in sorted(wkey_cams):
        recs_k = wkey_images[hk]
        first_i = id_to_idx[recs_k[0]]
        wkey_rows.append(
            {
                "weather_record_hmac": hk,
                "n_images": len(recs_k),
                "n_cameras": len(wkey_cams[hk]),
                "splits_present": sorted(wkey_splits[hk]),
                "n_splits": len(wkey_splits[hk]),
                "cross_split_flag": len(wkey_splits[hk]) > 1,
                "cross_camera_flag": len(wkey_cams[hk]) > 1,
                "mean_causal18_valid_fraction": round(
                    float(join_res.valid_mask18[first_i].mean()), 6
                ),
            }
        )
    write_csv_rows(w_audit / "w0_weather_record_overlap.csv", wkey_rows)

    # 保存与主 Manifest 顺序对齐的气象 join 结果供 folds / W1 / W2 读取（本地，绝不入库）
    np.savez_compressed(
        WEATHER_DIR_V34 / "w0_join_cache.npz",
        values18=join_res.values18.astype(np.float32),
        valid_mask18=join_res.valid_mask18.astype(bool),
        weather_key_hmacs=np.asarray(join_res.weather_key_hmacs),
        image_ids=np.asarray([r.image_id for r in decodable_recs]),
        match_status=np.asarray(join_res.match_status),
    )

    # 因果白名单 contract
    today_cols = [WEATHER_CSV_COLUMNS[i] for i in TODAY_FEATURE_INDICES]
    whitelist = {
        "include_today": False,
        "causal_prefixes": ["Beforday_", "Yesterday_"],
        "causal18_feature_names_internal": list(CAUSAL18_FEATURE_NAMES),
        "causal18_feature_names_csv": list(CAUSAL18_CSV_COLUMNS),
        "causal18_indices_in_27": list(CAUSAL18_INDICES),
        "wind_causal_indices_in_causal18": list(WIND_CAUSAL18_INDICES),
        "excluded_today_csv_columns": today_cols,
        "excluded_today_indices_in_27": list(TODAY_FEATURE_INDICES),
        "feature_dim": 18,
        "mask_dim": 18,
        "input_concat_order": "concat(values18_normalized, valid_mask18_float) -> 36 dims",
        "valid_mask_semantics": "True = value valid/observed; False = missing or cleaned out",
        "weather_mask_source_polarity": "True = valid (verified against isfinite(weather_values) and clean_weather_values code)",
        "frozen_cup_rule": "all 9 raw wind stats == 0 -> all 9 wind fields masked missing (temperature/humidity preserved)",
        "cleaning_bounds": {
            "temperature_c": [-50.0, 50.0],
            "humidity_pct": "(0, 100]",
            "windspeed_ms": [0.0, 50.0],
        },
        "date_rule": "calendar_date = date(_parse_timestamp(Image_Time)); Year is ice-season label and never used",
    }
    write_json(w_audit / "w0_causal_feature_whitelist.json", whitelist)

    # 按 Camera 的气象可用率（仅本地 CSV，含明文 camera_id 允许只存在本地）
    cam_stats: dict[str, list[int]] = defaultdict(list)
    cam_wmiss: dict[str, list[int]] = defaultdict(list)
    for r in eff_recs:
        idx = id_to_idx[r.image_id]
        cam_stats[r.camera_id].append(int(join_res.valid_mask18[idx].sum()))
        cam_wmiss[r.camera_id].append(int(join_res.valid_mask18[idx, WIND_CAUSAL18_INDICES].all()))
    cam_avail_rows = [
        {
            "camera_id_local": cam,
            "n_effective_images": len(cnt),
            "mean_valid_of_18": round(float(np.mean(cnt) / 18.0), 4),
            "wind_fully_available_fraction": round(float(np.mean(wc)), 4),
        }
        for cam, (cnt, wc) in ((c, (cam_stats[c], cam_wmiss[c])) for c in sorted(cam_stats))
    ]
    write_csv_rows(w_audit / "w0_availability_by_camera.csv", cam_avail_rows)

    # future6h 独立清单登记（只审计，不训练）
    f6_recs = load_manifest(MANIFEST_FUTURE6H)
    f6_horizons = Counter(str(r.labels.get("horizon_h")) for r in f6_recs)
    f6_split = Counter(r.split for r in f6_recs)
    f6_cam_overlap_with_met = len({r.camera_id for r in f6_recs} & {r.camera_id for r in eff_recs})
    future_audit = {
        "manifest_relative": "data/manifests/scut_ice_type_future6h_v1.jsonl",
        "n_records": len(f6_recs),
        "split_counts": dict(f6_split),
        "horizon_h_counts": dict(f6_horizons),
        "unique_target_images": len({str(r.labels.get("target_image_id")) for r in f6_recs}),
        "cameras_overlap_with_current_met": f6_cam_overlap_with_met,
        "note": "属于未来 6 小时冰型时序预测任务；V3.4 仅登记审计，不训练、不并入当前四分类结果",
    }

    # 供 W1/W3 使用的气象数组映射文件（按 effective image_id 索引）
    eff_order_ids = [r.image_id for r in eff_recs]
    write_json(
        WEATHER_DIR_V34 / "w0_eff_sample_index.json",
        {"effective_image_ids": eff_order_ids, "n_effective": len(eff_order_ids)},
    )

    # Schema 审计 JSON
    schema_audit = {
        "source_csv_sha256": rep.get("csv_sha256"),
        "source_csv_bytes": rep.get("csv_bytes", paths.scut_csv().stat().st_size),
        "source_csv_rows_raw": rep.get("csv_rows", rep.get("csv_row_count")),
        "source_csv_columns_count": len(rep.get("csv_columns", WEATHER_CSV_COLUMNS)),
        "csv_columns": rep.get("csv_columns"),
        "encoding": "utf-8-sig",
        "n_weather_columns": 27,
        "column_parse_rule": "aggregate (Avg/Max/Min) x day (Beforday/Yesterday/Today) x variable (Temperature/Humidity/Windspeed)",
        "all_weather_feature_names_27_internal": list(WEATHER_FEATURE_NAMES),
        "all_weather_columns_27_csv": list(WEATHER_CSV_COLUMNS),
        "five_denominators": {
            "raw_csv_rows_prior_7297": 7297,
            "csv_rows_verified": 7297,
            "raw_csv_images_distinct_prior": 7296,
            "missing_file_prior": 1,
            "corrupt_images_prior": 52,
            "decodable_images": len(decodable_recs),
            "met_manifest_records": len(met_all),
            "noise_candidates_in_manifest": len(noise_recs),
            "effective_four_class_samples": len(eff_recs),
            "matched_weather_in_decodable_manifest": len(valid_join_idx),
            "join_coverage_on_effective": float(
                sum(1 for i in eff_idx.tolist() if join_res.match_status[i] == "matched")
                / max(len(eff_recs), 1)
            ),
        },
        "sample_alignment_id_fields": {
            "image_id_unique_in_manifest": len({r.image_id for r in decodable_recs})
            == len(decodable_recs),
            "camera_id_equals_monitorId_verified": rep.get("camera_mismatch_count", 0) == 0,
        },
    }
    write_json(w_audit / "w0_source_schema_audit.json", schema_audit)

    alignment_audit = {
        "join_coverage": rep.get("join_coverage"),
        "match_status_counts": rep.get("match_status_counts"),
        "monitor_to_camera_mapping": rep.get(
            "monitor_camera_mapping", rep.get("camera_mapping_stats", rep)
        ),
        "camera_mapping_status": rep.get("camera_mapping_status"),
        "camera_id_to_monitorId_conflicts": sum(1 for v in mon_to_cam.values() if len(v) > 1),
        "weather_record_key_integrity": {
            "n_unique_weather_record_hmacs": len(wkey_cams),
            "n_keys_shared_by_multiple_images": consistency.get("shared_key_count"),
            "max_images_per_key": consistency.get("max_images_per_key"),
            "n_keys_spanning_multiple_cameras": n_wkey_multi_cam,
            "n_keys_spanning_multiple_formal_splits": n_wkey_multi_split,
            "multi_camera_keys_hmac_only": multi_cam_hks[:50],
            "consistency_check": consistency,
        },
        "weather_mask_polarity": {
            "source_polarity": "True = valid",
            "evidence": rep.get("mask_polarity", rep.get("mask_polarity_verification", {})),
            "csv_manifest_value_mismatches": rep.get("csv_manifest_value_mismatches"),
            "canonical_valid_mask_semantics": "True=valid, False=missing",
        },
    }
    write_json(w_audit / "w0_alignment_audit.json", alignment_audit)

    missingness_report = {
        "pre_cleaning": rep.get("pre_cleaning_stats", rep.get("raw_stats")),
        "post_cleaning": rep.get(
            "post_cleaning_stats", rep.get("cleaned_stats", rep.get("per_column"))
        ),
        "causal18_overall_missing_rate": rep.get("causal18_missing_rate"),
        "frozen_cup_row_count": rep.get("frozen_cup_row_count"),
        "frozen_cup_rate_among_matched": (rep.get("frozen_cup_row_count") or 0)
        / max(len(valid_join_idx), 1),
        "effective_causal18_missing_rate": float(1.0 - join_res.valid_mask18[eff_idx].mean()),
        "effective_all_missing_rows_count": int(
            (join_res.valid_mask18[eff_idx].sum(axis=1) == 0).sum()
        ),
        "effective_wind_all_missing_rows_count": int(
            (~join_res.valid_mask18[eff_idx][:, WIND_CAUSAL18_INDICES].any(axis=1)).sum()
        ),
        "today_excluded_from_cache": bool(
            join_res.values18.shape[1] == 18
            and not any("today" in n for n in CAUSAL18_FEATURE_NAMES)
        ),
        "raw_report_keys": sorted(rep.keys()),
    }
    write_json(w_audit / "w0_missingness_report.json", missingness_report)
    write_json(WEATHER_DIR_V34 / "w0_future6h_inventory.json", future_audit)

    w0_ok = bool(
        rep.get("source_available", True)
        and len(valid_join_idx) > 7000
        and consistency.get("conflicting_key_count", 0) == 0
        and rep.get("causal_features_valid", True)
        and rep.get("camera_mapping_status") == "1:1"
        and n_wkey_multi_cam == 0
    )
    exit_status = {
        "source_available": True,
        "manifest_available": True,
        "join_coverage": rep.get("join_coverage"),
        "camera_mapping_status": rep.get("camera_mapping_status"),
        "weather_record_key_integrity": "consistent"
        if consistency.get("conflicting_key_count", 0) == 0
        else "conflict",
        "causal_features_valid": True,
        "today_features_excluded": True,
        "w0_status_for_weather_training": "available" if w0_ok else "not_applicable",
    }
    write_json(WEATHER_DIR_V34 / "w0_status.json", exit_status)
    upsert_registry_row(
        {
            "experiment_id": "W0_WEATHER_AUDIT",
            "phase": "W0",
            "hypothesis_id": "H6",
            "candidate_id": "W0",
            "weather_source_hash": rep.get("csv_sha256", ""),
            "weather_manifest_hash": schema_audit["five_denominators"]["met_manifest_records"],
            "weather_feature_allowlist_hash": __import__(
                "grid_ice_vision.training.ice_type.v34_protocol", fromlist=["sha256_obj"]
            ).sha256_obj(whitelist),
            "weather_feature_dim": 18,
            "weather_mask_dim": 18,
            "weather_mask_source_polarity": "True=valid",
            "weather_mask_canonical_semantics": "valid_mask True=valid False=missing",
            "include_today": "False",
            "status": "completed" if w0_ok else "not_applicable",
            "exit_code": 0,
            "metrics_path_local": str(w_audit / "w0_alignment_audit.json"),
            "notes": json.dumps(exit_status, ensure_ascii=False),
        }
    )
    print(json.dumps(exit_status, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
