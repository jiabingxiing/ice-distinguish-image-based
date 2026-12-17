"""构建当前状态与 future6h 的图像 + 微气象融合清单。

当前清单保留源清单全部对齐记录，Dataset 再按父类规则过滤 noise。future6h
只允许同 camera、同 group、同 split 的非 noise 配对，并在 6±0.5 小时窗口内
选择最接近 6 小时的未来图。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import (
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
    write_manifest,
)
from grid_ice_vision.data.weather_features import (
    TODAY_FEATURE_INDICES,
    WEATHER_FEATURE_NAMES,
    WEATHER_SCHEMA,
    align_weather_to_records,
    extract_weather_matrix,
)

DEFAULT_CONFIG = "configs/data/ice_type_fusion.yaml"


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else paths.PROJ / path


def _timestamp(record: ManifestRecord) -> datetime:
    text = record.timestamp.replace("/", "-")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return datetime.strptime(text, "%Y-%m-%d %H:%M")


def _ice_type(record: ManifestRecord, key: str = "ice_type") -> str:
    value = str(record.labels.get(key, "unknown"))
    if value not in ICE_TYPE_FOUR_CLASSES:
        raise ValueError(f"{record.image_id}: {key}={value!r} 不在四类中")
    return value


def _with_source_metadata(
    records: list[ManifestRecord],
    *,
    weather_csv_sha256: str,
    source_manifest_sha256: str,
) -> list[ManifestRecord]:
    out: list[ManifestRecord] = []
    for record in records:
        labels = dict(record.labels)
        labels.update(
            {
                "weather_schema": WEATHER_SCHEMA,
                "weather_csv_sha256": weather_csv_sha256,
                "source_manifest_sha256": source_manifest_sha256,
            }
        )
        out.append(record.model_copy(update={"labels": labels}))
    return out


def build_future_records(
    records: list[ManifestRecord], *, horizon_h: float = 6.0, tolerance_h: float = 0.5
) -> list[ManifestRecord]:
    """为每条源记录选择同组、同 split 的最近 6 小时未来目标。"""
    if horizon_h <= 0.0 or tolerance_h < 0.0 or tolerance_h >= horizon_h:
        raise ValueError("future 参数必须满足 horizon_h > 0 且 0 <= tolerance_h < horizon_h")

    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx, record in enumerate(records):
        grouped[(record.camera_id, record.group_key, record.split)].append(idx)

    out: list[ManifestRecord] = []
    for key in sorted(grouped):
        indices = sorted(
            grouped[key],
            key=lambda idx: (_timestamp(records[idx]), records[idx].image_id),
        )
        for source_idx in indices:
            source = records[source_idx]
            if bool(source.labels.get("noise_candidate", False)):
                continue
            source_time = _timestamp(source)
            candidates: list[tuple[float, datetime, str, int]] = []
            for target_idx in indices:
                target = records[target_idx]
                if bool(target.labels.get("noise_candidate", False)):
                    continue
                target_time = _timestamp(target)
                delta_h = (target_time - source_time).total_seconds() / 3600.0
                if delta_h <= 0.0:
                    continue
                if abs(delta_h - horizon_h) > tolerance_h + 1e-9:
                    continue
                candidates.append(
                    (abs(delta_h - horizon_h), target_time, target.image_id, target_idx)
                )
            if not candidates:
                continue
            _, _, _, target_idx = min(candidates)
            target = records[target_idx]
            delta_h = (_timestamp(target) - source_time).total_seconds() / 3600.0
            labels = dict(source.labels)
            labels.update(
                {
                    "target_ice_type": _ice_type(target),
                    "target_image_id": target.image_id,
                    "target_timestamp": target.timestamp,
                    "horizon_h": round(delta_h, 6),
                    "target_split": target.split,
                }
            )
            out.append(source.model_copy(update={"labels": labels}))
    return out


def _class_distribution(records: list[ManifestRecord], key: str) -> dict[str, int]:
    counts = Counter(_ice_type(record, key) for record in records)
    return {name: int(counts.get(name, 0)) for name in ICE_TYPE_FOUR_CLASSES}


def _split_counts(records: list[ManifestRecord]) -> dict[str, int]:
    counts = Counter(record.split for record in records)
    return {split: int(counts.get(split, 0)) for split in ("train", "val", "test")}


def _weather_report(records: list[ManifestRecord], *, include_today: bool) -> dict[str, Any]:
    values, mask = extract_weather_matrix(records)
    causal = np.ones(len(WEATHER_FEATURE_NAMES), dtype=bool)
    causal[list(TODAY_FEATURE_INDICES)] = False
    return {
        "feature_names": list(WEATHER_FEATURE_NAMES),
        "include_today": bool(include_today),
        "missing_rate_overall": float(1.0 - mask.mean()) if mask.size else 0.0,
        "missing_rate_by_feature": {
            name: float(1.0 - mask[:, idx].mean()) if len(records) else 0.0
            for idx, name in enumerate(WEATHER_FEATURE_NAMES)
        },
        "strict_causal_18": {
            "n_features": int(causal.sum()),
            "missing_rate_overall": float(1.0 - mask[:, causal].mean())
            if mask[:, causal].size
            else 0.0,
            "missing_rate_by_feature": {
                name: float(1.0 - mask[:, idx].mean()) if len(records) else 0.0
                for idx, name in enumerate(WEATHER_FEATURE_NAMES)
                if causal[idx]
            },
        },
        "n_finite_values": int(np.isfinite(values).sum()),
    }


def _groups_document(records: list[ManifestRecord]) -> dict[str, Any]:
    grouped: dict[str, list[ManifestRecord]] = defaultdict(list)
    for record in records:
        grouped[record.group_key].append(record)
    groups: list[dict[str, Any]] = []
    group_to_split: dict[str, str] = {}
    for key in sorted(grouped):
        rows = grouped[key]
        splits = {record.split for record in rows}
        if len(splits) != 1:
            raise AssertionError(f"group {key} 跨 split：{sorted(splits)}")
        split = rows[0].split
        group_to_split[key] = split
        groups.append(
            {
                "group_key": key,
                "site_id": rows[0].site_id,
                "camera_id": rows[0].camera_id,
                "weather_event_id": rows[0].weather_event_id,
                "split": split,
                "n_images": len(rows),
            }
        )
    return {
        "schema": "scut_ice_type_met_v1_groups",
        "group_key_fields": ["site_id", "camera_id", "weather_event_id"],
        "group_to_split": group_to_split,
        "groups": groups,
    }


def build_manifests(
    *,
    source_manifest: str | Path,
    weather_csv: str | Path,
    current_manifest: str | Path,
    future_manifest: str | Path,
    groups_path: str | Path,
    report_path: str | Path,
    include_today: bool = False,
    horizon_h: float = 6.0,
    tolerance_h: float = 0.5,
) -> dict[str, Any]:
    """对齐、配对、写出四份产物，并返回 JSON 兼容报告。"""
    source_path = _project_path(source_manifest)
    csv_path = _project_path(weather_csv)
    current_path = _project_path(current_manifest)
    future_path = _project_path(future_manifest)
    groups_file = _project_path(groups_path)
    report_file = _project_path(report_path)

    source_records = load_manifest(source_path)
    assert_no_leakage(source_records)
    aligned = align_weather_to_records(source_records, csv_path, include_today=include_today)
    source_sha = sha256_file(source_path)
    weather_sha = sha256_file(csv_path)
    current = _with_source_metadata(
        aligned, weather_csv_sha256=weather_sha, source_manifest_sha256=source_sha
    )
    future = build_future_records(current, horizon_h=horizon_h, tolerance_h=tolerance_h)
    assert_no_leakage(current)
    assert_no_leakage(future)

    write_manifest(current, current_path)
    write_manifest(future, future_path)
    groups_file.parent.mkdir(parents=True, exist_ok=True)
    groups_file.write_text(
        json.dumps(_groups_document(current), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report: dict[str, Any] = {
        "schema": "ice_type_fusion_manifest_v1",
        "weather_schema": WEATHER_SCHEMA,
        "include_today": bool(include_today),
        "future": {"horizon_h": float(horizon_h), "tolerance_h": float(tolerance_h)},
        "current": {
            "rows": len(current),
            "class_distribution": _class_distribution(current, "ice_type"),
            "by_split": _split_counts(current),
            "weather": _weather_report(current, include_today=include_today),
        },
        "future6h": {
            "rows": len(future),
            "pair_count": len(future),
            "source_class_distribution": _class_distribution(future, "ice_type"),
            "target_class_distribution": _class_distribution(future, "target_ice_type"),
            "by_split": _split_counts(future),
            "weather": _weather_report(future, include_today=include_today),
        },
        "sha256": {
            "weather_csv": weather_sha,
            "source_manifest": source_sha,
            "current_manifest": sha256_file(current_path),
            "future_manifest": sha256_file(future_path),
            "groups": sha256_file(groups_file),
        },
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def _load_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError(f"配置根节点必须是 mapping：{path}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建图像 + 微气象融合清单")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--source-manifest", default=None)
    parser.add_argument("--weather-csv", default=None)
    parser.add_argument("--current-manifest", default=None)
    parser.add_argument("--future-manifest", default=None)
    parser.add_argument("--groups", default=None)
    parser.add_argument("--report", default=None)
    today_group = parser.add_mutually_exclusive_group()
    today_group.add_argument("--include-today", dest="include_today", action="store_true")
    today_group.add_argument("--no-include-today", dest="include_today", action="store_false")
    parser.set_defaults(include_today=None)
    parser.add_argument("--horizon-h", type=float, default=None)
    parser.add_argument("--tolerance-h", type=float, default=None)
    args = parser.parse_args(argv)

    config = _load_config(_project_path(args.config))
    outputs = config.get("outputs", {}) or {}
    future_config = config.get("future", {}) or {}
    include_today = (
        bool(config.get("include_today", False))
        if args.include_today is None
        else args.include_today
    )
    weather_csv = args.weather_csv or config.get("weather_csv") or paths.scut_csv()
    report = build_manifests(
        source_manifest=args.source_manifest or config["source_manifest"],
        weather_csv=weather_csv,
        current_manifest=args.current_manifest or outputs["current_manifest"],
        future_manifest=args.future_manifest or outputs["future_manifest"],
        groups_path=args.groups or outputs["groups"],
        report_path=args.report or outputs["report"],
        include_today=include_today,
        horizon_h=args.horizon_h
        if args.horizon_h is not None
        else float(future_config.get("horizon_h", 6.0)),
        tolerance_h=args.tolerance_h
        if args.tolerance_h is not None
        else float(future_config.get("tolerance_h", 0.5)),
    )
    print(
        json.dumps(
            {
                "current_rows": report["current"]["rows"],
                "future_pairs": report["future6h"]["pair_count"],
                "include_today": report["include_today"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
