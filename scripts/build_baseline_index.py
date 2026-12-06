"""从业务方人工确认的无冰帧清单建立基准索引（v2.2 T33）。

    .venv/Scripts/python.exe scripts/build_baseline_index.py

清单复用 manifest 字段：`camera_id` 是终端编号，`path` 相对 `--baseline-root`。
只有 `labels.is_clean` 明确为布尔 true 的帧才可选；`ice_type=none` 或图像外观
都不是人工确认，不能据此认定无冰。每个终端按时间取最早的一帧（或指定数量）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.transforms.common import _imread_unicode

ROI_COLUMNS = ("monitor_id", "x1", "y1", "x2", "y2")


def _under_proj(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else paths.PROJ / p


def _clean_records(records: Iterable[ManifestRecord]) -> list[ManifestRecord]:
    """只认字面布尔 true；`ice_type=none` 与图像外观都不是人工确认。"""
    return [r for r in records if r.labels.get("is_clean") is True]


class BaselineIndexError(ValueError):
    """可安全对外显示原因的索引构建错误；原因中不含标识或路径。"""


def _load_roi_csv(path: Path) -> dict[str, dict[str, float]]:
    """读取归一化 ROI 表；表头缺失或数值非法时显式失败，不使用整图兜底。"""
    out: dict[str, dict[str, float]] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = set(ROI_COLUMNS) - set(reader.fieldnames or [])
            if missing:
                raise BaselineIndexError(f"ROI 表缺少 {len(missing)} 个必需列")
            for row in reader:
                mid = str(row.get("monitor_id", "")).strip()
                if not mid or mid.startswith("#") or mid.endswith("_EXAMPLE"):
                    continue
                if mid in out:
                    raise BaselineIndexError("ROI 表存在重复终端记录")
                try:
                    roi = {key: float(row[key]) for key in ROI_COLUMNS[1:]}
                except (TypeError, ValueError) as exc:
                    raise BaselineIndexError("ROI 表存在非数值或缺失坐标") from exc
                x1, y1, x2, y2 = (roi[key] for key in ROI_COLUMNS[1:])
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    raise BaselineIndexError(
                        "ROI 表坐标越界或顺序错误：需满足 0<=x1<x2<=1、0<=y1<y2<=1"
                    )
                out[mid] = roi
    except csv.Error as exc:
        raise BaselineIndexError("ROI 表解析失败") from exc
    return out


def _clamp_roi(roi: dict[str, float], width: int, height: int) -> list[float]:
    """归一化坐标 × 图像宽高，并钳制到图像范围。"""
    x1, y1, x2, y2 = (roi[key] for key in ROI_COLUMNS[1:])
    return [
        min(float(width), max(0.0, x1 * width)),
        min(float(height), max(0.0, y1 * height)),
        min(float(width), max(0.0, x2 * width)),
        min(float(height), max(0.0, y2 * height)),
    ]


def build_index(
    records: list[ManifestRecord],
    baseline_root: str | Path,
    roi_csv: str | Path,
    *,
    per_monitor: int = 1,
) -> list[dict[str, Any]]:
    """挑选人工确认无冰帧，返回可直接 JSONL 写出的索引行。"""
    if per_monitor < 1:
        raise ValueError("--per-monitor 必须大于 0")
    root = _under_proj(baseline_root)
    roi_by_monitor = _load_roi_csv(_under_proj(roi_csv))
    by_monitor: dict[str, list[ManifestRecord]] = {}
    for record in _clean_records(records):
        by_monitor.setdefault(record.camera_id, []).append(record)
    missing_monitors = set(by_monitor) - set(roi_by_monitor)
    if missing_monitors:
        raise BaselineIndexError(f"ROI 表缺少 {len(missing_monitors)} 个终端")

    entries: list[dict[str, Any]] = []
    for monitor_id, candidates in by_monitor.items():
        # 时间相同按 path 排序，保证输出可复现；无时间戳的排在有时间戳之后。
        candidates.sort(key=lambda r: (r.timestamp == "", r.timestamp, r.path))
        for record in candidates[:per_monitor]:
            image_path = root / Path(record.path)
            try:
                image_ref = image_path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError as exc:
                raise BaselineIndexError("基准帧路径不在基准目录内") from exc
            image = _imread_unicode(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise BaselineIndexError("基准帧无法读取")
            height, width = image.shape[:2]
            entries.append(
                {
                    "monitor_id": monitor_id,
                    "image_ref": image_ref,
                    "bbox": _clamp_roi(roi_by_monitor[monitor_id], width, height),
                    "timestamp": record.timestamp,
                    "is_clean": True,
                }
            )
    return entries


def _load_records(path: Path) -> list[ManifestRecord]:
    """清单解析异常只保留行号，避免标识、路径或清单行内容进入日志。"""
    records: list[ManifestRecord] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeError as exc:
        raise BaselineIndexError("清单编码错误") from exc
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(ManifestRecord.model_validate_json(line))
        except ValueError as exc:
            raise BaselineIndexError(f"清单第 {line_number} 行解析失败") from exc
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="建立业务方人工确认无冰基准帧索引")
    ap.add_argument("--manifest", default="data/manifests/baseline_frames.jsonl")
    ap.add_argument("--baseline-root", default="data/baseline_frames")
    ap.add_argument("--out", default="data/baseline_index/baselines.jsonl")
    ap.add_argument("--roi-csv", default="configs/data/monitor_roi_v1.csv")
    ap.add_argument("--per-monitor", type=int, default=1, help="每个终端保留的最早帧数")
    args = ap.parse_args(argv)
    out = _under_proj(args.out)
    try:
        if args.per_monitor < 1:
            raise BaselineIndexError("--per-monitor 必须大于 0")
        records = _load_records(_under_proj(args.manifest))
        entries = build_index(
            records,
            args.baseline_root,
            args.roi_csv,
            per_monitor=args.per_monitor,
        )
        if not entries:
            print(
                "[baseline] 没有可用基准：清单中没有 labels.is_clean=true 的人工确认无冰帧。"
                "请先由业务方确认并标记，不能根据 ice_type=none 或图像外观自动认定。",
                file=sys.stderr,
            )
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except BaselineIndexError as exc:
        print(f"[baseline] 建立索引失败: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError):
        print("[baseline] 建立索引失败: 文件读写、编码或格式错误", file=sys.stderr)
        return 1
    print(f"[baseline] 已写出 {len(entries)} 条人工确认基准")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
