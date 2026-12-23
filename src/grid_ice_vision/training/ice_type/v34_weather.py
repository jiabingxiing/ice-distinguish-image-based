"""PLAN V3.4 气象支线：严格 T-2/T-1 因果特征、清洗、脱敏连接与融合模型。

约束（对应 PLAN_ICE_TYPE_RESEARCH_V3_4 §1.2、§7.6、W0–W2）：
- 只使用 ``Beforday_*`` 与 ``Yesterday_*`` 共 18 个历史日统计特征；任何 ``Today_*``
  字段在 loader、校验器和特征名白名单中一律拒绝。
- ``valid_mask`` 统一为 ``True = 值有效``、``False = 缺失``，与 18 个数值一一对应。
- ``weather_record_key`` 只取 ``monitorId`` 与 ``Image_Time`` 解析出的公历日期，
  绝不使用冰季标签 ``Year`` / ``ice_season``；对外只给 HMAC-SHA256，密钥放在仓库外。
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import os
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.weather_features import (
    WEATHER_CSV_COLUMNS,
    WEATHER_FEATURE_NAMES,
    WINDSPEED_FEATURE_INDICES,
    _parse_timestamp,
    clean_weather_values,
)

CLASSES: tuple[str, ...] = ("glaze", "rime", "wet_snow", "mixed")
"""四分类固定类别顺序。"""

CAUSAL18_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(WEATHER_FEATURE_NAMES) if not name.startswith("today_")
)
"""27 列内部顺序中属于 T-2/T-1 的 18 个索引（Avg/Max/Min × 前日/昨日 × 温/湿/风）。"""

CAUSAL18_FEATURE_NAMES: tuple[str, ...] = tuple(WEATHER_FEATURE_NAMES[i] for i in CAUSAL18_INDICES)
CAUSAL18_CSV_COLUMNS: tuple[str, ...] = tuple(WEATHER_CSV_COLUMNS[i] for i in CAUSAL18_INDICES)
CAUSAL18_CSV_INDICES: tuple[int, ...] = CAUSAL18_INDICES
"""18 个 CSV 列在 27 个气象列中的索引（注意与 CSV 物理列序不同，按列名取值）。"""

WIND_CAUSAL18_INDICES: tuple[int, ...] = tuple(
    j for j, name in enumerate(CAUSAL18_FEATURE_NAMES) if name.endswith("_windspeed")
)
"""18 列中风速列的位置（共 6 个）。"""

CAUSAL18_TH_INDICES: tuple[int, ...] = tuple(
    j
    for j, name in enumerate(CAUSAL18_FEATURE_NAMES)
    if name.endswith("_temperature") or name.endswith("_humidity")
)
"""18 列中温度+湿度列的位置（共 12 个），供 W1-C 使用。"""

CAUSAL18_SCALER_SCHEMA = "v34_causal18_scaler_v1"
DEFAULT_WEATHER_MANIFEST_NAME = "scut_ice_type_met_v1.jsonl"


def default_weather_manifest_path() -> Path:
    """返回专用气象清单的本地路径（只读）。"""
    return paths.PROJ / "data" / "manifests" / DEFAULT_WEATHER_MANIFEST_NAME


def _csv_column_to_internal_name(column: str) -> str:
    """把 CSV 列名映射为内部 27 列特征名（按列名语义，不依赖物理列位置）。"""
    day_map = {"Beforday": "day_before", "Yesterday": "yesterday", "Today": "today"}
    agg_map = {"Avg": "avg", "Max": "max", "Min": "min"}
    var_map = {
        "Temperature": "temperature",
        "Humidity": "humidity",
        "Windspeed": "windspeed",
    }
    parts = column.split("_")
    if len(parts) != 3 or parts[0] not in day_map:
        raise ValueError(f"未知气象 CSV 列名：{column}")
    day, agg, var = parts
    return f"{day_map[day]}_{agg_map[agg]}_{var_map[var]}"


# 模块级自检：内部名、CSV 列名与因果 18 列必须严格一一对应。
if tuple(_csv_column_to_internal_name(c) for c in WEATHER_CSV_COLUMNS) != WEATHER_FEATURE_NAMES:
    raise RuntimeError("WEATHER_CSV_COLUMNS 与 WEATHER_FEATURE_NAMES 语义顺序不一致")
assert len(CAUSAL18_INDICES) == 18
assert len(CAUSAL18_FEATURE_NAMES) == 18
assert len(CAUSAL18_CSV_COLUMNS) == 18


def reject_today_fields(names: Iterable[str]) -> None:
    """拒绝任何含 ``today``（忽略大小写，含 ``Today_`` / ``today_``）的字段名。"""
    for name in names:
        text = str(name)
        if "today" in text.lower():
            raise ValueError(f"禁止使用 Today 当日统计字段：{text!r}")


def assert_causal_feature_names(names: Iterable[str]) -> None:
    """断言字段名集合恰好为 18 个 T-2/T-1 特征，且不含任何 Today 字段。

    允许 18 个合法名字的任意排列，但不允许长度不等于 18、重复或越界名字。
    """
    name_list = [str(n) for n in names]
    reject_today_fields(name_list)
    if len(name_list) != len(CAUSAL18_FEATURE_NAMES):
        raise ValueError(f"因果特征名必须为 18 个，得到 {len(name_list)} 个")
    unknown = [n for n in name_list if n not in CAUSAL18_FEATURE_NAMES]
    if unknown or set(name_list) != set(CAUSAL18_FEATURE_NAMES):
        raise ValueError(f"存在非因果白名单特征名：{unknown or name_list}")


def _as_27_matrix(values27: np.ndarray) -> np.ndarray:
    raw = np.asarray(values27, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(WEATHER_FEATURE_NAMES):
        raise ValueError(f"values27 必须为 (N, 27)，得到 {raw.shape}")
    return raw


def extract_causal18(
    values27: np.ndarray, valid_mask27: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """从 27 列提取 18 列因果值与 canonical ``valid_mask``（True=有效）。

    重新执行 ``clean_weather_values(..., include_today=False)`` 获得 canonical 清洗结果；
    若调用方传入 ``valid_mask27``（True=有效），则与 canonical mask 取交集后再置 NaN。
    返回的 ``values18``（float32，缺失为 NaN）与 ``valid_mask`` 位置严格一一对应。
    """
    raw = _as_27_matrix(values27)
    cleaned27, canonical_mask27 = clean_weather_values(raw, include_today=False)
    idx = np.asarray(CAUSAL18_INDICES, dtype=np.int64)
    values18 = cleaned27[:, idx].copy()
    valid_mask = canonical_mask27[:, idx].copy()
    if valid_mask27 is not None:
        provided = np.asarray(valid_mask27, dtype=bool)
        if provided.shape != raw.shape:
            raise ValueError(f"valid_mask27 形状必须为 {raw.shape}，得到 {provided.shape}")
        valid_mask &= provided[:, idx]
    values18[~valid_mask] = np.nan
    # 1:1 对齐断言：valid_mask=True 当且仅当该位置为有限数值。
    assert np.array_equal(np.isfinite(values18), valid_mask), "values18 与 valid_mask 未一一对应"
    return values18.astype(np.float32), valid_mask


class CausalWeatherScaler:
    """仅在传入的训练子集上拟合的 18 维气象填补/截尾/标准化器。

    每列用有效值计算 median、Q1/Q3、IQR 和 ``[Q1-3*IQR, Q3+3*IQR]`` 截尾边界；
    scale 为截尾后有效值的标准差（std < 1e-6 时取 1.0）。无有效值的列 median=0、scale=1。
    绝不接触未传入 ``fit`` 的数据。
    """

    def __init__(self) -> None:
        self.feature_names: tuple[str, ...] = CAUSAL18_FEATURE_NAMES
        self.median = np.zeros(18, dtype=np.float64)
        self.q1 = np.zeros(18, dtype=np.float64)
        self.q3 = np.zeros(18, dtype=np.float64)
        self.iqr = np.zeros(18, dtype=np.float64)
        self.lower = np.zeros(18, dtype=np.float64)
        self.upper = np.zeros(18, dtype=np.float64)
        self.std = np.zeros(18, dtype=np.float64)
        self.scale = np.ones(18, dtype=np.float64)
        self.valid_counts = np.zeros(18, dtype=np.int64)
        self.fit_rows = 0
        self.fitted = False

    @staticmethod
    def _check_arrays(
        values18: np.ndarray, valid_mask18: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(values18, dtype=np.float64)
        mask = np.asarray(valid_mask18, dtype=bool)
        if raw.ndim != 2 or raw.shape[1] != 18:
            raise ValueError(f"values18 必须为 (N, 18)，得到 {raw.shape}")
        if mask.shape != raw.shape:
            raise ValueError(f"valid_mask18 形状必须为 {raw.shape}，得到 {mask.shape}")
        return raw, mask & np.isfinite(raw)

    def fit(self, values18: np.ndarray, valid_mask18: np.ndarray) -> CausalWeatherScaler:
        """仅用调用方给定的 train 子集拟合统计量。"""
        raw, valid = self._check_arrays(values18, valid_mask18)
        if raw.shape[0] == 0:
            raise ValueError("CausalWeatherScaler.fit 至少需要 1 行训练样本")
        self.fit_rows = int(raw.shape[0])
        self.valid_counts = valid.sum(axis=0).astype(np.int64)
        for j in range(18):
            observed = raw[valid[:, j], j]
            if observed.size == 0:
                self.median[j] = 0.0
                self.q1[j] = 0.0
                self.q3[j] = 0.0
                self.iqr[j] = 0.0
                self.lower[j] = 0.0
                self.upper[j] = 0.0
                self.std[j] = 0.0
                self.scale[j] = 1.0
                continue
            q1, med, q3 = np.percentile(observed, [25.0, 50.0, 75.0])
            iqr = float(q3 - q1)
            lo = float(q1 - 3.0 * iqr)
            hi = float(q3 + 3.0 * iqr)
            clipped = np.clip(observed, lo, hi)
            std = float(np.std(clipped))
            self.q1[j] = float(q1)
            self.median[j] = float(med)
            self.q3[j] = float(q3)
            self.iqr[j] = iqr
            self.lower[j] = lo
            self.upper[j] = hi
            self.std[j] = std
            self.scale[j] = std if std >= 1e-6 else 1.0
        self.fitted = True
        return self

    def transform(self, values18: np.ndarray, valid_mask18: np.ndarray) -> np.ndarray:
        """用训练 median 填补缺失，按训练边界截尾并标准化，返回 float32 (N, 18)。"""
        if not self.fitted:
            raise RuntimeError("CausalWeatherScaler 尚未 fit")
        raw, valid = self._check_arrays(values18, valid_mask18)
        filled = np.where(valid, raw, self.median[None, :])
        clipped = np.clip(filled, self.lower[None, :], self.upper[None, :])
        out = (clipped - self.median[None, :]) / self.scale[None, :]
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """导出 JSON 兼容字典（含 18 列契约顺序）。"""
        if not self.fitted:
            raise RuntimeError("CausalWeatherScaler 尚未 fit")
        return {
            "schema": CAUSAL18_SCALER_SCHEMA,
            "feature_names": list(CAUSAL18_FEATURE_NAMES),
            "csv_columns": list(CAUSAL18_CSV_COLUMNS),
            "include_today": False,
            "median": self.median.tolist(),
            "q1": self.q1.tolist(),
            "q3": self.q3.tolist(),
            "iqr": self.iqr.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "std": self.std.tolist(),
            "scale": self.scale.tolist(),
            "valid_counts": self.valid_counts.tolist(),
            "fit_rows": int(self.fit_rows),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalWeatherScaler:
        """从 ``to_dict`` 结果恢复并校验顺序与数值有效性。"""
        if data.get("schema") != CAUSAL18_SCALER_SCHEMA:
            raise ValueError(f"未知 scaler schema：{data.get('schema')!r}")
        if data.get("include_today") is not False:
            raise ValueError("scaler 必须满足 include_today=False")
        assert_causal_feature_names(data.get("feature_names", ()))
        if tuple(data.get("feature_names", ())) != CAUSAL18_FEATURE_NAMES:
            raise ValueError("scaler feature_names 顺序必须与 CAUSAL18_FEATURE_NAMES 完全一致")
        scaler = cls()
        for key in ("median", "q1", "q3", "iqr", "lower", "upper", "std", "scale"):
            arr = np.asarray(data[key], dtype=np.float64)
            if arr.shape != (18,) or not np.isfinite(arr).all():
                raise ValueError(f"scaler 字段 {key} 必须为 18 个有限数")
            setattr(scaler, key, arr)
        if np.any(scaler.scale <= 0.0):
            raise ValueError("scaler scale 必须为正数")
        scaler.valid_counts = np.asarray(data.get("valid_counts", [0] * 18), dtype=np.int64)
        if scaler.valid_counts.shape != (18,):
            raise ValueError("scaler valid_counts 必须为 18 个整数")
        scaler.fit_rows = int(data.get("fit_rows", 0))
        scaler.fitted = True
        return scaler


def weather_record_key(monitor_id: str, timestamp: str) -> str:
    """构造 ``monitorId|YYYY-MM-DD`` 键，日期仅来自 ``Image_Time`` 解析结果。

    严禁使用 ``Year`` 或 ``ice_season``（冰季标签而非日历年）。
    """
    dt = _parse_timestamp(timestamp)
    mon = str(monitor_id).strip()
    if not mon:
        raise ValueError("monitor_id 不能为空")
    return f"{mon}|{dt.date().isoformat()}"


def default_hmac_key_path() -> Path:
    """默认 HMAC 密钥路径（位于 git 仓库外的用户本地目录）。"""
    return Path.home() / ".local" / "share" / "grid_ice_vision" / "keys" / "v34_weather_hmac.key"


def load_or_create_hmac_key(key_path: Path | None = None) -> bytes:
    """读取或生成 32 字节 HMAC 密钥，确保文件权限为 0o600 且位于仓库外。"""
    path = (key_path or default_hmac_key_path()).expanduser()
    if path.resolve().is_relative_to(paths.PROJ.resolve()):
        raise ValueError(f"HMAC 密钥不得保存在 git 仓库内：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        key = path.read_bytes()
        if len(key) != 32:
            raise ValueError(f"HMAC 密钥必须为 32 字节，得到 {len(key)}：{path}")
    else:
        key = os.urandom(32)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(str(path), flags, 0o600)
        except FileExistsError:
            key = path.read_bytes()
        else:
            try:
                os.write(fd, key)
            finally:
                os.close(fd)
    path.chmod(0o600)
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"HMAC 密钥权限必须为 0600：{path}")
    return key


def hmac_hex(key: bytes, text: str) -> str:
    """计算完整 64 字符 HMAC-SHA256 hex 摘要。"""
    if len(key) != 32:
        raise ValueError("HMAC key 必须为 32 字节")
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


class WeatherHMAC:
    """绑定本地密钥的 weather_record_key 伪匿名化器。"""

    def __init__(self, key_path: Path | None = None, *, key: bytes | None = None) -> None:
        self.key_path = key_path or default_hmac_key_path()
        self.key = key if key is not None else load_or_create_hmac_key(self.key_path)
        if len(self.key) != 32:
            raise ValueError("HMAC key 必须为 32 字节")

    def hex(self, text: str) -> str:
        """对任意字符串计算 HMAC-SHA256。"""
        return hmac_hex(self.key, text)

    def record_hex(self, monitor_id: str, timestamp: str) -> str:
        """对 ``weather_record_key`` 计算 HMAC-SHA256。"""
        return self.hex(weather_record_key(monitor_id, timestamp))


def _parse_float_cell(text: Any) -> float:
    try:
        val = float(str(text).strip())
    except (TypeError, ValueError):
        return float("nan")
    return val if np.isfinite(val) else float("nan")


def _summary_stats(values: np.ndarray) -> dict[str, float | int | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "p5": None,
            "p50": None,
            "p95": None,
            "missing_rate": 1.0 if values.size else 0.0,
        }
    p5, p50, p95 = np.percentile(finite, [5.0, 50.0, 95.0])
    return {
        "count": int(finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "missing_rate": float(1.0 - finite.size / values.size) if values.size else 0.0,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class WeatherJoinResult:
    """``join_weather_to_records`` 的返回结构，数组行序与输入 ``records`` 完全一致。"""

    values18: np.ndarray
    valid_mask18: np.ndarray
    weather_key_hmacs: list[str]
    match_status: list[str]
    report: dict[str, Any]
    raw_values27: np.ndarray = field(repr=False)
    cleaned27: np.ndarray = field(repr=False)
    cleaned_mask27: np.ndarray = field(repr=False)


def _raw_row_from_csv(csv_row: dict[str, str]) -> np.ndarray:
    return np.asarray(
        [_parse_float_cell(csv_row.get(col, "")) for col in WEATHER_CSV_COLUMNS],
        dtype=np.float64,
    )


def _cross_check_manifest_weather(
    records: list[ManifestRecord],
    matched_indices: list[int],
    cleaned27: np.ndarray,
    cleaned_mask27: np.ndarray,
) -> dict[str, Any]:
    value_mismatches_causal = 0
    value_mismatches_full27 = 0
    mask_mismatches_full27 = 0
    polarity_true_and_nonnull = 0
    polarity_true_and_finite = 0
    polarity_true_and_clean_valid = 0
    polarity_cells = 0
    polarity_iff_nonnull_finite_ok = 0
    rows_with_manifest_weather = 0

    for i in matched_indices:
        labels = records[i].labels
        wv = labels.get("weather_values")
        wm = labels.get("weather_mask")
        if wv is None or wm is None or len(wv) != 27 or len(wm) != 27:
            continue
        rows_with_manifest_weather += 1
        for j in range(27):
            mval = wv[j]
            mvalid_raw = bool(wm[j])
            mfinite = mval is not None and np.isfinite(float(mval))
            polarity_cells += 1
            if mvalid_raw:
                if mval is not None:
                    polarity_true_and_nonnull += 1
                if mfinite:
                    polarity_true_and_finite += 1
                if bool(cleaned_mask27[i, j]):
                    polarity_true_and_clean_valid += 1
            if mvalid_raw == (mval is not None and mfinite):
                polarity_iff_nonnull_finite_ok += 1
            if mvalid_raw != bool(cleaned_mask27[i, j]):
                mask_mismatches_full27 += 1
            if mvalid_raw and bool(cleaned_mask27[i, j]) and mval is not None:
                diff = abs(float(mval) - float(cleaned27[i, j]))
                if diff > 1e-3:
                    value_mismatches_full27 += 1
                    if j in CAUSAL18_INDICES:
                        value_mismatches_causal += 1

    polarity_frac = polarity_iff_nonnull_finite_ok / polarity_cells if polarity_cells else 0.0
    return {
        "manifest_weather_row_count": rows_with_manifest_weather,
        "csv_manifest_value_mismatches": value_mismatches_full27,
        "csv_manifest_causal18_value_mismatches": value_mismatches_causal,
        "csv_manifest_full27_value_mismatches": value_mismatches_full27,
        "csv_manifest_mask_mismatches": mask_mismatches_full27,
        "mask_polarity_consistent": (
            polarity_cells > 0
            and polarity_frac == 1.0
            and value_mismatches_full27 == 0
            and mask_mismatches_full27 == 0
        ),
        "mask_polarity": {
            "raw_weather_mask_semantics": "True = value valid (non-null and finite)",
            "canonical_valid_mask_semantics": "True = valid, False = missing",
            "checked_cells": polarity_cells,
            "true_means_nonnull_fraction": (
                polarity_true_and_nonnull / polarity_cells if polarity_cells else 0.0
            ),
            "true_means_finite_fraction": (
                polarity_true_and_finite / polarity_cells if polarity_cells else 0.0
            ),
            "true_means_clean_valid_fraction": (
                polarity_true_and_clean_valid / polarity_cells if polarity_cells else 0.0
            ),
            "true_iff_value_nonnull_and_finite_fraction": polarity_frac,
        },
    }


def join_weather_to_records(
    records: list[ManifestRecord],
    csv_path: Path | None = None,
    key_path: Path | None = None,
) -> WeatherJoinResult:
    """把源 CSV 因果 18 气象连接到 Manifest 记录（严格按路径/相机/时间核验）。

    - 连接键：CSV 的 ``Year/Image_Name.jpg``（辅助核对 ``Image_Name``、``monitorId``、
      ``Image_Time``），其中 ``Year`` 仅用于定位源路径前缀，**从不**用于计算日历日期。
    - 每条记录的 ``weather_record_key`` 由 ``record.camera_id`` 与 ``record.timestamp``
      解析出的公历日期生成，并用仓库外密钥 HMAC 脱敏。
    - 任何未匹配/不一致行的 ``values18`` 全为 NaN、``valid_mask18`` 全为 False。
    """
    path = csv_path if csv_path is not None else paths.scut_csv()
    csv_sha = _sha256_file(path)
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        csv_rows = list(reader)

    missing_cols = [c for c in WEATHER_CSV_COLUMNS if c not in fieldnames]
    if missing_cols:
        raise ValueError(f"天气 CSV 缺少气象列：{missing_cols}")

    by_path: dict[str, dict[str, str]] = {}
    by_image_name: dict[str, list[dict[str, str]]] = {}
    duplicate_path_keys = 0
    for row in csv_rows:
        key = f"{int(float(row['Year']))}/{str(row['Image_Name']).strip()}.jpg"
        if key in by_path:
            duplicate_path_keys += 1
        else:
            by_path[key] = row
        by_image_name.setdefault(str(row["Image_Name"]).strip(), []).append(row)

    n_rows = len(csv_rows)
    raw_all_csv = (
        np.vstack([_raw_row_from_csv(r) for r in csv_rows]) if csv_rows else np.zeros((0, 27))
    )
    csv_frozen_cup = (
        int(np.all(raw_all_csv[:, list(WINDSPEED_FEATURE_INDICES)] == 0.0, axis=1).sum())
        if n_rows
        else 0
    )

    n = len(records)
    raw_mat = np.full((n, 27), np.nan, dtype=np.float64)
    values18 = np.full((n, 18), np.nan, dtype=np.float32)
    valid_mask18 = np.zeros((n, 18), dtype=bool)
    cleaned_full = np.full((n, 27), np.nan, dtype=np.float32)
    clean_mask_full = np.zeros((n, 27), dtype=bool)
    key_hmacs: list[str] = []
    match_status: list[str] = []
    status_counts = {
        "matched": 0,
        "unmatched_key": 0,
        "timestamp_mismatch": 0,
        "camera_mismatch": 0,
    }
    image_id_mismatch_count = 0
    timestamp_string_differs_parsed_equal = 0
    matched_indices: list[int] = []
    mon_to_cams: dict[str, set[str]] = {}
    cam_to_mons: dict[str, set[str]] = {}
    root_dir = paths.scut_root(must_exist=False)
    missing_image_files = 0

    for i, rec in enumerate(records):
        rec_path = str(rec.path).replace("\\", "/").removeprefix("./")
        csv_row = by_path.get(rec_path)
        if csv_row is None:
            cand = by_image_name.get(str(rec.image_id).strip(), [])
            if cand:
                csv_row = cand[0]
        if csv_row is None:
            match_status.append("unmatched_key")
            status_counts["unmatched_key"] += 1
            continue

        csv_image_name = str(csv_row["Image_Name"]).strip()
        csv_mon = str(csv_row["monitorId"]).strip()
        if csv_image_name != str(rec.image_id).strip():
            image_id_mismatch_count += 1
        if csv_mon != str(rec.camera_id).strip():
            match_status.append("camera_mismatch")
            status_counts["camera_mismatch"] += 1
            continue
        csv_dt = _parse_timestamp(str(csv_row["Image_Time"]))
        rec_dt = _parse_timestamp(str(rec.timestamp))
        if csv_dt != rec_dt:
            match_status.append("timestamp_mismatch")
            status_counts["timestamp_mismatch"] += 1
            continue
        if str(csv_row["Image_Time"]).strip() != str(rec.timestamp).strip():
            timestamp_string_differs_parsed_equal += 1

        image_file = root_dir / f"{int(float(csv_row['Year']))}/{csv_image_name}.jpg"
        if not image_file.is_file():
            missing_image_files += 1

        raw_row = _raw_row_from_csv(csv_row)
        clean_row, mask_row = clean_weather_values(raw_row[None, :], include_today=False)
        raw_mat[i] = raw_row
        cleaned_full[i] = clean_row[0]
        clean_mask_full[i] = mask_row[0]
        v18, m18 = extract_causal18(raw_row[None, :])
        values18[i] = v18[0]
        valid_mask18[i] = m18[0]

        match_status.append("matched")
        status_counts["matched"] += 1
        matched_indices.append(i)
        mon_to_cams.setdefault(csv_mon, set()).add(str(rec.camera_id))
        cam_to_mons.setdefault(str(rec.camera_id), set()).add(csv_mon)

    # 批量计算 HMAC（只加载一次密钥）。
    hmac_key = load_or_create_hmac_key(key_path)
    key_hmacs = [
        hmac_hex(hmac_key, weather_record_key(rec.camera_id, str(rec.timestamp)))
        if status == "matched"
        else ""
        for rec, status in zip(records, match_status, strict=True)
    ]

    mon_multi_cam = sum(1 for cams in mon_to_cams.values() if len(cams) > 1)
    cam_multi_mon = sum(1 for mons in cam_to_mons.values() if len(mons) > 1)
    n_monitors = len(mon_to_cams)
    n_cameras = len(cam_to_mons)
    frac_mon_1to1 = (n_monitors - mon_multi_cam) / n_monitors if n_monitors else 0.0
    camera_mapping_status = "1:1" if (mon_multi_cam == 0 and cam_multi_mon == 0) else "not_1_to_1"

    pre_clean = {}
    post_clean = {}
    for j, (internal, csv_col) in enumerate(
        zip(WEATHER_FEATURE_NAMES, WEATHER_CSV_COLUMNS, strict=True)
    ):
        raw_col_matched = raw_mat[matched_indices, j] if matched_indices else np.asarray([])
        post_col_matched = (
            np.where(clean_mask_full[matched_indices, j], cleaned_full[matched_indices, j], np.nan)
            if matched_indices
            else np.asarray([])
        )
        pre_clean[internal] = {**_summary_stats(raw_col_matched), "csv_column": csv_col}
        post_clean[internal] = {**_summary_stats(post_col_matched), "csv_column": csv_col}

    mc = _cross_check_manifest_weather(records, matched_indices, cleaned_full, clean_mask_full)
    try:
        assert_causal_feature_names(CAUSAL18_FEATURE_NAMES)
        reject_today_fields(CAUSAL18_CSV_COLUMNS)
        causal_features_valid = True
    except ValueError:
        causal_features_valid = False

    causal_missing_rate = (
        float(1.0 - valid_mask18[matched_indices].mean()) if matched_indices else 1.0
    )
    report: dict[str, Any] = {
        "csv_sha256": csv_sha,
        "csv_row_count": n_rows,
        "csv_col_count": len(fieldnames),
        "csv_encoding": "utf-8-sig",
        "csv_all_columns": fieldnames,
        "duplicate_csv_path_keys": duplicate_path_keys,
        "input_record_count": n,
        "raw_record_count": n,
        "matched_count": len(matched_indices),
        "unmatched_count": n - len(matched_indices),
        "match_status_counts": status_counts,
        "image_id_mismatch_count": image_id_mismatch_count,
        "timestamp_string_differs_parsed_equal_count": timestamp_string_differs_parsed_equal,
        "missing_image_file_count": missing_image_files,
        "join_coverage": len(matched_indices) / n if n else 0.0,
        "source_available": True,
        "manifest_available": mc["manifest_weather_row_count"] > 0,
        "manifest_path_hint": str(default_weather_manifest_path().name),
        "frozen_cup_row_count": csv_frozen_cup,
        "matched_frozen_cup_row_count": int(
            np.all(
                raw_mat[matched_indices][:, list(WINDSPEED_FEATURE_INDICES)] == 0.0, axis=1
            ).sum()
        )
        if matched_indices
        else 0,
        "pre_cleaning_stats": pre_clean,
        "post_cleaning_stats": post_clean,
        "causal18_missing_rate": causal_missing_rate,
        "monitor_camera_mapping": {
            "n_monitors": n_monitors,
            "n_cameras": n_cameras,
            "n_monitors_with_multiple_cameras": mon_multi_cam,
            "n_cameras_with_multiple_monitors": cam_multi_mon,
            "n_1_to_n_monitors": mon_multi_cam,
            "n_n_to_1_cameras": cam_multi_mon,
            "monitors_1_to_1_fraction": frac_mon_1to1,
            "definition": "monitors mapping to exactly one camera_id / total monitors",
        },
        "include_today": False,
        "feature_names": list(CAUSAL18_FEATURE_NAMES),
        "csv_columns": list(CAUSAL18_CSV_COLUMNS),
        "causal_indices_in_27": list(CAUSAL18_INDICES),
        "values18_valid_mask_order_aligned": True,
        "camera_mapping_status": camera_mapping_status,
        "causal_features_valid": causal_features_valid,
    }
    report.update(mc)
    # 保持未匹配行的日期 key 为空字符串（已置），并确保 plaintext 绝不写入 report。
    report["weather_record_key_format"] = "HMAC-SHA256(monitorId|YYYY-MM-DD(Image_Time))"

    return WeatherJoinResult(
        values18=values18,
        valid_mask18=valid_mask18,
        weather_key_hmacs=key_hmacs,
        match_status=match_status,
        report=report,
        raw_values27=raw_mat,
        cleaned27=cleaned_full,
        cleaned_mask27=clean_mask_full,
    )


def compute_weather_record_consistency(
    records: list[ManifestRecord],
    values18: np.ndarray,
    valid_mask18: np.ndarray,
    key_hmacs: Sequence[str],
) -> dict[str, Any]:
    """检查同一 ``weather_key_hmac`` 下多图的 ``values18`` 与 ``valid_mask`` 是否一致。

    只报告冲突计数与键的 HMAC（绝不平均或覆盖冲突数据），并检查空键/未匹配行。
    """
    vals = np.asarray(values18, dtype=np.float64)
    masks = np.asarray(valid_mask18, dtype=bool)
    if vals.ndim != 2 or vals.shape[1] != 18 or masks.shape != vals.shape:
        raise ValueError("values18 / valid_mask18 形状必须为 (N, 18) 且一致")
    n = vals.shape[0]
    if len(records) != n or len(key_hmacs) != n:
        raise ValueError("records、values18、key_hmacs 长度必须一致")

    groups: dict[str, list[int]] = {}
    empty_key_rows = 0
    for i, k in enumerate(key_hmacs):
        if not k:
            empty_key_rows += 1
            continue
        groups.setdefault(str(k), []).append(i)

    shared_keys = {k: idxs for k, idxs in groups.items() if len(idxs) > 1}
    max_images = max((len(idxs) for idxs in groups.values()), default=0)
    conflicts: list[dict[str, Any]] = []
    for key in sorted(shared_keys):
        idxs = shared_keys[key]
        ref_idx = idxs[0]
        value_diff_cells = 0
        mask_diff_cells = 0
        for other in idxs[1:]:
            v_eq = (vals[ref_idx] == vals[other]) | (
                np.isnan(vals[ref_idx]) & np.isnan(vals[other])
            )
            value_diff_cells += int((~v_eq).sum())
            mask_diff_cells += int((masks[ref_idx] != masks[other]).sum())
        if value_diff_cells or mask_diff_cells:
            conflicts.append(
                {
                    "weather_key_hmac": key,
                    "image_count": len(idxs),
                    "value_mismatch_cells_vs_first": value_diff_cells,
                    "mask_mismatch_cells_vs_first": mask_diff_cells,
                }
            )

    return {
        "total_rows": n,
        "unique_non_empty_keys": len(groups),
        "shared_key_count": len(shared_keys),
        "samples_on_shared_keys": sum(len(v) for v in shared_keys.values()),
        "max_images_per_key": int(max_images),
        "empty_key_row_count": empty_key_rows,
        "conflicting_key_count": len(conflicts),
        "has_conflicts": len(conflicts) > 0,
        "consistent": len(conflicts) == 0,
        "conflicts": conflicts,
    }


def connected_components_for_groups(
    camera_ids: list[str] | np.ndarray, weather_key_hmacs: list[str] | np.ndarray
) -> np.ndarray:
    """按 Camera 或 weather_record_key 共享关系求无向图连通分量。

    两个样本只要共享非空 ``camera_id`` 或共享非空 ``weather_key_hmac`` 就会合并。
    返回 ``"grp0000"`` 形式的确定性字符串 group id（按首个样本出现顺序编号）。
    """
    cams = [str(c) for c in camera_ids]
    keys = [str(k) for k in weather_key_hmacs]
    n = len(cams)
    if len(keys) != n:
        raise ValueError("camera_ids 与 weather_key_hmacs 长度必须一致")

    parent = list(range(n))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # 小根优先合并，保证根 id 确定性
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_cam: dict[str, int] = {}
    first_key: dict[str, int] = {}
    for i in range(n):
        cam = cams[i].strip()
        if cam:
            if cam in first_cam:
                union(i, first_cam[cam])
            else:
                first_cam[cam] = i
        key = keys[i]
        if key:
            if key in first_key:
                union(i, first_key[key])
            else:
                first_key[key] = i

    labels: list[str] = []
    label_for_root: dict[int, str] = {}
    for i in range(n):
        r = find(i)
        if r not in label_for_root:
            label_for_root[r] = f"grp{len(label_for_root):04d}"
        labels.append(label_for_root[r])
    return np.asarray(labels, dtype=np.str_)


# ---------------------------------------------------------------------------
# W2 神经气象与视觉-气象融合模型
# ---------------------------------------------------------------------------

VALID_FUSION_MODES = ("concat", "residual", "gated_residual", "weather_only")


class WeatherMLP(nn.Module):
    """气象 MLP：LayerNorm -> Linear -> GELU -> Dropout -> Linear。"""

    def __init__(
        self,
        in_dim: int = 36,
        hidden: int = 128,
        dropout: float = 0.2,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class WeatherFusionModel(nn.Module):
    """W2-B/C/D/E 融合模型：输入仅为视觉 logits/特征与 18 因果值 + 18 valid_mask。

    不接受、也不需要任何形态标签或 ``Today_*`` 输入。``gated_residual`` 在所有 18 个
    ``valid_mask`` 均为 False 时硬约束 ``gate=0``，使融合 logits 与 ``visual_logits`` 完全一致。
    """

    def __init__(
        self,
        mode: str,
        visual_dim: int = 384,
        n_classes: int = 4,
        weather_hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if mode not in VALID_FUSION_MODES:
            raise ValueError(f"未知融合 mode：{mode!r}，可选 {VALID_FUSION_MODES}")
        self.mode = mode
        self.visual_dim = int(visual_dim)
        self.n_classes = int(n_classes)
        self.weather_dim = 18

        self.weather_mlp = WeatherMLP(36, weather_hidden, dropout, n_classes)
        mlp_hidden = max(int(weather_hidden) * 2, 32)
        if mode == "concat":
            self.joint_mlp = WeatherMLP(self.visual_dim + 36, mlp_hidden, dropout, n_classes)
        if mode in ("residual", "gated_residual"):
            self.residual_mlp = WeatherMLP(self.visual_dim + 36, mlp_hidden, dropout, n_classes)
            last = self.residual_mlp.net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        if mode == "gated_residual":
            gate_in_dim = 18 + 1 + self.visual_dim
            self.gate_net = nn.Sequential(
                nn.LayerNorm(gate_in_dim),
                nn.Linear(gate_in_dim, weather_hidden),
                nn.GELU(),
                nn.Linear(weather_hidden, 1),
            )
            gate_last = self.gate_net[-1]
            assert isinstance(gate_last, nn.Linear)
            nn.init.constant_(gate_last.bias, -1.0)

        self.last_gate: Tensor | None = None

    @property
    def gate_mlp(self) -> nn.Module | None:
        """兼容别名：门控网络（非 gated_residual 模式为 None）。"""
        return getattr(self, "gate_net", None)

    def forward(
        self,
        visual_logits: Tensor,
        visual_feat: Tensor,
        weather_values_norm: Tensor,
        valid_mask: Tensor,
    ) -> Tensor:
        batch = int(visual_logits.shape[0]) if visual_logits.ndim >= 1 else 0
        if visual_logits.shape != (batch, self.n_classes) or visual_logits.ndim != 2:
            raise ValueError(
                f"visual_logits 必须为 (B, {self.n_classes})，得到 {tuple(visual_logits.shape)}"
            )
        if visual_feat.shape != (batch, self.visual_dim):
            raise ValueError(
                f"visual_feat 必须为 (B, {self.visual_dim})，得到 {tuple(visual_feat.shape)}"
            )
        if weather_values_norm.shape != (batch, self.weather_dim):
            raise ValueError(
                f"weather_values_norm 必须为 (B, 18)，得到 {tuple(weather_values_norm.shape)}"
            )
        if valid_mask.shape != (batch, self.weather_dim):
            raise ValueError(f"valid_mask 必须为 (B, 18)，得到 {tuple(valid_mask.shape)}")

        vmask = valid_mask.to(dtype=torch.bool)
        mask_f = vmask.to(dtype=torch.float32)
        vals_f = weather_values_norm.to(dtype=torch.float32)
        weather_vec = torch.cat([vals_f, mask_f], dim=1)
        has_valid = vmask.any(dim=1).float().view(-1, 1)

        if self.mode == "weather_only":
            self.last_gate = None
            return self.weather_mlp(weather_vec)

        assert self.mode in ("concat", "residual", "gated_residual")
        joint_in = torch.cat([visual_feat.to(dtype=torch.float32), weather_vec], dim=1)
        if self.mode == "concat":
            self.last_gate = None
            out: Tensor = self.joint_mlp(joint_in)  # type: ignore[attr-defined]
            return out.to(dtype=visual_logits.dtype)

        delta: Tensor = self.residual_mlp(joint_in)  # type: ignore[attr-defined]
        if self.mode == "residual":
            # 全缺失时残差严格置零（有值样本上仍提供纯残差校正）
            self.last_gate = None
            delta_zero = delta.to(dtype=visual_logits.dtype) * has_valid
            return visual_logits + delta_zero

        avail_ratio = mask_f.mean(dim=1)
        gate_in = torch.cat(
            [mask_f, avail_ratio.unsqueeze(1), visual_feat.to(torch.float32)], dim=1
        )
        gate_raw = torch.sigmoid(self.gate_net(gate_in))
        gate = gate_raw * has_valid
        self.last_gate = gate
        return visual_logits + (gate * delta).to(dtype=visual_logits.dtype)
