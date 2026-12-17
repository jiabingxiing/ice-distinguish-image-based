"""SCUT 前三日微气象清洗、清单对齐和 train-only 标准化。

CSV 的 ``Beforday_`` 是源拼写。内部统一使用 ``day_before_``，特征顺序固定为
Avg/Max/Min → 前日/昨日/当日 → 温度/湿度/风速，共 27 列。
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from grid_ice_vision.data.manifest import ManifestRecord

if TYPE_CHECKING:
    from grid_ice_vision.common.schemas import WeatherHistory

WEATHER_SCHEMA = "scut_daily_v1"
WEATHER_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{day}_{aggregate}_{variable}"
    for aggregate in ("avg", "max", "min")
    for day in ("day_before", "yesterday", "today")
    for variable in ("temperature", "humidity", "windspeed")
)
"""固定的 27 个内部特征名，顺序与 CSV 的 27 个微气象列一致。"""

_CSV_DAYS = ("Beforday", "Yesterday", "Today")
_CSV_AGGREGATES = ("Avg", "Max", "Min")
_CSV_VARIABLES = ("Temperature", "Humidity", "Windspeed")
WEATHER_CSV_COLUMNS: tuple[str, ...] = tuple(
    f"{day}_{aggregate}_{variable}"
    for aggregate in _CSV_AGGREGATES
    for day in _CSV_DAYS
    for variable in _CSV_VARIABLES
)
"""固定的 27 个 CSV 源列名，保留 ``Beforday_`` 源拼写。"""

DAY_PREFIXES = ("day_before_", "yesterday_", "today_")
TODAY_FEATURE_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(WEATHER_FEATURE_NAMES) if name.startswith("today_")
)
TEMPERATURE_FEATURE_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(WEATHER_FEATURE_NAMES) if name.endswith("_temperature")
)
HUMIDITY_FEATURE_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(WEATHER_FEATURE_NAMES) if name.endswith("_humidity")
)
WINDSPEED_FEATURE_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(WEATHER_FEATURE_NAMES) if name.endswith("_windspeed")
)


def _as_matrix(values: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """把输入校验为 float64 (N, 27) 与 bool (N, 27)，不修改调用方数组。"""
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(WEATHER_FEATURE_NAMES):
        raise ValueError(f"weather values 必须是 (N, 27)，得到 {raw.shape}")
    if mask is None:
        return raw, np.isfinite(raw)
    raw_mask = np.asarray(mask, dtype=bool).copy()
    if raw_mask.shape != raw.shape:
        raise ValueError(f"weather mask 形状必须为 {raw.shape}，得到 {raw_mask.shape}")
    return raw, raw_mask


def clean_weather_values(
    values: np.ndarray, *, include_today: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """清洗 27 列微气象，返回 float32 值和 bool 有效位。

    湿度、风速、温度的物理越界值设为缺失。一行 9 个风速原始值全为 0 时，
    按冻杯缺失处理。``include_today=False`` 时再屏蔽当日 9 列，避免使用
    图像拍摄之后的整日统计。
    """
    raw, mask = _as_matrix(values)
    clean = raw.copy()

    humidity = clean[:, HUMIDITY_FEATURE_INDICES]
    mask[:, HUMIDITY_FEATURE_INDICES] &= (humidity > 0.0) & (humidity <= 100.0)
    windspeed = clean[:, WINDSPEED_FEATURE_INDICES]
    mask[:, WINDSPEED_FEATURE_INDICES] &= (windspeed >= 0.0) & (windspeed <= 50.0)
    temperature = clean[:, TEMPERATURE_FEATURE_INDICES]
    mask[:, TEMPERATURE_FEATURE_INDICES] &= (temperature >= -50.0) & (temperature <= 50.0)

    frozen_cup = np.all(raw[:, WINDSPEED_FEATURE_INDICES] == 0.0, axis=1)
    # 冻杯只影响 9 个风速列，温度和湿度仍保留。
    wind_columns = np.asarray(WINDSPEED_FEATURE_INDICES)
    frozen_rows = np.flatnonzero(frozen_cup)
    if frozen_rows.size:
        mask[np.ix_(frozen_rows, wind_columns)] = False

    if not include_today:
        mask[:, TODAY_FEATURE_INDICES] = False
    clean[~mask] = np.nan
    return clean.astype(np.float32), mask


def _parse_float(value: Any) -> float:
    """把 CSV 单元格转为有限浮点数；空值和非法值返回 NaN。"""
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return float("nan")
    return parsed if np.isfinite(parsed) else float("nan")


def _parse_timestamp(value: Any) -> datetime:
    """解析 CSV/清单共用的时间格式，并保留无前导零的小时。"""
    text = str(value).strip().replace("/", "-")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                pass
        raise ValueError(f"无法解析时间戳：{value!r}") from None


def _mapping_key(year: Any, image_name: Any) -> str:
    """复用源清单的 ``Year/Image_Name.jpg`` 路径规则。"""
    try:
        year_int = int(float(str(year).strip()))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CSV Year 非法：{year!r}") from exc
    return f"{year_int}/{str(image_name).strip()}.jpg"


def _record_key(record: ManifestRecord) -> str:
    return str(record.path).replace("\\", "/").removeprefix("./")


def align_weather_to_records(
    records: list[ManifestRecord],
    csv_path: str | Path,
    *,
    include_today: bool = True,
) -> list[ManifestRecord]:
    """按路径、image_id、camera_id、timestamp 严格对齐 CSV 与清单。

    返回新记录，并把 27 列值、mask 和 schema 写入 ``labels``。任何缺失或
    标识不一致都会报错，避免静默错配训练样本。
    """
    path = Path(csv_path)
    keyed_rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        required = {
            "Year",
            "Image_Name",
            "monitorId",
            "Image_Time",
            *WEATHER_CSV_COLUMNS,
        }
        missing = sorted(required - fieldnames)
        if missing:
            raise ValueError(f"天气 CSV 缺少列：{missing}")
        for row in reader:
            key = _mapping_key(row["Year"], row["Image_Name"])
            if key in keyed_rows:
                raise ValueError(f"天气 CSV 映射不唯一：{key}")
            keyed_rows[key] = row

    seen_paths: set[str] = set()
    out: list[ManifestRecord] = []
    for record in records:
        key = _record_key(record)
        if key in seen_paths:
            raise ValueError(f"源清单路径不唯一：{key}")
        seen_paths.add(key)
        matched_row = keyed_rows.get(key)
        if matched_row is None:
            raise ValueError(f"清单记录未匹配天气 CSV：{record.image_id} ({key})")
        if str(matched_row["Image_Name"]).strip() != record.image_id:
            raise ValueError(f"{key}: image_id 与 CSV Image_Name 不一致")
        if str(matched_row["monitorId"]).strip() != record.camera_id:
            raise ValueError(f"{key}: camera_id 与 CSV monitorId 不一致")
        if _parse_timestamp(matched_row["Image_Time"]) != _parse_timestamp(record.timestamp):
            raise ValueError(f"{key}: timestamp 与 CSV Image_Time 不一致")

        raw = np.asarray([[_parse_float(matched_row[column]) for column in WEATHER_CSV_COLUMNS]])
        values, mask = clean_weather_values(raw, include_today=include_today)
        labels = dict(record.labels)
        labels.update(
            {
                "weather_schema": WEATHER_SCHEMA,
                "weather_feature_names": list(WEATHER_FEATURE_NAMES),
                "weather_values": [
                    float(value) if valid else None
                    for value, valid in zip(values[0], mask[0], strict=True)
                ],
                "weather_mask": [bool(valid) for valid in mask[0]],
                "weather_include_today": bool(include_today),
            }
        )
        out.append(record.model_copy(update={"labels": labels}))
    return out


def extract_weather_matrix(
    records: list[ManifestRecord],
) -> tuple[np.ndarray, np.ndarray]:
    """从 manifest 标签提取 float32 (N, 27) 值和 bool (N, 27) 有效位。"""
    values = np.full((len(records), len(WEATHER_FEATURE_NAMES)), np.nan, dtype=np.float32)
    mask = np.zeros_like(values, dtype=bool)
    for row_idx, record in enumerate(records):
        raw_values = record.labels.get("weather_values")
        if raw_values is None:
            continue
        if len(raw_values) != len(WEATHER_FEATURE_NAMES):
            raise ValueError(f"{record.image_id}: weather_values 必须为 27 列")
        raw_mask = record.labels.get("weather_mask")
        if raw_mask is not None and len(raw_mask) != len(WEATHER_FEATURE_NAMES):
            raise ValueError(f"{record.image_id}: weather_mask 必须为 27 列")
        row_values = np.asarray(
            [np.nan if value is None else float(value) for value in raw_values],
            dtype=np.float64,
        )
        row_mask = (
            np.asarray(raw_mask, dtype=bool) if raw_mask is not None else np.isfinite(row_values)
        )
        cleaned, inferred = clean_weather_values(row_values[None, :], include_today=True)
        values[row_idx] = cleaned[0]
        mask[row_idx] = inferred[0] & row_mask
    return values, mask


def weather_vector_from_history(
    history: WeatherHistory, *, include_today: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """把部署运行时的前三日历史映射为 27 值与 27 位有效掩码。

    ``history.days`` 必须按旧到新排列：前日、昨日、当日。默认屏蔽当日，
    与清单的严格因果配置一致。
    """
    days = list(history.days)
    if len(days) != 3:
        raise ValueError(f"WeatherHistory.days 必须为前日/昨日/当日三天，得到 {len(days)} 天")
    values = np.full((1, len(WEATHER_FEATURE_NAMES)), np.nan, dtype=np.float64)
    for aggregate_idx, aggregate in enumerate(("avg", "max", "min")):
        for day_idx, day in enumerate(days):
            triplet = getattr(day, aggregate)
            for variable_idx, variable in enumerate(
                ("temperature_c", "relative_humidity_pct", "wind_speed_ms")
            ):
                feature_idx = aggregate_idx * 9 + day_idx * 3 + variable_idx
                value = getattr(triplet, variable, None)
                values[0, feature_idx] = np.nan if value is None else float(value)
    return clean_weather_values(values, include_today=include_today)


class WeatherNormalizer:
    """仅在 train 记录上拟合的 27 维气象标准化器。

    有效 train 值计算 median、Q1/Q3 和 3*IQR 截尾边界；截尾后的有效值
    计算 std。transform 用 train median 填补缺失，再截尾并标准化。
    """

    def __init__(self) -> None:
        self.feature_names = WEATHER_FEATURE_NAMES
        self.median = np.zeros(len(WEATHER_FEATURE_NAMES), dtype=np.float64)
        self.q1 = np.zeros_like(self.median)
        self.q3 = np.zeros_like(self.median)
        self.lower = np.zeros_like(self.median)
        self.upper = np.zeros_like(self.median)
        self.std = np.zeros_like(self.median)
        self.scale = np.ones_like(self.median)
        self.fit_rows = 0
        self.valid_counts = np.zeros(len(WEATHER_FEATURE_NAMES), dtype=np.int64)
        self.fitted = False

    def fit(self, values: np.ndarray, mask: np.ndarray) -> WeatherNormalizer:
        """用调用方选定的 train 子集拟合；val/test 不得传入。"""
        raw, valid = _as_matrix(values, mask)
        if len(raw) == 0:
            raise ValueError("WeatherNormalizer.fit 至少需要一行 train 记录")
        valid &= np.isfinite(raw)
        self.fit_rows = len(raw)
        self.valid_counts = valid.sum(axis=0)
        for feature_idx in range(len(WEATHER_FEATURE_NAMES)):
            observed = raw[valid[:, feature_idx], feature_idx]
            if observed.size == 0:
                self.median[feature_idx] = 0.0
                self.q1[feature_idx] = 0.0
                self.q3[feature_idx] = 0.0
                self.lower[feature_idx] = 0.0
                self.upper[feature_idx] = 0.0
                self.std[feature_idx] = 0.0
                self.scale[feature_idx] = 1.0
                continue
            q1, median, q3 = np.percentile(observed, [25.0, 50.0, 75.0])
            iqr = float(q3 - q1)
            lower = float(q1 - 3.0 * iqr)
            upper = float(q3 + 3.0 * iqr)
            clipped = np.clip(observed, lower, upper)
            std = float(np.std(clipped))
            self.q1[feature_idx] = q1
            self.median[feature_idx] = median
            self.q3[feature_idx] = q3
            self.lower[feature_idx] = lower
            self.upper[feature_idx] = upper
            self.std[feature_idx] = std
            self.scale[feature_idx] = std if std > 1e-6 else 1.0
        self.fitted = True
        return self

    def transform(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """返回填补、截尾和标准化后的 float32 (N, 27) 数组。"""
        if not self.fitted:
            raise RuntimeError("WeatherNormalizer 尚未 fit")
        raw, valid = _as_matrix(values, mask)
        valid &= np.isfinite(raw)
        filled = np.where(valid, raw, self.median[None, :])
        clipped = np.clip(filled, self.lower[None, :], self.upper[None, :])
        normalized = (clipped - self.median[None, :]) / self.scale[None, :]
        return normalized.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入 checkpoint 的 JSON 兼容字典。"""
        if not self.fitted:
            raise RuntimeError("WeatherNormalizer 尚未 fit")
        return {
            "schema": WEATHER_SCHEMA,
            "feature_names": list(WEATHER_FEATURE_NAMES),
            "median": self.median.tolist(),
            "q1": self.q1.tolist(),
            "q3": self.q3.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "std": self.std.tolist(),
            "scale": self.scale.tolist(),
            "fit_rows": int(self.fit_rows),
            "valid_counts": self.valid_counts.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeatherNormalizer:
        """从 checkpoint 字典恢复标准化器，并校验特征顺序。"""
        if data.get("schema") != WEATHER_SCHEMA:
            raise ValueError(f"normalizer schema 必须为 {WEATHER_SCHEMA}")
        if tuple(data.get("feature_names", ())) != WEATHER_FEATURE_NAMES:
            raise ValueError("normalizer feature_names 与固定 27 列顺序不一致")
        normalizer = cls()
        for name in ("median", "q1", "q3", "lower", "upper", "std", "scale"):
            array = np.asarray(data[name], dtype=np.float64)
            if array.shape != (len(WEATHER_FEATURE_NAMES),) or not np.isfinite(array).all():
                raise ValueError(f"normalizer {name} 必须为 27 个有限数")
            setattr(normalizer, name, array)
        if np.any(normalizer.scale <= 0.0):
            raise ValueError("normalizer scale 必须为正数")
        normalizer.fit_rows = int(data.get("fit_rows", 0))
        normalizer.valid_counts = np.asarray(
            data.get("valid_counts", [0] * len(WEATHER_FEATURE_NAMES)), dtype=np.int64
        )
        if normalizer.valid_counts.shape != (len(WEATHER_FEATURE_NAMES),):
            raise ValueError("normalizer valid_counts 必须为 27 个整数")
        normalizer.fitted = True
        return normalizer
