"""图像 + 前三日微气象的覆冰类型融合数据集。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type import (
    IceTypeDataset,
    MaskMode,
    ViewMode,
    collate,
)
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.weather_features import (
    WEATHER_FEATURE_NAMES,
    WeatherNormalizer,
)
from grid_ice_vision.features.ice_type.roi import NormalizedRoi


class IceTypeFusionDataset(IceTypeDataset):
    """在 IceTypeDataset 图像预处理上追加 27 维微气象。

    ``weather_values`` 与 ``weather_mask`` 按输入 records 对齐。父类过滤
    noise/非法当前类别后，本类按记录对象重新索引数组，避免批次错位。
    future6h 记录优先使用 ``labels['target_ice_type']`` 作为标签。
    """

    def __init__(
        self,
        records: list[ManifestRecord],
        root: str | Path | None = None,
        *,
        weather_values: np.ndarray,
        weather_mask: np.ndarray,
        normalizer: WeatherNormalizer,
        image_size: int = 224,
        roi_size: int = 224,
        pad_value: int = 114,
        view_mode: ViewMode = "full",
        roi_map: dict[str, NormalizedRoi] | None = None,
        mask_mode: MaskMode = "none",
        train: bool = False,
        allow_hflip: bool = False,
        exclude_noise_candidates: bool = True,
        return_bgr: bool = False,
        seed: int = 42,
    ) -> None:
        input_records = list(records)
        values = np.asarray(weather_values, dtype=np.float32)
        mask = np.asarray(weather_mask, dtype=bool)
        if values.ndim != 2 or values.shape[1] != len(WEATHER_FEATURE_NAMES):
            raise ValueError(f"weather_values 必须是 (N, 27)，得到 {values.shape}")
        if mask.shape != values.shape:
            raise ValueError(f"weather_mask 形状必须为 {values.shape}，得到 {mask.shape}")
        if len(values) != len(input_records):
            raise ValueError(
                f"weather 行数 {len(values)} 与 records 行数 {len(input_records)} 不一致"
            )

        super().__init__(
            input_records,
            root,
            image_size=image_size,
            roi_size=roi_size,
            pad_value=pad_value,
            view_mode=view_mode,
            roi_map=roi_map,
            mask_mode=mask_mode,
            train=train,
            allow_hflip=allow_hflip,
            exclude_noise_candidates=exclude_noise_candidates,
            return_bgr=return_bgr,
            seed=seed,
        )

        original_index = {id(record): idx for idx, record in enumerate(input_records)}
        try:
            kept_indices = [original_index[id(record)] for record in self.records]
        except KeyError as exc:
            raise ValueError("IceTypeDataset 返回了输入之外的记录") from exc
        self.weather_values = normalizer.transform(values[kept_indices], mask[kept_indices])
        self.weather_mask = mask[kept_indices].copy()

        labels: list[int] = []
        for record in self.records:
            target = (
                record.labels["target_ice_type"]
                if "target_ice_type" in record.labels
                else record.labels["ice_type"]
            )
            if target not in ICE_TYPE_FOUR_CLASSES:
                raise ValueError(f"{record.image_id}: 非法目标类别 {target!r}")
            labels.append(ICE_TYPE_FOUR_CLASSES.index(target))
        self.label_values: list[int] = labels

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        item["label"] = torch.tensor(self.label_values[idx], dtype=torch.long)
        item["weather"] = torch.from_numpy(self.weather_values[idx])
        item["weather_mask"] = torch.from_numpy(self.weather_mask[idx].astype(np.float32))
        return item


def collate_fusion(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """复用图像 collate，并 stack 微气象值与有效位。"""
    out = collate(batch)
    out["weather"] = torch.stack([item["weather"] for item in batch])
    out["weather_mask"] = torch.stack([item["weather_mask"] for item in batch])
    return out
