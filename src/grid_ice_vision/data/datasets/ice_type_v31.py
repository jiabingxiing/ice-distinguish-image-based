"""V3.1 视图定义与数据集：Full / ROI / ROI 外扩 1.2× / 1.5× / Dual。

R0 Full、R1 monitor ROI、R2 检测器设备 ROI（本阶段不可用，见 P2 报告）、
R3 ROI 外扩 1.2×、R4 ROI 外扩 1.5×、R5 Full+ROI 双视图。

本模块只做视图裁切与增强/纹理挂接，不做磁盘写入与日志。
增强只允许在 train 数据集启用；val/test 必须 `train=False`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw
from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter
from grid_ice_vision.features.ice_type.roi import (
    NormalizedRoi,
    center_fallback_crop,
    crop_normalized_roi,
    expand_normalized_roi,
)

ViewName = Literal["full", "roi", "roi_expand_1.2", "roi_expand_1.5", "dual"]


@dataclass(frozen=True)
class ViewSpec:
    """一个视图设置的完整定义（写入报告/缓存 meta，不靠名字猜）。"""

    name: str
    mode: ViewName
    expand: float = 1.0
    description: str = ""


VIEW_SPECS: dict[str, ViewSpec] = {
    "R0": ViewSpec("R0", "full", 1.0, "Full image letterbox"),
    "R1": ViewSpec("R1", "roi", 1.0, "monitor_roi_v1.csv structural-saliency ROI"),
    "R3": ViewSpec("R3", "roi_expand_1.2", 1.2, "R1 ROI expanded 1.2x around center"),
    "R4": ViewSpec("R4", "roi_expand_1.5", 1.5, "R1 ROI expanded 1.5x around center"),
    "R5": ViewSpec("R5", "dual", 1.0, "Full + ROI dual view (shared frozen backbone)"),
}


def resolve_view_crops(
    image_bgr: NDArray[np.uint8],
    roi: NormalizedRoi | None,
    view: str,
) -> dict[str, NDArray[np.uint8]]:
    """按视图名返回 {视图键: BGR crop}。

    视图键：full / roi / roi_expand_1.2 / roi_expand_1.5 / dual_full / dual_roi。
    ROI 缺失时回退中心裁切（与既有 `center_fallback_crop` 一致），调用方应记录。
    """
    if view not in VIEW_SPECS:
        raise ValueError(f"未知 view={view!r}；可选 {tuple(VIEW_SPECS)}")
    spec = VIEW_SPECS[view]

    def roi_crop(expand: float) -> NDArray[np.uint8]:
        if roi is None:
            base = center_fallback_crop(image_bgr)
            # 没有 ROI 时外扩没有意义；保持中心裁切并记录（不假装有 ROI）
            return base
        r = expand_normalized_roi(roi, expand) if expand != 1.0 else roi
        return crop_normalized_roi(image_bgr, r)

    if spec.mode == "full":
        return {"full": image_bgr}
    if spec.mode == "roi":
        return {"roi": roi_crop(1.0)}
    if spec.mode == "roi_expand_1.2":
        return {"roi_expand_1.2": roi_crop(1.2)}
    if spec.mode == "roi_expand_1.5":
        return {"roi_expand_1.5": roi_crop(1.5)}
    # dual
    return {"dual_full": image_bgr, "dual_roi": roi_crop(1.0)}


def view_keys_for(view: str) -> tuple[str, ...]:
    return tuple(resolve_view_crops(np.zeros((4, 4, 3), dtype=np.uint8), None, view).keys())


@dataclass
class V31Sample:
    views: list[torch.Tensor]
    labels: int
    meta: dict[str, Any]
    bgr_views: list[NDArray[np.uint8]]
    view_keys: list[str]


class IceTypeV31Dataset(Dataset[dict[str, Any]]):
    """V3.1 视觉/纹理数据集。

    返回：
    - `views`: list[Tensor]，每个视图一个 (3,H,W) 张量；单视图长度为 1；
    - `bgr_views`: list[np.ndarray]，与 views 同序的增强后 BGR uint8（供纹理/诊断）；
    - `view_keys`: list[str]，如 ['full'] 或 ['dual_full','dual_roi']；
    - `label`, `image_id`, `monitor_id`, `year`, `resolution`, `roi_available`。
    """

    def __init__(
        self,
        records: list[ManifestRecord],
        root: str | None = None,
        *,
        view: str = "R0",
        image_size: int = 224,
        pad_value: int = 114,
        roi_map: dict[str, NormalizedRoi] | None = None,
        exclude_noise_candidates: bool = True,
        train: bool = False,
        augment_group: str = "A0",
        augment_seed: int = 42,
    ) -> None:
        self.root = paths.scut_root() if root is None else root
        self.view = view
        self.image_size = int(image_size)
        self.pad_value = int(pad_value)
        self.roi_map = roi_map or {}
        self.records = [
            r
            for r in records
            if (not exclude_noise_candidates or not bool(r.labels.get("noise_candidate", False)))
            and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
        ]
        self.augmenter: BitexAugmenter | None = None
        if train and augment_group != "A0":
            self.augmenter = BitexAugmenter(
                BitexAugConfig(group=augment_group, seed=augment_seed)  # type: ignore[arg-type]
            )
        self.view_keys = view_keys_for(view)

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, rel: str) -> str:
        p = paths.native_path(rel)
        if p.is_absolute():
            return str(p)
        return str(paths.native_path(self.root) / p)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        img = load_image(self._resolve(r.path))
        roi = self.roi_map.get(r.camera_id)
        crops = resolve_view_crops(img, roi, self.view)
        keys = list(crops.keys())
        bgr_views: list[NDArray[np.uint8]] = []
        for k in keys:
            crop = crops[k]
            if self.augmenter is not None:
                crop = self.augmenter(crop)
            bgr_views.append(np.ascontiguousarray(crop))
        views = [
            torch.from_numpy(to_chw(letterbox(c, self.image_size, self.pad_value)))
            for c in bgr_views
        ]
        return {
            "views": views,
            "bgr_views": bgr_views,
            "view_keys": keys,
            "label": torch.tensor(
                ICE_TYPE_FOUR_CLASSES.index(str(r.labels["ice_type"])), dtype=torch.long
            ),
            "image_id": r.image_id,
            "monitor_id": r.camera_id,
            "year": str(r.labels.get("ice_season", r.weather_event_id)),
            "resolution": f"{r.width}x{r.height}",
            "roi_available": roi is not None,
        }


def collate_v31(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "views": [
            torch.stack([b["views"][i] for b in batch]) for i in range(len(batch[0]["views"]))
        ],
        "bgr_views": [b["bgr_views"] for b in batch],
        "view_keys": batch[0]["view_keys"],
        "label": torch.stack([b["label"] for b in batch]),
        "image_id": [b["image_id"] for b in batch],
        "monitor_id": [b["monitor_id"] for b in batch],
        "year": [b["year"] for b in batch],
        "resolution": [b["resolution"] for b in batch],
        "roi_available": [b["roi_available"] for b in batch],
    }
    return out
