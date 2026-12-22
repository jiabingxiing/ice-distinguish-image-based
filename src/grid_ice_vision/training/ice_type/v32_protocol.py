"""PLAN V3.2 统一实验协议（P1）：readout 选择、cache key 与 seed 汇总。

V3.1 的 P4 / P6 / P7 各自维护一份不含 `ml_patch_attn` 的固定 readout 列表
（见 `ice_type_v32_audit.md` §3）。V3.2 起只允许走 `select_visual_readout()`
单一入口：readout 必须由显式实验配置给出，不得静默回退到旧的固定读出。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: V3.2 的可训练 Patch readout（P2 M0–M3）。M0 是 V3.1 的 `ml_patch_attn`。
PATCH_READOUTS: tuple[str, ...] = (
    "ml_patch_attn",
    "ml_patch_attn_layer_specific",
    "ml_patch_attn_layer_static",
    "ml_patch_attn_layer_dynamic",
    "ml_patch_attn_cls_guided",
)

#: 其余固定读出（保留作历史对照；不能被 select 悄悄选中）。
FIXED_READOUTS: tuple[str, ...] = (
    "cls_final",
    "patch_mean_final",
    "cls_patch_mean_final",
    "register_mean_final",
    "cls_patch_register_final",
    "ml_cls_concat",
    "ml_patch_mean_concat",
    "mid_patch_final_cls",
)

ALL_READOUTS: tuple[str, ...] = PATCH_READOUTS + FIXED_READOUTS

#: V3.2 默认的视觉基线（M0）：R1 / 224 / Block 3,6,9,12 / DINOv3 ViT-S/16。
DEFAULT_LAYERS: tuple[int, ...] = (3, 6, 9, 12)
DEFAULT_VIEW: str = "R1"
DEFAULT_IMAGE_SIZE: int = 224
DEFAULT_BACKBONE: str = "vit_small_patch16_dinov3.lvd1689m"
DEFAULT_BACKBONE_TAG: str = "dinov3s16"


@dataclass(frozen=True)
class VisualReadoutSpec:
    """一次视觉读出的完整显式配置（写入结果 JSON / CSV / checkpoint metadata）。"""

    readout: str
    layers: tuple[int, ...] = DEFAULT_LAYERS
    view: str = DEFAULT_VIEW
    image_size: int = DEFAULT_IMAGE_SIZE
    backbone: str = DEFAULT_BACKBONE
    backbone_tag: str = DEFAULT_BACKBONE_TAG
    protocol: str = "monitor_holdout"
    weight_sha256: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "readout": self.readout,
            "layers": list(self.layers),
            "view": self.view,
            "image_size": self.image_size,
            "backbone": self.backbone,
            "backbone_tag": self.backbone_tag,
            "protocol": self.protocol,
            "weight_sha256": self.weight_sha256,
            **({"extra": self.extra} if self.extra else {}),
        }


def select_visual_readout(spec: VisualReadoutSpec | dict[str, Any] | str) -> str:
    """从显式配置取 readout；缺失/未知时抛错，绝不回退。

    允许传入字符串（必须出现在 ALL_READOUTS 里），或带 `readout` 字段的配置 dict。
    传 dict 时必须有 `readout` 键；允许 `fallback_readout` 之外的一切字段被忽略。
    """
    if isinstance(spec, VisualReadoutSpec):
        readout = spec.readout
        origin = "VisualReadoutSpec"
    elif isinstance(spec, dict):
        if "readout" not in spec:
            raise ValueError("显式配置缺少 readout 字段；不允许静默回退到默认读出")
        readout = str(spec["readout"])
        origin = "dict"
    elif isinstance(spec, str):
        readout = spec
        origin = "str"
    else:  # pragma: no cover - defensive
        raise TypeError(f"不支持 readout spec 类型 {type(spec)!r}")
    if not readout:
        raise ValueError("readout 为空；不允许静默回退")
    if readout not in ALL_READOUTS:
        raise ValueError(f"未知 readout={readout!r}（来自 {origin}）；可选 {ALL_READOUTS}")
    return readout


def is_patch_readout(readout: str) -> bool:
    return readout in PATCH_READOUTS


def visual_cache_key(
    *,
    protocol: str,
    view: str,
    image_size: int,
    backbone: str,
    weight_sha256: str,
    layers: tuple[int, ...] = DEFAULT_LAYERS,
    preprocessing: str = "letterbox_pad114_imagenet",
    readout_version: str = "v3.2-readout-v1",
) -> str:
    """V3.2 统一 visual cache key：backbone/weights/layers/view/size/preproc/readout 版本。"""
    payload = {
        "protocol": protocol,
        "view": view,
        "image_size": int(image_size),
        "backbone": backbone,
        "weight_sha256": weight_sha256,
        "layers": [int(v) for v in layers],
        "preprocessing": preprocessing,
        "readout_version": readout_version,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def seed_summary(values: list[float] | tuple[float, ...]) -> dict[str, float]:
    """多种子汇总：mean / std(ddof=1) / min / max / n。"""
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    vals = [float(v) for v in a.tolist()]
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)), 4) if a.size > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def summarize_seeds(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """从逐 seed 评测 dict 汇总 macro_f1 / accuracy / balanced_accuracy。"""
    keys = ("macro_f1", "accuracy", "balanced_accuracy")
    out: dict[str, Any] = {"n_seeds": len(per_seed), "seeds": [s.get("seed") for s in per_seed]}
    for k in keys:
        out[k] = seed_summary([float(s.get(k, 0.0)) for s in per_seed])
    return out


def log_run_header(spec: VisualReadoutSpec, cache_key: str | None = None) -> str:
    """运行前打印一行最终配置（backbone/readout/layers/image_size/view/cache key）。"""
    parts = [
        f"backbone={spec.backbone}",
        f"readout={spec.readout}",
        f"layers={list(spec.layers)}",
        f"image_size={spec.image_size}",
        f"view={spec.view}",
    ]
    if cache_key:
        parts.append(f"cache_key={cache_key}")
    return "[v32] " + " ".join(parts)
