"""覆冰类型特征抽取的 GPU 能力层（P1）。

本模块只做「把既有的抽取流程搬到 GPU 并补齐可配置性」，**编排逻辑仍由
`feature_extractor.py` 负责**，两条路径共用同一数据集、同一清单校验、同一缓存格式。

设计约束（AGENTS.md §1 与计划 §0.3）：
- 不写死 `cuda:0`：设备一律来自配置，并记录 `CUDA_VISIBLE_DEVICES` 映射；
- 不升级依赖、不改 `pyproject.toml`；
- 特征缓存 meta 必须能证明「这份特征是谁、在什么精度、用什么预处理抽的」。
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from grid_ice_vision.data.datasets.ice_type import (
    IceTypeDataset,
    MaskMode,
    ViewMode,
    collate,
    load_monitor_roi_table,
)
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.classical import (
    ClassicalFeatureConfig,
    extract_classical_features,
)
from grid_ice_vision.features.ice_type.quality import (
    IceTypeQualityThresholds,
    evaluate_ice_type_quality,
)
from grid_ice_vision.features.ice_type.roi import NormalizedRoi
from grid_ice_vision.training.engine import AmpPolicy, resolve_amp

PrecisionMode = Literal["auto", "off", "bf16", "fp16", "fp32"]

CACHE_SCHEMA_VERSION = "p1-gpu-v1"
"""特征缓存 meta 的 schema 版本；字段语义变化时递增，读取方据此拒绝旧缓存。"""


@dataclass(frozen=True)
class DeviceConfig:
    """抽取/训练的设备与并行策略（全部来自配置，不写死）。"""

    device: str = "cpu"
    precision: PrecisionMode = "auto"
    batch_size: int = 16
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None, *, default_batch: int = 16) -> DeviceConfig:
        c = cfg or {}
        t = c.get("training", {}) or {}
        raw_device = str(t.get("device", c.get("device", "cpu")))
        nw = int(t.get("num_workers", 0))
        pf = t.get("prefetch_factor")
        return cls(
            device=normalize_device(raw_device),
            precision=normalize_precision(t.get("precision", c.get("precision", "auto"))),
            batch_size=int(t.get("batch_size", default_batch)),
            num_workers=nw,
            pin_memory=bool(t.get("pin_memory", nw > 0)),
            persistent_workers=bool(t.get("persistent_workers", nw > 0)),
            prefetch_factor=int(pf) if pf is not None else (4 if nw > 0 else None),
        )

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1，得到 {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers 不能为负，得到 {self.num_workers}")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("persistent_workers=True 需要 num_workers > 0")
        if self.prefetch_factor is not None and self.num_workers == 0:
            raise ValueError("prefetch_factor 只在 num_workers > 0 时有意义")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"配置要求 {self.device}，但 torch.cuda.is_available() 为 False")


def normalize_device(raw: str) -> str:
    """把 `auto|cuda|cuda:3|cpu` 规范成合法 device 串。"""
    value = str(raw).strip().lower()
    if value in ("auto", ""):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "gpu":
        return "cuda"
    if value.startswith("cuda"):
        return value
    if value == "cpu":
        return "cpu"
    raise ValueError(f"不支持的 device={raw!r}；用 auto/cpu/cuda/cuda:<n>")


def normalize_precision(raw: Any) -> PrecisionMode:
    value = str(raw).strip().lower()
    if value in ("true", "1", "yes", "on"):
        return "auto"
    if value in ("false", "0", "no", "none"):
        return "off"
    if value == "fp32":
        return "fp32"
    if value in ("auto", "off", "bf16", "fp16"):
        return value  # type: ignore[return-value]
    raise ValueError(f"未知 precision={raw!r}；用 auto/off/bf16/fp16/fp32")


def build_amp_policy(precision: PrecisionMode, device: str) -> AmpPolicy:
    """复用 `training/engine.py` 的 AMP 策略，并补上 bf16 能力校验。

    CUDA 上 bf16 需要 `torch.cuda.is_bf16_supported()`；不支持时明确回退 fp16，
    而不是静默跑在 fp32 上假装用了 bf16（计划 §4.2「所有 precision 选择进入日志」）。
    """
    if device.startswith("cuda"):
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            return AmpPolicy(
                enabled=True,
                dtype=torch.float16,
                use_scaler=True,
                reason="cuda 不支持 bf16，回退 fp16 + scaler",
            )
        if precision == "fp32":
            return AmpPolicy(False, None, False, "显式 fp32")
        if precision == "auto":
            if torch.cuda.is_bf16_supported():
                return AmpPolicy(True, torch.bfloat16, False, "cuda bf16（Blackwell 无需 scaler）")
            return AmpPolicy(True, torch.float16, True, "cuda fp16 + scaler（无 bf16 能力）")
        return resolve_amp(precision, device)
    if precision in ("bf16", "fp16"):
        return resolve_amp(precision, device)
    return resolve_amp(precision, device)


def environment_fingerprint() -> dict[str, Any]:
    """记录可复核的环境指纹（写进缓存 meta 与训练产物）。"""
    import timm

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cudnn": torch.backends.cudnn.version(),
        "bf16_supported": (
            bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "platform": platform.platform(),
    }
    with contextlib.suppress(Exception):
        import torchvision

        info["torchvision"] = torchvision.__version__
    return info


def resolve_transform_stats(backbone: IceTypeBackbone) -> dict[str, Any]:
    """取骨干的官方预处理参数（mean/std/input_size/crop_pct）。

    `data/transforms/common.py::to_chw` 目前固定用 ImageNet 统计量。多数 timm 模型
    与 ImageNet 相同，但**必须核对**：不一致时缓存 meta 会记录实际差异，调用方据此
    决定是否要用 `--feature-tag` 隔离缓存，绝不能静默共用错误统计量。
    """
    out: dict[str, Any] = {"mean": None, "std": None, "input_size": None, "crop_pct": None}
    body = getattr(backbone, "body", None)
    if body is None:
        return out
    with contextlib.suppress(Exception):
        import timm.data as timm_data

        cfg = timm_data.resolve_model_data_config(body)  # type: ignore[attr-defined]
        out["mean"] = [round(float(v), 6) for v in cfg.get("mean", [])]
        out["std"] = [round(float(v), 6) for v in cfg.get("std", [])]
        out["input_size"] = [int(v) for v in cfg.get("input_size", [])]
        out["crop_pct"] = round(float(cfg.get("crop_pct", 1.0)), 6)
    return out


def _imagenet_stats() -> tuple[list[float], list[float]]:
    """仓库 `to_chw` 当前固定使用的 ImageNet 归一化统计量。"""
    return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def check_transform_consistency(backbone: IceTypeBackbone, image_size: int) -> dict[str, Any]:
    """核对骨干官方 mean/std 与仓库硬编码的 ImageNet 统计量是否一致。

    返回 `{"matches_imagenet": bool, "official": {...}, "used": {...}, "note": str}`；
    不一致时 `note` 明确提示必须用独立 feature_tag 隔离缓存。
    """
    used_mean, used_std = _imagenet_stats()
    official = resolve_transform_stats(backbone)
    off_mean = official.get("mean")
    off_std = official.get("std")
    matches = True
    note = ""
    if off_mean and off_std:
        matches = bool(
            np.allclose(
                np.asarray(off_mean, dtype=float), np.asarray(used_mean, dtype=float), atol=1e-4
            )
            and np.allclose(
                np.asarray(off_std, dtype=float), np.asarray(used_std, dtype=float), atol=1e-4
            )
        )
        if not matches:
            note = (
                f"骨干官方 mean/std={off_mean}/{off_std} 与仓库当前固定使用的 ImageNet "
                f"统计量不一致；使用现有 to_chw 会引入预处理偏差，必须用独立 feature_tag "
                f"并在此次实验报告中说明。"
            )
    else:
        note = (
            "无法解析骨干官方预处理参数（resolve_model_data_config 失败），按 ImageNet 统计量处理。"
        )
    return {
        "matches_imagenet": matches,
        "official": official,
        "used": {"mean": used_mean, "std": used_std, "input_size": image_size},
        "note": note,
    }


def build_eval_loader(
    records: list[ManifestRecord],
    *,
    root: str | Path | None = None,
    image_size: int = 224,
    roi_size: int = 224,
    pad_value: int = 114,
    view_mode: ViewMode = "full",
    roi_map: dict[str, NormalizedRoi] | None = None,
    mask_mode: MaskMode = "none",
    exclude_noise_candidates: bool = True,
    dcfg: DeviceConfig | None = None,
    return_bgr: bool = False,
    limit: int | None = None,
) -> tuple[DataLoader[Any], IceTypeDataset]:
    """构建确定性（无增强）评估 DataLoader，按配置补齐并行与锁页内存。"""
    cfg = dcfg or DeviceConfig()
    cfg.validate()
    recs = records[:limit] if limit is not None else records
    ds = IceTypeDataset(
        recs,
        root=root,
        image_size=image_size,
        roi_size=roi_size,
        pad_value=pad_value,
        view_mode=view_mode,
        roi_map=roi_map,
        mask_mode=mask_mode,
        train=False,
        exclude_noise_candidates=exclude_noise_candidates,
        return_bgr=return_bgr,
    )
    if len(ds) == 0:
        raise ValueError("待抽取特征的数据集为空")
    kwargs: dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "shuffle": False,
        "num_workers": cfg.num_workers,
        "collate_fn": collate,
        "pin_memory": cfg.pin_memory and cfg.device.startswith("cuda"),
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = cfg.persistent_workers
        kwargs["prefetch_factor"] = cfg.prefetch_factor or 4
    return DataLoader(ds, **kwargs), ds


def move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    """把 batch 里的张量移动到 device（非阻塞，配合 pin_memory）。"""
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def forward_pooled(
    backbone: IceTypeBackbone,
    x: Tensor,
    *,
    amp: AmpPolicy | None = None,
    output_tokens: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """一次前向拿到池化特征；`output_tokens=True` 时同时给 patch 网格统计。

    返回 `(pooled, aux)`，`aux` 可含 `patch_mean`（若骨干支持）与 token 形状，
    供 `cls+token_mean` 之外的局部特征研究与日志使用。
    """
    backbone.eval()
    aux: dict[str, Any] = {}
    use_amp = bool(amp and amp.enabled and amp.dtype is not None and x.is_cuda)
    autocast_ctx: Any = (
        torch.autocast(device_type="cuda", dtype=amp.dtype, enabled=True)
        if (use_amp and amp is not None and amp.dtype is not None)
        else _NullContext()
    )
    with torch.inference_mode(), autocast_ctx:
        if output_tokens:
            try:
                prefix, patch = backbone.forward_tokens(x)
                aux["n_prefix_tokens"] = int(prefix.shape[1])
                aux["n_patch_tokens"] = int(patch.shape[1]) if patch is not None else 0
                if patch is not None:
                    aux["patch_mean"] = patch.mean(dim=1).float()
            except (AttributeError, ValueError):
                aux["tokens_unavailable"] = True
        pooled = backbone.forward_single(x)
    return pooled.float(), aux


class _NullContext:
    """无操作的上下文管理器（CPU 路径不套 autocast）。"""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> Literal[False]:
        return False


def extract_split_features_gpu(
    records: list[ManifestRecord],
    *,
    root: str | Path | None = None,
    backbone: IceTypeBackbone | None = None,
    image_size: int = 224,
    roi_size: int = 224,
    pad_value: int = 114,
    view_mode: ViewMode = "full",
    roi_map: dict[str, NormalizedRoi] | None = None,
    mask_mode: MaskMode = "none",
    exclude_noise_candidates: bool = True,
    extract_classical: bool = False,
    classical_cfg: ClassicalFeatureConfig | None = None,
    quality_thresholds: IceTypeQualityThresholds | None = None,
    limit: int | None = None,
    dcfg: DeviceConfig | None = None,
    output_tokens: bool = False,
    augment_group: str | None = None,
    augment_views: int = 1,
    augment_seed: int = 42,
) -> dict[str, Any]:
    """GPU/device-aware 版全图/ROI 特征抽取，输出结构与既有的
    `feature_extractor.extract_split_features` 完全一致（多一个 `device_stats` 键）。

    与 CPU 版的差异只有执行方式：设备移动、AMP、`inference_mode`、DataLoader 并行；
    数据集、视角语义、质量分计算与标签顺序全部复用同一实现。
    """
    cfg = dcfg or DeviceConfig()
    cfg.validate()
    amp = build_amp_policy(cfg.precision, cfg.device)
    loader, _ds = build_eval_loader(
        records,
        root=root,
        image_size=image_size,
        roi_size=roi_size,
        pad_value=pad_value,
        view_mode=view_mode,
        roi_map=roi_map,
        mask_mode=mask_mode,
        exclude_noise_candidates=exclude_noise_candidates,
        dcfg=cfg,
        # 质量分与传统特征都吃 BGR uint8，必须让数据集回传（与 CPU 路径一致）
        return_bgr=True,
        limit=limit,
    )

    on_gpu = backbone is not None
    if backbone is not None:
        backbone.eval()
        backbone.freeze_all()
        backbone.to(cfg.device)

    # 增强视图（只允许用于 train，调用方负责；这里再挡一次，防止 val/test 被增强污染）
    augmenter = None
    n_views = 0
    if augment_group and augment_group != "A0" and augment_views > 0:
        from grid_ice_vision.data.augment.ice_type_groups import (
            AugmentConfig,
            IceTypeAugmenter,
        )

        augmenter = IceTypeAugmenter(AugmentConfig(group=augment_group, seed=augment_seed))  # type: ignore[arg-type]
        n_views = max(1, int(augment_views))

    x_full_list: list[np.ndarray] = []
    x_roi_list: list[np.ndarray] = []
    x_cls_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    q_list: list[float] = []
    image_ids: list[str] = []
    monitor_ids: list[str] = []
    bureaus: list[str] = []
    years: list[str] = []
    resolutions: list[str] = []
    roi_avail_list: list[bool] = []

    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(cfg.device)
        torch.cuda.synchronize(cfg.device)

    t0 = time.perf_counter()
    tokens_seen = 0
    for raw_batch in loader:
        batch = move_batch(raw_batch, cfg.device) if on_gpu else raw_batch
        if backbone is not None:
            f_full, aux = forward_pooled(
                backbone, batch["image"], amp=amp, output_tokens=output_tokens
            )
            x_full_list.append(f_full.cpu().numpy().astype(np.float32))
            if "roi_image" in batch:
                f_roi, _ = forward_pooled(backbone, batch["roi_image"], amp=amp)
                x_roi_list.append(f_roi.cpu().numpy().astype(np.float32))
            if aux.get("n_patch_tokens"):
                tokens_seen = int(aux["n_patch_tokens"])

        # 质量分与传统特征始终在 CPU 上按原逻辑计算（与 CPU 路径逐位一致）
        for idx_b, img_bgr in enumerate(raw_batch["image_bgr"]):
            roi_bgr = raw_batch["roi_bgr"][idx_b] if "roi_bgr" in raw_batch else None
            q_bgr = raw_batch["quality_bgr"][idx_b] if "quality_bgr" in raw_batch else img_bgr
            q = evaluate_ice_type_quality(
                q_bgr, thresholds=quality_thresholds, roi_image_bgr=roi_bgr
            )
            q_list.append(q.q_image)
            if extract_classical:
                feat_c = extract_classical_features(img_bgr, cfg=classical_cfg)
                if roi_bgr is not None:
                    feat_r = extract_classical_features(roi_bgr, cfg=classical_cfg)
                    feat_c = np.concatenate([feat_c, feat_r]).astype(np.float32)
                x_cls_list.append(feat_c)

        y_list.append(raw_batch["label"].numpy().astype(np.int64))
        image_ids.extend(raw_batch["image_id"])
        monitor_ids.extend(raw_batch["monitor_id"])
        bureaus.extend(raw_batch["bureau"])
        years.extend(raw_batch["year"])
        resolutions.extend(raw_batch["resolution"])
        roi_avail_list.extend(raw_batch["roi_available"])

    # ---- 增强视图：对同一批训练图再抽 n_views 轮 ----
    # 这些行是**同一观测的额外视图**，不是新样本（计划 §8.1）。它们复用同一个
    # image_id 与标签，只多一个 `view_index>0` 标记；统计与 split 判定必须按
    # image_id 归并，且 view_index>0 的行只允许出现在 train 缓存里。
    view_indices: list[int] = [0] * len(image_ids)
    if augmenter is not None and n_views > 0 and backbone is not None:
        from grid_ice_vision.common import paths as _paths
        from grid_ice_vision.data.transforms.common import letterbox, load_image, to_chw
        from grid_ice_vision.features.ice_type.roi import (
            center_fallback_crop,
            crop_normalized_roi,
        )

        root_dir = Path(root) if root is not None else _paths.scut_root()
        by_id = {r.image_id: r for r in records}
        base_ids = list(image_ids)
        n_base = len(base_ids)
        base_y = np.concatenate(y_list, axis=0) if y_list else np.zeros(0, dtype=np.int64)
        base_q = list(q_list)
        base_mon = list(monitor_ids)
        base_bur = list(bureaus)
        base_yr = list(years)
        base_res = list(resolutions)
        base_roi = list(roi_avail_list)
        base_cls = [row for row in x_cls_list]
        all_y = [base_y]
        x_cls_list = []

        for view_i in range(1, n_views + 1):
            vt_full: list[np.ndarray] = []
            vt_roi_imgs: list[np.ndarray] = []
            for image_id in base_ids:
                rec = by_id[image_id]
                img = load_image(root_dir / rec.path)
                roi_obj = (roi_map or {}).get(rec.camera_id)
                vt_full.append(to_chw(letterbox(augmenter(img), image_size, pad_value=pad_value)))
                if view_mode in ("roi", "dual"):
                    crop = (
                        crop_normalized_roi(img, roi_obj)
                        if roi_obj is not None
                        else center_fallback_crop(img)
                    )
                    vt_roi_imgs.append(
                        to_chw(letterbox(augmenter(crop), roi_size, pad_value=pad_value))
                    )
            xb = torch.from_numpy(np.stack(vt_full)).to(cfg.device, non_blocking=True)
            f_full, _ = forward_pooled(backbone, xb, amp=amp)
            x_full_list.append(f_full.cpu().numpy().astype(np.float32))
            if vt_roi_imgs:
                xr = torch.from_numpy(np.stack(vt_roi_imgs)).to(cfg.device, non_blocking=True)
                f_roi, _ = forward_pooled(backbone, xr, amp=amp)
                x_roi_list.append(f_roi.cpu().numpy().astype(np.float32))
            # 标签与元数据整体复制（同一 image_id），质量分沿用原图（质检看原图语义）
            all_y.append(base_y)
            q_list.extend(base_q)
            monitor_ids.extend(base_mon)
            bureaus.extend(base_bur)
            years.extend(base_yr)
            resolutions.extend(base_res)
            roi_avail_list.extend(base_roi)
            image_ids.extend(base_ids)
            view_indices.extend([view_i] * n_base)
            if extract_classical and base_cls:
                x_cls_list.extend(base_cls)
            else:
                x_cls_list.extend([row for row in base_cls])
        if not extract_classical:
            x_cls_list = []
        y_list = all_y

    if cfg.device.startswith("cuda"):
        torch.cuda.synchronize(cfg.device)
        peak = torch.cuda.max_memory_allocated(cfg.device) / (1024**2)
        device_index = torch.device(cfg.device).index or 0
        device_name = torch.cuda.get_device_name(device_index)
    else:
        peak = 0.0
        device_name = platform.processor() or "cpu"
    elapsed_s = time.perf_counter() - t0
    n_images = max(len(image_ids), 1)

    out: dict[str, Any] = {
        "y": np.concatenate(y_list, axis=0),
        "view_index": np.asarray(view_indices, dtype=np.int16),
        "quality_scores": np.asarray(q_list, dtype=np.float32),
        "image_ids": np.asarray(image_ids),
        "monitor_ids": np.asarray(monitor_ids),
        "bureaus": np.asarray(bureaus),
        "years": np.asarray(years),
        "resolutions": np.asarray(resolutions),
        "roi_available": np.asarray(roi_avail_list, dtype=bool),
        "elapsed_s": round(elapsed_s, 3),
        "device_stats": {
            "device": cfg.device,
            "device_name": device_name,
            "amp_enabled": amp.enabled,
            "amp_dtype": str(amp.dtype).replace("torch.", "") if amp.dtype else None,
            "amp_reason": amp.reason,
            "peak_vram_MB": round(peak, 1),
            "batch_size": cfg.batch_size,
            "num_workers": cfg.num_workers,
            "n_patch_tokens": tokens_seen,
            "ms_per_image": round(elapsed_s * 1000.0 / n_images, 2),
        },
    }
    if x_full_list:
        out["X_full"] = np.concatenate(x_full_list, axis=0)
    if x_roi_list:
        out["X_roi"] = np.concatenate(x_roi_list, axis=0)
    if x_cls_list:
        out["X_classical"] = np.stack(x_cls_list, axis=0)
    return out


def smoke_test(
    backbone: IceTypeBackbone,
    *,
    device: str = "cuda",
    precision: PrecisionMode = "auto",
    image_size: int = 224,
    batch_size: int = 8,
    num_classes: int = 4,
) -> dict[str, Any]:
    """单 batch GPU smoke test：forward → backward → optimizer step。

    检查项（计划 §4.2）：loss 有限、梯度存在且有限、显存放得下、设备映射正确。
    失败一律抛错，不做静默降级。
    """
    amp = build_amp_policy(precision, device)
    backbone.to(device)
    backbone.freeze_all()
    backbone.train()
    head = nn.Linear(int(backbone.feature_dim), num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp.use_scaler and amp.dtype == torch.float16)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    y = torch.randint(0, num_classes, (batch_size,), device=device)

    use_amp = amp.enabled and amp.dtype is not None and device.startswith("cuda")
    t0 = time.perf_counter()
    with torch.autocast(
        device_type="cuda" if device.startswith("cuda") else "cpu", dtype=amp.dtype, enabled=use_amp
    ):
        feats = backbone.forward_single(x)
        logits = head(feats.float())
        loss = torch.nn.functional.cross_entropy(logits, y)
    if not torch.isfinite(loss):
        raise RuntimeError(f"smoke test loss 非有限值: {loss.item()}")
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        opt.step()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    head_grads = [p.grad for p in head.parameters() if p.grad is not None]
    if not head_grads:
        raise RuntimeError("smoke test 后分类头没有梯度")
    if not all(bool(torch.isfinite(g).all()) for g in head_grads):
        raise RuntimeError("smoke test 分类头梯度含 NaN/Inf")
    frozen_with_grad = [
        n for n, p in backbone.named_parameters() if p.requires_grad and p.grad is not None
    ]
    if frozen_with_grad:
        raise RuntimeError(f"冻结骨干仍有梯度: {frozen_with_grad[:5]}")

    peak = torch.cuda.max_memory_allocated(device) / (1024**2) if device.startswith("cuda") else 0.0
    device_index = torch.device(device).index or 0
    return {
        "ok": True,
        "device": device,
        "device_name": (
            torch.cuda.get_device_name(device_index) if device.startswith("cuda") else "cpu"
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "amp_enabled": amp.enabled,
        "amp_dtype": str(amp.dtype).replace("torch.", "") if amp.dtype else None,
        "amp_reason": amp.reason,
        "loss": round(float(loss.detach()), 6),
        "feature_dim": int(backbone.feature_dim),
        "batch_size": batch_size,
        "image_size": image_size,
        "peak_vram_MB": round(peak, 1),
        "step_ms": round(elapsed_ms, 2),
        "n_head_params": int(sum(p.numel() for p in head.parameters())),
    }


def build_cache_meta(
    *,
    backbone: IceTypeBackbone | None,
    extra: dict[str, Any],
    precision: PrecisionMode,
    device: str,
    image_size: int,
    output_tokens: bool,
) -> dict[str, Any]:
    """组装特征缓存 meta（计划 §4.3 要求的全部字段）。"""
    env = environment_fingerprint()
    meta: dict[str, Any] = {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "precision": precision,
        "device": device,
        "image_size": image_size,
        "output_tokens": output_tokens,
        "env": {
            "torch": env["torch"],
            "timm": env["timm"],
            "torchvision": env.get("torchvision"),
            "python": env["python"],
            "cuda": env["torch_cuda"],
        },
        **extra,
    }
    if backbone is not None:
        transform = check_transform_consistency(backbone, image_size)
        meta["transform"] = {
            "matches_imagenet": transform["matches_imagenet"],
            "official_mean": transform["official"].get("mean"),
            "official_std": transform["official"].get("std"),
            "used_mean": transform["used"]["mean"],
            "used_std": transform["used"]["std"],
            "note": transform["note"],
        }
        patch_size: list[int] | None = None
        with contextlib.suppress(Exception):
            body = backbone.body
            patch_size = [int(v) for v in body.patch_embed.patch_size]  # type: ignore[union-attr]
        meta["backbone_detail"] = {
            "name": backbone.spec.name,
            "family": "vit" if patch_size else "cnn",
            "feature_dim": int(backbone.feature_dim),
            "patch_size": patch_size,
            "pool": backbone.pool,
            "pretrained": bool(backbone.spec.pretrained),
            "n_prefix_tokens": int(getattr(backbone.body, "num_prefix_tokens", 0) or 0),
        }
    return meta


def cache_meta_problems(meta: dict[str, Any]) -> list[str]:
    """检查缓存 meta 的完整性；返回问题列表（空表示可接受）。

    旧缓存（P1 之前的 MobileNet 特征）没有 `cache_schema`，属于**合法旧产物**，
    由 `_meta_mismatches` 的缺省机制兼容；本函数只用于新写入前的自检。
    """
    problems: list[str] = []
    if not meta.get("cache_schema"):
        problems.append("缺少 cache_schema")
    if not meta.get("manifest_sha256"):
        problems.append("缺少 manifest_sha256")
    if meta.get("backbone") and not meta.get("backbone_detail"):
        problems.append("缺 backbone_detail")
    if meta.get("backbone_detail") and not meta.get("env"):
        problems.append("缺 env 版本信息")
    return problems


def json_safe(**kwargs: Any) -> str:
    """把 meta 序列化为可写入 NPZ 的字符串（不丢非 ASCII）。"""
    return json.dumps(kwargs, ensure_ascii=False)


def roi_map_from_config(cfg: dict[str, Any] | None) -> dict[str, NormalizedRoi]:
    """按配置读取 ROI 表（供脚本层调用；提取器本身不解析配置）。"""
    c = cfg or {}
    data_cfg = c.get("data", {}) or {}
    return load_monitor_roi_table(str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv")))
