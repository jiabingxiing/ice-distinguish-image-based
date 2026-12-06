"""纯 CPU 特征抽取与 NPZ 磁盘缓存（P1 手工特征 + P2 MobileNetV3-Small 576 维特征）。"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type import (
    IceTypeDataset,
    MaskMode,
    ViewMode,
    collate,
    load_monitor_roi_table,
)
from grid_ice_vision.data.manifest import ManifestRecord, assert_no_leakage, load_manifest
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


def configure_cpu_threads(max_threads: int = 8) -> int:
    """设置 CPU 线程预算，避免 DataLoader/MKL 过度抢占。"""
    n = min(os.cpu_count() or 4, max_threads)
    torch.set_num_threads(n)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    return n


def extract_split_features(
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
    batch_size: int = 16,
    num_workers: int = 0,
    exclude_noise_candidates: bool = True,
    extract_classical: bool = False,
    classical_cfg: ClassicalFeatureConfig | None = None,
    quality_thresholds: IceTypeQualityThresholds | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """抽取给定记录列表的全图/ROI CNN 特征（及可选传统手工特征）与评估元数据。"""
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
        return_bgr=True,
    )
    if len(ds) == 0:
        raise ValueError("待抽取特征的数据集为空")

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
    )

    if backbone is not None:
        backbone.eval()
        backbone.freeze_all()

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

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            if backbone is not None:
                f_full = backbone.forward_single(batch["image"]).cpu().numpy().astype(np.float32)
                x_full_list.append(f_full)
                if "roi_image" in batch:
                    f_roi = (
                        backbone.forward_single(batch["roi_image"]).cpu().numpy().astype(np.float32)
                    )
                    x_roi_list.append(f_roi)

            for idx_b, img_bgr in enumerate(batch["image_bgr"]):
                roi_bgr = batch["roi_bgr"][idx_b] if "roi_bgr" in batch else None
                # 背景抑制时质检看原图（数据集给出 `quality_bgr`），特征看屏蔽后的图
                q_bgr = batch["quality_bgr"][idx_b] if "quality_bgr" in batch else img_bgr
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

            y_list.append(batch["label"].numpy().astype(np.int64))
            image_ids.extend(batch["image_id"])
            monitor_ids.extend(batch["monitor_id"])
            bureaus.extend(batch["bureau"])
            years.extend(batch["year"])
            resolutions.extend(batch["resolution"])
            roi_avail_list.extend(batch["roi_available"])

    elapsed_s = time.perf_counter() - t0
    out: dict[str, Any] = {
        "y": np.concatenate(y_list, axis=0),
        "quality_scores": np.asarray(q_list, dtype=np.float32),
        "image_ids": np.asarray(image_ids),
        "monitor_ids": np.asarray(monitor_ids),
        "bureaus": np.asarray(bureaus),
        "years": np.asarray(years),
        "resolutions": np.asarray(resolutions),
        "roi_available": np.asarray(roi_avail_list, dtype=bool),
        "elapsed_s": round(elapsed_s, 3),
    }
    if x_full_list:
        out["X_full"] = np.concatenate(x_full_list, axis=0)
    if x_roi_list:
        out["X_roi"] = np.concatenate(x_roi_list, axis=0)
    if x_cls_list:
        out["X_classical"] = np.stack(x_cls_list, axis=0)
    return out


def save_feature_cache(out_path: str | Path, data: dict[str, Any], meta: dict[str, Any]) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    payload["extract_meta"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(p, **payload)
    return p


def load_feature_cache(npz_path: str | Path) -> dict[str, Any]:
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"特征缓存不存在: {p}")
    with np.load(p, allow_pickle=False) as z:
        out: dict[str, Any] = {k: z[k] for k in z.files if k != "extract_meta"}
        if "extract_meta" in z.files:
            out["meta"] = json.loads(str(z["extract_meta"].item()))
    return out


SPLITS: tuple[str, ...] = ("train", "val", "test")


def cache_stem(protocol: str, image_size: int, tag: str = "") -> str:
    """特征缓存文件名的主体：`scut_<协议>_<尺寸>[_<标签>]`，文件名是 `<主体>_<split>_features.npz`。

    `tag` 用来区分不同骨干或预处理得到的特征（如 `vits14_cls`），避免互相覆盖。
    """
    return f"scut_{protocol}_{image_size}{f'_{tag}' if tag else ''}"


def load_cached_protocol(
    protocol: str,
    *,
    manifest_path: str | Path,
    feature_dir: str | Path,
    image_size: int = 224,
    tag: str = "",
    splits: tuple[str, ...] = SPLITS,
) -> dict[str, dict[str, Any]]:
    """读取某协议各 split 的特征 NPZ，并把清单记录按 `image_id` 对齐（v2.2）。

    返回 `{split: {"X": float32 特征, "records": 对齐的清单记录, **NPZ 其余数组}}`。
    文件名由 `cache_stem()` 给出。没有 `tag` 且缺省文件不存在时，回退到 v1 的双视角缓存
    `scut_<协议>_<尺寸>_roi_<split>_features.npz`（Temporal 协议只有这一种缓存），
    同样取全图特征 `X_full`。特征缓存里的 `image_id` 必须全部能在清单里找到，否则报错：
    缓存与清单不配套时不能静默继续。
    """
    by_id = {r.image_id: r for r in load_manifest(manifest_path)}
    stem = cache_stem(protocol, image_size, tag)
    out: dict[str, dict[str, Any]] = {}
    for split in splits:
        path = Path(feature_dir) / f"{stem}_{split}_features.npz"
        legacy = Path(feature_dir) / f"scut_{protocol}_{image_size}_roi_{split}_features.npz"
        if not path.exists() and not tag and legacy.exists():
            path = legacy
        cache = load_feature_cache(path)
        ids = [str(v) for v in cache["image_ids"].tolist()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(
                f"{protocol}/{split}: 特征缓存里有 {len(missing)} 个 image_id 不在清单中，"
                "先重抽特征再评估"
            )
        out[split] = {
            **cache,
            "X": np.asarray(cache["X_full"], dtype=np.float32),
            "records": [by_id[i] for i in ids],
        }
    return out


def derive_protocol_cache(
    src_protocol: str,
    dst_protocol: str,
    *,
    src_manifest: str | Path,
    dst_manifest: str | Path,
    feature_dir: str | Path,
    image_size: int = 224,
    tag: str = "",
) -> dict[str, int]:
    """由一个协议的特征缓存派生另一个协议的缓存（v2.2 T22）。

    两个协议用的是同一批图，只是划分不同。特征只抽一次，这里按目标清单的 split
    重新分组落盘，省掉一半的抽取时间。源缓存的 `image_id` 集合必须与目标清单的
    有效记录完全一致，标签也必须逐图相同。
    """
    src = load_cached_protocol(
        src_protocol,
        manifest_path=src_manifest,
        feature_dir=feature_dir,
        image_size=image_size,
        tag=tag,
    )
    dst_records = [
        r
        for r in load_manifest(dst_manifest)
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
    ]
    if len(dst_records) != sum(len(v["records"]) for v in src.values()):
        raise ValueError(
            f"源缓存共 {sum(len(v['records']) for v in src.values())} 张，"
            f"目标清单有效记录 {len(dst_records)} 张，无法派生"
        )

    arrays = {
        key: np.concatenate([src[sp][key] for sp in SPLITS], axis=0)
        for key in src[SPLITS[0]]
        if isinstance(src[SPLITS[0]][key], np.ndarray)
    }
    src_ids = [str(v) for v in arrays["image_ids"].tolist()]
    src_label = {i: int(y) for i, y in zip(src_ids, arrays["y"].tolist(), strict=True)}
    row_of = {image_id: idx for idx, image_id in enumerate(src_ids)}
    missing = [r.image_id for r in dst_records if r.image_id not in row_of]
    if missing:
        raise ValueError(f"目标清单里有 {len(missing)} 张图不在源缓存中")
    bad = [
        r.image_id
        for r in dst_records
        if src_label[r.image_id] != ICE_TYPE_FOUR_CLASSES.index(str(r.labels["ice_type"]))
    ]
    if bad:
        raise ValueError(f"有 {len(bad)} 张图的冰型标签在两份清单里不一致")

    stem = cache_stem(dst_protocol, image_size, tag)
    counts: dict[str, int] = {}
    for split in SPLITS:
        rows = [row_of[r.image_id] for r in dst_records if r.split == split]
        payload = {key: value[rows] for key, value in arrays.items()}
        save_feature_cache(
            Path(feature_dir) / f"{stem}_{split}_features.npz",
            payload,
            {
                "split": split,
                "protocol": dst_protocol,
                "image_size": image_size,
                "backbone": (src[SPLITS[0]].get("meta") or {}).get("backbone"),
                "n_samples": len(rows),
                "derived_from": src_protocol,
            },
        )
        counts[split] = len(rows)
    return counts


def split_concatenated_cache(
    feature_dir: str | Path,
    *,
    protocol: str,
    image_size: int,
    src_tag: str,
    out_tags: tuple[str, str],
) -> dict[str, dict[str, int]]:
    """把 `pool="cls+token_mean"` 一次前向存下的拼接缓存拆成两套缓存（v2.2 T22）。

    前一半列是 CLS，后一半列是 patch 均值。拼接缓存保留不删，占用只有两倍单套大小。
    """
    src_stem = cache_stem(protocol, image_size, src_tag)
    out: dict[str, dict[str, int]] = {tag: {} for tag in out_tags}
    for split in SPLITS:
        cache = load_feature_cache(Path(feature_dir) / f"{src_stem}_{split}_features.npz")
        feats = np.asarray(cache["X_full"], dtype=np.float32)
        half = feats.shape[1] // 2
        meta = dict(cache.get("meta") or {})
        parts = (feats[:, :half], feats[:, half:])
        for tag, part, pool in zip(out_tags, parts, ("cls", "token_mean"), strict=True):
            save_feature_cache(
                Path(feature_dir) / f"{cache_stem(protocol, image_size, tag)}_{split}_features.npz",
                {**cache, "X_full": np.ascontiguousarray(part)},
                {**meta, "feature_tag": tag, "pool": pool, "split_from": src_tag},
            )
            out[tag][split] = int(part.shape[0])
    return out


def extract_and_cache_features(
    cfg: dict[str, Any],
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    use_roi: bool | None = None,
    extract_classical: bool = False,
    extract_cnn: bool = True,
    root: str | Path | None = None,
    limit_per_split: int | None = None,
) -> dict[str, Any]:
    """按配置从 manifest 抽取各 split 特征并落盘 NPZ 缓存。"""
    data_cfg = cfg.get("data", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}

    protocol = str(data_cfg.get("protocol", "monitor_holdout"))
    manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    manifest_path = Path(str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl")))
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path

    records = load_manifest(manifest_path)
    assert_no_leakage(records)

    image_size = int(data_cfg.get("image_size", 224))
    roi_size = int(data_cfg.get("roi_size", 224))
    pad_value = int(data_cfg.get("pad_value", 114))
    roi_enabled = bool(data_cfg.get("use_roi", False)) if use_roi is None else use_roi
    view_mode: ViewMode = "dual" if roi_enabled else "full"
    roi_map = load_monitor_roi_table(
        str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv"))
    )
    mask_mode: MaskMode = str(data_cfg.get("mask_mode", "none"))  # type: ignore[assignment]
    exclude_noise = bool(data_cfg.get("exclude_noise_candidates", True))
    batch_size = int(tr_cfg.get("batch_size", 16))
    num_workers = int(tr_cfg.get("num_workers", 0))
    threads = configure_cpu_threads(int(tr_cfg.get("cpu_threads", 8)))

    backbone: IceTypeBackbone | None = None
    backbone_name = str(model_cfg.get("backbone", "mobilenetv3_small_100"))
    pool = str(model_cfg.get("pool", "gap"))
    tag = str(data_cfg.get("feature_tag", "") or "")
    if extract_cnn:
        provider = str(model_cfg.get("provider", "timm"))
        pretrained = bool(model_cfg.get("pretrained", True))
        backbone = IceTypeBackbone(
            backbone_name,
            provider=provider,  # type: ignore[arg-type]
            pretrained=pretrained,
            allow_fallback=bool(model_cfg.get("allow_fallback", False)),
            pool=pool,  # type: ignore[arg-type]
            image_size=image_size if pool != "gap" else None,
        )
        backbone.freeze_all()

    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = paths.PROJ / feat_dir

    cls_cfg = ClassicalFeatureConfig.from_config(cfg)
    q_th = IceTypeQualityThresholds.from_config(cfg)

    prefix = cache_stem(protocol, image_size, tag)
    if roi_enabled:
        prefix += "_roi"
    man_label = (
        paths.rel_posix(manifest_path)
        if manifest_path.resolve().is_relative_to(paths.PROJ.resolve())
        else manifest_path.name
    )
    summary: dict[str, Any] = {
        "protocol": protocol,
        "manifest": man_label,
        "image_size": image_size,
        "roi_enabled": roi_enabled,
        "feature_tag": tag,
        "mask_mode": mask_mode,
        "threads": threads,
        "backbone": backbone.spec.name if backbone is not None else None,
        "pool": pool,
        "feature_dim": int(backbone.feature_dim) if backbone is not None else None,
        "classes": list(ICE_TYPE_FOUR_CLASSES),
        "splits": {},
    }

    for sp in splits:
        sp_recs = [r for r in records if r.split == sp]
        if not sp_recs:
            raise ValueError(f"split={sp!r} 为空")
        data = extract_split_features(
            sp_recs,
            root=root,
            backbone=backbone,
            image_size=image_size,
            roi_size=roi_size,
            pad_value=pad_value,
            view_mode=view_mode,
            roi_map=roi_map,
            mask_mode=mask_mode,
            batch_size=batch_size,
            num_workers=num_workers,
            exclude_noise_candidates=exclude_noise,
            extract_classical=extract_classical,
            classical_cfg=cls_cfg,
            quality_thresholds=q_th,
            limit=limit_per_split,
        )
        meta = {
            "split": sp,
            "protocol": protocol,
            "image_size": image_size,
            "roi_enabled": roi_enabled,
            "feature_tag": tag,
            "mask_mode": mask_mode,
            "n_masked": int(data["roi_available"].sum()) if mask_mode != "none" else 0,
            "backbone": backbone.spec.name if backbone is not None else None,
            "pool": pool,
            "n_samples": len(data["y"]),
            "elapsed_s": data["elapsed_s"],
        }
        out_npz = feat_dir / f"{prefix}_{sp}_features.npz"
        save_feature_cache(out_npz, data, meta)
        npz_label = (
            paths.rel_posix(out_npz)
            if out_npz.resolve().is_relative_to(paths.PROJ.resolve())
            else str(out_npz)
        )
        summary["splits"][sp] = {
            "path": npz_label,
            "n_samples": len(data["y"]),
            "elapsed_s": data["elapsed_s"],
            "ms_per_image": round(data["elapsed_s"] * 1000.0 / max(len(data["y"]), 1), 2),
        }

    return summary
