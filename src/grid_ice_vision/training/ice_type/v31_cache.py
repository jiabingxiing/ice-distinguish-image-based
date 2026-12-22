"""V3.1 特征缓存：多层 CLS / Patch / Register token 与可选纹理（PLAN V3.1 §6.4、§17）。

缓存键必须包含：manifest 哈希、split、view/ROI、分辨率、预处理、backbone 权重、
token layer、readout 源、增强组/seed、纹理配置、代码版本。这里把这些全部写进
`extract_meta`，并按 (protocol, view, image_size, backbone_tag, variant) 组织文件名。

模块边界：本模块属于 training/，可读写文件；features/ 模块保持纯计算。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.data.datasets.ice_type_v31 import (
    VIEW_SPECS,
    IceTypeV31Dataset,
    collate_v31,
)
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.quality import evaluate_ice_type_quality
from grid_ice_vision.features.ice_type.texture import (
    GlcmConfig,
    LbpConfig,
    texture_feature_names,
)
from grid_ice_vision.features.ice_type.tokens import forward_multilayer_tokens, inspect_token_layout
from grid_ice_vision.training.ice_type.gpu_extractor import DeviceConfig, build_amp_policy

CACHE_SCHEMA = "v3.1-token-v1"
FEATURE_DIR = paths.PROJ / "artifacts" / "features_v31"
LOG_DIR = paths.PROJ / "artifacts" / "logs" / "v31"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=paths.PROJ,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def weight_hash(backbone_name: str) -> dict[str, str]:
    """在 HF 缓存中定位预训练权重并返回 SHA-256（找不到时明确记录 not_found）。"""
    import hashlib

    hub = Path(os.environ.get("HF_HOME", paths.PROJ / "artifacts" / "hf-cache")) / "hub"
    repo_dir = hub / f"models--timm--{backbone_name}"
    out = {"repo": f"timm/{backbone_name}", "sha256": "", "file": "", "source": "timm pretrained"}
    if not repo_dir.exists():
        out["sha256"] = "not_found"
        return out
    candidates: list[Path] = []
    for snap in (repo_dir / "snapshots").glob("*"):
        for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"):
            p = snap / name
            if p.exists():
                candidates.append(p)
    if not candidates:
        out["sha256"] = "not_found"
        return out
    p = sorted(candidates)[0]
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out["sha256"] = h.hexdigest()
    out["file"] = p.name
    return out


def cache_path(
    *,
    protocol: str,
    view: str,
    image_size: int,
    backbone_tag: str,
    variant: str = "",
    split: str = "train",
) -> Path:
    stem = f"v31_{protocol}_{view}_{image_size}_{backbone_tag}"
    if variant:
        stem += f"_{variant}"
    return FEATURE_DIR / f"{stem}_{split}.npz"


def save_cache(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    payload: dict[str, Any] = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
    payload["extract_meta"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    np.savez(tmp, **payload)
    os.replace(tmp, path)
    return path


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"V3.1 特征缓存不存在: {path}")
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {k: z[k] for k in z.files if k != "extract_meta"}
        if "extract_meta" in z.files:
            out["meta"] = json.loads(str(z["extract_meta"].item()))
    return out


@dataclass
class ExtractConfig:
    protocol: str = "monitor_holdout"
    view: str = "R1"
    image_size: int = 224
    layers: tuple[int, ...] = (3, 6, 9, 12)
    backbone: str = "vit_small_patch16_dinov3.lvd1689m"
    backbone_tag: str = "dinov3s16"
    include_patch: bool = True
    train_augment: str = "A0"
    augment_seed: int = 42
    texture: str = "none"  # none | glcm | lbp | glcm+lbp | glcm_bitex | glcm_scale
    batch_size: int = 64
    num_workers: int = 8
    device: str = "cuda:2"
    precision: str = "bf16"


def texture_config_from_name(name: str) -> tuple[tuple[str, ...], GlcmConfig, LbpConfig] | None:
    if name == "none":
        return None
    if name == "glcm":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=64,
            window_size=7,
            mode="global",
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "glcm_bitex":
        # 论文参照：128 级、7×7 局部窗口、0/45/90 三方向、七统计量
        glcm = GlcmConfig(
            distances=(1,), angles=(0.0, 45.0, 90.0), levels=128, window_size=7, mode="windowed"
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "glcm_scale":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=64,
            window_size=31,
            mode="windowed",
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "glcm_l16":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=16,
            window_size=7,
            mode="global",
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "glcm_l32":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=32,
            window_size=7,
            mode="global",
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "glcm_w15":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=64,
            window_size=15,
            mode="windowed",
        )
        return ("glcm",), glcm, LbpConfig()
    if name == "lbp":
        return ("lbp",), GlcmConfig(), LbpConfig(radius=1, points=8)
    if name == "lbp16":
        return ("lbp",), GlcmConfig(), LbpConfig(radius=2, points=16)
    if name == "glcm+lbp":
        glcm = GlcmConfig(
            distances=(1, 2, 4),
            angles=(0.0, 45.0, 90.0, 135.0),
            levels=64,
            window_size=7,
            mode="global",
        )
        return ("glcm", "lbp"), glcm, LbpConfig()
    raise ValueError(f"未知 texture={name!r}")


def _texture_meta(name: str) -> dict[str, Any]:
    """texture 配置的 JSON 元数据（含 feature_names）；name 必须非 none。"""
    tc = texture_config_from_name(name)
    if tc is None:
        raise ValueError("texture=none 没有 texture_config")
    include, glcm, lbp = tc
    return {
        "name": name,
        "glcm": vars(glcm),
        "lbp": vars(lbp),
        "feature_names": texture_feature_names(glcm=glcm, lbp=lbp, include=include),
    }


def _texture_for_bgr(
    bgr: np.ndarray, name: str, *, fast_glcm: bool = True
) -> tuple[np.ndarray, list[str]]:
    cfg = texture_config_from_name(name)
    if cfg is None:
        raise ValueError("texture=none 不应调用 _texture_for_bgr")
    include, glcm, lbp = cfg
    parts: list[np.ndarray] = []
    names: list[str] = []
    if "glcm" in include:
        if fast_glcm and glcm.mode == "windowed":
            from grid_ice_vision.features.ice_type.texture import extract_glcm_features_fast

            parts.append(extract_glcm_features_fast(bgr, glcm))
        else:
            from grid_ice_vision.features.ice_type.texture import extract_glcm_features

            parts.append(extract_glcm_features(bgr, glcm))
        names.extend(glcm.names())
    if "lbp" in include:
        from grid_ice_vision.features.ice_type.texture import extract_lbp_features

        parts.append(extract_lbp_features(bgr, lbp))
        names.extend(f"lbp_u{i}" for i in range(lbp.feature_dim))
    return np.concatenate(parts).astype(np.float32), names


def extract_texture_split(
    records: list[ManifestRecord],
    *,
    view: str,
    roi_map: dict[str, Any] | None,
    texture: str,
    train_augment: str,
    augment_seed: int,
    workers: int = 32,
) -> tuple[np.ndarray, list[str]]:
    """并行抽取与视觉同 view、同增强的纹理向量（线程池，逐图独立 RNG）。

    对每个样本用 `(augment_seed, index)` 派生独立增强器，保证并行下与串行同结果；
    A0 不做增强。纹理与视觉使用同一增强后的 BGR 视图（计划 §12.3）。
    """
    from concurrent.futures import ThreadPoolExecutor

    from grid_ice_vision.data.datasets.ice_type_v31 import resolve_view_crops
    from grid_ice_vision.data.transforms.common import load_image
    from grid_ice_vision.features.ice_type.augment_v31 import BitexAugConfig, BitexAugmenter

    root = paths.scut_root()
    cfg = texture_config_from_name(texture)
    if cfg is None:
        raise ValueError("texture=none 不应调用 extract_texture_split")

    def one(item: tuple[int, ManifestRecord]) -> np.ndarray:
        idx, r = item
        img = load_image(paths.native_path(root) / r.path)
        roi = (roi_map or {}).get(r.camera_id)
        crops = resolve_view_crops(img, roi, view)
        # 取第一个视图键（dual 纹理按 ROI 取：P4 的纹理分支与 R1 对齐）
        key = next(iter(crops))
        bgr = crops[key]
        if train_augment != "A0":
            aug = BitexAugmenter(
                BitexAugConfig(group=train_augment, seed=augment_seed + idx)  # type: ignore[arg-type]
            )
            bgr = aug(bgr)
        vec, _names = _texture_for_bgr(bgr, texture)
        return vec

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        vecs = list(ex.map(one, list(enumerate(records))))
    include, glcm_cfg, lbp_cfg = cfg
    names = texture_feature_names(glcm=glcm_cfg, lbp=lbp_cfg, include=include)
    return np.stack(vecs).astype(np.float32), names


def extract_split(
    records: list[ManifestRecord],
    cfg: ExtractConfig,
    *,
    manifest_sha256: str,
    split: str,
    roi_map: dict[str, Any] | None,
    train: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """抽取一个 split 的多层 token（及可选纹理）并返回 (data, meta)。"""
    configure_hf_mirror()
    configure_torch_cache()
    if cfg.view not in VIEW_SPECS:
        raise ValueError(f"未知 view={cfg.view}")
    backbone = IceTypeBackbone(
        cfg.backbone, pretrained=True, allow_fallback=False, pool="cls", image_size=cfg.image_size
    )
    backbone.eval()
    backbone.freeze_all()
    backbone.to(cfg.device)
    layout = inspect_token_layout(backbone, cfg.image_size)
    layers = list(cfg.layers)
    dcfg = DeviceConfig(
        device=cfg.device,
        precision=cfg.precision,  # type: ignore[arg-type]
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    amp = build_amp_policy(dcfg.precision, dcfg.device)
    ds = IceTypeV31Dataset(
        records,
        view=cfg.view,
        image_size=cfg.image_size,
        roi_map=roi_map or {},
        train=train and cfg.train_augment != "A0",
        augment_group=cfg.train_augment,
        augment_seed=cfg.augment_seed,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_v31,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    n = len(ds)
    c = layout.embed_dim
    cls_list: list[np.ndarray] = []
    pm_list: list[np.ndarray] = []
    reg_list: list[np.ndarray] = []
    patch_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    q_list: list[float] = []
    ids: list[str] = []
    cams: list[str] = []
    years: list[str] = []
    res_list: list[str] = []
    roi_avail: list[bool] = []
    t0 = time.perf_counter()
    use_amp = amp.enabled and amp.dtype is not None
    pre_tex: np.ndarray | None = None
    if cfg.texture != "none":
        pre_tex, _ = extract_texture_split(
            ds.records,
            view=cfg.view,
            roi_map=roi_map,
            texture=cfg.texture,
            train_augment=cfg.train_augment if train else "A0",
            augment_seed=cfg.augment_seed,
            workers=max(8, cfg.num_workers * 4),
        )
    for batch in loader:
        # 每个样本可能有多个视图（dual）；这里要求单视图，dual 由两个缓存组合
        if len(batch["views"]) != 1:
            raise ValueError("extract_split 只接受单视图；dual 用 R0 + R1 两个缓存组合")
        x = batch["views"][0].to(cfg.device, non_blocking=True)
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=amp.dtype, enabled=use_amp),
        ):
            tok = forward_multilayer_tokens(backbone, x, layers, image_size=cfg.image_size)
        cls_list.append(tok["cls"].float().cpu().numpy().astype(np.float16))
        pm_list.append(tok["patch_mean"].float().cpu().numpy().astype(np.float16))
        if "register_mean" in tok:
            reg_list.append(tok["register_mean"].float().cpu().numpy().astype(np.float16))
        if cfg.include_patch:
            patch_list.append(tok["patch"].float().cpu().numpy().astype(np.float16))
        for bgr_views in batch["bgr_views"]:
            q = evaluate_ice_type_quality(bgr_views[0])
            q_list.append(float(q.q_image))
        y_list.append(batch["label"].numpy().astype(np.int64))
        ids.extend(batch["image_id"])
        cams.extend(batch["monitor_id"])
        years.extend(batch["year"])
        res_list.extend(batch["resolution"])
        roi_avail.extend(batch["roi_available"])
    data: dict[str, Any] = {
        "y": np.concatenate(y_list),
        "image_ids": np.asarray(ids),
        "monitor_ids": np.asarray(cams),
        "years": np.asarray(years),
        "resolutions": np.asarray(res_list),
        "quality_scores": np.asarray(q_list, dtype=np.float32),
        "roi_available": np.asarray(roi_avail, dtype=bool),
        "cls": np.concatenate(cls_list, axis=0),
        "patch_mean": np.concatenate(pm_list, axis=0),
        "layers": np.asarray(layers, dtype=np.int64),
        "patch_grid": np.asarray(layout.patch_grid, dtype=np.int64),
    }
    if reg_list:
        data["register_mean"] = np.concatenate(reg_list, axis=0)
    if patch_list:
        data["patch"] = np.concatenate(patch_list, axis=0)
    if pre_tex is not None:
        data["X_texture"] = pre_tex
    meta: dict[str, Any] = {
        "cache_schema": CACHE_SCHEMA,
        "protocol": cfg.protocol,
        "split": split,
        "view": cfg.view,
        "view_mode": VIEW_SPECS[cfg.view].mode,
        "roi_expand": VIEW_SPECS[cfg.view].expand,
        "roi_source": "configs/data/monitor_roi_v1.csv (structural saliency, not manual box)",
        "image_size": cfg.image_size,
        "pad_value": 114,
        "resize": "letterbox preserve aspect, INTER_LINEAR",
        "normalize": "ImageNet mean/std after BGR->RGB",
        "backbone": cfg.backbone,
        "backbone_tag": cfg.backbone_tag,
        "weight": weight_hash(cfg.backbone),
        "layers_1based": layers,
        "layers_0based": [int(v) - 1 for v in layers],
        "token_norm": "timm forward_intermediates norm=True (final LayerNorm per selected layer)",
        "n_prefix_tokens": layout.n_prefix,
        "n_cls": layout.n_cls,
        "n_register": layout.n_register,
        "patch_grid": list(layout.patch_grid),
        "patch_size": list(layout.patch_size),
        "embed_dim": c,
        "n_samples": int(n),
        "manifest_sha256": manifest_sha256,
        "train_augment": cfg.train_augment if train else "A0",
        "augment_seed": cfg.augment_seed if train else None,
        "include_patch": cfg.include_patch,
        "storage": "cls/patch_mean/register_mean per selected layer"
        + (" + patch tokens" if cfg.include_patch else ""),
        "texture": cfg.texture,
        "texture_config": _texture_meta(cfg.texture) if cfg.texture != "none" else None,
        "code_commit": git_commit(),
        "precision": cfg.precision,
        "device": cfg.device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    # tuples -> list for JSON
    if meta["texture_config"]:
        for k in ("glcm", "lbp"):
            if meta["texture_config"][k] is not None:
                for kk, vv in list(meta["texture_config"][k].items()):
                    if isinstance(vv, tuple):
                        meta["texture_config"][k][kk] = list(vv)
    return data, meta


def extract_protocol(
    cfg: ExtractConfig,
    *,
    records: list[ManifestRecord],
    manifest_sha256: str,
    roi_map: dict[str, Any] | None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    variant: str = "",
    out_paths: dict[str, Path] | None = None,
) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for split in splits:
        recs = [r for r in records if r.split == split]
        train = split == "train"
        path = cache_path(
            protocol=cfg.protocol,
            view=cfg.view,
            image_size=cfg.image_size,
            backbone_tag=cfg.backbone_tag,
            variant=variant,
            split=split,
        )
        data, meta = extract_split(
            recs, cfg, manifest_sha256=manifest_sha256, split=split, roi_map=roi_map, train=train
        )
        save_cache(path, data, meta)
        out[split] = path
        print(
            f"[v31 extract] {cfg.protocol} {cfg.view} {cfg.image_size} {cfg.backbone_tag} "
            f"{variant} {split}: n={len(recs)} -> {path.name} ({meta['elapsed_s']}s)",
            flush=True,
        )
    return out
