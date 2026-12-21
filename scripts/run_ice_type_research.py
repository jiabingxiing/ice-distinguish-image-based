"""覆冰类型研究链路的 GPU 特征抽取与融合头训练入口（PLAN_ICE_TYPE_RESEARCH_V1 P1/P2/P4）。

与既有脚本的分工：
- `scripts/extract_ice_type_features.py`：CPU/sklearn 基线路径，产物格式不变；
- 本脚本：device-aware 抽取（含纹理分支）与 torch 融合头训练，产物写
  `artifacts/ice_type/research_v1/<experiment_id>/`。

用法示例：
    # GPU 冻结特征（ROI 视角，DINOv3 ViT-S/16）
    uv run python scripts/run_ice_type_research.py extract \\
        --config configs/train/ice_type_gpu.yaml --feature-tag dinov3_vits16_roi

    # 训练融合头（先视觉单分支）
    uv run python scripts/run_ice_type_research.py train \\
        --config configs/train/ice_type_gpu.yaml --exp-id F0_visual \\
        --fusion none --device cuda:3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache, load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.datasets.ice_type import load_monitor_roi_table
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.texture import (
    GlcmConfig,
    LbpConfig,
    extract_texture_vector,
)
from grid_ice_vision.training.ice_type.feature_extractor import (
    cache_stem,
    load_feature_cache,
    save_feature_cache,
)
from grid_ice_vision.training.ice_type.gpu_extractor import (
    DeviceConfig,
    build_cache_meta,
    extract_split_features_gpu,
    smoke_test,
)
from grid_ice_vision.training.ice_type.gpu_train import GpuTrainConfig, train_head


def _resolve(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else paths.PROJ / q


def _manifest_for(cfg: dict[str, Any]) -> Path:
    data_cfg = cfg.get("data", {}) or {}
    key = (
        "temporal_manifest"
        if str(data_cfg.get("protocol", "monitor_holdout")) == "temporal_holdout"
        else "manifest"
    )
    return _resolve(data_cfg.get(key, "data/manifests/scut_ice_type_v1.jsonl"))


def _feature_dir(cfg: dict[str, Any]) -> Path:
    return _resolve((cfg.get("training", {}) or {}).get("feature_dir", "artifacts/features"))


def _split_records(cfg: dict[str, Any], split: str) -> list[Any]:
    records = load_manifest(_manifest_for(cfg))
    exclude = bool((cfg.get("data", {}) or {}).get("exclude_noise_candidates", True))
    out = []
    for r in records:
        if r.split != split:
            continue
        if exclude and bool(r.labels.get("noise_candidate", False)):
            continue
        if str(r.labels.get("ice_type")) not in ICE_TYPE_FOUR_CLASSES:
            continue
        out.append(r)
    return out


# --------------------------------------------------------------------------- extract
def cmd_extract(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    data_cfg = cfg.get("data", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    texture_cfg = cfg.get("texture", {}) or {}
    dcfg = DeviceConfig.from_config(cfg)
    if args.device:
        dcfg = DeviceConfig(
            device=args.device,
            precision=dcfg.precision,
            batch_size=args.batch_size or dcfg.batch_size,
            num_workers=dcfg.num_workers,
            pin_memory=dcfg.pin_memory,
            persistent_workers=dcfg.persistent_workers,
            prefetch_factor=dcfg.prefetch_factor,
        )
    if args.batch_size:
        dcfg = DeviceConfig(
            device=dcfg.device,
            precision=dcfg.precision,
            batch_size=args.batch_size,
            num_workers=dcfg.num_workers,
            pin_memory=dcfg.pin_memory,
            persistent_workers=dcfg.persistent_workers,
            prefetch_factor=dcfg.prefetch_factor,
        )
    dcfg.validate()

    protocol = str(data_cfg.get("protocol", "monitor_holdout"))
    image_size = int(data_cfg.get("image_size", 224))
    roi_size = int(data_cfg.get("roi_size", 224))
    pad_value = int(data_cfg.get("pad_value", 114))
    use_roi = bool(data_cfg.get("use_roi", True))
    view_mode = str(data_cfg.get("view_mode", "roi" if use_roi else "full"))
    mask_mode = str(data_cfg.get("mask_mode", "none"))
    backbone_name = str(model_cfg.get("backbone", "vit_small_patch16_dinov3.lvd1689m"))
    pool = str(model_cfg.get("pool", "cls+token_mean"))
    tag = str(args.feature_tag if args.feature_tag is not None else data_cfg.get("feature_tag", ""))
    if not tag:
        print("[extract] 研究链路必须给 --feature-tag，避免覆盖默认缓存", file=sys.stderr)
        return 2

    manifest_path = _manifest_for(cfg)
    records = load_manifest(manifest_path)
    assert_no_leakage(records)
    roi_map = load_monitor_roi_table(
        str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv"))
    )

    backbone = IceTypeBackbone(
        backbone_name,
        provider=str(model_cfg.get("provider", "timm")),  # type: ignore[arg-type]
        pretrained=bool(model_cfg.get("pretrained", True)),
        allow_fallback=False,
        pool=pool,  # type: ignore[arg-type]
        image_size=int(args.image_size or image_size) if pool != "gap" else None,
    )
    backbone.freeze_all()

    used_size = int(args.image_size or image_size)
    if args.smoke:
        smoke = smoke_test(
            backbone, device=dcfg.device, precision=dcfg.precision, image_size=used_size
        )
        print("[extract] smoke:", json.dumps(smoke, ensure_ascii=False), flush=True)

    feat_dir = _feature_dir(cfg)
    stem = cache_stem(protocol, used_size, tag) + ("_roi" if use_roi else "")
    do_texture = bool(texture_cfg.get("enabled", False)) or args.texture
    include = (
        tuple(str(v) for v in texture_cfg.get("method", "glcm").split("+")) if do_texture else ()
    )

    summary: dict[str, Any] = {
        "protocol": protocol,
        "image_size": used_size,
        "roi_enabled": use_roi,
        "view_mode": view_mode,
        "mask_mode": mask_mode,
        "feature_tag": tag,
        "backbone": backbone.spec.name,
        "pool": pool,
        "device": dcfg.device,
        "precision": dcfg.precision,
        "texture": {"enabled": do_texture, "include": list(include)},
        "manifest_sha256": sha256_file(manifest_path),
        "splits": {},
    }

    t0 = time.perf_counter()
    for split in ("train", "val", "test"):
        recs = _split_records(cfg, split)
        if not recs:
            raise ValueError(f"split={split} 为空")
        out_npz = feat_dir / f"{stem}_{split}_features.npz"
        # 增强只作用于 train；val/test 永远走确定性流程（计划 §8.1）
        use_aug = bool(args.augment and args.augment != "A0" and split == "train")
        views = int(args.augment_views) if use_aug else 0
        data = extract_split_features_gpu(
            recs,
            backbone=backbone,
            image_size=used_size,
            roi_size=int(args.image_size or roi_size),
            pad_value=pad_value,
            view_mode=view_mode,  # type: ignore[arg-type]
            roi_map=roi_map,
            mask_mode=mask_mode,  # type: ignore[arg-type]
            exclude_noise_candidates=False,  # 已在 _split_records 过滤
            dcfg=dcfg,
            output_tokens=bool(model_cfg.get("output_tokens", False)),
            augment_group=str(args.augment) if views > 0 else None,
            augment_views=views,
            augment_seed=int((cfg.get("augment", {}) or {}).get("seed", 42)),
        )
        if views > 0:
            note = (
                f"{views} 个增强视图（组 {args.augment}）已并入训练特征；"
                "视图不是独立观测，样本数仍按原图计"
            )
            print(f"[extract] train: {note}", flush=True)
        if do_texture:
            tex = _extract_texture_for_records(
                recs, data, cfg, include=include, use_roi=use_roi, roi_map=roi_map
            )
            if tex is not None:
                data["X_texture"] = tex
        meta = build_cache_meta(
            backbone=backbone,
            extra={
                "split": split,
                "protocol": protocol,
                "roi_enabled": use_roi,
                "view_mode": view_mode,
                "mask_mode": mask_mode,
                "feature_tag": tag,
                "backbone": backbone.spec.name,
                "pool": pool,
                "manifest_sha256": sha256_file(manifest_path),
                "n_samples": len(data["y"]),
                "n_loaded": len(data["y"]),
                "n_selected": len(recs),
                "n_missing": len(recs) - len(data["y"]),
                "partial": len(data["y"]) != len(recs),
                "texture_enabled": do_texture,
                "augment_group": str(args.augment) if use_aug else "A0",
                "augment_views": int(views),
                "texture_include": list(include),
                "feature_dim": int(data["X_full"].shape[1]),
                "texture_dim": int(data["X_texture"].shape[1]) if "X_texture" in data else 0,
                "elapsed_s": data["elapsed_s"],
                "device_stats": data["device_stats"],
            },
            precision=dcfg.precision,
            device=dcfg.device,
            image_size=used_size,
            output_tokens=bool(model_cfg.get("output_tokens", False)),
        )
        save_feature_cache(out_npz, data, meta)
        summary["splits"][split] = {
            "path": out_npz.as_posix(),
            "n_samples": len(data["y"]),
            "feature_dim": int(data["X_full"].shape[1]),
            "texture_dim": int(data["X_texture"].shape[1]) if "X_texture" in data else 0,
            "elapsed_s": data["elapsed_s"],
            "device_stats": data["device_stats"],
        }
        print(
            f"[extract] {split}: n={len(data['y'])} dim={data['X_full'].shape[1]} "
            f"{data['device_stats']['ms_per_image']} ms/img -> {out_npz.name}",
            flush=True,
        )

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json = Path(args.out or (paths.PROJ / "artifacts/reports" / f"ice_type_extract_{tag}.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _extract_texture_for_records(
    recs: list[Any],
    data: dict[str, Any],
    cfg: dict[str, Any],
    *,
    include: tuple[str, ...],
    use_roi: bool,
    roi_map: dict[str, Any],
    workers: int = 16,
) -> Any:
    """按 `data["image_ids"]` 的顺序抽取纹理特征（主实验只在有效 ROI 内计算）。

    GLCM/LBP 在 CPU 上算，单图约 20–40 ms，7k 张串行要 4 分钟；这里用线程池并行读图 +
    计算（OpenCV 与 numpy 在计算密集段会释放 GIL）。ROI 缺失时回退中心裁切并**记录**，
    不静默用全图替代（计划 §5.3）。
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from grid_ice_vision.data.transforms.common import load_image
    from grid_ice_vision.features.ice_type.roi import center_fallback_crop, crop_normalized_roi

    texture_cfg = cfg.get("texture", {}) or {}
    glcm = GlcmConfig.from_config(cfg)
    lbp = LbpConfig.from_config(cfg)
    roi_only = bool(texture_cfg.get("roi_only", True))
    root = paths.scut_root()
    by_id = {r.image_id: r for r in recs}
    ids = [str(v) for v in np.asarray(data["image_ids"]).tolist()]
    use = include or ("glcm",)
    n_fallback = 0

    def one(image_id: str) -> np.ndarray:
        nonlocal n_fallback
        rec = by_id[image_id]
        img = load_image(root / rec.path)
        roi = roi_map.get(rec.camera_id)
        if roi_only:
            if roi is not None:
                crop = crop_normalized_roi(img, roi)
            else:
                crop = center_fallback_crop(img)
                n_fallback += 1
        else:
            crop = img
        if crop.size == 0:
            crop = img
            n_fallback += 1
        return extract_texture_vector(crop, glcm=glcm, lbp=lbp, include=use)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        vecs = list(ex.map(one, ids))
    if n_fallback:
        print(f"[texture] {n_fallback} 张 ROI 不可用，已回退中心裁切并记录", flush=True)
    data["texture_roi_fallback"] = np.int64(n_fallback)
    return np.stack(vecs).astype(np.float32)


# ----------------------------------------------------------------------------- train
def _load_split(
    cfg: dict[str, Any], tag: str, split: str, *, use_roi: bool, size: int
) -> dict[str, Any]:
    feat_dir = _feature_dir(cfg)
    stem = cache_stem(
        str((cfg.get("data", {}) or {}).get("protocol", "monitor_holdout")), size, tag
    )
    if use_roi:
        stem += "_roi"
    return load_feature_cache(feat_dir / f"{stem}_{split}_features.npz")


def cmd_train(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    import numpy as np

    data_cfg = cfg.get("data", {}) or {}
    size = int(data_cfg.get("image_size", 224))
    use_roi = bool(data_cfg.get("use_roi", True))
    tag = str(args.feature_tag if args.feature_tag is not None else data_cfg.get("feature_tag", ""))
    if not tag:
        print("[train] 必须给 --feature-tag 指明用哪套缓存", file=sys.stderr)
        return 2

    dcfg = DeviceConfig.from_config(cfg)
    if args.device:
        dcfg = DeviceConfig(
            device=args.device,
            precision=dcfg.precision,
            batch_size=args.batch_size or dcfg.batch_size,
            num_workers=dcfg.num_workers,
            pin_memory=dcfg.pin_memory,
            persistent_workers=dcfg.persistent_workers,
            prefetch_factor=dcfg.prefetch_factor,
        )
    dcfg.validate()

    tr = _load_split(cfg, tag, "train", use_roi=use_roi, size=size)
    va = _load_split(cfg, tag, "val", use_roi=use_roi, size=size)
    X_tr = np.asarray(tr["X_full"], dtype=np.float32)
    y_tr = np.asarray(tr["y"], dtype=np.int64)
    X_va = np.asarray(va["X_full"], dtype=np.float32)
    y_va = np.asarray(va["y"], dtype=np.int64)
    q_tr = np.asarray(tr["quality_scores"], dtype=np.float32)
    q_va = np.asarray(va["quality_scores"], dtype=np.float32)
    visual_dim = int(X_tr.shape[1])

    use_texture = bool(args.texture) or "X_texture" in tr
    texture_dim = 0
    if use_texture:
        if "X_texture" not in tr or "X_texture" not in va:
            print("[train] 缓存里没有 X_texture；先带 --texture 抽取", file=sys.stderr)
            return 2
        Tex_tr = np.asarray(tr["X_texture"], dtype=np.float32)
        Tex_va = np.asarray(va["X_texture"], dtype=np.float32)
        # 标准化统计量只用 train 拟合
        mu = Tex_tr.mean(axis=0, keepdims=True)
        sd = Tex_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr = np.hstack([X_tr, (Tex_tr - mu) / sd]).astype(np.float32)
        X_va = np.hstack([X_va, (Tex_va - mu) / sd]).astype(np.float32)
        texture_dim = int(Tex_tr.shape[1])
        cfg.setdefault("texture", {})["scaler_mean"] = mu.ravel().tolist()
        cfg.setdefault("texture", {})["scaler_std"] = sd.ravel().tolist()
        # 训练用的纹理标准化统计量必须落盘：评估端若用 test 自己的统计量重算，
        # 就是隐蔽的泄漏/口径不一致。写进模型配置与 metrics 均可读。
        texture_scaler = {
            "mean": [float(v) for v in mu.ravel()],
            "std": [float(v) for v in sd.ravel()],
            "n_features": int(Tex_tr.shape[1]),
            "fit_on": "train",
        }
        cfg["texture"]["scaler"] = texture_scaler

    tcfg = GpuTrainConfig.from_config(cfg)
    if args.fusion:
        tcfg = GpuTrainConfig(
            epochs=int(args.epochs or tcfg.epochs),
            head_lr=tcfg.head_lr,
            weight_decay=tcfg.weight_decay,
            dropout=tcfg.dropout,
            label_smoothing=tcfg.label_smoothing,
            early_stopping_patience=int(args.patience or tcfg.early_stopping_patience),
            grad_clip_norm=tcfg.grad_clip_norm,
            grad_accum_steps=tcfg.grad_accum_steps,
            batch_size=int(args.batch_size or tcfg.batch_size),
            eval_batch_size=tcfg.eval_batch_size,
            seed=int(args.seed or tcfg.seed),
            fusion=args.fusion,
            hidden=int(args.hidden or tcfg.hidden),
            proj_dim=tcfg.proj_dim,
            use_quality=not args.no_quality,
            classifier_type=tcfg.classifier_type,
            min_coverage=tcfg.min_coverage,
            tau_q=tcfg.tau_q,
            resume=tcfg.resume,
        )
    elif args.epochs or args.patience or args.seed:
        tcfg = GpuTrainConfig(
            epochs=int(args.epochs or tcfg.epochs),
            head_lr=tcfg.head_lr,
            weight_decay=tcfg.weight_decay,
            dropout=tcfg.dropout,
            label_smoothing=tcfg.label_smoothing,
            early_stopping_patience=int(args.patience or tcfg.early_stopping_patience),
            grad_clip_norm=tcfg.grad_clip_norm,
            grad_accum_steps=tcfg.grad_accum_steps,
            batch_size=int(args.batch_size or tcfg.batch_size),
            eval_batch_size=tcfg.eval_batch_size,
            seed=int(args.seed or tcfg.seed),
            fusion=tcfg.fusion,
            hidden=tcfg.hidden,
            proj_dim=tcfg.proj_dim,
            use_quality=tcfg.use_quality,
            classifier_type=tcfg.classifier_type,
            min_coverage=tcfg.min_coverage,
            tau_q=tcfg.tau_q,
            resume=tcfg.resume,
        )

    exp_id = args.exp_id or f"{tcfg.fusion}_{tag}"
    out_dir = (
        _resolve((cfg.get("training", {}) or {}).get("out_dir", "artifacts/ice_type/research_v1"))
        / exp_id
    )
    manifest_path = _manifest_for(cfg)
    cwd = _resolve(".")
    import subprocess

    commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=False
        ).stdout.strip()
        or "unknown"
    )

    res = train_head(
        X_tr,
        y_tr,
        X_va,
        y_va,
        visual_dim=visual_dim,
        has_texture=use_texture,
        q_train=q_tr,
        q_val=q_va,
        cfg=tcfg,
        dcfg=dcfg,
        out_dir=out_dir,
        texture_dim=texture_dim,
        extra_meta={
            "experiment_id": exp_id,
            "feature_tag": tag,
            "protocol": str(data_cfg.get("protocol", "monitor_holdout")),
            "manifest_sha256": sha256_file(manifest_path),
            "image_size": size,
            "roi_enabled": use_roi,
            "view_mode": str(data_cfg.get("view_mode", "roi")),
            "backbone": str((cfg.get("model", {}) or {}).get("backbone", "")),
            "pool": str((cfg.get("model", {}) or {}).get("pool", "")),
            "seed": tcfg.seed,
            "code_commit": commit,
            "texture_config": cfg.get("texture", {}),
            "texture_scaler": (cfg.get("texture", {}) or {}).get("scaler"),
            "fusion_config": cfg.get("fusion", {}),
            "n_train_rows": len(y_tr),
            "n_val_rows": len(y_va),
        },
    )
    payload = {
        k: v
        for k, v in res.items()
        if k not in ("head", "temp_scaler", "reject_thresholds", "val_logits", "val_probs")
    }
    payload["out_dir"] = str(out_dir)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="覆冰类型研究链路 GPU 抽取与融合头训练")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="device-aware 特征抽取（含可选纹理）")
    ex.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    ex.add_argument("--backbone", default=None, help="覆盖 model.backbone")
    ex.add_argument(
        "--pool",
        default=None,
        choices=["gap", "cls", "token_mean", "cls+token_mean"],
        help="覆盖 model.pool",
    )
    ex.add_argument("--feature-tag", default=None)
    ex.add_argument("--device", default=None)
    ex.add_argument("--batch-size", type=int, default=None)
    ex.add_argument("--image-size", type=int, default=None)
    ex.add_argument("--texture", action="store_true", help="同时抽取纹理特征")
    ex.add_argument("--smoke", action="store_true", help="抽取前先跑单 batch GPU smoke test")
    ex.add_argument(
        "--augment",
        default=None,
        choices=["A0", "A1", "A2", "A3", "A4"],
        help="增强组（只对 train；A0=无增强）。增强视图写成独立维度不参与样本计数",
    )
    ex.add_argument(
        "--augment-views",
        type=int,
        default=1,
        help="每张训练图额外生成多少个增强视图（不改变独立样本数，只把这些视图一起训练）",
    )
    ex.add_argument("--out", default=None)

    tr = sub.add_parser("train", help="训练融合头")
    tr.add_argument("--config", default="configs/train/ice_type_gpu.yaml")
    tr.add_argument("--feature-tag", default=None)
    tr.add_argument("--exp-id", default=None)
    tr.add_argument(
        "--fusion", default=None, choices=["none", "concat", "gated", "hadamard", "cross_attention"]
    )
    tr.add_argument("--device", default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--patience", type=int, default=None)
    tr.add_argument("--seed", type=int, default=None)
    tr.add_argument("--hidden", type=int, default=None)
    tr.add_argument("--texture", action="store_true")
    tr.add_argument("--no-quality", action="store_true", help="门控去掉 q_image 的对照")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()
    # CLI 覆盖（骨干/池化）：必须落在 load_config 之后、抽取之前
    if getattr(args, "backbone", None):
        cfg.setdefault("model", {})["backbone"] = args.backbone
    if getattr(args, "pool", None):
        cfg.setdefault("model", {})["pool"] = args.pool
    if args.cmd == "extract":
        return cmd_extract(args, cfg)
    return cmd_train(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
