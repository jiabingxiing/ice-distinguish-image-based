"""覆冰类型训练与加载编排器（统一衔接 P1/P2/P3 与推理/导出链路）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, sha256_file
from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.features.ice_type.calibrate import (
    MultiClassTemperatureScaler,
    RejectionThresholds,
)
from grid_ice_vision.features.ice_type.classifier import (
    IceTypeLinearHead,
    SklearnClassifierAdapter,
    export_torch_head,
)
from grid_ice_vision.features.ice_type.infer import (
    IceTypeInferConfig,
    IceTypeInferencer,
    IceTypeTorchModel,
)
from grid_ice_vision.features.ice_type.quality import IceTypeQualityThresholds
from grid_ice_vision.training.checkpoint import load_into
from grid_ice_vision.training.ice_type.feature_extractor import (
    cache_stem,
    extract_and_cache_features,
    load_feature_cache_with_manifest,
)
from grid_ice_vision.training.ice_type.finetune import run_finetune
from grid_ice_vision.training.ice_type.train_svm import (
    ClassifierTrainConfig,
    train_cached_classifier,
)

TrainStage = Literal["p1_classical", "p2_frozen", "p3_finetune"]


def _cache_prefix(cfg: dict[str, Any], use_roi: bool | None = None) -> str:
    data_cfg = cfg.get("data", {}) or {}
    protocol = str(data_cfg.get("protocol", "monitor_holdout"))
    size = int(data_cfg.get("image_size", 224))
    roi_flag = bool(data_cfg.get("use_roi", False)) if use_roi is None else use_roi
    prefix = cache_stem(protocol, size, str(data_cfg.get("feature_tag", "") or ""))
    if roi_flag:
        prefix += "_roi"
    return prefix


def _feature_matrix(cache: dict[str, Any], view_mode: str, use_classical: bool) -> np.ndarray:
    if use_classical:
        if "X_classical" not in cache:
            raise KeyError(
                "缓存中缺少 X_classical，请先带 --classical 抽取或直接用 p1_classical 运行"
            )
        return np.asarray(cache["X_classical"], dtype=np.float32)
    if view_mode == "full":
        return np.asarray(cache["X_full"], dtype=np.float32)
    if view_mode == "roi":
        return np.asarray(cache["X_roi"], dtype=np.float32)
    if view_mode == "dual":
        return np.hstack([cache["X_full"], cache["X_roi"]]).astype(np.float32)
    raise ValueError(f"未知 view_mode={view_mode!r}")


def keep_rows_excluding_lowest(
    audit_csv: str | Path, ratio: float, train_image_ids: list[str]
) -> tuple[np.ndarray, int]:
    """噪声鲁棒训练（v2.2 T24）：按审计表剔除训练行，返回 (保留掩码, 剔除行数)。

    只看当前训练集的审计行；额外 train 行、缺行、重复行或非有限置信度都报错。
    比例按当前训练行数计算，val 与 test 不参与排名。
    """
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"剔除比例必须在 [0, 1) 内，得到 {ratio}")
    current_ids = [str(v) for v in train_image_ids]
    if len(current_ids) != len(set(current_ids)):
        raise ValueError("当前训练集存在重复 image_id，不能按审计表剔除")
    current = set(current_ids)
    with Path(audit_csv).open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    confidence: dict[str, float] = {}
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in current:
            raise ValueError(
                f"审计表含 {len(rows)} 条 train 行，但部分不属于当前训练集；"
                "请对同一协议与划分重跑 scripts/audit_label_noise.py"
            )
        if image_id in confidence:
            raise ValueError(f"审计表存在重复训练图: {image_id}")
        value = float(row["self_confidence"])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"审计表 self_confidence 必须在 [0, 1] 内: {image_id}")
        confidence[image_id] = value
    missing = [i for i in current_ids if i not in confidence]
    if missing:
        raise ValueError(
            f"审计表缺 {len(missing)} 张训练图，先对同一协议重跑 scripts/audit_label_noise.py"
        )
    ranked = sorted(current_ids, key=lambda image_id: confidence[image_id])
    drop_ids = set(ranked[: int(len(ranked) * ratio)])
    keep = np.asarray([i not in drop_ids for i in current_ids], dtype=bool)
    return keep, int((~keep).sum())


def run_training(
    cfg: dict[str, Any],
    *,
    stage: TrainStage = "p2_frozen",
    out_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """执行指定阶段训练并落盘模型与校准产物。"""
    configure_hf_mirror(str(cfg.get("hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()

    data_cfg = cfg.get("data", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    tr_cfg = cfg.get("training", {}) or {}

    base_out = Path(str(tr_cfg.get("out_dir", "artifacts/ice_type")))
    if not base_out.is_absolute():
        base_out = paths.PROJ / base_out
    version = str(tr_cfg.get("version", "v1"))

    if out_dir is None:
        if stage == "p1_classical":
            target_dir = base_out / f"{version}_p1_classical"
        elif stage == "p3_finetune":
            target_dir = base_out / f"{version}_p3_finetune"
        else:
            target_dir = base_out / version
    else:
        target_dir = Path(out_dir)

    if stage == "p3_finetune":
        return run_finetune(cfg, out_dir=target_dir, root=root)

    feat_dir = Path(str(tr_cfg.get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = paths.PROJ / feat_dir

    use_roi = bool(data_cfg.get("use_roi", False))
    view_mode = str(data_cfg.get("view_mode", "dual" if use_roi else "full"))
    if use_roi and view_mode not in ("roi", "dual"):
        raise ValueError("use_roi=true 时 view_mode 必须是 roi 或 dual")
    if not use_roi and view_mode in ("roi", "dual"):
        raise ValueError("view_mode 为 roi/dual 时必须同时开启 use_roi")
    prefix = _cache_prefix(cfg, use_roi=use_roi)
    manifest_key = (
        "temporal_manifest"
        if str(data_cfg.get("protocol", "")) == "temporal_holdout"
        else "manifest"
    )
    manifest_path = Path(str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl")))
    if not manifest_path.is_absolute():
        manifest_path = paths.PROJ / manifest_path
    assert_no_leakage(load_manifest(manifest_path))
    tr_npz = feat_dir / f"{prefix}_train_features.npz"
    va_npz = feat_dir / f"{prefix}_val_features.npz"

    use_classical = stage == "p1_classical"
    expected_meta = {
        "pool": str(model_cfg.get("pool", "gap")),
        "feature_tag": str(data_cfg.get("feature_tag", "") or ""),
        "mask_mode": str(data_cfg.get("mask_mode", "none")),
        "roi_enabled": use_roi,
    }
    if not use_classical:
        expected_meta["backbone"] = str(model_cfg.get("backbone", "mobilenetv3_small_100"))
    need_extract = not (tr_npz.exists() and va_npz.exists())
    if not need_extract and use_classical:
        c_tr = load_feature_cache_with_manifest(
            tr_npz,
            manifest_path=manifest_path,
            protocol=str(data_cfg.get("protocol", "monitor_holdout")),
            split="train",
            require_x_full=False,
        )
        need_extract = "X_classical" not in c_tr

    if need_extract:
        extract_and_cache_features(
            cfg,
            splits=("train", "val", "test"),
            use_roi=use_roi,
            extract_classical=use_classical,
            extract_cnn=(not use_classical),
            root=root,
        )

    c_tr = load_feature_cache_with_manifest(
        tr_npz,
        manifest_path=manifest_path,
        protocol=str(data_cfg.get("protocol", "monitor_holdout")),
        split="train",
        expected_meta=expected_meta,
    )
    c_va = load_feature_cache_with_manifest(
        va_npz,
        manifest_path=manifest_path,
        protocol=str(data_cfg.get("protocol", "monitor_holdout")),
        split="val",
        expected_meta=expected_meta,
    )
    X_tr = _feature_matrix(c_tr, view_mode, use_classical)
    X_va = _feature_matrix(c_va, view_mode, use_classical)
    y_tr = np.asarray(c_tr["y"], dtype=np.int64)
    y_va = np.asarray(c_va["y"], dtype=np.int64)
    q_va = np.asarray(c_va["quality_scores"], dtype=np.float32)

    dropped = 0
    drop_meta: dict[str, Any] = {}
    drop_cfg = tr_cfg.get("drop_lowest") or {}
    if drop_cfg:
        audit = Path(str(drop_cfg["csv"]))
        audit = audit if audit.is_absolute() else paths.PROJ / audit
        keep, dropped = keep_rows_excluding_lowest(
            audit,
            float(drop_cfg["ratio"]),
            [str(v) for v in c_tr["image_ids"].tolist()],
        )
        X_tr, y_tr = X_tr[keep], y_tr[keep]
        missing_classes = [
            ICE_TYPE_FOUR_CLASSES[c]
            for c in range(len(ICE_TYPE_FOUR_CLASSES))
            if not np.any(y_tr == c)
        ]
        if missing_classes:
            raise ValueError(f"drop_lowest 后训练集缺少类别: {missing_classes}；请降低剔除比例")
        drop_meta = {
            "drop_lowest": True,
            "drop_lowest_csv_sha256": sha256_file(audit),
            "drop_lowest_protocol": str(data_cfg.get("protocol", "monitor_holdout")),
            "drop_ratio": float(drop_cfg["ratio"]),
            "dropped_train_rows": dropped,
            "n_train_rows_before_drop": len(y_tr) + dropped,
        }

    tcfg = ClassifierTrainConfig.from_config(cfg)
    meta = {
        "model_kind": "classical_sklearn" if use_classical else "frozen_sklearn",
        "stage": stage,
        "backbone": "classical_hsv_lbp_hog_gabor"
        if use_classical
        else str(model_cfg.get("backbone", "mobilenetv3_small_100")),
        "provider": "classical" if use_classical else str(model_cfg.get("provider", "timm")),
        "view_mode": view_mode,
        "image_size": int(data_cfg.get("image_size", 224)),
        "roi_size": int(data_cfg.get("roi_size", 224)),
        "pad_value": int(data_cfg.get("pad_value", 114)),
        "protocol": str(data_cfg.get("protocol", "monitor_holdout")),
        "pool": str(model_cfg.get("pool", "gap")),
        "feature_tag": str(data_cfg.get("feature_tag", "") or ""),
        "mask_mode": str(data_cfg.get("mask_mode", "none")),
        "roi_csv": str(data_cfg.get("roi_csv", "configs/data/monitor_roi_v1.csv")),
        "manifest_sha256": sha256_file(manifest_path),
        "dropped_train_rows": dropped,
        **drop_meta,
        "version": version,
    }
    threads = int(tr_cfg.get("cpu_threads", 8))
    if threads < 1:
        raise ValueError("training.cpu_threads 必须大于 0")
    with threadpool_limits(limits=threads):
        res = train_cached_classifier(
            X_tr,
            y_tr,
            X_va,
            y_va,
            cfg=tcfg,
            val_quality_scores=q_va,
            out_dir=target_dir,
            extra_meta=meta,
        )
    return {
        "stage": stage,
        "out_dir": str(target_dir),
        "n_train_rows": len(y_tr),
        "dropped_train_rows": dropped,
        "classifier_type": res["classifier_type"],
        "best_C": res["best_C"],
        "c_trials": res["c_trials"],
        "val_macro_f1": res["val_macro_f1"],
        "temperature": res["temperature"],
        "reject_search": res["reject_search"],
    }


def load_ice_type_inferencer(
    model_dir: str | Path,
    *,
    device: str = "cpu",
    allow_fallback: bool = False,
) -> tuple[IceTypeInferencer, dict[str, Any]]:
    """从产物目录加载骨干 + 分类器 + 温度标定 + 拒识阈值并装配为推理器。"""
    configure_hf_mirror()
    configure_torch_cache()

    md = Path(model_dir)
    if not md.is_absolute():
        md = paths.PROJ / md
    mcfg = yaml.safe_load((md / "model_config.yaml").read_text(encoding="utf-8")) or {}
    temp_d = json.loads((md / "temperature.json").read_text(encoding="utf-8"))
    rej_d = json.loads((md / "reject_thresholds.json").read_text(encoding="utf-8"))

    scaler = MultiClassTemperatureScaler.from_dict(temp_d)
    rej_th = RejectionThresholds.from_config(rej_d)
    infer_cfg = IceTypeInferConfig(
        image_size=int(mcfg.get("image_size", 224)),
        roi_size=int(mcfg.get("roi_size", 224)),
        pad_value=int(mcfg.get("pad_value", 114)),
        view_mode=str(mcfg.get("view_mode", "full")),  # type: ignore[arg-type]
        mask_mode=str(mcfg.get("mask_mode", "none")),  # type: ignore[arg-type]
        model_name=str(mcfg.get("backbone", "mobilenetv3_small_100")),
        model_version=str(mcfg.get("version", md.name)),
        quality_thresholds=IceTypeQualityThresholds(tau_q=rej_th.tau_q),
        rejection_thresholds=rej_th,
    )

    provider = str(mcfg.get("provider", "timm"))
    pool = str(mcfg.get("pool", "gap"))
    backbone = IceTypeBackbone(
        str(mcfg.get("backbone", "mobilenetv3_small_100")),
        provider=provider if provider in ("timm", "torchvision") else "timm",  # type: ignore[arg-type]
        pretrained=(str(mcfg.get("model_kind", "")) == "frozen_sklearn"),
        allow_fallback=allow_fallback,
        pool=pool,  # type: ignore[arg-type]
        image_size=int(mcfg.get("image_size", 224)) if pool != "gap" else None,
    )

    if str(mcfg.get("model_kind", "")) == "finetune_torch" or (md / "best.pt").exists():
        in_dim = int(mcfg.get("feature_dim", 576))
        head = IceTypeLinearHead(in_dim=in_dim, num_classes=len(ICE_TYPE_FOUR_CLASSES), dropout=0.0)
        torch_model = IceTypeTorchModel(
            backbone, head, view_mode=infer_cfg.view_mode, temperature=1.0
        )
        load_into(torch_model, md / "best.pt", strict=False, device=device)
        inferencer = IceTypeInferencer(
            backbone=torch_model.backbone,
            head=torch_model.head,
            scaler=scaler,
            cfg=infer_cfg,
            device=device,
        )
        return inferencer, mcfg

    std_scaler = joblib.load(md / "scaler.joblib")
    clf_path = md / "classifier.joblib"
    if not clf_path.exists():
        clf_path = md / "svm_classifier.joblib"
    clf = joblib.load(clf_path)
    if [int(c) for c in clf.classes_] != list(range(len(ICE_TYPE_FOUR_CLASSES))):
        raise ValueError(f"分类器类别与固定四类顺序不一致: {clf.classes_}")
    adapter = SklearnClassifierAdapter(std_scaler, clf)
    inferencer = IceTypeInferencer(
        backbone=backbone,
        head=adapter,
        scaler=scaler,
        cfg=infer_cfg,
        device=device,
    )
    return inferencer, mcfg


def build_exportable_torch_model(
    model_dir: str | Path,
    *,
    allow_fallback: bool = False,
) -> tuple[IceTypeTorchModel, dict[str, Any]]:
    """将已训练好的冻结 SVM/LR/MLP 或微调模型打包为单个可导出 ONNX 的 PyTorch 模块。"""
    configure_hf_mirror()
    configure_torch_cache()

    md = Path(model_dir)
    if not md.is_absolute():
        md = paths.PROJ / md
    mcfg = yaml.safe_load((md / "model_config.yaml").read_text(encoding="utf-8")) or {}
    temp_d = json.loads((md / "temperature.json").read_text(encoding="utf-8"))
    temperature = float(temp_d.get("temperature", 1.0))

    provider = str(mcfg.get("provider", "timm"))
    view_mode = str(mcfg.get("view_mode", "full"))
    vm: Any = view_mode if view_mode in ("full", "roi", "dual") else "full"

    pool = str(mcfg.get("pool", "gap"))
    backbone = IceTypeBackbone(
        str(mcfg.get("backbone", "mobilenetv3_small_100")),
        provider=provider if provider in ("timm", "torchvision") else "timm",  # type: ignore[arg-type]
        pretrained=(str(mcfg.get("model_kind", "")) == "frozen_sklearn"),
        allow_fallback=allow_fallback,
        pool=pool,  # type: ignore[arg-type]
        image_size=int(mcfg.get("image_size", 224)) if pool != "gap" else None,
    )

    if str(mcfg.get("model_kind", "")) == "finetune_torch" or (md / "best.pt").exists():
        in_dim = int(mcfg.get("feature_dim", 576))
        head: Any = IceTypeLinearHead(
            in_dim=in_dim, num_classes=len(ICE_TYPE_FOUR_CLASSES), dropout=0.0
        )
        wrapper = IceTypeTorchModel(backbone, head, view_mode=vm, temperature=temperature)
        load_into(wrapper, md / "best.pt", strict=False, device="cpu")
        wrapper.eval()
        return wrapper, mcfg

    std_scaler = joblib.load(md / "scaler.joblib")
    clf_path = md / "classifier.joblib"
    if not clf_path.exists():
        clf_path = md / "svm_classifier.joblib"
    clf = joblib.load(clf_path)
    if [int(c) for c in clf.classes_] != list(range(len(ICE_TYPE_FOUR_CLASSES))):
        raise ValueError(f"分类器类别与固定四类顺序不一致: {clf.classes_}")
    torch_head = export_torch_head(std_scaler, clf)
    wrapper = IceTypeTorchModel(backbone, torch_head, view_mode=vm, temperature=temperature)
    wrapper.eval()
    return wrapper, mcfg
