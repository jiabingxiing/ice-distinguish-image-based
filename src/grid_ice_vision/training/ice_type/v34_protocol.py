"""PLAN V3.4 统一协议：路径、hash、registry、fold 契约与评估口径。

本模块只服务于 Train 内 Camera-group OOF 研究：正式 Manifest、Split、Test 与生产
`severity.ice_type.mode` 均只读；Monitor Test 仅作 `development_holdout_repeatedly_observed`
历史对照，Temporal-Holdout 标记为 `exploratory_contaminated`。
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import hmac
import json
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.training.ice_type.v31_cache import cache_path, load_cache
from grid_ice_vision.training.ice_type.v32_cache import load_valid_mask, valid_mask_path
from grid_ice_vision.training.ice_type.v33_protocol import (
    LAYERS,
    VIEW,
    sha256_file,
    sha256_text,
    write_json,
)

CLASSES: tuple[str, ...] = ICE_TYPE_FOUR_CLASSES
N_CLASSES: int = len(CLASSES)
SEEDS_EXPLORE: tuple[int, ...] = (42, 43, 44)
SEEDS_FINAL: tuple[int, ...] = (42, 43, 44, 45, 46)
BACKBONE: str = "vit_small_patch16_dinov3.lvd1689m"
BACKBONE_TAG: str = "dinov3s16"
IMAGE_SIZE: int = 224
PROTOCOL: str = "monitor_holdout"
V33_BASELINE_COMMIT: str = "05f83c5f1dabfb6a2d63dce741d1e5b2be8cd8f9"
V34_BRANCH: str = "feat/ice-type-research-v3-4"
MONITOR_TEST_STATUS: str = "development_holdout_repeatedly_observed"
TEMPORAL_STATUS: str = "exploratory_contaminated"
PRODUCTION_GATE_G2: float = 0.70

_PROJ: Path = paths.PROJ
V34_DIR: Path = _PROJ / "artifacts" / "ice_type" / "v34"
AUDIT_DIR: Path = V34_DIR / "audit"
FOLDS_DIR: Path = V34_DIR / "folds"
CACHE_DIR_V34: Path = V34_DIR / "cache"
CHECKPOINT_DIR_V34: Path = V34_DIR / "checkpoints"
PREDICTION_DIR_V34: Path = V34_DIR / "predictions"
LOG_DIR_V34: Path = V34_DIR / "logs"
METRICS_DIR_V34: Path = V34_DIR / "metrics"
PLOT_DIR_V34: Path = V34_DIR / "plots"
REPORT_DIR_V34: Path = V34_DIR / "reports"
CONFIG_DIR_V34: Path = V34_DIR / "configs"
WEATHER_DIR_V34: Path = V34_DIR / "weather"
LOCAL_REPORTS_DIR: Path = _PROJ / "artifacts" / "reports"
PUBLIC_RECORD_PATH: Path = _PROJ / "docs" / "records" / "ice-type-research-v34-2026-12-23.md"

MANIFEST_MONITOR: Path = _PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl"
MANIFEST_TEMPORAL: Path = _PROJ / "data" / "manifests" / "scut_ice_type_temporal_v1.jsonl"
MANIFEST_MET: Path = _PROJ / "data" / "manifests" / "scut_ice_type_met_v1.jsonl"
MANIFEST_FUTURE6H: Path = _PROJ / "data" / "manifests" / "scut_ice_type_future6h_v1.jsonl"
CONFIG_BASE: Path = _PROJ / "configs" / "train" / "ice_type_v32_base.yaml"
PIPELINE_CONFIG: Path = _PROJ / "configs" / "model" / "pipeline.yaml"

REGISTRY_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "phase",
    "hypothesis_id",
    "candidate_id",
    "parent_commit",
    "code_commit",
    "config_hash",
    "manifest_hash",
    "fold_hash",
    "cache_hash",
    "seed",
    "fold_id",
    "backbone",
    "view",
    "image_size",
    "layers",
    "readout",
    "augmentation_policy",
    "sampler_strategy",
    "sampler_weight_hash",
    "sampler_effective_sample_size",
    "auxiliary_targets",
    "auxiliary_label_mapping_hash",
    "auxiliary_validity_mask_hash",
    "auxiliary_loss_components",
    "auxiliary_loss_weights",
    "loss_components",
    "loss_weights",
    "weather_source_hash",
    "weather_manifest_hash",
    "weather_feature_allowlist_hash",
    "weather_record_key_hash",
    "weather_feature_dim",
    "weather_mask_dim",
    "weather_mask_source_polarity",
    "weather_mask_canonical_semantics",
    "include_today",
    "weather_missing_policy",
    "weather_gate_policy",
    "optimizer",
    "max_epochs",
    "early_stopping_rule",
    "train_camera_count",
    "val_camera_count",
    "train_sample_count",
    "val_sample_count",
    "status",
    "exit_code",
    "checkpoint_path_local",
    "prediction_path_local",
    "metrics_path_local",
    "notes",
)

FOLDS_FILENAME: str = "v34_group_folds.json"


def ensure_v34_dirs() -> None:
    for d in (
        AUDIT_DIR,
        FOLDS_DIR,
        CACHE_DIR_V34,
        CHECKPOINT_DIR_V34,
        PREDICTION_DIR_V34,
        LOG_DIR_V34,
        METRICS_DIR_V34,
        PLOT_DIR_V34,
        REPORT_DIR_V34,
        CONFIG_DIR_V34,
        WEATHER_DIR_V34 / "audit",
        WEATHER_DIR_V34 / "baseline",
        WEATHER_DIR_V34 / "fusion",
        WEATHER_DIR_V34 / "analysis",
    ):
        d.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    return sha256_file(path)


def save_json(path: Path, payload: Any) -> Path:
    return write_json(path, payload)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_PROJ,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def git_branch() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=_PROJ,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def sha256_obj(obj: Any) -> str:
    return sha256_text(json.dumps(obj, ensure_ascii=False, sort_keys=True))


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_csv_rows(
    path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str] | None = None
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = list(fieldnames) if fieldnames is not None else []
    if fieldnames is None:
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_cell(r.get(k, "")) for k in fields})
    os.replace(tmp, p)
    return p


def _csv_cell(v: Any) -> Any:
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def upsert_registry_row(row: dict[str, Any], registry_path: Path | None = None) -> Path:
    """按 `experiment_id` upsert 一行实验 registry（本地 CSV）。"""
    ensure_v34_dirs()
    path = registry_path or (METRICS_DIR_V34 / "v34_experiment_registry.csv")
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    full = {k: row.get(k, "") for k in REGISTRY_COLUMNS}
    exp_id = str(full["experiment_id"])
    replaced = False
    for i, r in enumerate(existing):
        if r.get("experiment_id") == exp_id:
            existing[i] = {**r, **full}
            replaced = True
            break
    if not replaced:
        existing.append(full)
    write_csv_rows(path, existing, fieldnames=list(REGISTRY_COLUMNS))
    return path


# --------------------------------------------------------------------- token caches


def load_base_token_cache(split: str) -> dict[str, Any]:
    p = cache_path(
        protocol=PROTOCOL,
        view=VIEW,
        image_size=IMAGE_SIZE,
        backbone_tag=BACKBONE_TAG,
        variant="base",
        split=split,
    )
    cache = load_cache(p)
    meta = cache.get("meta", {})
    problems: list[str] = []
    if str(meta.get("backbone", BACKBONE)) != BACKBONE:
        problems.append(f"backbone={meta.get('backbone')}")
    if tuple(meta.get("layers_1based", ())) != LAYERS:
        problems.append(f"layers={meta.get('layers_1based')}")
    if str(meta.get("view", VIEW)) != VIEW or int(meta.get("image_size", 0)) != IMAGE_SIZE:
        problems.append("view/image_size mismatch")
    if problems:
        raise ValueError(f"V3.1 base token cache 不符合 V3.4 契约 ({split}): {problems}")
    return cache


def load_base_valid_mask(split: str) -> np.ndarray:
    _, m = load_valid_mask(valid_mask_path(PROTOCOL, VIEW, IMAGE_SIZE, BACKBONE_TAG, split))
    return np.asarray(m, dtype=bool)


def load_train_token_bundle() -> dict[str, Any]:
    """读取 Train 的 R1/224 原图 token 与 valid mask，并对齐主 Manifest。"""
    from grid_ice_vision.data.manifest import load_manifest

    cache = load_base_token_cache("train")
    masks = load_base_valid_mask("train")
    records = load_manifest(MANIFEST_MONITOR)
    tr_records = [
        r
        for r in records
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]
    ids = np.asarray(cache["image_ids"]).astype(str)
    if list(ids) != [r.image_id for r in tr_records]:
        raise ValueError("token cache image_ids 与正式 Manifest Train 顺序不一致")
    return {
        "cls": np.asarray(cache["cls"], dtype=np.float16),
        "patch": np.asarray(cache["patch"], dtype=np.float16),
        "patch_mask": masks,
        "y": np.asarray(cache["y"], dtype=np.int64),
        "image_ids": ids,
        "camera_ids": np.asarray(cache["monitor_ids"]).astype(str),
        "records": tr_records,
        "cache_path": str(
            cache_path(
                protocol=PROTOCOL,
                view=VIEW,
                image_size=IMAGE_SIZE,
                backbone_tag=BACKBONE_TAG,
                variant="base",
                split="train",
            )
        ),
    }


def load_manifest_split_tokens(split: str) -> dict[str, Any]:
    cache = load_base_token_cache(split)
    masks = load_base_valid_mask(split)
    return {
        "cls": torch.from_numpy(np.asarray(cache["cls"], dtype=np.float16)),
        "patch": torch.from_numpy(np.asarray(cache["patch"], dtype=np.float16)),
        "patch_mask": torch.from_numpy(np.asarray(masks, dtype=bool)),
        "y": np.asarray(cache["y"], dtype=np.int64),
        "image_ids": np.asarray(cache["image_ids"]).astype(str),
        "camera_ids": np.asarray(cache["monitor_ids"]).astype(str),
    }


def to_device_tokens(
    tokens: dict[str, Any] | Any, indices: np.ndarray | torch.Tensor, device: str
) -> dict[str, torch.Tensor]:
    idx = torch.as_tensor(indices, dtype=torch.long) if isinstance(indices, np.ndarray) else indices
    out: dict[str, torch.Tensor] = {}
    for k, v in tokens.items():
        if not isinstance(v, torch.Tensor) or k == "layers":
            continue
        t = v[idx].to(device, non_blocking=True)
        out[k] = t.bool() if k == "patch_mask" else t.float()
    return out


# --------------------------------------------------------------------- HMAC pseudonymization


def get_local_hmac_key(key_path: Path | None = None) -> bytes:
    """仓库外受控密钥；不存在则创建 32 字节随机密钥并设 0o600 权限。"""
    p = (
        Path(key_path)
        if key_path is not None
        else Path.home() / ".local" / "share" / "grid_ice_vision" / "keys" / "v34_hmac.key"
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, os.urandom(32))
        finally:
            os.close(fd)
    with contextlib.suppress(OSError):
        os.chmod(p, 0o600)
    key = p.read_bytes()
    if len(key) < 32:
        raise ValueError(f"HMAC 密钥长度不足: {len(key)}")
    return key


def hmac_tag(key: bytes, value: str) -> str:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()


def pseudonym_hash(value: str, salt: str = "v34") -> str:
    """不可逆（对已给定标签值不可逆的公开摘要仅用于非敏感类别/数值，ID 用 HMAC）。"""
    return sha256_text(f"{salt}|{value}")


# --------------------------------------------------------------------- folds contract


def folds_file_path() -> Path:
    return FOLDS_DIR / FOLDS_FILENAME


def load_group_folds(path: Path | None = None) -> dict[str, Any]:
    p = path or folds_file_path()
    payload = json.loads(p.read_text(encoding="utf-8"))
    fold_hash = compute_fold_hash(payload)
    recorded = payload.get("fold_hash")
    if recorded is not None and recorded != fold_hash:
        raise ValueError(f"fold hash 不匹配: recorded={recorded} computed={fold_hash}")
    return payload


def compute_fold_hash(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "fold_hash"}
    return sha256_obj(body)


def fold_index_map(payload: dict[str, Any]) -> dict[str, int]:
    return {str(k): int(v) for k, v in payload["sample_fold"].items()}


def indices_for_fold(
    payload: dict[str, Any], fold_id: int, image_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """返回指定外层 fold 的 outer-train 与 outer-val 在 Train 缓存中的索引。"""
    smap = fold_index_map(payload)
    fid = [smap.get(str(i), -1) for i in image_ids.tolist()]
    arr = np.asarray(fid, dtype=np.int64)
    tr_idx = np.where(arr != int(fold_id))[0]
    va_idx = np.where(arr == int(fold_id))[0]
    if len(va_idx) == 0:
        raise ValueError(f"fold {fold_id} 没有 outer-validation 样本")
    return tr_idx, va_idx


def split_inner_dev_groups(
    outer_train_indices: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    y: np.ndarray,
    *,
    dev_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """从 outer-train 内按 group 切出 inner-dev（默认约 15% 样本量）；不拆 group。

    使用 `StratifiedGroupKFold` 在 outer-train 的 group 内划分一次（约 1/7≈14.3%），
    缺失类时分层退化为普通贪心装箱，绝不拆分 group。
    """
    from sklearn.model_selection import StratifiedGroupKFold

    outer_tr_arr = np.asarray(outer_train_indices, dtype=np.int64)
    g_all = np.asarray([str(g) for g in groups], dtype=str)
    tr_groups = g_all[outer_tr_arr]
    yy = np.asarray(y, dtype=np.int64)[outer_tr_arr]
    n_unique_groups = len(set(tr_groups.tolist()))
    if n_unique_groups < 2:
        raise ValueError("outer-train group 数不足 2，无法划分 inner-dev")
    is_dev = np.zeros(len(outer_tr_arr), dtype=bool)
    try:
        n_splits = min(7, n_unique_groups)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        # StratifiedGroupKFold.split 返回 (train_idx, test_idx)：取 test_idx 作为 inner-dev（约 1/7 样本）
        _, dev_pos = next(sgkf.split(np.zeros(len(outer_tr_arr)), yy, tr_groups))
        is_dev[dev_pos] = True
    except ValueError:
        uniq = np.unique(tr_groups)
        rng = np.random.default_rng(seed)
        order = sorted(
            uniq.tolist(), key=lambda u: (-int((tr_groups == u).sum()), float(rng.random()))
        )
        target = max(1, round(len(outer_tr_arr) * dev_fraction))
        cur = 0
        dev_groups: set[str] = set()
        for u in order:
            if cur >= target:
                break
            dev_groups.add(str(u))
            cur += int((tr_groups == u).sum())
        is_dev = np.asarray([t in dev_groups for t in tr_groups], dtype=bool)
    inner_dev_idx = outer_tr_arr[is_dev]
    inner_train_idx = outer_tr_arr[~is_dev]
    if len(inner_dev_idx) == 0 or len(inner_train_idx) == 0:
        raise ValueError("inner-dev 划分结果为空")
    return inner_train_idx, inner_dev_idx


# --------------------------------------------------------------------- evaluation


def camera_metrics_for_oof(
    y_true: np.ndarray, y_pred: np.ndarray, cameras: np.ndarray, min_camera_samples: int = 1
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """按 Camera 计算 Macro-F1（该 Camera 有 support 的类别上求宏平均）。"""
    cams = np.asarray([str(c) for c in cameras], dtype=str)
    yy = np.asarray(y_true, dtype=np.int64)
    pp = np.asarray(y_pred, dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for cam in sorted(set(cams.tolist())):
        m = cams == cam
        yt, yp = yy[m], pp[m]
        present = sorted(set(yt.tolist()))
        f1s = f1_score(yt, yp, labels=present, average=None, zero_division=0)
        support_by_cls = {int(c): int((yt == c).sum()) for c in range(N_CLASSES)}
        rows.append(
            {
                "camera_hash": camera_hash_str(cam),
                "n_samples": int(m.sum()),
                "n_classes_present": len(present),
                "support_by_class": support_by_cls,
                "macro_f1_present_classes": round(float(np.mean(f1s)), 6) if len(f1s) else 0.0,
                "accuracy": round(float((yt == yp).mean()), 6),
            }
        )
    eligible = [r for r in rows if r["n_samples"] >= min_camera_samples]
    summary: dict[str, Any] = {
        "n_cameras": len(rows),
        "min_camera_samples_filter": min_camera_samples,
        "n_cameras_in_summary": len(eligible),
        "camera_macro_f1": round(
            float(np.mean([r["macro_f1_present_classes"] for r in eligible])), 6
        )
        if eligible
        else 0.0,
        "camera_macro_f1_std": round(
            float(np.std([r["macro_f1_present_classes"] for r in eligible])), 6
        )
        if eligible
        else 0.0,
    }
    if eligible:
        worst = min(eligible, key=lambda r: (r["macro_f1_present_classes"], -r["n_samples"]))
        summary["worst_camera_macro_f1"] = worst["macro_f1_present_classes"]
        summary["worst_camera_hash"] = worst["camera_hash"]
        summary["worst_camera_n_samples"] = worst["n_samples"]
        summary["worst_camera_n_classes_present"] = worst["n_classes_present"]
        worst5 = sorted(eligible, key=lambda r: r["macro_f1_present_classes"])[:5]
        summary["bottom5_cameras_mean_f1"] = round(
            float(np.mean([r["macro_f1_present_classes"] for r in worst5])), 6
        )
    return summary, rows


def camera_hash_str(camera_id: str) -> str:
    return hashlib.sha256(f"v34-camera|{camera_id}".encode()).hexdigest()[:12]


def nll_ece(logits: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    probs = np.exp(logp)
    y = np.asarray(y_true, dtype=np.int64)
    nll = float(-logp[np.arange(len(y)), y].mean())
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        sel = (conf >= edges[b]) & (conf < edges[b + 1] if b < n_bins - 1 else conf <= 1.0)
        if sel.any():
            ece += (sel.sum() / len(y)) * abs(float(conf[sel].mean() - correct[sel].mean()))
    return {"nll": round(nll, 6), "ece": round(ece, 6)}


def compute_oof_metrics(
    logits: np.ndarray,
    y_true: np.ndarray,
    cameras: np.ndarray,
    fold_ids: np.ndarray | None = None,
    *,
    seed: int | None = None,
    n_bootstrap: int = 300,
) -> dict[str, Any]:
    lg = np.asarray(logits, dtype=np.float64)
    yy = np.asarray(y_true, dtype=np.int64)
    pred = lg.argmax(axis=1)
    macro = float(
        f1_score(yy, pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0)
    )
    per_cls: list[dict[str, Any]] = []
    for c, name in enumerate(CLASSES):
        tp = int(((pred == c) & (yy == c)).sum())
        fp = int(((pred == c) & (yy != c)).sum())
        fn = int(((pred != c) & (yy == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_cls.append(
            {
                "class": name,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "support": int((yy == c).sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(yy.tolist(), pred.tolist(), strict=True):
        cm[t, p] += 1
    cam_summary, _cam_rows = camera_metrics_for_oof(yy, pred, cameras, min_camera_samples=5)
    fold_macro: list[float] = []
    fold_details: list[dict[str, Any]] = []
    if fold_ids is not None:
        fids = np.asarray(fold_ids, dtype=np.int64)
        for f in sorted(set(fids.tolist())):
            m = fids == f
            present_labels = sorted(set(yy[m].tolist()))
            fmacro = float(
                f1_score(yy[m], pred[m], labels=present_labels, average="macro", zero_division=0)
            )
            fmacro4 = float(
                f1_score(
                    yy[m], pred[m], labels=list(range(N_CLASSES)), average="macro", zero_division=0
                )
            )
            fold_macro.append(fmacro)
            fold_details.append(
                {
                    "fold_id": int(f),
                    "n": int(m.sum()),
                    "macro_f1_present_labels": round(fmacro, 6),
                    "macro_f1_all4_labels": round(fmacro4, 6),
                    "n_classes_with_support": len(present_labels),
                }
            )
    probs = np.exp(lg - lg.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    sorted_lg = np.sort(lg, axis=1)
    conf_metrics = nll_ece(lg, yy)
    out: dict[str, Any] = {
        "n_samples": len(yy),
        "pooled_macro_f1": round(macro, 6),
        "accuracy": round(float((pred == yy).mean()), 6),
        "fold_macro_f1_mean": round(float(np.mean(fold_macro)), 6) if fold_macro else None,
        "fold_macro_f1_std": round(float(np.std(fold_macro)), 6) if fold_macro else None,
        "per_class": per_cls,
        "confusion_matrix": cm.tolist(),
        "mixed_to_rime_rate": round(float(cm[3, 1] / cm[3].sum()) if cm[3].sum() else 0.0, 6),
        "wet_snow_to_rime_rate": round(float(cm[2, 1] / cm[2].sum()) if cm[2].sum() else 0.0, 6),
        "false_mixed_count": int(((pred == 3) & (yy != 3)).sum()),
        "camera": cam_summary,
        "folds": fold_details,
        "mean_confidence": round(float(probs.max(axis=1).mean()), 6),
        "mean_margin": round(float((sorted_lg[:, -1] - sorted_lg[:, -2]).mean()), 6),
        **conf_metrics,
        "note_macro_definition": (
            "pooled_macro_f1 averages all 4 classes (support=0 class contributes 0); "
            "camera_macro_f1 averages each camera's macro-F1 over classes present in that camera "
            "for cameras with >=5 samples."
        ),
    }
    if seed is not None and n_bootstrap > 0 and len(yy) > 0:
        rng = np.random.default_rng(seed)
        uniq_cams = np.asarray(sorted(set(str(c) for c in cameras.tolist())), dtype=str)
        cam_to_idx = {c: np.where(np.asarray(cameras).astype(str) == c)[0] for c in uniq_cams}
        if len(uniq_cams) >= 4:
            vals = []
            for _ in range(n_bootstrap):
                pick = rng.choice(uniq_cams, size=len(uniq_cams), replace=True)
                idx = np.concatenate([cam_to_idx[c] for c in pick])
                vals.append(
                    float(
                        f1_score(
                            yy[idx],
                            pred[idx],
                            labels=list(range(N_CLASSES)),
                            average="macro",
                            zero_division=0,
                        )
                    )
                )
            out["camera_cluster_bootstrap_macro_f1_ci95"] = [
                round(float(np.percentile(vals, 2.5)), 6),
                round(float(np.percentile(vals, 97.5)), 6),
            ]
    return out


def metrics_by_camera_rows(
    logits: np.ndarray, y_true: np.ndarray, cameras: np.ndarray
) -> list[dict[str, Any]]:
    pred = np.asarray(logits).argmax(axis=1)
    _, rows = camera_metrics_for_oof(y_true, pred, cameras, min_camera_samples=1)
    return rows


def paired_delta_summary(
    base_logits_by_seed: dict[int, np.ndarray],
    cand_logits_by_seed: dict[int, np.ndarray],
    y_true: np.ndarray,
    cameras: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, Any]:
    deltas: list[dict[str, Any]] = []
    common_seeds = sorted(set(base_logits_by_seed) & set(cand_logits_by_seed))
    for s in common_seeds:
        b = np.asarray(base_logits_by_seed[s]).argmax(axis=1)
        c = np.asarray(cand_logits_by_seed[s]).argmax(axis=1)
        bf1 = float(
            f1_score(y_true, b, labels=list(range(N_CLASSES)), average="macro", zero_division=0)
        )
        cf1 = float(
            f1_score(y_true, c, labels=list(range(N_CLASSES)), average="macro", zero_division=0)
        )
        cam_b, _ = camera_metrics_for_oof(y_true, b, cameras)
        cam_c, _ = camera_metrics_for_oof(y_true, c, cameras)
        deltas.append(
            {
                "seed": int(s),
                "macro_f1_delta": round(cf1 - bf1, 6),
                "camera_macro_f1_delta": round(
                    cam_c["camera_macro_f1"] - cam_b["camera_macro_f1"], 6
                ),
                "worst_camera_delta": round(
                    cam_c.get("worst_camera_macro_f1", 0.0)
                    - cam_b.get("worst_camera_macro_f1", 0.0),
                    6,
                ),
            }
        )
    vals = np.asarray([d["macro_f1_delta"] for d in deltas], dtype=np.float64)
    # fold 维度 paired delta（每折内计算再汇总）
    fold_deltas: list[float] = []
    for f in sorted(set(int(v) for v in np.asarray(fold_ids).tolist())):
        m = np.asarray(fold_ids) == f
        b_all = [base_logits_by_seed[s][m].argmax(axis=1) for s in common_seeds]
        c_all = [cand_logits_by_seed[s][m].argmax(axis=1) for s in common_seeds]
        for bp, cp in zip(b_all, c_all, strict=True):
            fb = float(
                f1_score(
                    y_true[m], bp, labels=list(range(N_CLASSES)), average="macro", zero_division=0
                )
            )
            fc = float(
                f1_score(
                    y_true[m], cp, labels=list(range(N_CLASSES)), average="macro", zero_division=0
                )
            )
            fold_deltas.append(fc - fb)
    return {
        "common_seeds": common_seeds,
        "mean_macro_f1_delta": round(float(vals.mean()), 6) if len(vals) else 0.0,
        "std_macro_f1_delta_over_seeds": round(float(vals.std()), 6) if len(vals) else 0.0,
        "min_seed_delta": round(float(vals.min()), 6) if len(vals) else 0.0,
        "max_seed_delta": round(float(vals.max()), 6) if len(vals) else 0.0,
        "positive_seed_fraction": round(float((vals > 0).mean()), 6) if len(vals) else 0.0,
        "fold_seed_paired_delta_mean": round(float(np.mean(fold_deltas)), 6)
        if fold_deltas
        else 0.0,
        "fold_seed_paired_delta_std": round(float(np.std(fold_deltas)), 6) if fold_deltas else 0.0,
        "per_seed": deltas,
    }


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
