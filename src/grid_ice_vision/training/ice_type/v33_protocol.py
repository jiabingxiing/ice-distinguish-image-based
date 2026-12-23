"""PLAN V3.3 统一协议：路径常量、C1 产物加载、预测记录与设备选择。

V3.3 只做错误驱动的诊断与轻量分类头研究，不重训 DINOv3 骨干，不修改正式
Manifest / Split / Test。本模块只提供协议常量与加载/记录工具，不包含分析算法
（分析算法在 `evaluation/ice_type_error_analysis.py` 与
`evaluation/ice_type_selective.py`）。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.features.ice_type.patch_readout_v32 import attention_entropy
from grid_ice_vision.training.ice_type.v31_cache import cache_path, load_cache
from grid_ice_vision.training.ice_type.v32_cache import load_valid_mask, valid_mask_path
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32

# ------------------------------------------------------------------ protocol constants

CLASSES: tuple[str, ...] = ICE_TYPE_FOUR_CLASSES
SEEDS_FINAL: tuple[int, ...] = (42, 43, 44, 45, 46)
SEEDS_EXPLORE: tuple[int, ...] = (42, 43, 44)
PROTOCOL: str = "monitor_holdout"
VIEW: str = "R1"
IMAGE_SIZE: int = 224
BACKBONE: str = "vit_small_patch16_dinov3.lvd1689m"
BACKBONE_TAG: str = "dinov3s16"
LAYERS: tuple[int, ...] = (3, 6, 9, 12)
EMBED_DIM: int = 384
PATCH_GRID: tuple[int, int] = (14, 14)
C1_READOUT: str = "ml_patch_attn"
C1_CANDIDATE_ID: str = "C1"
N_CLASSES: int = len(CLASSES)

#: V3.2 C1 的头结构（与 `run_v32_final.py` / `v32_eval.train_eval_token_head` 一致）
C1_HEAD_KWARGS: dict[str, Any] = {
    "hidden": 512,
    "dropout": 0.2,
    "attn_hidden": 128,
}

# ------------------------------------------------------------------ paths

_PROJ: Path = paths.PROJ
REPORT_DIR: Path = _PROJ / "artifacts" / "reports"
V33_DIR: Path = _PROJ / "artifacts" / "ice_type" / "v33"
CACHE_DIR: Path = V33_DIR / "cache"
CHECKPOINT_DIR: Path = V33_DIR / "checkpoints"
PREDICTION_DIR: Path = V33_DIR / "predictions"
V32_DIR: Path = _PROJ / "artifacts" / "ice_type" / "v32"
C1_CHECKPOINT_DIR: Path = V32_DIR / "checkpoints"
C1_PREDICTION_DIR: Path = V32_DIR / "predictions"
MANIFEST_MONITOR: Path = _PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl"
MANIFEST_TEMPORAL: Path = _PROJ / "data" / "manifests" / "scut_ice_type_temporal_v1.jsonl"
CONFIG_BASE: Path = _PROJ / "configs" / "train" / "ice_type_v32_base.yaml"
ROI_CSV: Path = _PROJ / "configs" / "data" / "monitor_roi_v1.csv"

#: 供脚本使用的项目根别名（`PROJ` 只允许在 `common/paths.py` 定义，见 test_no_host_paths）
PROJECT_ROOT: Path = _PROJ

V33_SUBDIRS: tuple[Path, ...] = (CACHE_DIR, CHECKPOINT_DIR, PREDICTION_DIR)


def ensure_v33_dirs() -> None:
    for d in V33_SUBDIRS:
        d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ hashing / io


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: str | Path, payload: Any) -> Path:
    """原子写 JSON（先写临时文件再 rename）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return p


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        if not rows:
            f.write("")
        else:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    os.replace(tmp, p)
    return p


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        return (out.stdout or "").strip()
    except Exception:
        return ""


def git_branch() -> str:
    return _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], _PROJ) or "unknown"


def git_commit() -> str:
    return _run(["git", "rev-parse", "HEAD"], _PROJ) or "unknown"


def git_status_short() -> str:
    return _run(["git", "status", "--short"], _PROJ)


def manifest_sha256(path: Path = MANIFEST_MONITOR) -> str:
    return sha256_file(path)


def config_sha256() -> str:
    return sha256_file(CONFIG_BASE)


# ------------------------------------------------------------------ C1 artifacts


def c1_checkpoint_path(seed: int) -> Path:
    return C1_CHECKPOINT_DIR / f"final_C1_ml_patch_attn_seed{seed}.pt"


def c1_logits_path(seed: int) -> Path:
    return C1_PREDICTION_DIR / f"final_C1_ml_patch_attn_seed{seed}.npz"


def c1_checkpoint_sha(seed: int) -> str:
    return sha256_file(c1_checkpoint_path(seed))


def load_c1_logits(seed: int) -> dict[str, Any]:
    with np.load(c1_logits_path(seed), allow_pickle=False) as z:
        return {
            "logits": np.asarray(z["logits"], dtype=np.float32),
            "y": np.asarray(z["y"], dtype=np.int64),
            "image_ids": np.asarray(z["image_ids"]).astype(str),
        }


def make_c1_head(
    seed: int,
    *,
    embed_dim: int = EMBED_DIM,
    num_layers: int = len(LAYERS),
) -> TokenHeadV32:
    """构造与 V3.2 C1 同结构的 TokenHeadV32 并加载冻结的读出/头权重。"""
    head = TokenHeadV32(
        C1_READOUT,
        embed_dim=int(embed_dim),
        num_layers=int(num_layers),
        hidden=int(C1_HEAD_KWARGS["hidden"]),
        dropout=float(C1_HEAD_KWARGS["dropout"]),
        attn_hidden=int(C1_HEAD_KWARGS["attn_hidden"]),
    )
    state = torch.load(c1_checkpoint_path(seed), map_location="cpu", weights_only=True)
    head.load_state_dict(state)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head


# ------------------------------------------------------------------ caches / masks


def load_v33_caches(
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in splits:
        p = cache_path(
            protocol=PROTOCOL,
            view=VIEW,
            image_size=IMAGE_SIZE,
            backbone_tag=BACKBONE_TAG,
            variant="base",
            split=split,
        )
        out[split] = load_cache(p)
    return out


def load_v33_masks(splits: tuple[str, ...] = ("train", "val", "test")) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for split in splits:
        _, m = load_valid_mask(valid_mask_path(PROTOCOL, VIEW, IMAGE_SIZE, BACKBONE_TAG, split))
        out[split] = np.asarray(m, dtype=bool)
    return out


def mask_fingerprint(mask: np.ndarray, image_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(mask, dtype=bool).tobytes())
    h.update("\n".join(str(v) for v in image_ids).encode("utf-8"))
    return h.hexdigest()


# ------------------------------------------------------------------ device selection


def gpu_inventory() -> list[dict[str, Any]]:
    """返回物理 GPU 清单（nvidia-smi）；不可用时返回空列表。"""
    text = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            out.append(
                {
                    "index": int(parts[0]),
                    "uuid": parts[1],
                    "name": parts[2],
                    "memory_total_mb": int(float(parts[3])),
                    "memory_used_mb": int(float(parts[4])),
                    "utilization_gpu": int(float(parts[5])),
                    "driver_version": parts[6],
                }
            )
        except ValueError:
            continue
    return out


def gpu_device_mapping(device: str) -> dict[str, Any]:
    """把 torch 逻辑设备（如 `cuda:2`）映射到物理 GPU UUID（考虑 `CUDA_VISIBLE_DEVICES`）。"""
    inv = gpu_inventory()
    info: dict[str, Any] = {
        "requested_device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", None),
        "logical_index": None,
        "physical_index": None,
        "physical_uuid": None,
    }
    if not device.startswith("cuda"):
        return info
    try:
        logical = int(device.split(":")[1]) if ":" in device else 0
    except ValueError:
        return info
    info["logical_index"] = logical
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        tokens = [t.strip() for t in visible.split(",") if t.strip()]
        if 0 <= logical < len(tokens):
            tok = tokens[logical]
            if tok.startswith("GPU-") or tok.startswith("MIG-"):
                info["physical_uuid"] = tok
                for g in inv:
                    if g["uuid"] == tok:
                        info["physical_index"] = g["index"]
            elif tok.isdigit():
                info["physical_index"] = int(tok)
    else:
        info["physical_index"] = logical
    if info["physical_index"] is None and info["physical_uuid"] is not None:
        for g in inv:
            if g["uuid"] == info["physical_uuid"]:
                info["physical_index"] = g["index"]
    if info["physical_uuid"] is None and info["physical_index"] is not None:
        for g in inv:
            if g["index"] == info["physical_index"]:
                info["physical_uuid"] = g["uuid"]
    return info


def gpu_runtime_stats(device: str, t_start: float) -> dict[str, Any]:
    """返回训练耗时（秒）、峰值显存（MiB）与设备映射，用于 §7 训练执行记录。"""
    import time

    peak_mb: float | None = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024**2), 1)
    return {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "peak_gpu_memory_mb": peak_mb,
        "gpu_mapping": gpu_device_mapping(device),
    }


def select_device(preferred: str | None = None) -> str:
    """选择空闲 GPU（最大空闲显存）；preferred 显式给出时直接采用。"""
    if preferred and preferred not in ("auto", ""):
        return preferred
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    best, best_free = 0, -1
    for i in range(n):
        try:
            free, _ = torch.cuda.mem_get_info(i)
        except Exception:
            continue
        if int(free) > best_free:
            best, best_free = i, int(free)
    return f"cuda:{best}"


def device_mapping(device: str) -> dict[str, Any]:
    """记录逻辑设备与物理 GPU（CUDA_VISIBLE_DEVICES 映射）的对应关系。"""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return {
        "selected_device": device,
        "cuda_visible_devices": visible,
        "gpu_inventory": gpu_inventory(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }


# ------------------------------------------------------------------ C1 forward


@torch.no_grad()
def c1_forward(
    head: TokenHeadV32,
    tokens: dict[str, torch.Tensor],
    *,
    device: str = "cpu",
    batch_size: int = 64,
    with_attention: bool = False,
) -> dict[str, np.ndarray | None]:
    """跑 C1 读出：返回 logits、读出特征与可选逐层 patch 注意力。

    `tokens` 与 `make_token_inputs` 输出一致（cls/patch/patch_mask）。
    """
    head.to(device).eval()
    n = int(next(iter(tokens.values())).shape[0])
    logits_parts: list[np.ndarray] = []
    feat_parts: list[np.ndarray] = []
    pw_parts: list[np.ndarray] = []
    lw_parts: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch: dict[str, torch.Tensor] = {}
        for k, v in tokens.items():
            if k == "layers":
                continue
            b = v[start:end].to(device)
            batch[k] = b.bool() if k == "patch_mask" else b.float()
        mask = batch.get("patch_mask")
        feat, info = head.readout.forward_with_attention(batch, mask)
        lg = head.head(feat)
        logits_parts.append(lg.float().cpu().numpy())
        feat_parts.append(feat.float().cpu().numpy())
        if with_attention:
            pw_parts.append(info["patch_weights"].float().cpu().numpy())
            lw = info.get("layer_weights")
            if lw is not None:
                lw_parts.append(lw.float().cpu().numpy())
    out: dict[str, np.ndarray | None] = {
        "logits": np.concatenate(logits_parts, axis=0),
        "features": np.concatenate(feat_parts, axis=0),
        "patch_weights": np.concatenate(pw_parts, axis=0) if pw_parts else None,
        "layer_weights": np.concatenate(lw_parts, axis=0) if lw_parts else None,
    }
    return out


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropy_np(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def camera_hash(camera_id: str) -> str:
    return hashlib.sha256(f"v33-camera|{camera_id}".encode()).hexdigest()[:12]


# ------------------------------------------------------------------ prediction records


def build_prediction_rows(
    *,
    split: str,
    image_ids: np.ndarray,
    y: np.ndarray,
    logits: np.ndarray,
    camera_ids: np.ndarray,
    years: np.ndarray,
    seed: int,
    checkpoint_sha: str,
    manifest_sha: str,
    quality_scores: np.ndarray | None = None,
    resolutions: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """逐样本预测记录（P1 要求的统一台账字段）。"""
    lg = np.asarray(logits, dtype=np.float64)
    probs = softmax_np(lg)
    pred = probs.argmax(axis=1)
    sorted_lg = np.sort(lg, axis=1)
    margin = sorted_lg[:, -1] - sorted_lg[:, -2]
    conf = probs.max(axis=1)
    ent = entropy_np(probs)
    yy = np.asarray(y, dtype=np.int64)
    rows: list[dict[str, Any]] = []
    n = len(yy)
    for i in range(n):
        row: dict[str, Any] = {
            "sample_id": str(image_ids[i]),
            "split": split,
            "true_label": CLASSES[int(yy[i])],
            "pred_label": CLASSES[int(pred[i])],
            "correct": int(pred[i] == yy[i]),
            "confidence": round(float(conf[i]), 6),
            "margin": round(float(margin[i]), 6),
            "entropy": round(float(ent[i]), 6),
            "camera_id_hash": camera_hash(str(camera_ids[i])),
            "year_bucket": str(years[i]),
            "seed": int(seed),
            "checkpoint_sha": checkpoint_sha,
            "manifest_sha": manifest_sha,
        }
        if quality_scores is not None:
            row["quality_score"] = round(float(quality_scores[i]), 4)
        if resolutions is not None:
            row["resolution"] = str(resolutions[i])
        for c, name in enumerate(CLASSES):
            row[f"logit_{name}"] = round(float(lg[i, c]), 6)
        for c, name in enumerate(CLASSES):
            row[f"prob_{name}"] = round(float(probs[i, c]), 6)
        rows.append(row)
    return rows


def prediction_arrays(
    *,
    split: str,
    image_ids: np.ndarray,
    y: np.ndarray,
    logits: np.ndarray,
    camera_ids: np.ndarray,
    years: np.ndarray,
    seed: int,
    checkpoint_sha: str,
    manifest_sha: str,
    features: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """逐样本预测数组（npz 存储用）。"""
    probs = softmax_np(logits)
    lg = np.asarray(logits, dtype=np.float64)
    sorted_lg = np.sort(lg, axis=1)
    out: dict[str, np.ndarray] = {
        "image_ids": np.asarray(image_ids).astype(str),
        "y": np.asarray(y, dtype=np.int64),
        "logits": np.asarray(logits, dtype=np.float32),
        "probs": probs.astype(np.float32),
        "pred": probs.argmax(axis=1).astype(np.int64),
        "confidence": probs.max(axis=1).astype(np.float32),
        "margin": (sorted_lg[:, -1] - sorted_lg[:, -2]).astype(np.float32),
        "entropy": entropy_np(probs).astype(np.float32),
        "camera_ids": np.asarray(camera_ids).astype(str),
        "years": np.asarray(years).astype(str),
        "seed": np.asarray([seed], dtype=np.int64),
        "checkpoint_sha": np.asarray([checkpoint_sha]),
        "manifest_sha": np.asarray([manifest_sha]),
        "split": np.asarray([split]),
    }
    if features is not None:
        out["features"] = np.asarray(features, dtype=np.float32)
    return out


def attention_entropy_np(weights: np.ndarray) -> np.ndarray:
    w = torch.from_numpy(np.asarray(weights, dtype=np.float32))
    return attention_entropy(w).numpy()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def current_env_info() -> dict[str, Any]:
    import platform

    import timm

    return {
        "generated_at": now_iso(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cpu_count": os.cpu_count(),
        "git_branch": git_branch(),
        "git_commit": git_commit(),
        "git_status": git_status_short(),
        "nvidia_smi": _run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv",
            ]
        ),
        "gpu_inventory": gpu_inventory(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
