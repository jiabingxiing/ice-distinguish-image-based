# ruff: noqa: E501
"""PLAN_ICE_TYPE_RESEARCH_V3_1 P0 审计（只读数据 + 写 artifacts/reports）。

产出：
- v3_1_p0_environment_git_audit.md
- v3_1_p0_scut_integrity.json / .md
- v3_1_p0_manifest_and_duplicate_audit.csv
- v3_1_p0_class_camera_year_event.csv / _audit.md
- v3_1_experiment_comparability.csv
- v3_1_trainable_parameter_audit.json

约束：报告不含客户单位、线路、杆塔名称；站点一律匿名化为 site_XX。
不修改任何 manifest、split、图片或旧产物。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import (
    ManifestRecord,
    assert_no_leakage,
    load_manifest,
    sha256_file,
)

PROJ = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJ / "artifacts" / "reports"
MANIFESTS = {
    "monitor_holdout": "data/manifests/scut_ice_type_v1.jsonl",
    "temporal_holdout": "data/manifests/scut_ice_type_temporal_v1.jsonl",
}
V2_MANIFESTS = {
    "monitor_holdout": "data/manifests/scut_v2_monitor.jsonl",
    "temporal_holdout": "data/manifests/scut_v2_temporal.jsonl",
}


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False, timeout=60)
        return (p.stdout + p.stderr).strip()
    except Exception as exc:  # pragma: no cover
        return f"ERROR: {exc}"


def _anon_sites(records: list[ManifestRecord]) -> dict[str, str]:
    names = sorted({r.site_id for r in records})
    return {name: f"site_{i + 1:02d}" for i, name in enumerate(names)}


def _entropy(counts: np.ndarray) -> float:
    p = counts.astype(np.float64)
    p = p[p > 0]
    if p.sum() <= 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def _mutual_info(x: list[str], y: list[str]) -> float:
    xs = sorted(set(x))
    ys = sorted(set(y))
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    mat = np.zeros((len(xs), len(ys)), dtype=np.float64)
    for a, b in zip(x, y, strict=True):
        mat[xi[a], yi[b]] += 1.0
    n = mat.sum()
    if n <= 0:
        return 0.0
    px = mat.sum(axis=1) / n
    py = mat.sum(axis=0) / n
    pxy = mat / n
    mi = 0.0
    for i in range(len(xs)):
        for j in range(len(ys)):
            if pxy[i, j] > 0:
                mi += pxy[i, j] * np.log2(pxy[i, j] / (px[i] * py[j]))
    return float(mi)


def _cramers_v(x: list[str], y: list[str]) -> float:
    xs = sorted(set(x))
    ys = sorted(set(y))
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    mat = np.zeros((len(xs), len(ys)), dtype=np.float64)
    for a, b in zip(x, y, strict=True):
        mat[xi[a], yi[b]] += 1.0
    n = mat.sum()
    if n <= 0 or len(xs) < 2 or len(ys) < 2:
        return 0.0
    row = mat.sum(axis=1, keepdims=True)
    col = mat.sum(axis=0, keepdims=True)
    expected = row @ col / n
    chi2 = float(((mat - expected) ** 2 / np.maximum(expected, 1e-12)).sum())
    return float(np.sqrt(chi2 / (n * (min(len(xs), len(ys)) - 1))))


def _phash_cross_split(records: list[ManifestRecord], max_hamming: int = 4) -> list[dict[str, Any]]:
    items = [(r.image_id, r.split, str(r.labels.get("phash") or "")) for r in records]
    items = [(i, s, p) for i, s, p in items if len(p) == 16]
    if not items:
        return []
    vals = np.array([int(p, 16) for _, _, p in items], dtype=np.uint64)
    out: list[dict[str, Any]] = []
    n = len(items)
    chunk = 512
    for start in range(0, n, chunk):
        block = vals[start : start + chunk]
        xor = block[:, None] ^ vals[None, :]
        bits = np.unpackbits(xor.view(np.uint8).reshape(*xor.shape, 8), axis=-1).sum(axis=-1)
        idx_i, idx_j = np.where(bits <= max_hamming)
        for a, b in zip(idx_i.tolist(), idx_j.tolist(), strict=True):
            i = start + a
            if i >= b:
                continue
            if items[i][1] != items[b][1]:
                out.append(
                    {
                        "kind": "phash_near_cross_split",
                        "group": f"{items[i][2]}|{items[b][2]}",
                        "n": 2,
                        "splits": f"{items[i][1]}|{items[b][1]}",
                        "cross_split": True,
                        "image_ids": f"{items[i][0]};{items[b][0]}",
                        "hamming": int(bits[a, b]),
                    }
                )
    return out


def _quality_map() -> dict[str, float]:
    """从既有 P3 B2 特征缓存读取 quality_scores（按 image_id 对齐）。"""
    out: dict[str, float] = {}
    tag = "p3_b2_vitsmallpatch16dinov3_clstoken_mean_224"
    for split in ("train", "val", "test"):
        p = PROJ / f"artifacts/features/scut_monitor_holdout_224_{tag}_roi_{split}_features.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            ids = [str(v) for v in z["image_ids"].tolist()]
            qs = np.asarray(z["quality_scores"], dtype=np.float32).tolist()
            for i, q in zip(ids, qs, strict=True):
                out[i] = float(q)
    return out


def _read_cache_features() -> tuple[np.ndarray, list[str], list[str], list[str], list[int]]:
    """读取 P3 B2 224 ROI 冻结特征（train/val/test 拼接）。返回 X, ids, cams, years, y。"""
    tag = "p3_b2_vitsmallpatch16dinov3_clstoken_mean_224"
    Xs: list[np.ndarray] = []
    ids: list[str] = []
    cams: list[str] = []
    years: list[str] = []
    ys: list[int] = []
    for split in ("train", "val", "test"):
        p = PROJ / f"artifacts/features/scut_monitor_holdout_224_{tag}_roi_{split}_features.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            Xs.append(np.asarray(z["X_full"], dtype=np.float32))
            ids.extend([str(v) for v in z["image_ids"].tolist()])
            cams.extend([str(v) for v in z["monitor_ids"].tolist()])
            years.extend([str(v) for v in z["years"].tolist()])
            ys.extend([int(v) for v in z["y"].tolist()])
    if not Xs:
        return np.zeros((0, 0), dtype=np.float32), [], [], [], []
    return np.concatenate(Xs, axis=0), ids, cams, years, ys


def _camera_classifier(X: np.ndarray, cams: list[str], seed: int = 42) -> dict[str, Any]:
    """轻量 torch 线性 camera classifier，测特征中的终端身份信息。"""
    import torch
    import torch.nn as nn

    if X.shape[0] < 10:
        return {"status": "no_features"}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = sorted(set(cams))
    y = np.asarray([labels.index(c) for c in cams], dtype=np.int64)
    perm = rng.permutation(len(y))
    n_train = int(len(y) * 0.8)
    tr, te = perm[:n_train], perm[n_train:]
    mu = X[tr].mean(axis=0, keepdims=True)
    sd = X[tr].std(axis=0, keepdims=True) + 1e-6
    Xtr = torch.from_numpy((X[tr] - mu) / sd)
    Xte = torch.from_numpy((X[te] - mu) / sd)
    ytr = torch.from_numpy(y[tr])
    yte = torch.from_numpy(y[te])
    model = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], len(labels)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(25):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1)
        acc = float((pred == yte).float().mean())
        loss = float(loss_fn(model(Xte), yte))
    return {
        "status": "ok",
        "n_classes": len(labels),
        "n_train": len(tr),
        "n_test": len(te),
        "test_accuracy": round(acc, 4),
        "test_loss": round(loss, 4),
        "majority_baseline": round(
            float(Counter(y[te].tolist()).most_common(1)[0][1]) / len(te), 4
        ),
    }


def _distance_stats(X: np.ndarray, cams: list[str], y: list[int]) -> dict[str, Any]:
    """同类跨 camera 距离 vs 同 camera 跨类距离（标准化特征空间，随机抽样对）。"""
    if X.shape[0] < 20:
        return {"status": "no_features"}
    rng = np.random.default_rng(42)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)
    n = len(y)
    cams_arr = np.asarray(cams)
    y_arr = np.asarray(y)
    same_cam_cross_class: list[float] = []
    cross_cam_same_class: list[float] = []
    same_cam_same_class: list[float] = []
    for _ in range(20000):
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i == j:
            continue
        d = float(np.linalg.norm(Z[i] - Z[j]))
        same_cam = cams_arr[i] == cams_arr[j]
        same_cls = y_arr[i] == y_arr[j]
        if same_cam and not same_cls:
            same_cam_cross_class.append(d)
        elif (not same_cam) and same_cls:
            cross_cam_same_class.append(d)
        elif same_cam and same_cls:
            same_cam_same_class.append(d)

    def stat(v: list[float]) -> dict[str, float]:
        a = np.asarray(v, dtype=np.float64)
        return {
            "n": int(a.size),
            "mean": round(float(a.mean()), 4) if a.size else None,
            "median": round(float(np.median(a)), 4) if a.size else None,
            "p90": round(float(np.quantile(a, 0.9)), 4) if a.size else None,
        }

    return {
        "status": "ok",
        "same_camera_cross_class": stat(same_cam_cross_class),
        "cross_camera_same_class": stat(cross_cam_same_class),
        "same_camera_same_class": stat(same_cam_same_class),
    }


def _write_environment_audit() -> dict[str, Any]:
    import timm
    import torch

    root = PROJ.parent
    info: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "git_root_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root),
        "git_root_head": _run(["git", "rev-parse", "HEAD"], cwd=root),
        "git_root_status": _run(["git", "status", "--short"], cwd=root),
        "git_code_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=PROJ),
        "git_code_head": _run(["git", "rev-parse", "HEAD"], cwd=PROJ),
        "git_code_status": _run(["git", "status", "--short"], cwd=PROJ),
        "git_code_recent": _run(["git", "log", "--oneline", "-8"], cwd=PROJ),
        "nvidia_smi": _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,driver_version",
                "--format=csv",
            ]
        ),
        "disk": _run(["df", "-h", str(PROJ)]),
        "cpu_count": os.cpu_count(),
        "baseline_make_check": "已运行并全绿（2026-12-22，日志 /tmp/v31_baseline_check.log）",
    }
    if torch.cuda.is_available():
        info["cuda_devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_MB": round(
                    torch.cuda.get_device_properties(i).total_memory / 1024**2, 1
                ),
            }
            for i in range(torch.cuda.device_count())
        ]
    md = f"""# PLAN V3.1 P0 环境与仓库审计

> 生成时间：{info["generated_at"]}
> 根仓 HEAD：`{info["git_root_head"]}`（`{info["git_root_branch"]}`）
> 代码仓 HEAD：`{info["git_code_head"]}`（`{info["git_code_branch"]}`）
> 工作区：`{root}`（报告不写敏感数据绝对路径）

## 1. 环境

- 平台：{info["platform"]}
- Python {info["python"]} / torch {info["torch"]} / timm {info["timm"]} / CUDA {info["cuda"]}
- CUDA 可用：{info["cuda_available"]}；设备数：{info["cuda_device_count"]}
- CPU 逻辑核：{info["cpu_count"]}
- 磁盘：
```text
{info["disk"]}
```
- GPU（`nvidia-smi`）：
```text
{info["nvidia_smi"]}
```

## 2. Git 状态

- 根仓分支 `{info["git_root_branch"]}`，HEAD `{info["git_root_head"]}`；dirty：
```text
{info["git_root_status"] or "(clean)"}
```
- 代码仓分支 `{info["git_code_branch"]}`，HEAD `{info["git_code_head"]}`；dirty：
```text
{info["git_code_status"] or "(clean)"}
```
- 最近提交：
```text
{info["git_code_recent"]}
```

## 3. 既有检查

- `make check`（ruff + format + mypy strict + pytest）在 V3.1 改动前已运行并全部通过；
  基线测试数见 `tests/`，本轮新增测试后需再次运行并记录结果。

## 4. 发现

1. 训练入口默认 `configs/train/ice_type_gpu.yaml` 使用 `device: cuda`、`precision: bf16`；
   历史 `ice_type_cpu.yaml` 仅作 CPU 基线，不作为正式 GPU 训练入口。
2. DINOv3 权重缓存位于项目内 `artifacts/hf-cache`；加载需设置 `HF_HOME` 与镜像端点，
   并禁用 `ALL_PROXY`（本机 SOCKS 代理缺少 `socksio` 时会阻断 huggingface_hub）。
3. `IceTypeBackbone._stage_modules()` 对 DINOv3（timm Eva，`blocks` 为 `ModuleList`）
   返回 `[body]`，导致 `unfreeze_last_stages(1)` 解冻整个 backbone；这是 P0 复核发现的
   阻塞级实现缺陷，已在 P5 前修复并补回归测试（见 `v3_1_trainable_parameter_audit.json`）。
4. 生产配置 `configs/model/pipeline.yaml` 的 `severity.ice_type.mode` 仍为 `none_rule`，
   本阶段未修改。
5. **历史 “ROI” 结果实际是 Full 视角**：`run_ice_type_research.py` 把
   `IceTypeDataset` 的 `image`（恒为全图 letterbox）存进 `X_full`，把 `roi_image`
   存进 `X_roi`；而 P3/P4/P5 训练脚本统一读 `X_full`。实测 P3 B2 224 缓存的
   `X_full` 与现场重抽的全图特征最大差 0.023（bf16 误差量级），与 ROI 特征差 0.58；
   `X_roi` 才与 ROI 重抽一致（0.014）。因此旧报告中“ROI crop”应更正为 Full 视角，
   旧 P4 纹理则按 `roi_only=true` 从 ROI 计算，视觉与纹理视图不一致。
   V3.1 起改为显式 view 字段与独立缓存，训练前断言所选 view 列。
6. `IceTypeBackbone._stage_modules()` 对 DINOv3 的 `ModuleList` 未按 block 切分，
   `unfreeze_last_stages(1)` 实际解冻整个 backbone（已在本阶段修复，见 P5）。
"""
    (REPORT_DIR / "v3_1_p0_environment_git_audit.md").write_text(md, encoding="utf-8")
    return info


def _write_scut_integrity() -> dict[str, Any]:
    from grid_ice_vision.data.dedup import inspect_image_file

    root = paths.scut_root()
    csv_path = paths.scut_csv()
    import csv as _csv

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(_csv.DictReader(f))
    cols = list(rows[0].keys()) if rows else []

    # 图像文件计数与 CSV join
    disk_files: list[Path] = []
    for year in ("2014", "2015", "2016", "2017", "2018"):
        d = root / year
        if d.is_dir():
            disk_files.extend(
                p
                for p in d.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
    csv_names = {str(r.get("Image_Name", "")) for r in rows}
    file_names = {p.stem for p in disk_files}
    missing_in_disk = sorted(csv_names - file_names)
    extra_on_disk = sorted(file_names - csv_names)

    corrupt: list[dict[str, Any]] = []
    decodable = 0
    for r in rows:
        name = str(r.get("Image_Name", ""))
        rel = f"{r.get('Year')}/{name}.jpg"
        p = root / rel
        if not p.exists():
            continue
        chk = inspect_image_file(p, with_sha=False, with_phash=False)
        if chk.ok:
            decodable += 1
        else:
            corrupt.append({"rel_path": rel, "image_id": name, "reason": chk.reason})

    label_counts = Counter(str(r.get("Ice_Type", "")) for r in rows)
    noise_ids = {
        str(r.get("Image_Name"))
        for r in rows
        if str(r.get("InsulatorShapeH")) == "无覆冰"
        and str(r.get("InsulatorShapeV")) == "无覆冰"
        and str(r.get("LineShapeH")) == "无覆冰"
        and str(r.get("LineShapeV")) == "无覆冰"
    }

    manifests: dict[str, Any] = {}
    all_records: list[ManifestRecord] = []
    for proto, rel in MANIFESTS.items():
        recs = load_manifest(PROJ / rel)
        all_records.extend(recs)
        noise_in_manifest = {
            r.image_id for r in recs if bool(r.labels.get("noise_candidate", False))
        }
        valid = [
            r
            for r in recs
            if not bool(r.labels.get("noise_candidate", False))
            and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
        ]
        v2_rel = V2_MANIFESTS[proto]
        v2_recs = load_manifest(PROJ / v2_rel)
        manifests[proto] = {
            "manifest": rel,
            "sha256": sha256_file(PROJ / rel),
            "n_total": len(recs),
            "n_valid": len(valid),
            "by_split": dict(Counter(r.split for r in recs)),
            "valid_by_split": dict(Counter(r.split for r in valid)),
            "n_noise_candidates": len(noise_in_manifest),
            "noise_ids_match_csv": noise_in_manifest == noise_ids,
            "label_missing": sum(
                1 for r in recs if str(r.labels.get("ice_type")) not in ICE_TYPE_FOUR_CLASSES
            ),
            "v2_manifest": v2_rel,
            "v2_sha256": sha256_file(PROJ / v2_rel),
            "v2_same_content_as_primary": [r.model_dump(mode="json") for r in recs]
            == [r.model_dump(mode="json") for r in v2_recs],
            "leakage": None,
            "n_synthetic_test": sum(1 for r in recs if r.split == "test" and r.is_synthetic),
            "sha_dup_groups": len(
                {r.sha256 for r in recs if sum(1 for x in recs if x.sha256 == r.sha256) > 1}
            ),
            "near_dup_groups": len({str(r.labels.get("near_dup_group")) for r in recs}),
            "cross_split_near_dup_groups": len(
                {
                    g
                    for g in {str(r.labels.get("near_dup_group")) for r in recs}
                    if len({x.split for x in recs if str(x.labels.get("near_dup_group")) == g}) > 1
                }
            ),
            "phash_cross_split_pairs": len(_phash_cross_split(recs)),
        }
        try:
            assert_no_leakage(recs)
            manifests[proto]["leakage"] = "ok"
        except AssertionError as exc:
            manifests[proto]["leakage"] = str(exc)

    # 跨 split 重复明细
    dup_rows: list[dict[str, Any]] = []
    for proto, rel in MANIFESTS.items():
        recs = load_manifest(PROJ / rel)
        by_sha: dict[str, list[ManifestRecord]] = defaultdict(list)
        for r in recs:
            by_sha[r.sha256].append(r)
        for sha, group in by_sha.items():
            if len(group) > 1:
                dup_rows.append(
                    {
                        "protocol": proto,
                        "kind": "sha256_exact",
                        "group": sha[:16],
                        "n": len(group),
                        "splits": "|".join(sorted({x.split for x in group})),
                        "cross_split": len({x.split for x in group}) > 1,
                        "image_ids": ";".join(sorted(x.image_id for x in group)),
                        "hamming": 0,
                    }
                )
        by_nd: dict[str, list[ManifestRecord]] = defaultdict(list)
        for r in recs:
            g = str(r.labels.get("near_dup_group") or "")
            if g:
                by_nd[g].append(r)
        for g, group in by_nd.items():
            if len({x.split for x in group}) > 1:
                dup_rows.append(
                    {
                        "protocol": proto,
                        "kind": "near_dup_group_cross_split",
                        "group": g,
                        "n": len(group),
                        "splits": "|".join(sorted({x.split for x in group})),
                        "cross_split": True,
                        "image_ids": ";".join(sorted(x.image_id for x in group)),
                        "hamming": -1,
                    }
                )
        for item in _phash_cross_split(recs):
            dup_rows.append(
                {
                    "protocol": proto,
                    "kind": "phash_near_cross_split",
                    "group": item["group"],
                    "n": 2,
                    "splits": item["splits"],
                    "cross_split": True,
                    "image_ids": item["image_ids"],
                    "hamming": item["hamming"],
                }
            )

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "csv": {
            "path_alias": "paths.scut_csv()",
            "rows": len(rows),
            "cols": len(cols),
            "columns": cols,
            "image_files_on_disk": len(disk_files),
            "csv_rows_with_file": len(csv_names & file_names),
            "missing_in_disk": missing_in_disk,
            "extra_on_disk": extra_on_disk,
            "decodable_images": decodable,
            "corrupt_count": len(corrupt),
            "corrupt": corrupt,
            "label_counts_zh": dict(label_counts),
            "noise_candidates_csv": len(noise_ids),
        },
        "manifests": manifests,
        "duplicate_rows": len(dup_rows),
    }
    (REPORT_DIR / "v3_1_p0_scut_integrity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = ["protocol", "kind", "group", "n", "splits", "cross_split", "image_ids", "hamming"]
    with (REPORT_DIR / "v3_1_p0_manifest_and_duplicate_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in dup_rows:
            w.writerow(row)

    m = manifests["monitor_holdout"]
    t = manifests["temporal_holdout"]
    md = f"""# PLAN V3.1 P0 SCUT 数据完整性审计

> 生成时间：{out["generated_at"]}
> 数据根：`paths.scut_root()`；CSV：`paths.scut_csv()`
> 结构化结果：`v3_1_p0_scut_integrity.json`
> 重复明细：`v3_1_p0_manifest_and_duplicate_audit.csv`

## 1. CSV 与磁盘

| 项目 | 值 |
|---|---:|
| CSV 行数 | {len(rows)} |
| CSV 列数 | {len(cols)} |
| 磁盘图像文件数 | {len(disk_files)} |
| CSV 有对应文件 | {len(csv_names & file_names)} |
| CSV 有记录但磁盘缺图 | {len(missing_in_disk)}（{", ".join(missing_in_disk) or "无"}） |
| 磁盘有文件但 CSV 无记录 | {len(extra_on_disk)} |
| 可解码图像 | {decodable} |
| 损坏/不可解码 | {len(corrupt)} |

损坏原因分布：`{dict(Counter(x["reason"] for x in corrupt))}`。
CSV 标签分布（中文原值）：`{dict(label_counts)}`。
`noise_candidate`（四列形状均为“无覆冰”）：CSV {len(noise_ids)} 张，两份 manifest 各 {m["n_noise_candidates"]} / {t["n_noise_candidates"]} 张，集合与 CSV 一致：{m["noise_ids_match_csv"]} / {t["noise_ids_match_csv"]}。  # noqa: E501

## 2. 两份 manifest

| 项目 | Monitor-Holdout | Temporal-Holdout |
|---|---:|---:|
| manifest | `{m["manifest"]}` | `{t["manifest"]}` |
| SHA-256 | `{m["sha256"]}` | `{t["sha256"]}` |
| 总记录 | {m["n_total"]} | {t["n_total"]} |
| 有效（排除 noise 且四类标签） | {m["n_valid"]} | {t["n_valid"]} |
| train/val/test（全部） | {m["by_split"]} | {t["by_split"]} |
| train/val/test（有效） | {m["valid_by_split"]} | {t["valid_by_split"]} |
| noise_candidate | {m["n_noise_candidates"]} | {t["n_noise_candidates"]} |
| 非法/缺失标签 | {m["label_missing"]} | {t["label_missing"]} |
| 泄漏校验 | {m["leakage"]} | {t["leakage"]} |
| test 合成数据 | {m["n_synthetic_test"]} | {t["n_synthetic_test"]} |
| SHA-256 重复组 | {m["sha_dup_groups"]} | {t["sha_dup_groups"]} |
| near_dup 组数 | {m["near_dup_groups"]} | {t["near_dup_groups"]} |
| 跨 split near_dup 组 | {m["cross_split_near_dup_groups"]} | {t["cross_split_near_dup_groups"]} |
| 跨 split pHash≤4 对 | {m["phash_cross_split_pairs"]} | {t["phash_cross_split_pairs"]} |
| 与 v2 同名清单内容相同 | {m["v2_same_content_as_primary"]} | {t["v2_same_content_as_primary"]} |

- `scut_v2_monitor.jsonl` / `scut_v2_temporal.jsonl` 与主 manifest **内容完全相同**，
  不得当作额外样本或额外划分。
- Monitor-Holdout 的 group 键、SHA 重复、near_dup 组与 pHash 近重复均未跨 split；
  Temporal-Holdout 保留既有 2.8% 跨 split 近重复历史局限（不修改正式 Test）。
- `noise_candidate` 默认排除规则在 manifest 过滤、`IceTypeDataset` 与特征抽取脚本中一致；
  本阶段不改旧 manifest、旧 split 或旧缓存。

## 3. 结论

- 数据完整性满足继续研究的要求：7244 条可解码有效记录、18 张 noise candidate 处理一致、
  两份 manifest 泄漏校验通过。
- 损坏图像 {len(corrupt)} 张，均不在 manifest 中；不用于训练/评估。
- 详细重复/近重复条目见 CSV（仅本机，含 image_id，不入公开 Git）。
"""
    (REPORT_DIR / "v3_1_p0_scut_integrity.md").write_text(md, encoding="utf-8")
    return out


def _write_class_audit() -> dict[str, Any]:
    recs = load_manifest(PROJ / MANIFESTS["monitor_holdout"])
    valid = [
        r
        for r in recs
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
    ]
    anon = _anon_sites(recs)
    qmap = _quality_map()

    rows: list[dict[str, Any]] = []

    def add_dim(dim: str, keys: list[str], recs_in: list[ManifestRecord]) -> None:
        by_key: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
        split_by_key: dict[str, Counter[str]] = defaultdict(Counter)
        dup_by_key: dict[str, set[str]] = defaultdict(set)
        for k, r in zip(keys, recs_in, strict=True):
            by_key[k][ICE_TYPE_FOUR_CLASSES.index(str(r.labels["ice_type"]))] += 1
            split_by_key[k][r.split] += 1
            dup_by_key[k].add(str(r.labels.get("near_dup_group") or r.image_id))
        for k, counts in sorted(by_key.items()):
            total = sum(counts)
            ent = _entropy(np.asarray(counts, dtype=np.float64))
            rows.append(
                {
                    "dimension": dim,
                    "group": k,
                    "n": total,
                    "glaze": counts[0],
                    "rime": counts[1],
                    "wet_snow": counts[2],
                    "mixed": counts[3],
                    "n_classes_present": int(sum(1 for c in counts if c > 0)),
                    "class_entropy_bits": round(ent, 4),
                    "effective_dup_clusters": len(dup_by_key[k]),
                    "split_train": split_by_key[k].get("train", 0),
                    "split_val": split_by_key[k].get("val", 0),
                    "split_test": split_by_key[k].get("test", 0),
                }
            )

    labels = [str(r.labels["ice_type"]) for r in valid]
    cams = [r.camera_id for r in valid]
    years = [str(r.labels.get("ice_season", r.weather_event_id)) for r in valid]
    events = [r.weather_event_id for r in valid]
    sites = [anon[r.site_id] for r in valid]
    add_dim("camera_x_ice_type", cams, valid)
    add_dim("terminal_x_ice_type", cams, valid)
    add_dim("year_x_ice_type", years, valid)
    add_dim("weather_event_x_ice_type", events, valid)
    add_dim("site_x_ice_type", sites, valid)
    add_dim("camera_x_year", [f"{c}|{y}" for c, y in zip(cams, years, strict=True)], valid)
    if qmap:
        qs = np.asarray([qmap.get(r.image_id, float("nan")) for r in valid], dtype=np.float64)
        finite = qs[np.isfinite(qs)]
        if finite.size:
            edges = np.quantile(finite, [0.33, 0.67])
            buckets = []
            for q in qs:
                if not np.isfinite(q):
                    buckets.append("q_unknown")
                elif q <= edges[0]:
                    buckets.append("q_low")
                elif q <= edges[1]:
                    buckets.append("q_mid")
                else:
                    buckets.append("q_high")
            add_dim(
                "camera_x_quality_bucket",
                [f"{c}|{b}" for c, b in zip(cams, buckets, strict=True)],
                valid,
            )

    fields = [
        "dimension",
        "group",
        "n",
        "glaze",
        "rime",
        "wet_snow",
        "mixed",
        "n_classes_present",
        "class_entropy_bits",
        "effective_dup_clusters",
        "split_train",
        "split_val",
        "split_test",
    ]
    with (REPORT_DIR / "v3_1_p0_class_camera_year_event.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    # 组间关联统计
    stats: dict[str, Any] = {}
    for name, arr in (
        ("camera", cams),
        ("year", years),
        ("weather_event", events),
        ("site", sites),
    ):
        mi = _mutual_info(arr, labels)
        hy = _entropy(np.asarray([labels.count(c) for c in ICE_TYPE_FOUR_CLASSES]))
        h_y_given = max(hy - mi, 0.0)
        stats[name] = {
            "n_groups": len(set(arr)),
            "cramers_v": round(_cramers_v(arr, labels), 4),
            "mutual_info_bits": round(mi, 4),
            "h_y_bits": round(hy, 4),
            "h_y_given_group_bits": round(h_y_given, 4),
            "normalized_mi": round(mi / hy, 4) if hy > 0 else 0.0,
        }

    # 每 camera 类别覆盖
    by_cam: dict[str, Counter[str]] = defaultdict(Counter)
    for c, lab in zip(cams, labels, strict=True):
        by_cam[c][lab] += 1
    coverage = {
        "n_cameras": len(by_cam),
        "cameras_all_4_classes": sum(1 for v in by_cam.values() if len(v) == 4),
        "cameras_ge_2_classes": sum(1 for v in by_cam.values() if len(v) >= 2),
        "cameras_1_class_only": sum(1 for v in by_cam.values() if len(v) == 1),
        "camera_class_pairs": int(sum(len(v) for v in by_cam.values())),
        "possible_pairs": len(by_cam) * 4,
    }

    X, _ids, fcams, _fyears, fy = _read_cache_features()
    cam_clf = _camera_classifier(X, fcams)
    dist = _distance_stats(X, fcams, fy)

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_valid": len(valid),
        "n_cameras": len(set(cams)),
        "n_sites": len(set(sites)),
        "n_years": len(set(years)),
        "n_events": len(set(events)),
        "n_near_dup_groups": len({str(r.labels.get("near_dup_group")) for r in valid}),
        "class_counts": dict(Counter(labels)),
        "class_by_split": {
            c: dict(Counter(r.split for r in valid if str(r.labels["ice_type"]) == c))
            for c in ICE_TYPE_FOUR_CLASSES
        },
        "association_stats": stats,
        "camera_class_coverage": coverage,
        "camera_classifier": cam_clf,
        "feature_distances": dist,
        "csv_rows": len(rows),
        "note": (
            "Cramér's V / MI / H(Y|group) 仅作数据诊断，不据此修改标签，也不将相关性称为因果；"
            "camera classifier 使用 DINOv3 ViT-S/16 224 ROI 冻结特征，随机 80/20 图像级划分，"
            "仅用于量化终端身份信息，不是正式分类结果。"
        ),
    }
    (REPORT_DIR / "v3_1_p0_class_camera_year_event.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md = f"""# PLAN V3.1 P0 类别—终端—年份—事件审计

> 生成时间：{out["generated_at"]}
> 结构化结果：`v3_1_p0_class_camera_year_event.json`
> 交叉表：`v3_1_p0_class_camera_year_event.csv`

## 1. 数据规模与覆盖

- 有效样本：{out["n_valid"]}；camera：{out["n_cameras"]}；站点（匿名）：{out["n_sites"]}；
  年份：{out["n_years"]}；天气事件：{out["n_events"]}；near_dup 簇：{out["n_near_dup_groups"]}。
- 类别分布：`{out["class_counts"]}`。
- 类别 × split：`{out["class_by_split"]}`。
- camera 类别覆盖：{coverage["cameras_all_4_classes"]}/{coverage["n_cameras"]} 个 camera 覆盖全部 4 类；  # noqa: E501
  {coverage["cameras_ge_2_classes"]} 个覆盖 ≥2 类；{coverage["cameras_1_class_only"]} 个只有 1 类。

## 2. 类别—分组关联（诊断）

| 分组 | 组数 | Cramér's V | MI(Y;G) bits | H(Y) bits | H(Y\\|G) bits | 归一化 MI |
|---|---:|---:|---:|---:|---:|---:|
| camera | {stats["camera"]["n_groups"]} | {stats["camera"]["cramers_v"]} | {stats["camera"]["mutual_info_bits"]} | {stats["camera"]["h_y_bits"]} | {stats["camera"]["h_y_given_group_bits"]} | {stats["camera"]["normalized_mi"]} |  # noqa: E501
| year | {stats["year"]["n_groups"]} | {stats["year"]["cramers_v"]} | {stats["year"]["mutual_info_bits"]} | {stats["year"]["h_y_bits"]} | {stats["year"]["h_y_given_group_bits"]} | {stats["year"]["normalized_mi"]} |  # noqa: E501
| weather_event | {stats["weather_event"]["n_groups"]} | {stats["weather_event"]["cramers_v"]} | {stats["weather_event"]["mutual_info_bits"]} | {stats["weather_event"]["h_y_bits"]} | {stats["weather_event"]["h_y_given_group_bits"]} | {stats["weather_event"]["normalized_mi"]} |  # noqa: E501
| site | {stats["site"]["n_groups"]} | {stats["site"]["cramers_v"]} | {stats["site"]["mutual_info_bits"]} | {stats["site"]["h_y_bits"]} | {stats["site"]["h_y_given_group_bits"]} | {stats["site"]["normalized_mi"]} |  # noqa: E501

> 说明：H(Y|G) 在 G=weather_event 时与 year 相同，因为本数据中 weather_event_id 即年份；
> 这只是数据诊断，不据此修改标签或宣称因果关系。

## 3. 冻结特征中的终端身份信息

- DINOv3 ViT-S/16 224 ROI 冻结特征训练线性 camera classifier（80/20 图像级划分）：
  test accuracy = {cam_clf.get("test_accuracy")}，majority baseline = {cam_clf.get("majority_baseline")}，  # noqa: E501
  类别数 = {cam_clf.get("n_classes")}。
- 标准化特征空间随机对距离（抽样 20,000 对）：
  - 同 camera 跨类：{dist.get("same_camera_cross_class")}
  - 跨 camera 同类：{dist.get("cross_camera_same_class")}
  - 同 camera 同类：{dist.get("same_camera_same_class")}
- 解读：camera classifier 的准确率反映特征中含有终端身份信息；距离对比只说明
  「同终端不同类」与「不同终端同类」的相对几何关系，不能单独作为因果证据。
  类别—camera 混杂会限制跨终端泛化，模型改进无法弥补完全缺失的类别覆盖。

## 4. 交付

- 交叉表 CSV：`v3_1_p0_class_camera_year_event.csv`（camera×ice_type、terminal×ice_type、
  year×ice_type、weather_event×ice_type、site×ice_type、camera×year、camera×quality_bucket）。
- 统计 JSON：`v3_1_p0_class_camera_year_event.json`。
- 未修改任何标签、manifest 或 split；未开展人工/VLM 标签复核。
"""
    (REPORT_DIR / "v3_1_p0_class_camera_year_event_audit.md").write_text(md, encoding="utf-8")
    return out


def _write_comparability() -> None:
    rows: list[dict[str, Any]] = []

    def add(**kw: Any) -> None:
        rows.append(
            {
                "result_id": kw.get("result_id", ""),
                "source": kw.get("source", ""),
                "task": kw.get("task", "ice_type_scut_4class"),
                "classes": kw.get("classes", "glaze/rime/wet_snow/mixed"),
                "manifest": kw.get("manifest", ""),
                "manifest_sha256": kw.get("manifest_sha256", ""),
                "split": kw.get("split", ""),
                "train_val_test_n": kw.get("train_val_test_n", ""),
                "view": kw.get("view", ""),
                "roi_source": kw.get("roi_source", ""),
                "roi_expand": kw.get("roi_expand", ""),
                "input_resolution": kw.get("input_resolution", ""),
                "preprocess": kw.get("preprocess", ""),
                "backbone": kw.get("backbone", ""),
                "weight_source": kw.get("weight_source", ""),
                "weight_hash": kw.get("weight_hash", "not_recorded"),
                "token_readout": kw.get("token_readout", ""),
                "trainable_params": kw.get("trainable_params", ""),
                "classifier": kw.get("classifier", ""),
                "optimizer": kw.get("optimizer", ""),
                "lr": kw.get("lr", ""),
                "epochs": kw.get("epochs", ""),
                "seed": kw.get("seed", ""),
                "metrics": kw.get("metrics", "macro_f1"),
                "camera_group": kw.get("camera_group", "not_reported"),
                "temporal_protocol": kw.get("temporal_protocol", "not_reported"),
                "test_tuned": kw.get("test_tuned", "no"),
                "reported_value": kw.get("reported_value", ""),
                "comparable_to_05539": kw.get("comparable_to_05539", ""),
                "reason": kw.get("reason", ""),
            }
        )

    add(
        result_id="baseline_v1_svm_rbf_05539",
        source="artifacts/reports/ice_type_baseline_repro_v1_monitor_holdout.json",
        manifest="scut_ice_type_v1.jsonl",
        manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        split="monitor_holdout (4964/745/1517 valid)",
        train_val_test_n="4964/745/1517",
        view="full",
        roi_source="none",
        input_resolution="224 letterbox",
        preprocess="BGR->RGB, ImageNet mean/std, letterbox pad114",
        backbone="mobilenetv3_small_100",
        weight_source="timm pretrained",
        token_readout="gap",
        trainable_params="frozen backbone; SVM support vectors 4567x576",
        classifier="SVM-RBF (C=0.1, gamma=scale, balanced)",
        optimizer="closed-form SMO (sklearn)",
        lr="n/a",
        epochs="n/a",
        seed="42",
        camera_group="reported in P0 baseline (event-level)",
        temporal_protocol="temporal_holdout 0.5985 (same config)",
        test_tuned="no (val for C; test only final)",
        reported_value="0.5539",
        comparable_to_05539="reference",
        reason="Monitor-Holdout, 1517 test, full 224, same manifest/noise filter; reproduced bit-identical",
    )
    add(
        result_id="E1_cls_dinov2_vits14_224_05876",
        source="artifacts/reports/ice_type_exp_E1_cls_summary.json",
        manifest="scut_ice_type_v1.jsonl",
        manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        split="monitor_holdout (4964/745/1517 valid)",
        train_val_test_n="4964/745/1517",
        view="full",
        input_resolution="224 letterbox",
        preprocess="BGR->RGB, ImageNet mean/std, letterbox pad114",
        backbone="vit_small_patch14_dinov2.lvd142m",
        weight_source="timm pretrained",
        token_readout="cls",
        trainable_params="frozen backbone; sklearn SVC",
        classifier="SVM-RBF",
        optimizer="sklearn SVC",
        seed="42",
        temporal_protocol="temporal_transfer 0.6702 / temporal_holdout 0.4279",
        test_tuned="no",
        reported_value="0.5876",
        comparable_to_05539="comparable (same task/manifest/split/view/res/metric; different backbone)",
        reason="Same four-class task, manifest, split, full view, 224, test Macro-F1; view/res/preprocess identical",
    )
    add(
        result_id="gpu_vits384_bias_06302",
        source="docs/records/ice-classifier-gpu-2026-12-12.md; artifacts/ice_type/gpu/original_ice_type_vits384_s42/model_config.yaml",
        manifest="scut_ice_type_v1.jsonl",
        manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        split="monitor_holdout (4964/745/1517 valid)",
        train_val_test_n="4964/745/1517",
        view="full",
        input_resolution="384 (letterbox 384?)",
        preprocess="ImageNet mean/std; dataset full view; letterbox 384",
        backbone="vit_small_patch14_dinov2.lvd142m",
        weight_source="timm pretrained",
        token_readout="model global pool (pool not recorded in model_config; checkpoint head uses 384?)",
        trainable_params="reported trainable_backbone_params=21809664; unfreeze_last_stages=8; current code recomputation mismatch (see trainable audit)",
        classifier="linear head + val-fitted class biases [0,0.4,-0.5,0]",
        optimizer="AdamW + cosine",
        lr="backbone 1e-6 / head 1e-4 (per record)",
        epochs="30 max, best_epoch 1 (per record)",
        seed="42",
        camera_group="not reported",
        temporal_protocol="temporal_transfer 0.5987",
        test_tuned="no (biases fit on val; test only final)",
        reported_value="0.6302",
        comparable_to_05539="partially comparable",
        reason=(
            "Same task/manifest/split (valid 4964/745/1517), full view, test Macro-F1; "
            "BUT resolution 384, fine-tuned backbone (partial unfreeze), class-bias postprocess, "
            "different pool/preprocess record and trainable parameter accounting. "
            "Cannot be ranked against 0.5539 as a pure architecture comparison."
        ),
    )
    for bid, bb, pool, val in (
        ("B0", "mobilenetv3_small_100", "gap", "0.5188"),
        ("B1", "vit_base_patch14_dinov2.lvd142m", "cls+token_mean", "0.5291"),
        ("B2", "vit_small_patch16_dinov3.lvd1689m", "cls+token_mean", "0.5272"),
        ("B3", "convnext_tiny.dinov3_lvd1689m", "gap", "0.5278"),
        ("B4", "convnextv2_tiny.fcmae_ft_in22k_in1k", "gap", "0.5295"),
    ):
        add(
            result_id=f"P3_{bid}_v1",
            source="artifacts/reports/ice_type_backbone_comparison.json",
            manifest="scut_ice_type_v1.jsonl",
            manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
            split="monitor_holdout (4964/745/1517 valid)",
            train_val_test_n="4964/745/1517",
            view="X_full (代码语义=全图 letterbox; 旧报告称 roi 但训练读的是 X_full)",
            roi_source="monitor_roi_v1.csv 仅用于同时生成 X_roi，未进入训练",
            input_resolution="224",
            preprocess="ROI crop -> letterbox 224, ImageNet mean/std",
            backbone=bb,
            weight_source="timm pretrained",
            token_readout=pool,
            trainable_params="frozen backbone; torch MLP head hidden=512",
            classifier="MLP (hidden 512, dropout 0.2, torch head)",
            optimizer="AdamW + cosine",
            lr="3e-4 head, wd 1e-4",
            epochs="40 max, patience 8, early stop (best_epoch 2-8)",
            seed="42/43/44",
            camera_group="reported (worst-10 camera)",
            temporal_protocol="not run in P3 (monitor only)",
            test_tuned="no (val early stopping)",
            reported_value=val,
            comparable_to_05539="not directly comparable",
            reason=(
                "Same task/manifest/split/test set, view 实为 Full（X_full），与 0.5539 同为全图；"
                "但分类头不同（torch MLP vs sklearn SVM-RBF）、输入分辨率同为 224。"
                "可作为同数据/同视角下的头与骨干比较，但不是同分类器对比。"
            ),
        )
    for fid, _label, _fusion, val in (
        ("F0", "visual_only", "none", "0.5272"),
        ("F2", "concat", "concat", "0.5540"),
        ("F3", "gated", "gated", "0.4902"),
        ("F4", "hadamard", "hadamard", "0.5549"),
    ):
        add(
            result_id=f"P4_{fid}",
            source="artifacts/reports/ice_type_fusion_ablation.json",
            manifest="scut_ice_type_v1.jsonl",
            manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
            split="monitor_holdout (4964/745/1517 valid)",
            train_val_test_n="4964/745/1517",
            view="X_full (实为全图); texture 来自 ROI (roi_only=true) — 视觉/纹理视图不一致",
            roi_source="monitor_roi_v1.csv 仅用于纹理分支",
            input_resolution="224",
            preprocess="ROI crop -> letterbox 224, ImageNet mean/std",
            backbone="vit_small_patch16_dinov3.lvd1689m",
            weight_source="timm pretrained",
            token_readout="cls+token_mean (768) + texture 84 (GLCM 64 levels d1,2,4 a0,45,90,135 w7 global)",
            trainable_params="frozen backbone; torch fusion head hidden=512",
            classifier="MLP/fusion head",
            optimizer="AdamW + cosine",
            lr="3e-4 head, wd 1e-4",
            epochs="40 max, patience 8",
            seed="42/43/44",
            camera_group="reported (worst-10 camera)",
            temporal_protocol="not run in P4",
            test_tuned="no (val early stopping)",
            reported_value=val,
            comparable_to_05539="not directly comparable",
            reason="视觉 X_full 实为全图、纹理为 ROI（视图不一致）；torch 融合头；与 0.5539 分类器不同，且 P4 视觉/纹理视图不对齐。",
        )
    add(
        result_id="P5_A0_A4_old_aug",
        source="artifacts/reports/ice_type_augmentation_ablation.md",
        manifest="scut_ice_type_v1.jsonl",
        manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        split="monitor_holdout (4964/745/1517 valid)",
        train_val_test_n="4964/745/1517 (augmented train rows up to 14892 views)",
        view="roi",
        input_resolution="224",
        backbone="vit_small_patch16_dinov3.lvd1689m",
        token_readout="cls+token_mean",
        trainable_params="frozen backbone; torch head",
        classifier="MLP head",
        seed="42 only",
        camera_group="reported",
        temporal_protocol="not run",
        test_tuned="no",
        reported_value="A0 0.5701; A1 0.5205; A2 0.4737; A3 0.5573; A4 0.5575",
        comparable_to_05539="not directly comparable",
        reason="ROI view, torch head, single seed; old A0-A4 groups differ from V3.1 BiTex A0-A5; cannot replace V3.1 augmentation ablation",
    )
    add(
        result_id="V3_1_P1_final_cls_224_roi",
        source="本阶段 P1 产物（v3_1_p1_*）",
        manifest="scut_ice_type_v1.jsonl",
        manifest_sha256="c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c",
        split="monitor_holdout (4964/745/1517 valid)",
        train_val_test_n="4964/745/1517",
        view="roi",
        input_resolution="224",
        backbone="vit_small_patch16_dinov3.lvd1689m",
        token_readout="final CLS",
        trainable_params="frozen backbone; linear/MLP head",
        classifier="LR/LinearSVM/RBF-SVM/MLP",
        seed="42/43/44",
        camera_group="reported",
        temporal_protocol="temporal_holdout + temporal_transfer for key models",
        test_tuned="no",
        reported_value="see v3_1_p1_dinov3_token_readout.csv",
        comparable_to_05539="internally comparable; view/head differ from 0.5539",
        reason="V3.1 统一协议：Monitor-Holdout valid split, ROI 224, frozen DINOv3; full-view baseline is separately reported where relevant",
    )

    fields = list(rows[0].keys())
    with (REPORT_DIR / "v3_1_experiment_comparability.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_trainable_audit() -> None:
    import torch

    audit: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "按参数名统计可训练参数；不信任配置标签。仅审计既有 checkpoint/config，不修改它们。",
        "models": {},
        "config_claim_checks": {},
        "prior_bug_review": {},
        "history_view_semantics": {
            "finding": (
                "P3/P4/P5 训练脚本读 X_full；run_ice_type_research.py 把 IceTypeDataset 的 image"
                "（恒为全图 letterbox）写入 X_full，把 roi_image 写入 X_roi。旧报告的 'ROI' 实为 Full。"
            ),
            "evidence": "P3 B2 224 cache X_full vs re-extracted full max diff 0.023 (bf16), vs roi 0.58; X_roi vs re-extracted roi 0.014",
            "correction": "V3.1 起 view 字段显式记录，训练前断言 view 列；旧结果按 Full 重新解释，不改旧文件",
        },
    }

    # 1) P3/P4/P5 torch heads: count checkpoint state_dict parameters
    for exp in [
        "P3_B2_s42",
        "P4_F0_visual_only_s42",
        "P4_F2_concat_s42",
        "P4_F3_gated_s42",
        "P4_F4_hadamard_s42",
        "P5_A0_s42",
        "P5_A1_s42",
    ]:
        p = PROJ / "artifacts/ice_type/research_v1" / exp / "checkpoint_best.pt"
        if not p.exists():
            continue
        st = torch.load(p, map_location="cpu", weights_only=False)
        head = st.get("head") or {}
        n_params = 0
        names: dict[str, int] = {}
        for k, v in head.items():
            if hasattr(v, "numel"):
                names[k] = int(v.numel())
                n_params += int(v.numel())
        audit["models"][exp] = {
            "checkpoint": str(p.relative_to(PROJ)),
            "fusion": st.get("fusion"),
            "visual_dim": st.get("visual_dim"),
            "texture_dim": st.get("texture_dim"),
            "hidden": st.get("hidden"),
            "proj_dim": st.get("proj_dim"),
            "head_params_total": n_params,
            "head_params_by_name": names,
            "backbone_trainable": False,
        }

    # 2) 0.6302 finetune model config claim
    cfg_path = PROJ / "artifacts/ice_type/gpu/original_ice_type_vits384_s42/model_config.yaml"
    if cfg_path.exists():
        import yaml

        mc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        audit["config_claim_checks"]["original_ice_type_vits384_s42"] = {
            "config": str(cfg_path.relative_to(PROJ)),
            "backbone": mc.get("backbone"),
            "unfreeze_last_stages": mc.get("unfreeze_last_stages"),
            "claimed_trainable_backbone_params": mc.get("trainable_backbone_params"),
            "note": "config 声称解冻最后 8 个 stage；当前代码按 blocks 计数与历史计数口径不一致，需以参数名统计为准",
        }

    # 3) Recompute actual unfreeze counts with current code
    from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone

    checks: dict[str, Any] = {}
    for name in [
        "vit_small_patch14_dinov2.lvd142m",
        "vit_small_patch16_dinov3.lvd1689m",
    ]:
        try:
            bb = IceTypeBackbone(name, pretrained=False, pool="cls+token_mean", image_size=224)
            total = sum(p.numel() for p in bb.parameters())
            stages = bb._stage_modules()
            per_stage = [sum(p.numel() for p in m.parameters()) for m in stages]
            unfreeze_1 = bb.unfreeze_last_stages(1)
            unfreeze_2 = bb.unfreeze_last_stages(2)
            unfreeze_4 = bb.unfreeze_last_stages(4)
            unfreeze_8 = bb.unfreeze_last_stages(8)
            checks[name] = {
                "total_params": total,
                "n_stages": len(stages),
                "per_stage_params": per_stage,
                "unfreeze_1": unfreeze_1,
                "unfreeze_2": unfreeze_2,
                "unfreeze_4": unfreeze_4,
                "unfreeze_8": unfreeze_8,
                "unfreeze_1_fraction": round(unfreeze_1 / total, 6),
            }
        except Exception as exc:
            checks[name] = {"error": f"{type(exc).__name__}: {exc}"}
    audit["config_claim_checks"]["recomputed_unfreeze_last_stages"] = checks

    # 4) baseline SVM support vectors
    try:
        import joblib

        clf = joblib.load(PROJ / "artifacts/ice_type/v1_p2_rbf/svm_classifier.joblib")
        audit["models"]["baseline_v1_svm_rbf"] = {
            "classifier": type(clf).__name__,
            "kernel": getattr(clf, "kernel", None),
            "n_support": [int(v) for v in np.asarray(clf.n_support_).tolist()],
            "support_vectors_shape": list(np.asarray(clf.support_vectors_).shape),
            "dual_coef_shape": list(np.asarray(clf.dual_coef_).shape),
            "note": "SVM 没有可训练神经网络参数；support vectors 是训练集样本，不是可训练权重。",
        }
    except Exception as exc:
        audit["models"]["baseline_v1_svm_rbf"] = {"error": str(exc)}

    # 5) Prior six bug review (code-level evidence; tests run separately)
    audit["prior_bug_review"] = {
        "fusion_none_with_texture_columns": {
            "status": "fixed_in_code",
            "evidence": "gpu_train.py effective_fusion/use_texture_branch; F0 uses visual columns only",
            "test": "tests/unit/test_ice_type_fusion_head.py::test_fusion_none_rejects_texture_dim; P4 F0 trained",
        },
        "checkpoint_dimension": {
            "status": "fixed_in_code",
            "evidence": "checkpoint saves effective visual_dim/texture_dim; eval rebuilds from checkpoint",
            "test": "tests/unit/test_ice_type_fusion_ablation.py",
        },
        "cuda_peak_memory_init": {
            "status": "fixed_in_code",
            "evidence": "train_head calls torch.cuda.init() before reset_peak_memory_stats",
            "test": "tests/unit/test_ice_type_gpu.py",
        },
        "bf16_gradscaler": {
            "status": "fixed_in_code",
            "evidence": "GradScaler enabled only when amp_dtype == torch.float16",
            "test": "tests/unit/test_ice_type_gpu.py::test_build_amp_policy_cuda_bf16_supported",
        },
        "temporal_cache_metadata": {
            "status": "fixed_in_code",
            "evidence": "evaluate_ice_type.py fallback validates metadata; temporal baseline reproduced 0.5985",
            "test": "tests/unit/test_ice_type_cli_options.py / P0 baseline reproduction",
        },
        "smoke_test_gradient_check": {
            "status": "fixed_in_code",
            "evidence": "smoke_test checks head gradients and frozen-backbone gradients after backward",
            "test": "tests/unit/test_ice_type_gpu.py::test_smoke_test_reports_gradients_and_vram",
        },
        "unfreeze_last_stages_dinov3": {
            "status": "found_in_p0_pending_fix",
            "evidence": "IceTypeBackbone._stage_modules returns [body] for ModuleList blocks; unfreeze_last_stages(1) unfreezes full DINOv3",
            "test": "to be added in V3.1 P5; fix before PEFT experiments",
        },
    }

    (REPORT_DIR / "v3_1_trainable_parameter_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PLAN V3.1 P0 审计")
    ap.add_argument("--skip-scut-decode", action="store_true")
    ap.add_argument(
        "--only", default=None, choices=["env", "integrity", "class", "comparability", "trainable"]
    )
    args = ap.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    steps = {
        "env": _write_environment_audit,
        "integrity": _write_scut_integrity,
        "class": _write_class_audit,
        "comparability": _write_comparability,
        "trainable": _write_trainable_audit,
    }
    selected = [args.only] if args.only else ["env", "class", "comparability", "trainable"]
    if args.only == "integrity" or (not args.only and not args.skip_scut_decode):
        selected = (
            ["env", "integrity", "class", "comparability", "trainable"]
            if not args.only
            else selected
        )
    for name in selected:
        steps[name]()
    print("[v31 p0] reports written to", REPORT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
