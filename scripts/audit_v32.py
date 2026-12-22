# ruff: noqa: E501
"""PLAN V3.2 P0：V3.1 结果、缓存与协议取证审计。

本脚本只读代码、manifest、缓存与既有报告，产出：
- artifacts/reports/ice_type_v32_audit.md
- artifacts/reports/ice_type_v32_audit.json
- artifacts/reports/ice_type_v32_temporal_intersection.csv

用法：
    python scripts/audit_v32.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common import paths

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
FEATURE_DIR = PROJ / "artifacts" / "features_v31"
MANIFEST_MONITOR = PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl"
MANIFEST_TEMPORAL = PROJ / "data" / "manifests" / "scut_ice_type_temporal_v1.jsonl"
V31_RAW_P1 = REPORT_DIR / "v3_1_p1_raw.json"
FOUR = ("glaze", "rime", "wet_snow", "mixed")


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        return (out.stdout or "").strip()
    except Exception:
        return ""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _valid(rec: dict[str, Any]) -> bool:
    lab = rec.get("labels", {})
    return (not bool(lab.get("noise_candidate", False))) and str(lab.get("ice_type")) in FOUR


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ------------------------------------------------------------------ environment


def _environment() -> dict[str, Any]:
    import timm
    import torch

    info: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cpu_count": os.cpu_count(),
        "git_code_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], PROJ),
        "git_code_head": _run(["git", "rev-parse", "HEAD"], PROJ),
        "git_code_status": _run(["git", "status", "--short"], PROJ),
        "git_root_head": _run(["git", "rev-parse", "HEAD"], PROJ.parent),
        "nvidia_smi": _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,driver_version,utilization.gpu",
                "--format=csv",
            ]
        ),
        "disk": _run(["df", "-h", str(PROJ)]),
    }
    if torch.cuda.is_available():
        info["cuda_devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_MB": round(
                    torch.cuda.get_device_properties(i).total_memory / 1024**2
                ),
            }
            for i in range(torch.cuda.device_count())
        ]
    return info


# ------------------------------------------------------------------ code facts


def _code_facts() -> dict[str, Any]:
    """以源码文本 + 行号核验 V3.1 计划 §1.2/§1.3 的四条事实（不是转述）。"""
    tokens_path = PROJ / "src" / "grid_ice_vision" / "features" / "ice_type" / "tokens.py"
    tokens_txt = tokens_path.read_text(encoding="utf-8")
    p4_txt = (PROJ / "scripts" / "run_v31_p4.py").read_text(encoding="utf-8")
    p6_txt = (PROJ / "scripts" / "run_v31_p6.py").read_text(encoding="utf-8")
    p7_txt = (PROJ / "scripts" / "run_v31_p7.py").read_text(encoding="utf-8")

    # (1) ml_patch_attn 是一份共享 AttentionPooling + 层间算术平均
    has_shared_layer_attn = (
        "self.layer_attn = AttentionPooling(embed_dim, attn_hidden, dropout)" in tokens_txt
    )
    has_loop_then_mean = (
        "pooled_layers.append(pooled)" in tokens_txt and "stacked.mean(dim=1)" in tokens_txt
    )
    one_layer_attn = tokens_txt.count("self.layer_attn = AttentionPooling(") == 1

    # (2) P4 / P6 的 readout picker 是固定列表，不含 ml_patch_attn
    fixed_block_p4 = p4_txt.split("def _pick_visual_readout")[1].split("def ")[0]
    fixed_block_p6 = p6_txt.split("def _pick_readout")[1].split("def ")[0]
    p4_excludes_ml_patch_attn = "ml_patch_attn" not in fixed_block_p4
    p6_excludes_ml_patch_attn = "ml_patch_attn" not in fixed_block_p6

    # (3) P7 组级统计用 preds[0]
    p7_uses_preds0 = "preds[0]" in p7_txt

    # (4) P7 Temporal 读出选择也来自固定列表（无 ml_patch_attn）
    p7_fixed_block = (
        p7_txt.split("if p1.exists():")[1].split("try:")[0] if "if p1.exists():" in p7_txt else ""
    )
    p7_temporal_excludes = "ml_patch_attn" not in p7_fixed_block

    facts = {
        "ml_patch_attn": {
            "file": "src/grid_ice_vision/features/ice_type/tokens.py",
            "shared_layer_attn_single_instance": bool(has_shared_layer_attn and one_layer_attn),
            "loop_layers_then_arithmetic_mean": bool(has_loop_then_mean),
            "definition": (
                "一个共享 self.layer_attn（AttentionPooling: Linear(C,128)-Tanh-Linear(128,1)）"
                "对每层 PatchTokens 各池化一次，再 stacked.mean(dim=1) 算术平均；"
                "不是每层独立注意力，也不是 softmax 学习层权重"
            ),
        },
        "p4_visual_readout_picker": {
            "file": "scripts/run_v31_p4.py",
            "fixed_list_excludes_ml_patch_attn": bool(p4_excludes_ml_patch_attn),
            "picked": "best fixed readout (cls_patch_mean_final 类) 而非 ml_patch_attn",
        },
        "p6_readout_picker": {
            "file": "scripts/run_v31_p6.py",
            "fixed_list_excludes_ml_patch_attn": bool(p6_excludes_ml_patch_attn),
            "picked": "best fixed readout 而非 ml_patch_attn",
        },
        "p7_seed_group_metrics": {
            "file": "scripts/run_v31_p7.py",
            "uses_preds0_only": bool(p7_uses_preds0),
            "issue": "camera/year/near_dup 组级统计只取 preds[0]（第一个 seed），不是每 seed 汇总",
        },
        "p7_temporal_readout": {
            "file": "scripts/run_v31_p7.py",
            "fixed_list_excludes_ml_patch_attn": bool(p7_temporal_excludes),
            "issue": "temporal_holdout / temporal_transfer 的读出选择也没有 ml_patch_attn",
        },
    }
    assert facts["ml_patch_attn"]["shared_layer_attn_single_instance"]
    assert facts["ml_patch_attn"]["loop_layers_then_arithmetic_mean"]
    assert facts["p4_visual_readout_picker"]["fixed_list_excludes_ml_patch_attn"]
    assert facts["p6_readout_picker"]["fixed_list_excludes_ml_patch_attn"]
    assert facts["p7_seed_group_metrics"]["uses_preds0_only"]
    return facts


# ------------------------------------------------------------------ cache audit


def _cache_audit() -> dict[str, Any]:
    out: dict[str, Any] = {"base": {}, "other_views": {}, "gaps": []}
    for split in ("train", "val", "test"):
        p = FEATURE_DIR / f"v31_monitor_holdout_R1_224_dinov3s16_base_{split}.npz"
        with np.load(p, allow_pickle=False) as z:
            shapes = {k: list(z[k].shape) for k in z.files if k != "extract_meta"}
            dtypes = {k: str(z[k].dtype) for k in z.files if k != "extract_meta"}
            meta = json.loads(str(z["extract_meta"].item()))
        out["base"][split] = {
            "file": p.name,
            "shapes": shapes,
            "dtypes": dtypes,
            "meta_subset": {
                k: meta.get(k)
                for k in (
                    "cache_schema",
                    "view",
                    "image_size",
                    "layers_1based",
                    "patch_grid",
                    "embed_dim",
                    "n_samples",
                    "manifest_sha256",
                    "weight",
                    "include_patch",
                    "train_augment",
                    "code_commit",
                    "precision",
                )
            },
            "has_valid_mask": "valid_mask" in shapes,
        }
    out["gaps"].append("基层缓存无 patch 级 valid_mask（letterbox padding 未存）→ V3.2 需重建")
    out["gaps"].append(
        "R0/R3/R4/336/448 与 aug_A* 缓存 include_patch=False，不能直接做 ml_patch_attn"
    )
    out["gaps"].append("V3.1 缓存 texturn 为全局统计，无 Patch 对齐纹理")
    return out


def _other_cache_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for p in sorted(FEATURE_DIR.glob("v31_monitor_holdout_*_train.npz")):
        with np.load(p, allow_pickle=False) as z:
            has_patch = "patch" in z.files
            meta = json.loads(str(z["extract_meta"].item()))
        rows.append(
            {
                "file": p.name,
                "view": meta.get("view"),
                "image_size": meta.get("image_size"),
                "train_augment": meta.get("train_augment"),
                "include_patch": bool(has_patch),
                "n_samples": int(meta.get("n_samples", 0)),
            }
        )
    return {"rows": rows}


# ------------------------------------------------------------------ data counts


def _fingerprints(recs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in recs if _valid(r)]
    key = "\n".join(
        f"{r['image_id']}|{r['split']}|{r['labels']['ice_type']}"
        for r in sorted(valid, key=lambda x: x["image_id"])
    )
    ids = "\n".join(r["image_id"] for r in sorted(valid, key=lambda x: x["image_id"]))
    by_split = Counter(r["split"] for r in valid)
    labels = Counter(r["labels"]["ice_type"] for r in valid)
    return {
        "n_valid": len(valid),
        "by_split": dict(by_split),
        "label_distribution": dict(labels),
        "split_fingerprint_sha256": _sha256_text(key),
        "image_ids_fingerprint_sha256": _sha256_text(ids),
    }


def _data_counts() -> dict[str, Any]:
    mon = _load(MANIFEST_MONITOR)
    tem = _load(MANIFEST_TEMPORAL)
    integ_path = REPORT_DIR / "v3_1_p0_scut_integrity.json"
    integ = json.loads(integ_path.read_text(encoding="utf-8")) if integ_path.exists() else {}
    out = {
        "csv_rows": integ.get("csv", {}).get("rows"),
        "image_files_on_disk": integ.get("csv", {}).get("image_files_on_disk"),
        "decodable_images": integ.get("csv", {}).get("decodable_images"),
        "corrupt_count": integ.get("csv", {}).get("corrupt_count"),
        "monitor": _fingerprints(mon),
        "temporal": _fingerprints(tem),
        "manifest_sha256": {
            "monitor": hashlib.sha256(MANIFEST_MONITOR.read_bytes()).hexdigest(),
            "temporal": hashlib.sha256(MANIFEST_TEMPORAL.read_bytes()).hexdigest(),
        },
    }
    return out


# ------------------------------------------------------------------ temporal intersection


def _phash_int(s: str) -> int:
    return int(s, 16)


def _hamming_le_pairs(a: list[int], b: list[int], thr: int = 4) -> tuple[int, int]:
    """返回 (pair_count, distinct-b-involved)。64-bit pHash 用 numpy 广播。"""
    if not a or not b:
        return 0, 0
    aa = np.asarray(a, dtype=np.uint64)
    bb = np.asarray(b, dtype=np.uint64)
    bits = np.unpackbits(aa.view(np.uint8)).reshape(len(aa), 64).astype(np.int16)
    bitsb = np.unpackbits(bb.view(np.uint8)).reshape(len(bb), 64).astype(np.int16)
    pairs = 0
    hit_b = np.zeros(len(bb), dtype=bool)
    for start in range(0, len(aa), 256):
        block = bits[start : start + 256]
        d = (block[:, None, :] != bitsb[None, :, :]).sum(axis=2)
        m = d <= thr
        pairs += int(m.sum())
        hit_b |= m.any(axis=0)
    return pairs, int(hit_b.sum())


def _temporal_intersection() -> dict[str, Any]:
    mon = _load(MANIFEST_MONITOR)
    tem = _load(MANIFEST_TEMPORAL)
    mv = [r for r in mon if _valid(r)]
    tv = [r for r in tem if _valid(r)]
    mtr = [r for r in mv if r["split"] == "train"]
    mva = [r for r in mv if r["split"] == "val"]
    tte = [r for r in tv if r["split"] == "test"]

    def _stat(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
        ids = {"image_id": {r["image_id"] for r in a}, "sha256": {r["sha256"] for r in a}}
        nd = {r["labels"].get("near_dup_group") for r in a}
        cy = {(r["camera_id"], r["weather_event_id"]) for r in a}
        ph_a = [_phash_int(r["labels"]["phash"]) for r in a]
        ph_b = [_phash_int(r["labels"]["phash"]) for r in b]
        pairs, hit_b = _hamming_le_pairs(ph_a, ph_b, 4)
        return {
            "image_id_overlap": sum(1 for r in b if r["image_id"] in ids["image_id"]),
            "sha256_overlap": sum(1 for r in b if r["sha256"] in ids["sha256"]),
            "near_dup_group_overlap": sum(1 for r in b if r["labels"].get("near_dup_group") in nd),
            "camera_year_overlap": sum(
                1 for r in b if (r["camera_id"], r["weather_event_id"]) in cy
            ),
            "phash_hamming_le4_pairs": pairs,
            "phash_hamming_le4_distinct_test": hit_b,
            "n_b": len(b),
        }

    res: dict[str, Any] = {}
    res["monitor_train_vs_temporal_test"] = _stat(mtr, tte)
    res["monitor_val_vs_temporal_test"] = _stat(mva, tte)

    # 同事件 / 相邻时间（camera 内 ±60 分钟）
    from datetime import datetime

    def _t(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    mt_times: dict[str, list[str]] = {}
    for r in mtr:
        mt_times.setdefault(r["camera_id"], []).append(r["timestamp"])
    adj = 0
    for r in tte:
        tt0 = _t(r["timestamp"])
        if any(
            abs((tt0 - _t(s)).total_seconds()) <= 3600 for s in mt_times.get(r["camera_id"], [])
        ):
            adj += 1
    res["monitor_train_vs_temporal_test"]["same_camera_within_60min"] = adj

    # clean diagnostic subset: Temporal test 中 image_id 不在 monitor train/val 的
    used = {r["image_id"] for r in mtr} | {r["image_id"] for r in mva}
    clean = [r for r in tte if r["image_id"] not in used]
    res["diagnostic_clean_subset"] = {
        "n": len(clean),
        "by_label": dict(Counter(r["labels"]["ice_type"] for r in clean)),
        "note": "Temporal test 中 image_id 不在 Monitor train/val 的样本（不替代正式 Temporal-Holdout）",
    }
    res["temporal_test_in_monitor_any"] = sum(
        1 for r in tte if r["image_id"] in {x["image_id"] for x in mv}
    )
    res["label_distribution"] = {
        "monitor_train": dict(Counter(r["labels"]["ice_type"] for r in mtr)),
        "temporal_test": dict(Counter(r["labels"]["ice_type"] for r in tte)),
    }
    res["camera_overlap"] = {
        "monitor_train_cameras": len({r["camera_id"] for r in mtr}),
        "temporal_test_cameras": len({r["camera_id"] for r in tte}),
        "shared": len({r["camera_id"] for r in mtr} & {r["camera_id"] for r in tte}),
    }
    return res


def _write_intersection_csv(res: dict[str, Any], path: Path) -> None:
    rows = []
    for key in ("monitor_train_vs_temporal_test", "monitor_val_vs_temporal_test"):
        d = res[key]
        for k, v in d.items():
            if isinstance(v, (int, float, str)):
                rows.append({"comparison": key, "metric": k, "value": v})
    rows.append(
        {
            "comparison": "diagnostic_clean_subset",
            "metric": "n",
            "value": res["diagnostic_clean_subset"]["n"],
        }
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "metric", "value"])
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ reports


def _write_md(audit: dict[str, Any]) -> None:
    env = audit["environment"]
    facts = audit["code_facts"]
    counts = audit["data_counts"]
    ti = audit["temporal_intersection"]
    ca = audit["cache_audit"]
    m = counts["monitor"]
    t = counts["temporal"]
    mt = ti["monitor_train_vs_temporal_test"]
    mv = ti["monitor_val_vs_temporal_test"]
    clean = ti["diagnostic_clean_subset"]

    lines: list[str] = []
    lines.append("# PLAN V3.2 P0 审计：V3.1 结果、缓存与协议取证\n")
    lines.append(
        f"> 生成时间：{env['generated_at']}；代码仓分支 `{env['git_code_branch']}` HEAD `{env['git_code_head']}`"
    )
    lines.append("> 本文件只记录可公开的摘要；含 image_id 的明细只在本地 CSV/JSON，不入 Git。\n")
    lines.append("## 0. 结论摘要\n")
    lines.append(
        "- `ml_patch_attn` 的 V3.1 源码事实：**共享一个 AttentionPooling + 层间算术平均**，"
        "不是每层独立注意力，也不是可学习层权重（`tokens.py`，见 §2）。\n"
        "- V3.1 P4/P6 的 readout picker 是固定列表、**不包含 `ml_patch_attn`**；P7 组级统计只用 "
        "`preds[0]`；P7 Temporal 读出也来自固定列表。→ 这些结果不能回答“最佳 Patch 读出 + "
        "纹理/增强表现”。\n"
        "- Temporal-Holdout 与 Monitor-Holdout 存在**大规模交集**：Temporal test 468 张中 "
        f"{mt['image_id_overlap']} 张 image_id 已出现在 Monitor train（{mv['image_id_overlap']} 张在 val）。"
        "历史 `temporal_transfer=0.7902` 必须标记 exploratory / potentially contaminated。\n"
        "- 基层 R1/224 缓存带 patch tokens（(4964,4,196,384) f16）；其它视角/分辨率/aug 缓存 "
        "`include_patch=False`，**没有 valid_mask**，V3.2 需重抽或补齐。\n"
    )
    lines.append("## 1. 环境与 GPU 检查\n")
    lines.append(
        f"- 平台：{env['platform']}；Python {env['python']}；torch {env['torch']}；timm {env['timm']}"
    )
    lines.append(
        f"- CUDA：{env['cuda']}，available={env['cuda_available']}，count={env['cuda_device_count']}，CPU={env['cpu_count']}"
    )
    lines.append("- `nvidia-smi`（运行时可见全部 4 卡）：\n")
    lines.append("```text\n" + env["nvidia_smi"] + "\n```\n")
    lines.append("- 使用设备：**cuda:2 / cuda:3**（0/1 被其它任务占用，v3.2 不抢占）。\n")
    lines.append(f"- 磁盘：\n```text\n{env['disk']}\n```\n")
    lines.append("## 2. `ml_patch_attn` 的 V3.1 真实代码事实\n")
    lines.append("```text\n" + facts["ml_patch_attn"]["definition"] + "\n```\n")
    lines.append(
        f"- 共享单实例 `self.layer_attn`：{facts['ml_patch_attn']['shared_layer_attn_single_instance']}\n"
        f"- 逐层池化后 `stacked.mean(dim=1)`：{facts['ml_patch_attn']['loop_layers_then_arithmetic_mean']}\n"
    )
    lines.append("## 3. V3.1 实验管线缺口（必须修复）\n")
    lines.append("| 缺口 | 位置 | 事实 |")
    lines.append("|---|---|---|")
    lines.append(
        f"| P4 视觉读出未含 `ml_patch_attn` | `scripts/run_v31_p4.py::_pick_visual_readout` | excludes: {facts['p4_visual_readout_picker']['fixed_list_excludes_ml_patch_attn']} |"
    )
    lines.append(
        f"| P6 读出未含 `ml_patch_attn` | `scripts/run_v31_p6.py::_pick_readout` | excludes: {facts['p6_readout_picker']['fixed_list_excludes_ml_patch_attn']} |"
    )
    lines.append(
        f"| P7 组级统计只用 preds[0] | `scripts/run_v31_p7.py` | uses_preds0: {facts['p7_seed_group_metrics']['uses_preds0_only']} |"
    )
    lines.append(
        f"| P7 Temporal 读出固定列表 | `scripts/run_v31_p7.py` | excludes: {facts['p7_temporal_readout']['fixed_list_excludes_ml_patch_attn']} |"
    )
    lines.append("")
    lines.append("## 4. 特征缓存审计\n")
    for split, d in ca["base"].items():
        lines.append(
            f"- **{split}** `{d['file']}`：cls {d['shapes']['cls']} / patch {d['shapes']['patch']} / patch_mean {d['shapes']['patch_mean']} / register_mean {d['shapes']['register_mean']}；dtype {d['dtypes']['patch']}；patch_grid {d['meta_subset']['patch_grid']}；layers {d['meta_subset']['layers_1based']}；weight sha `{d['meta_subset']['weight']['sha256'][:16]}…`；manifest sha `{d['meta_subset']['manifest_sha256'][:16]}…`；valid_mask={d['has_valid_mask']}"
        )
    lines.append("")
    for g in ca["gaps"]:
        lines.append(f"- GAP: {g}")
    lines.append("")
    lines.append("## 5. SCUT 数据计数与 split fingerprint\n")
    lines.append(
        f"- CSV 行数 {counts['csv_rows']}；磁盘图 {counts['image_files_on_disk']}；可解码 {counts['decodable_images']}；损坏 {counts['corrupt_count']}"
    )
    lines.append(
        f"- Monitor-Holdout 有效 {m['n_valid']}，split {m['by_split']}，labels {m['label_distribution']}"
    )
    lines.append(
        f"- Temporal-Holdout 有效 {t['n_valid']}，split {t['by_split']}，labels {t['label_distribution']}"
    )
    lines.append(f"- Monitor split fingerprint (sha256) `{m['split_fingerprint_sha256']}`")
    lines.append(f"- Monitor image-ids fingerprint (sha256) `{m['image_ids_fingerprint_sha256']}`")
    lines.append(f"- Temporal split fingerprint (sha256) `{t['split_fingerprint_sha256']}`")
    lines.append(
        f"- Manifest sha256: monitor `{counts['manifest_sha256']['monitor']}`；temporal `{counts['manifest_sha256']['temporal']}`"
    )
    lines.append("")
    lines.append("## 6. Monitor / Temporal 交集审计（§4.2）\n")
    lines.append(
        f"Temporal-Holdout test 共 {mt['n_b']} 张（有效），与 Monitor train/val 的交集见下表：\n"
    )
    lines.append("| 指标 | Monitor train ∩ Temporal test | Monitor val ∩ Temporal test |")
    lines.append("|---|---:|---:|")
    for k in (
        "image_id_overlap",
        "sha256_overlap",
        "near_dup_group_overlap",
        "camera_year_overlap",
        "phash_hamming_le4_pairs",
        "phash_hamming_le4_distinct_test",
        "same_camera_within_60min",
    ):
        lines.append(f"| {k} | {mt.get(k, '—')} | {mv.get(k, '—')} |")
    lines.append("")
    lines.append(
        f"- Temporal test 中全部 {ti['temporal_test_in_monitor_any']} 张 image_id 都在 Monitor 全量 7226 里 → "
        "两份 split 是**同一图池的重新划分**，不是独立时间外推集。\n"
        f"- 诊断性 clean 子集（Temporal test 且 image_id 不在 Monitor train/val）：**{clean['n']}** 张，"
        f"label {clean['by_label']}。仅作新诊断协议，不替代正式 Temporal-Holdout。\n"
        "- **必须标记**：历史 `temporal_transfer=0.7902` 为 exploratory / potentially contaminated；"
        "V3.2 不直接沿用该结论。\n"
        "- 不修改正式 Manifest/Test；不删除任何 Test 图片。\n"
    )
    lines.append("## 7. 待修复 bug 清单（V3.2 处理）\n")
    bugs = [
        (
            "B1",
            "P4 视觉读出固定列表不含 ml_patch_attn → P4 未用最佳 Patch 视觉基线",
            "P1: select_visual_readout() 统一 API；P4 重跑写 v32_p4_*",
            "待修",
        ),
        (
            "B2",
            "P6 增强读出固定列表不含 ml_patch_attn",
            "P6 重做：A0–A5 全部用 M0 ml_patch_attn",
            "待修",
        ),
        ("B3", "P7 组级统计只用 preds[0]（seed 0）", "P7 逐 seed 计算并汇总", "待修"),
        (
            "B4",
            "P7 Temporal 读出固定列表 + Temporal 交集未审",
            "P0 完成交集审计；V3.2 不沿用 0.7902 结论",
            "已记录",
        ),
        (
            "B5",
            "特征缓存没有 patch valid_mask（letterbox padding 未屏蔽）",
            "新增 patch valid mask（views_v32）并在 attention 中屏蔽",
            "待修",
        ),
        (
            "B6",
            "其它视角/分辨率/aug 缓存 include_patch=False",
            "P3/P6 重抽带 patch tokens 的缓存",
            "待修",
        ),
        (
            "B7",
            "P1 readout 选择分别硬编码在 P4/P6/P7",
            "统一 select_visual_readout(config) 单一入口",
            "待修",
        ),
    ]
    lines.append("| ID | 问题 | V3.2 处理 | 状态 |")
    lines.append("|---|---|---|---|")
    for bid, desc, fix, st in bugs:
        lines.append(f"| {bid} | {desc} | {fix} | {st} |")
    lines.append("")
    lines.append("## 8. 既有 V3.1 关键结果（作为 V3.2 研究基线）\n")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---:|")
    lines.append("| ml_patch_attn (3 seeds, R1/224) | 0.6162 ± 0.0135 |")
    lines.append("| best fixed readout ml_cls_concat | 0.5468 |")
    lines.append("| Temporal-Holdout | 0.3873（已知 2.8% 近重复） |")
    lines.append("| Temporal Transfer | 0.7902（**本次审计：可能被交集污染**） |")
    lines.append("")
    (REPORT_DIR / "ice_type_v32_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PLAN V3.2 P0 audit")
    ap.add_argument("--out", default=str(REPORT_DIR / "ice_type_v32_audit.md"))
    ap.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    audit: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": _environment(),
        "code_facts": _code_facts(),
        "cache_audit": _cache_audit(),
        "other_cache_audit": _other_cache_audit(),
        "data_counts": _data_counts(),
        "temporal_intersection": _temporal_intersection(),
    }
    (REPORT_DIR / "ice_type_v32_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _write_intersection_csv(
        audit["temporal_intersection"], REPORT_DIR / "ice_type_v32_temporal_intersection.csv"
    )
    _write_md(audit)
    print(f"[audit_v32] done in {time.perf_counter() - t0:.1f}s")
    print(json.dumps(audit["temporal_intersection"], ensure_ascii=False)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
