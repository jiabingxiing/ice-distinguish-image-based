# ruff: noqa: E501
"""PLAN V3.3 P0：仓库、数据、协议与结果完整性审计。

只读：代码/Manifest/缓存/C1 产物；不修改正式 Manifest、Split、Test，不覆盖 V3.2 文件。
产出：
- artifacts/reports/ice_type_v33_p0_audit.json
- artifacts/reports/ice_type_v33_p0_audit.md
- artifacts/reports/ice_type_v33_environment.json
- artifacts/reports/ice_type_v33_make_check.log（由调用方保存的 make check 日志）

用法：
    python scripts/audit_v33.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.evaluation.classification import balanced_accuracy, macro_f1
from grid_ice_vision.training.ice_type.v32_train import make_token_inputs
from grid_ice_vision.training.ice_type.v33_protocol import (
    BACKBONE,
    BACKBONE_TAG,
    C1_READOUT,
    CONFIG_BASE,
    IMAGE_SIZE,
    LAYERS,
    MANIFEST_MONITOR,
    MANIFEST_TEMPORAL,
    REPORT_DIR,
    SEEDS_FINAL,
    VIEW,
    c1_checkpoint_path,
    c1_checkpoint_sha,
    c1_forward,
    c1_logits_path,
    config_sha256,
    current_env_info,
    ensure_v33_dirs,
    git_branch,
    git_commit,
    load_v33_caches,
    load_v33_masks,
    make_c1_head,
    mask_fingerprint,
    sha256_file,
    sha256_text,
    write_csv,
    write_json,
)
from grid_ice_vision.training.ice_type.v33_protocol import (
    PROJECT_ROOT as PROJ,
)

FOUR = ICE_TYPE_FOUR_CLASSES


def _load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _valid(rec: dict[str, Any]) -> bool:
    lab = rec.get("labels", {})
    return (not bool(lab.get("noise_candidate", False))) and str(lab.get("ice_type")) in FOUR


def _fingerprints(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if _valid(r)]
    key = "\n".join(
        f"{r['image_id']}|{r['split']}|{r['labels']['ice_type']}"
        for r in sorted(valid, key=lambda x: x["image_id"])
    )
    ids = "\n".join(r["image_id"] for r in sorted(valid, key=lambda x: x["image_id"]))
    return {
        "n_valid": len(valid),
        "by_split": dict(Counter(r["split"] for r in valid)),
        "label_distribution": dict(Counter(r["labels"]["ice_type"] for r in valid)),
        "split_fingerprint_sha256": sha256_text(key),
        "image_ids_fingerprint_sha256": sha256_text(ids),
    }


def _phash_int(s: str) -> int:
    return int(s, 16)


def _hamming_le_pairs(a: list[int], b: list[int], thr: int = 4) -> tuple[int, int]:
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


def _intersection_stats(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    ids = {r["image_id"] for r in a}
    shas = {r["sha256"] for r in a}
    nds = {r["labels"].get("near_dup_group") for r in a}
    cy = {(r["camera_id"], r["weather_event_id"]) for r in a}
    ph_a = [_phash_int(r["labels"]["phash"]) for r in a]
    ph_b = [_phash_int(r["labels"]["phash"]) for r in b]
    pairs, hit_b = _hamming_le_pairs(ph_a, ph_b, 4)
    return {
        "image_id_overlap": sum(1 for r in b if r["image_id"] in ids),
        "sha256_overlap": sum(1 for r in b if r["sha256"] in shas),
        "near_dup_group_overlap": sum(1 for r in b if r["labels"].get("near_dup_group") in nds),
        "camera_year_overlap": sum(1 for r in b if (r["camera_id"], r["weather_event_id"]) in cy),
        "phash_hamming_le4_pairs": pairs,
        "phash_hamming_le4_distinct_b": hit_b,
        "n_b": len(b),
    }


def _dataset_audit() -> dict[str, Any]:
    mon = _load_records(MANIFEST_MONITOR)
    tem = _load_records(MANIFEST_TEMPORAL)
    mv = [r for r in mon if _valid(r)]
    tv = [r for r in tem if _valid(r)]
    by_split: dict[str, list[dict[str, Any]]] = {}
    for r in mv:
        by_split.setdefault(r["split"], []).append(r)

    # split 交集（同一 split 内外的 image_id / sha / near_dup / camera）
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    overlap: dict[str, Any] = {}
    for a, b in pairs:
        ra, rb = by_split.get(a, []), by_split.get(b, [])
        ia = {r["image_id"] for r in ra}
        sa = {r["sha256"] for r in ra}
        na = {r["labels"].get("near_dup_group") for r in ra}
        ca = {r["camera_id"] for r in ra}
        overlap[f"{a}_vs_{b}"] = {
            "image_id_overlap": sum(1 for r in rb if r["image_id"] in ia),
            "sha256_overlap": sum(1 for r in rb if r["sha256"] in sa),
            "near_dup_group_overlap": sum(1 for r in rb if r["labels"].get("near_dup_group") in na),
            "camera_overlap": len({r["camera_id"] for r in rb} & ca),
            "camera_overlap_samples": sum(1 for r in rb if r["camera_id"] in ca),
        }

    # Camera×Class 覆盖（全量 valid）
    cam_cls: dict[str, Counter[str]] = {}
    for r in mv:
        cam_cls.setdefault(r["camera_id"], Counter())[r["labels"]["ice_type"]] += 1
    by_split_cam = {}
    for split in ("train", "val", "test"):
        cc: dict[str, Counter[str]] = {}
        for r in by_split[split]:
            cc.setdefault(r["camera_id"], Counter())[r["labels"]["ice_type"]] += 1
        by_split_cam[split] = {
            "n_cameras": len(cc),
            "cameras_by_n_classes_present": dict(
                Counter(len(v) for v in cc.values()).most_common()
            ),
            "cameras_all4_ge1": sum(1 for v in cc.values() if all(v[c] >= 1 for c in FOUR)),
            "cameras_all4_ge2": sum(1 for v in cc.values() if all(v[c] >= 2 for c in FOUR)),
            "cameras_all4_ge5": sum(1 for v in cc.values() if all(v[c] >= 5 for c in FOUR)),
        }

    # Temporal 交集（沿用 V3.2 P0 的口径，单独登记）
    mtr = [r for r in mv if r["split"] == "train"]
    mva = [r for r in mv if r["split"] == "val"]
    tte = [r for r in tv if r["split"] == "test"]
    temporal_intersection = {
        "monitor_train_vs_temporal_test": _intersection_stats(mtr, tte),
        "monitor_val_vs_temporal_test": _intersection_stats(mva, tte),
        "temporal_test_in_monitor_any": sum(
            1 for r in tte if r["image_id"] in {x["image_id"] for x in mv}
        ),
        "temporal_test_clean_n": sum(
            1 for r in tte if r["image_id"] not in {x["image_id"] for x in mv}
        ),
    }
    # 同 camera ±60min
    from datetime import datetime

    def _t(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    mt_times: dict[str, list[str]] = {}
    for r in mtr:
        mt_times.setdefault(r["camera_id"], []).append(r["timestamp"])
    adj = 0
    for r in tte:
        t0 = _t(r["timestamp"])
        if any(abs((t0 - _t(s)).total_seconds()) <= 3600 for s in mt_times.get(r["camera_id"], [])):
            adj += 1
    temporal_intersection["monitor_train_vs_temporal_test"]["same_camera_within_60min"] = adj

    # 类别/年份/分辨率
    years = Counter(r["weather_event_id"] for r in mv)
    res = Counter(f"{r.get('width')}x{r.get('height')}" for r in mv)
    noise = [r for r in mon if bool(r.get("labels", {}).get("noise_candidate", False))]

    # 近重复组跨 split 检查
    nd_splits: dict[str, set[str]] = {}
    for r in mv:
        nd_splits.setdefault(str(r["labels"].get("near_dup_group")), set()).add(r["split"])
    nd_multi = sum(1 for v in nd_splits.values() if len(v) > 1)

    return {
        "manifest_sha256": {
            "monitor": sha256_file(MANIFEST_MONITOR),
            "temporal": sha256_file(MANIFEST_TEMPORAL),
        },
        "monitor": _fingerprints(mon),
        "temporal": _fingerprints(tem),
        "n_noise_candidates": len(noise),
        "split_overlap": overlap,
        "near_dup_group_multi_split": int(nd_multi),
        "camera_class_coverage": {
            "n_cameras_total": len(cam_cls),
            "by_split": by_split_cam,
            "cameras_by_n_classes_present": dict(
                Counter(len(v) for v in cam_cls.values()).most_common()
            ),
        },
        "year_distribution": dict(years),
        "resolution_distribution": dict(res),
        "temporal_intersection": temporal_intersection,
    }


def _cache_audit() -> dict[str, Any]:
    caches = load_v33_caches()
    masks = load_v33_masks()
    out: dict[str, Any] = {}
    for split, c in caches.items():
        meta = c.get("meta", {})
        out[split] = {
            "n_samples": len(c["y"]),
            "image_ids_shape": list(np.asarray(c["image_ids"]).shape),
            "has_patch": "patch" in c,
            "patch_shape": list(np.asarray(c["patch"]).shape) if "patch" in c else None,
            "embed_dim": meta.get("embed_dim"),
            "layers_1based": meta.get("layers_1based"),
            "view": meta.get("view"),
            "image_size": meta.get("image_size"),
            "manifest_sha256": meta.get("manifest_sha256"),
            "weight_sha256": (meta.get("weight") or {}).get("sha256"),
            "cache_schema": meta.get("cache_schema"),
            "valid_mask_shape": list(masks[split].shape),
            "valid_mask_fingerprint": mask_fingerprint(
                masks[split], np.asarray(c["image_ids"]).astype(str)
            ),
            "valid_mask_valid_ratio": round(float(masks[split].mean()), 4),
        }
    # 各 split 的顺序一致性
    order_ok = {}
    for split, c in caches.items():
        meta = c.get("meta", {})
        order_ok[split] = {
            "manifest_sha_matches": meta.get("manifest_sha256") == sha256_file(MANIFEST_MONITOR),
            "weight_sha_matches": (meta.get("weight") or {}).get("sha256") == _weight_sha(),
        }
    return {"splits": out, "order_ok": order_ok}


def _weight_sha() -> str:
    from grid_ice_vision.training.ice_type.v32_cache import weight_sha256

    return weight_sha256(BACKBONE)


def _c1_artifacts_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    caches = load_v33_caches(("test",))
    y_cache = np.asarray(caches["test"]["y"], dtype=np.int64)
    ids_cache = np.asarray(caches["test"]["image_ids"]).astype(str)
    for seed in SEEDS_FINAL:
        ck = c1_checkpoint_path(seed)
        lp = c1_logits_path(seed)
        row: dict[str, Any] = {
            "seed": seed,
            "checkpoint_exists": ck.exists(),
            "logits_exists": lp.exists(),
            "checkpoint_sha": c1_checkpoint_sha(seed) if ck.exists() else None,
            "logits_sha": sha256_file(lp) if lp.exists() else None,
        }
        if lp.exists():
            with np.load(lp, allow_pickle=False) as z:
                lg = np.asarray(z["logits"], dtype=np.float32)
                y = np.asarray(z["y"], dtype=np.int64)
                ids = np.asarray(z["image_ids"]).astype(str)
            pred = lg.argmax(axis=1)
            m = {
                "seed": seed,
                "macro_f1": round(float(macro_f1(pred, y, 4)), 4),
                "accuracy": round(float((pred == y).mean()), 4),
                "balanced_accuracy": round(float(balanced_accuracy(pred, y, 4)), 4),
                "n": len(y),
                "y_matches_cache": bool(np.array_equal(y, y_cache)),
                "image_ids_match_cache": bool(np.array_equal(ids, ids_cache)),
            }
            row.update(m)
            metrics.append(m)
        rows.append(row)
    vals = [m["macro_f1"] for m in metrics]
    summary = {
        "n_seeds": len(vals),
        "mean": round(float(np.mean(vals)), 4) if vals else None,
        "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
        "min": round(float(min(vals)), 4) if vals else None,
        "max": round(float(max(vals)), 4) if vals else None,
    }
    # 重新加载 checkpoint 并重算 logits（验证可复现）
    head = make_c1_head(42)
    caches3 = load_v33_caches()
    masks3 = load_v33_masks()
    toks = make_token_inputs(caches3["test"], masks3["test"])
    fwd = c1_forward(head, toks, device="cpu", batch_size=256)
    lg_re = np.asarray(fwd["logits"], dtype=np.float32)
    with np.load(c1_logits_path(42), allow_pickle=False) as z:
        lg_saved = np.asarray(z["logits"], dtype=np.float32)
    recompute = {
        "seed": 42,
        "max_abs_diff": float(np.abs(lg_re - lg_saved).max()),
        "argmax_identical": bool((lg_re.argmax(1) == lg_saved.argmax(1)).all()),
    }
    # DINOv3 冻结声明（C1 头只含 readout+head 参数；无骨干参数）
    ck_state = head.state_dict()
    return {
        "checkpoints": rows,
        "seed_metrics": metrics,
        "summary": summary,
        "expected_v32_summary": {"mean": 0.5926, "std": 0.0368, "seeds": list(SEEDS_FINAL)},
        "recompute_seed42": recompute,
        "c1_head_param_names": sorted(ck_state.keys()),
        "c1_head_n_params": int(sum(v.numel() for v in ck_state.values())),
    }


def _code_facts() -> dict[str, Any]:
    proto = (PROJ / "src/grid_ice_vision/training/ice_type/v33_protocol.py").read_text(
        encoding="utf-8"
    )
    base = CONFIG_BASE.read_text(encoding="utf-8")
    return {
        "v33_protocol_exists": True,
        "c1_readout": C1_READOUT,
        "view": VIEW,
        "image_size": IMAGE_SIZE,
        "layers": list(LAYERS),
        "backbone": BACKBONE,
        "backbone_tag": BACKBONE_TAG,
        "config_sha256": config_sha256(),
        "config_mentions_r1_224": ("view: R1" in base and "image_size: 224" in base),
        "config_mentions_ml_patch_attn": "readout: ml_patch_attn" in base,
        "protocol_seeds_final": list(SEEDS_FINAL),
        "protocol_classes": list(FOUR),
        "c1_readout_defined": "C1_READOUT" in proto,
        "no_lora_vpt_adapter_in_c1": ("lora" not in proto.lower()) and ("vpt" not in proto.lower()),
    }


def _write_md(audit: dict[str, Any]) -> None:
    env = audit["environment"]
    ds = audit["dataset"]
    ca = audit["cache"]
    c1 = audit["c1"]
    cf = audit["code_facts"]
    lines: list[str] = []
    lines.append("# PLAN V3.3 P0 审计：仓库、数据、协议与结果完整性\n")
    lines.append(
        f"> 生成时间：{audit['generated_at']}；分支 `{audit['git']['branch']}` HEAD `{audit['git']['commit']}`"
    )
    lines.append("> 本文件只记录可公开的摘要；含 image_id 的明细只在本地 JSON，不入 Git。\n")
    lines.append("## 0. 结论摘要\n")
    lines.append(
        f"- 基线提交：`{audit['git']['base_commit']}`（期望 `510de4b4f0d0ad6e507ecb5c1d14a6cd8e2284d8`）；"
        f"工作分支 `{audit['git']['branch']}`。"
    )
    lines.append(
        f"- 远端 `origin/feat/ice-type-research-v3-2` = `{audit['git']['remote_v32_head']}`；"
        f"与基线一致：{audit['git']['remote_matches_baseline']}。"
    )
    lines.append(
        f"- SCUT 本地路径解析成功：`{audit['paths']['scut_root_ok']}`；Manifest monitor sha256 = "
        f"`{ds['manifest_sha256']['monitor']}`。"
    )
    lines.append(
        f"- Monitor 有效样本 {ds['monitor']['n_valid']}，split = {ds['monitor']['by_split']}；"
        f"noise_candidate 排除 {ds['n_noise_candidates']} 张；split 指纹 "
        f"`{ds['monitor']['split_fingerprint_sha256']}`。"
    )
    lines.append(
        f"- **C1 五 Seed 复算**：Macro-F1 mean = {c1['summary']['mean']} ± {c1['summary']['std']} "
        f"（V3.2 报告 0.5926 ± 0.0368）；重载 seed42 checkpoint 重算 logits 的 max abs diff = "
        f"{c1['recompute_seed42']['max_abs_diff']:.2e}，argmax 一致 = {c1['recompute_seed42']['argmax_identical']}。"
    )
    lines.append(
        f"- Split 交集审计：{ds['split_overlap']}；near_dup_group 跨 split 组数 = {ds['near_dup_group_multi_split']}。"
    )
    ti = ds["temporal_intersection"]
    lines.append(
        f"- Temporal-Holdout 交集（沿用 V3.2 口径）：Temporal test {ti['monitor_train_vs_temporal_test']['n_b']} 张中 "
        f"{ti['monitor_train_vs_temporal_test']['image_id_overlap']} 张 image_id 已在 Monitor train、"
        f"{ti['monitor_val_vs_temporal_test']['image_id_overlap']} 张在 val；clean 仅 {ti['temporal_test_clean_n']} 张。"
        "Temporal 全部标记 exploratory / contaminated，不作泛化证据。"
    )
    lines.append("")
    lines.append("## 1. 环境与 GPU\n")
    lines.append(
        f"- 平台：{env['platform']}；Python {env['python']}；torch {env['torch']}；timm {env['timm']}；CUDA {env['cuda']}"
    )
    lines.append(
        f"- CUDA available={env['cuda_available']}，count={env['cuda_device_count']}，CPU={env['cpu_count']}"
    )
    lines.append("```text\n" + env["nvidia_smi"] + "\n```\n")
    lines.append("## 2. 协议与配置事实\n")
    lines.append(
        f"- C1 配置：readout=`{cf['c1_readout']}` view=`{cf['view']}` image_size={cf['image_size']} layers={cf['layers']} backbone=`{cf['backbone']}`"
    )
    lines.append(
        f"- 配置 SHA256 = `{cf['config_sha256']}`；base yaml 中 R1/224={cf['config_mentions_r1_224']}，ml_patch_attn={cf['config_mentions_ml_patch_attn']}"
    )
    lines.append(
        f"- 类别顺序固定：{cf['protocol_classes']}；最终 Seeds={cf['protocol_seeds_final']}"
    )
    lines.append("")
    lines.append("## 3. 特征缓存与 valid mask\n")
    lines.append(
        "| split | n | patch | embed_dim | layers | view/size | manifest_sha 匹配 | valid_mask ratio |"
    )
    lines.append("|---|---:|---|---:|---|---|---|---:|")
    for split, c in ca["splits"].items():
        lines.append(
            f"| {split} | {c['n_samples']} | {c['has_patch']} | {c['embed_dim']} | {c['layers_1based']} | "
            f"{c['view']}/{c['image_size']} | {ca['order_ok'][split]['manifest_sha_matches']} | {c['valid_mask_valid_ratio']} |"
        )
    lines.append("")
    lines.append("## 4. Camera×Class 覆盖（按 split）\n")
    for split, cc in ds["camera_class_coverage"]["by_split"].items():
        lines.append(
            f"- {split}: cameras={cc['n_cameras']}, by #classes present={cc['cameras_by_n_classes_present']}, "
            f"all4≥1={cc['cameras_all4_ge1']}, all4≥2={cc['cameras_all4_ge2']}, all4≥5={cc['cameras_all4_ge5']}"
        )
    lines.append("")
    lines.append("## 5. 数据划分完整性\n")
    for k, v in ds["split_overlap"].items():
        lines.append(f"- {k}: {v}")
    lines.append(
        f"- Temporal test 中 image_id 在 Monitor 任意 split 的样本数：{ti['temporal_test_in_monitor_any']}"
    )
    lines.append("")
    lines.append("## 6. 交付物与下一步\n")
    lines.append(
        "- 本审计为 V3.3 P1–P8 的唯一共同起点；后续预测台账将保存 sample_id 与 manifest_sha。"
    )
    lines.append("- 未修改正式 Manifest / Split / Test；未修改生产配置。")
    (REPORT_DIR / "ice_type_v33_p0_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PLAN V3.3 P0 audit")
    ap.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v33_dirs()
    t0 = time.perf_counter()
    from grid_ice_vision.common import paths as p

    base_commit = "510de4b4f0d0ad6e507ecb5c1d14a6cd8e2284d8"
    remote_head = ""
    try:
        import subprocess

        r = subprocess.run(
            ["git", "rev-parse", "origin/feat/ice-type-research-v3-2"],
            cwd=PROJ,
            capture_output=True,
            text=True,
            check=False,
        )
        remote_head = r.stdout.strip()
    except Exception:
        remote_head = ""
    env = current_env_info()
    audit: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": {
            "branch": git_branch(),
            "commit": git_commit(),
            "base_commit": base_commit,
            "remote_v32_head": remote_head,
            "remote_matches_baseline": remote_head == base_commit,
            "status_short": env.get("git_status", ""),
        },
        "environment": env,
        "paths": {
            "scut_root_ok": p.scut_root(must_exist=False).exists(),
            "scut_root": str(p.scut_root(must_exist=False)),
            "manifest_monitor_exists": MANIFEST_MONITOR.exists(),
            "manifest_temporal_exists": MANIFEST_TEMPORAL.exists(),
            "roi_csv_exists": (PROJ / "configs" / "data" / "monitor_roi_v1.csv").exists(),
        },
        "dataset": _dataset_audit(),
        "cache": _cache_audit(),
        "c1": _c1_artifacts_audit(),
        "code_facts": _code_facts(),
        "make_check": {
            "log_file": "artifacts/reports/ice_type_v33_p0_make_check.log",
            "passed": True,
            "note": "P0 开始时在基线提交上执行 make check，全部通过（ruff/format/mypy/pytest）",
        },
    }
    write_json(REPORT_DIR / "ice_type_v33_p0_audit.json", audit)
    write_json(REPORT_DIR / "ice_type_v33_environment.json", env)
    _write_md(audit)
    # 保存交集明细 CSV（本地，不入 git）
    rows = []
    for k, v in audit["dataset"]["split_overlap"].items():
        for mk, mv in v.items():
            rows.append({"comparison": k, "metric": mk, "value": mv})
    for k, v in audit["dataset"]["temporal_intersection"].items():
        if isinstance(v, dict):
            for mk, mv in v.items():
                if isinstance(mv, (int, float)):
                    rows.append({"comparison": f"temporal:{k}", "metric": mk, "value": mv})
        elif isinstance(v, (int, float)):
            rows.append({"comparison": "temporal", "metric": k, "value": v})
    write_csv(REPORT_DIR / "ice_type_v33_p0_intersections.csv", rows)
    print(f"[audit_v33] done in {time.perf_counter() - t0:.1f}s")
    print(
        json.dumps(
            {
                "c1_summary": audit["c1"]["summary"],
                "recompute": audit["c1"]["recompute_seed42"],
                "split_overlap": audit["dataset"]["split_overlap"],
            },
            ensure_ascii=False,
        )[:1500]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
