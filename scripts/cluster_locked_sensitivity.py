"""Temporal-Holdout 簇锁定敏感性分析（v2.2 核查项 S4）。

Temporal 协议按年份切分，不做近重复簇锁定。实测有 18 个 pHash 簇跨划分，
其中 13 张 test 图与 train/val 的近重复帧同簇。本脚本量化这一点的影响：

1. 读同一份清单与同一份特征缓存，不重抽特征；
2. 构造「簇锁定」变体：每个簇整体归入它的多数帧原本所在的 split，
   平票时按 train > val > test 的优先级，保证簇不跨划分；
3. 用同一模型目录（默认 `artifacts/ice_type/v1`）在两种划分下各评估一次，
   逐图口径与簇级口径并列报告。

只做敏感性分析：不修改官方清单，不改变任何基线数字。输出到 `artifacts/reports/`。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate_ice_type import _manifest_path, _resolve_model_dir
from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
from grid_ice_vision.data.manifest import ManifestRecord, load_manifest, sha256_file
from grid_ice_vision.evaluation.ice_type.aggregate import group_keys, image_vs_grouped
from grid_ice_vision.features.ice_type.calibrate import MultiClassTemperatureScaler
from grid_ice_vision.features.ice_type.classifier import SklearnClassifierAdapter
from grid_ice_vision.training.ice_type.feature_extractor import (
    load_feature_cache_with_manifest,
)

SPLIT_PRIORITY: tuple[str, ...] = ("train", "val", "test")


def cluster_of(record: ManifestRecord) -> str:
    """与 `evaluation.ice_type.aggregate.group_keys` 保持同一取法。"""
    cluster = str(record.labels.get("near_dup_group", ""))
    return cluster if cluster else f"single|{record.image_id}"


def lock_clusters(records: list[ManifestRecord]) -> tuple[list[ManifestRecord], dict[str, Any]]:
    """把每个簇整体归入一个 split，返回 (新记录, 迁移统计)。"""
    by_cluster: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in records:
        by_cluster[cluster_of(r)].append(r)

    target: dict[str, str] = {}
    moved: list[dict[str, Any]] = []
    for cluster, members in by_cluster.items():
        counts = Counter(r.split for r in members)
        if len(counts) == 1:
            target[cluster] = members[0].split
            continue
        best = max(counts.values())
        winners = [s for s in SPLIT_PRIORITY if counts.get(s, 0) == best]
        chosen = winners[0]
        target[cluster] = chosen
        moved.append(
            {
                "cluster": cluster,
                "splits_before": dict(sorted(counts.items())),
                "chosen": chosen,
                "images": len(members),
                "images_moved": sum(1 for r in members if r.split != chosen),
            }
        )

    out = [r.model_copy(update={"split": target[cluster_of(r)]}) for r in records]
    return out, {
        "cross_split_clusters": len(moved),
        "clusters_total": len(by_cluster),
        "images_moved": sum(item["images_moved"] for item in moved),
        "moved": sorted(moved, key=lambda d: -d["images"]),
    }


def _load_model(
    cfg: dict[str, Any], model_dir: Path
) -> tuple[SklearnClassifierAdapter, MultiClassTemperatureScaler, dict[str, Any]]:
    mcfg = yaml.safe_load((model_dir / "model_config.yaml").read_text(encoding="utf-8")) or {}
    temp_d = json.loads((model_dir / "temperature.json").read_text(encoding="utf-8"))
    scaler = MultiClassTemperatureScaler.from_dict(temp_d)
    std_scaler = joblib.load(model_dir / "scaler.joblib")
    clf_path = model_dir / "classifier.joblib"
    if not clf_path.exists():
        clf_path = model_dir / "svm_classifier.joblib"
    adapter = SklearnClassifierAdapter(std_scaler, joblib.load(clf_path))
    return adapter, scaler, mcfg


def _feature_prefix(
    cfg: dict[str, Any], mcfg: dict[str, Any], protocol: str
) -> tuple[str, str, int, str]:
    data_cfg = cfg.get("data", {}) or {}
    view_mode = str(mcfg.get("view_mode", data_cfg.get("view_mode", "full")))
    size = int(mcfg.get("image_size", data_cfg.get("image_size", 224)))
    mask_mode = str(mcfg.get("mask_mode", data_cfg.get("mask_mode", "none")))
    tag = str(mcfg.get("feature_tag", "") or "")
    use_roi = view_mode in ("roi", "dual")
    prefix = f"scut_{protocol}_{size}" + ("_roi" if use_roi else "") + (f"_{tag}" if tag else "")
    return prefix, view_mode, size, mask_mode


def _load_all_splits(
    cfg: dict[str, Any],
    mcfg: dict[str, Any],
    protocol: str,
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """把 train/val/test 三个缓存拼起来，返回 (特征, 标签, image_id 顺序, 说明)。

    簇锁定会改变 test 的成员，只读官方 test 缓存得不到新划分的结果。
    """
    prefix, view_mode, size, mask_mode = _feature_prefix(cfg, mcfg, protocol)
    feat_dir = Path(str((cfg.get("training", {}) or {}).get("feature_dir", "artifacts/features")))
    if not feat_dir.is_absolute():
        feat_dir = paths.PROJ / feat_dir
    manifest_path = _manifest_path(cfg, protocol)
    tag = str(mcfg.get("feature_tag", "") or "")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ids: list[str] = []
    notes: list[str] = []
    for split in SPLIT_PRIORITY:
        cache_path = feat_dir / f"{prefix}_{split}_features.npz"
        if not cache_path.exists() and view_mode == "full" and not tag:
            alt = feat_dir / f"scut_{protocol}_{size}_roi_{split}_features.npz"
            if alt.exists():
                cache_path = alt
                notes.append(f"{split}: {alt.name}")
        cache = load_feature_cache_with_manifest(
            cache_path,
            manifest_path=manifest_path,
            protocol=protocol,
            split=split,
            expected_meta={
                "backbone": str(mcfg.get("backbone", "mobilenetv3_small_100")),
                "pool": str(mcfg.get("pool", "gap")),
                "feature_tag": tag,
                "mask_mode": mask_mode,
                # 不复核 roi_enabled：v1 是 view_mode=full，但特征取自同时存了 ROI 的缓存里的
                # X_full。这里只读 X_full，与 v1 评估口径一致。
            },
            require_x_full=False,
        )
        if view_mode == "full":
            x = np.asarray(cache["X_full"], dtype=np.float32)
        elif view_mode == "roi":
            x = np.asarray(cache["X_roi"], dtype=np.float32)
        else:
            x = np.hstack([cache["X_full"], cache["X_roi"]]).astype(np.float32)
        xs.append(x)
        ys.append(np.asarray(cache["y"], dtype=np.int64))
        ids.extend(str(v) for v in cache["image_ids"].tolist())

    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        ids,
        "; ".join(notes),
    )


def _scores_for(
    x: np.ndarray,
    y: np.ndarray,
    ids: list[str],
    split_of: dict[str, str],
    adapter: SklearnClassifierAdapter,
    scaler: MultiClassTemperatureScaler,
    records_by_id: dict[str, ManifestRecord],
    split: str,
) -> dict[str, Any]:
    """在指定 split 的行上算逐图与事件级指标。"""
    rows = [i for i, image_id in enumerate(ids) if split_of.get(image_id) == split]
    if not rows:
        return {"n": 0, "image_and_grouped": None}
    probs = scaler.predict_proba(adapter.predict_logits(x[rows]))
    y_sub = y[rows]
    recs = [records_by_id[ids[i]] for i in rows]
    return {
        "n": len(y_sub),
        "image_and_grouped": image_vs_grouped(
            probs, y_sub, group_keys(recs), len(ICE_TYPE_FOUR_CLASSES)
        ),
    }


def _split_sizes(records: list[ManifestRecord]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        out[r.split] = out.get(r.split, 0) + 1
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Temporal-Holdout 簇锁定敏感性分析")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument(
        "--protocol", default="temporal_holdout", choices=["temporal_holdout", "monitor_holdout"]
    )
    ap.add_argument("--model-dir", default="artifacts/ice_type/v1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    model_dir = _resolve_model_dir(cfg, "p2_frozen", args.model_dir)
    _, _, mcfg = _load_model(cfg, model_dir)
    manifest_path = _manifest_path(cfg, args.protocol)

    data_cfg = cfg.get("data", {}) or {}
    exclude_noise = bool(data_cfg.get("exclude_noise_candidates", True))
    records = [
        r
        for r in load_manifest(manifest_path)
        if not (exclude_noise and bool(r.labels.get("noise_candidate", False)))
        and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
    ]
    locked, lock_stats = lock_clusters(records)

    report: dict[str, Any] = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": args.protocol,
        "manifest": paths.rel_posix(manifest_path)
        if manifest_path.is_relative_to(paths.PROJ)
        else str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model_dir": paths.rel_posix(model_dir)
        if model_dir.is_relative_to(paths.PROJ)
        else str(model_dir),
        "n_images": len(records),
        "official_split_sizes": _split_sizes(records),
        "cluster_locked_split_sizes": _split_sizes(locked),
        "cluster_lock": lock_stats,
        "note": "敏感性分析：不修改官方清单，不改变任何基线数字。",
        "evaluations": {},
    }

    # 原划分：test 直接评估
    x, y, ids, cache_note = _load_all_splits(cfg, mcfg, args.protocol)
    adapter, scaler, _ = _load_model(cfg, model_dir)
    records_by_id = {r.image_id: r for r in records}
    missing = [i for i in ids if i not in records_by_id]
    if missing:
        raise RuntimeError(f"特征缓存里有 {len(missing)} 条记录不在清单中，例如 {missing[:3]}")
    report["cache_note"] = cache_note or "全部使用不带 roi 的全图缓存"
    report["n_feature_rows"] = len(ids)

    official_split_of = {r.image_id: r.split for r in records}
    locked_split_of = {r.image_id: r.split for r in locked}
    for label, split_of in (("official", official_split_of), ("cluster_locked", locked_split_of)):
        report["evaluations"][label] = _scores_for(
            x, y, ids, split_of, adapter, scaler, records_by_id, "test"
        )

    out_path = (
        Path(args.out)
        if args.out
        else paths.PROJ
        / "artifacts"
        / "reports"
        / f"cluster_locked_sensitivity_{args.protocol}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    off = report["evaluations"]["official"]["image_and_grouped"]
    lock = report["evaluations"]["cluster_locked"]["image_and_grouped"]
    print(
        f"[s4] {args.protocol} n={report['n_images']} "
        f"跨划分簇={lock_stats['cross_split_clusters']} "
        f"迁移图数={lock_stats['images_moved']}"
    )
    print(f"[s4] 划分（原）    : {report['official_split_sizes']}")
    print(f"[s4] 划分（簇锁定）: {report['cluster_locked_split_sizes']}")
    print(
        f"[s4] 逐图 Macro-F1  原={off['image']['macro_f1']:.4f} (n={off['image']['n']})  "
        f"簇锁定={lock['image']['macro_f1']:.4f} (n={lock['image']['n']})"
    )
    for key in ("terminal_day", "terminal_season", "cluster"):
        if key in off and key in lock:
            print(
                f"[s4] {key:<16} 原={off[key]['macro_f1']:.4f} (组 {off[key]['n']})  "
                f"簇锁定={lock[key]['macro_f1']:.4f} (组 {lock[key]['n']})"
            )
    print(f"[s4] 写出 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
