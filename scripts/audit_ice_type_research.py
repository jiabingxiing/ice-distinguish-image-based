"""覆冰类型研究 P0 数据与标签审计（只读，产物写 artifacts/reports/）。

产出：
- `ice_type_data_audit.json`：两份协议 manifest 的统计、哈希、泄漏、ROI 与重复候选汇总；
- `ice_type_data_audit_duplicates.csv`：重复/近重复跨 split 候选表；
- `ice_type_audit_gallery/<class>_<n>.jpg`：按类别抽样的标注质量画廊（本机内网，不入 git）。

红线：报告与 JSON 不写客户/站点真实名称，站点一律匿名化为 `site_01` 等编号；
不修改任何 manifest、图片或 split。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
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

MANIFESTS: dict[str, str] = {
    "monitor_holdout": "data/manifests/scut_ice_type_v1.jsonl",
    "temporal_holdout": "data/manifests/scut_ice_type_temporal_v1.jsonl",
}


def _anon_sites(records: list[ManifestRecord]) -> dict[str, str]:
    """站点真实名称 → site_01 编号（仅用于报告，不落真实名称）。"""
    names = sorted({r.site_id for r in records})
    return {name: f"site_{i + 1:02d}" for i, name in enumerate(names)}


def _audit_manifest(
    protocol: str,
    manifest_rel: str,
    root: Path,
    roi_map: dict[str, Any],
    anon: dict[str, str],
) -> dict[str, Any]:
    manifest_path = PROJ / manifest_rel
    records = load_manifest(manifest_path)

    # 1. 硬检查：泄漏、唯一 ID、标签合法、合成数
    leak: str | None = None
    try:
        assert_no_leakage(records)
    except AssertionError as exc:
        leak = str(exc)

    ids = [r.image_id for r in records]
    dup_ids = [i for i, c in Counter(ids).items() if c > 1]
    labels_out_of_set = sum(
        1 for r in records if str(r.labels.get("ice_type")) not in ICE_TYPE_FOUR_CLASSES
    )

    # 2. 文件可读与 SHA-256
    n_missing = 0
    n_bad_sha = 0
    n_unreadable = 0
    sha_missing = 0
    for r in records:
        p = root / r.path
        if not p.exists():
            n_missing += 1
            continue
        if not r.sha256:
            sha_missing += 1
        elif sha256_file(p) != r.sha256:
            n_bad_sha += 1
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            n_unreadable += 1

    # 3. 分布
    by_split = Counter(r.split for r in records)
    by_class = Counter(str(r.labels.get("ice_type")) for r in records)
    by_class_split: dict[str, dict[str, int]] = {
        c: dict(Counter(r.split for r in records if str(r.labels.get("ice_type")) == c))
        for c in ICE_TYPE_FOUR_CLASSES
    }
    by_site = Counter(r.site_id for r in records)
    by_camera = Counter(r.camera_id for r in records)
    by_year = Counter(str(r.labels.get("ice_season", r.weather_event_id)) for r in records)
    by_res = Counter(f"{r.width}x{r.height}" for r in records)
    n_noise = sum(1 for r in records if bool(r.labels.get("noise_candidate", False)))
    n_noise_valid = sum(
        1
        for r in records
        if not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in ICE_TYPE_FOUR_CLASSES
    )
    n_synthetic = sum(1 for r in records if r.is_synthetic)
    n_synthetic_test = sum(1 for r in records if r.split == "test" and r.is_synthetic)
    n_groups = len({r.group_key for r in records})
    n_groups_cross = _cross_split_groups(records)

    # 4. ROI 可用率（按 camera_id 匹配 monitor_roi_v1.csv）
    roi_avail = sum(1 for r in records if r.camera_id in roi_map)
    roi_avail_by_split = {
        sp: {
            "n": sum(1 for r in records if r.split == sp),
            "roi": sum(1 for r in records if r.split == sp and r.camera_id in roi_map),
        }
        for sp in ("train", "val", "test")
    }
    roi_monitors = set(roi_map)
    cameras = {r.camera_id for r in records}
    roi_unused = sorted(roi_monitors - cameras)

    # 5. 重复/近重复：sha256 重复组、near_dup_group 跨 split、phash 近重复（hamming<=4）
    sha_groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in records:
        sha_groups[r.sha256].append(r)
    sha_dup_groups = {k: v for k, v in sha_groups.items() if len(v) > 1}
    nd_groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in records:
        g = str(r.labels.get("near_dup_group") or "")
        if g:
            nd_groups[g].append(r)
    nd_cross = {k: v for k, v in nd_groups.items() if len({x.split for x in v}) > 1}
    sha_cross = {k: v for k, v in sha_dup_groups.items() if len({x.split for x in v}) > 1}
    phash_cross = _phash_cross_split(records, max_hamming=4)

    # 6. 标签语义：四类中文映射（来自 manifest）
    class_zh: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        class_zh[str(r.labels.get("ice_type"))][str(r.labels.get("ice_type_zh", ""))] += 1

    # 7. 每类按 split 的 noise 候选数
    noise_by_split = Counter(
        r.split for r in records if bool(r.labels.get("noise_candidate", False))
    )

    # 8. 重复候选表（只保留跨 split 或同 sha 多份，供人工核查）
    dup_rows: list[dict[str, Any]] = []
    for k, v in sha_dup_groups.items():
        dup_rows.append(
            {
                "kind": "sha256_exact",
                "group": k[:12],
                "n": len(v),
                "splits": "|".join(sorted({x.split for x in v})),
                "cross_split": len({x.split for x in v}) > 1,
                "image_ids": ";".join(sorted(x.image_id for x in v))[:500],
            }
        )
    for k, v in nd_cross.items():
        dup_rows.append(
            {
                "kind": "near_dup_group_cross_split",
                "group": k,
                "n": len(v),
                "splits": "|".join(sorted({x.split for x in v})),
                "cross_split": True,
                "image_ids": ";".join(sorted(x.image_id for x in v))[:500],
            }
        )
    for item in phash_cross:
        dup_rows.append(item)

    return {
        "protocol": protocol,
        "manifest": manifest_rel,
        "manifest_sha256": sha256_file(manifest_path),
        "n_total": len(records),
        "by_split": dict(by_split),
        "by_class": {c: by_class.get(c, 0) for c in ICE_TYPE_FOUR_CLASSES},
        "by_class_split": by_class_split,
        "class_zh": {k: dict(v) for k, v in class_zh.items()},
        "n_sites": len(by_site),
        "n_cameras": len(by_camera),
        "n_groups": n_groups,
        "n_groups_cross_split": n_groups_cross,
        "by_year": dict(sorted(by_year.items())),
        "by_resolution_top": dict(by_res.most_common(8)),
        "n_noise_candidates": n_noise,
        "noise_by_split": dict(noise_by_split),
        "n_valid_after_filters": n_noise_valid,
        "n_synthetic": n_synthetic,
        "n_synthetic_in_test": n_synthetic_test,
        "leakage": leak,
        "dup_image_ids": len(dup_ids),
        "labels_out_of_set": labels_out_of_set,
        "sha_missing": sha_missing,
        "files_missing": n_missing,
        "sha_mismatch": n_bad_sha,
        "images_unreadable": n_unreadable,
        "roi_available": roi_avail,
        "roi_available_rate": round(roi_avail / max(len(records), 1), 4),
        "roi_available_by_split": roi_avail_by_split,
        "roi_csv_monitors": len(roi_monitors),
        "roi_csv_unused_monitors": len(roi_unused),
        "sha_dup_groups": len(sha_dup_groups),
        "sha_dup_cross_split": len(sha_cross),
        "near_dup_group_cross_split": len(nd_cross),
        "phash_cross_split_pairs": len(phash_cross),
        "dup_rows": dup_rows,
    }


def _cross_split_groups(records: list[ManifestRecord]) -> int:
    seen: dict[str, set[str]] = defaultdict(set)
    for r in records:
        seen[r.group_key].add(r.split)
    return sum(1 for v in seen.values() if len(v) > 1)


def _phash_cross_split(records: list[ManifestRecord], max_hamming: int = 4) -> list[dict[str, Any]]:
    """phash 汉明距离 <= max_hamming 且跨 split 的图片对（抽样上限 200 条）。"""
    items = [(r.image_id, r.split, str(r.labels.get("phash") or "")) for r in records]
    items = [(i, s, p) for i, s, p in items if len(p) == 16]
    if not items:
        return []
    vals = np.array([int(p, 16) for _, _, p in items], dtype=np.uint64)
    out: list[dict[str, Any]] = []
    n = len(items)
    # 分块按位异或计数，避免 N^2 内存爆炸
    chunk = 512
    for start in range(0, n, chunk):
        block = vals[start : start + chunk]
        xor = block[:, None] ^ vals[None, :]
        # 统计 64 位中 1 的个数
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
                        "image_ids": f"{items[i][0]};{items[b][0]}"[:500],
                    }
                )
                if len(out) >= 200:
                    return out
    return out


def _sample_gallery(
    records: list[ManifestRecord],
    root: Path,
    out_dir: Path,
    per_class: int = 8,
    seed: int = 42,
) -> dict[str, int]:
    """按类别抽样生成标注质量画廊（仅本机内网，不入 git）。"""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for cls in ICE_TYPE_FOUR_CLASSES:
        pool = [
            r
            for r in records
            if str(r.labels.get("ice_type")) == cls and not bool(r.labels.get("noise_candidate"))
        ]
        if not pool:
            continue
        take = min(per_class, len(pool))
        idx = rng.choice(len(pool), size=take, replace=False)
        tiles: list[np.ndarray] = []
        for j in idx:
            r = pool[int(j)]
            img = cv2.imread(str(root / r.path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (224, 224))
            cv2.putText(
                img,
                f"{cls} | {r.split} | {r.camera_id}",
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(img)
        if not tiles:
            continue
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        grid = np.zeros((rows * 224, cols * 224, 3), dtype=np.uint8)
        for k, t in enumerate(tiles):
            rr, cc = divmod(k, cols)
            grid[rr * 224 : (rr + 1) * 224, cc * 224 : (cc + 1) * 224] = t
        cv2.imwrite(str(out_dir / f"{cls}_gallery.jpg"), grid)
        counts[cls] = len(tiles)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="覆冰类型 P0 数据与标签审计（只读）")
    ap.add_argument("--root", default=None, help="SCUT 数据根（默认 paths.scut_root()）")
    ap.add_argument("--no-gallery", action="store_true")
    ap.add_argument("--json-out", default=str(REPORT_DIR / "ice_type_data_audit.json"))
    ap.add_argument("--dup-csv-out", default=str(REPORT_DIR / "ice_type_data_audit_duplicates.csv"))
    args = ap.parse_args(argv)

    root = Path(args.root) if args.root else paths.scut_root()
    if not root.exists():
        print(f"数据根不存在: {root}", file=sys.stderr)
        return 1

    # ROI 表
    import csv as _csv

    roi_map: dict[str, Any] = {}
    roi_path = PROJ / "configs/data/monitor_roi_v1.csv"
    if roi_path.exists():
        with roi_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in _csv.DictReader(f):
                mid = str(row.get("monitor_id", "")).strip()
                if mid and not mid.endswith("_EXAMPLE"):
                    roi_map[mid] = row

    all_records = []
    for rel in MANIFESTS.values():
        all_records.extend(load_manifest(PROJ / rel))
    anon = _anon_sites(all_records)

    report: dict[str, Any] = {
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root_exists": True,
        "roi_csv": "configs/data/monitor_roi_v1.csv",
        "protocols": {},
        "gallery": {},
    }
    all_dup_rows: list[dict[str, Any]] = []
    for protocol, rel in MANIFESTS.items():
        item = _audit_manifest(protocol, rel, root, roi_map, anon)
        all_dup_rows.extend(item.pop("dup_rows"))
        report["protocols"][protocol] = item
        print(
            f"[audit] {protocol}: n={item['n_total']} leakage={item['leakage']} "
            f"sha_mismatch={item['sha_mismatch']} unreadable={item['images_unreadable']} "
            f"roi_rate={item['roi_available_rate']} phash_cross={item['phash_cross_split_pairs']}"
        )

    if not args.no_gallery:
        report["gallery"] = _sample_gallery(
            load_manifest(PROJ / MANIFESTS["monitor_holdout"]),
            root,
            REPORT_DIR / "ice_type_audit_gallery",
        )

    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_out = Path(args.dup_csv_out)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "group", "n", "splits", "cross_split", "image_ids"]
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in all_dup_rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    print(f"[audit] saved: {json_out}")
    print(f"[audit] saved: {csv_out} ({len(all_dup_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
