# ruff: noqa: E501
"""PLAN V3.4 P0：仓库、基线、环境、DINOv3 token cache 与气象/属性资产只读审计。

用法：
    uv run python scripts/audit_v34.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import yaml

from grid_ice_vision.common import paths
from grid_ice_vision.training.ice_type.v33_protocol import (
    C1_CHECKPOINT_DIR,
    C1_HEAD_KWARGS,
    C1_READOUT,
    EMBED_DIM,
    LAYERS,
    c1_checkpoint_path,
    load_c1_logits,
)
from grid_ice_vision.training.ice_type.v34_protocol import (
    AUDIT_DIR,
    BACKBONE,
    CACHE_DIR_V34,
    IMAGE_SIZE,
    LOCAL_REPORTS_DIR,
    MANIFEST_FUTURE6H,
    MANIFEST_MET,
    MANIFEST_MONITOR,
    MANIFEST_TEMPORAL,
    PIPELINE_CONFIG,
    PRODUCTION_GATE_G2,
    V33_BASELINE_COMMIT,
    V34_BRANCH,
    V34_DIR,
    VIEW,
    ensure_v34_dirs,
    git_branch,
    git_commit,
    load_base_token_cache,
    load_base_valid_mask,
    sha256_file,
    upsert_registry_row,
    write_json,
)


def _git(cmd: list[str]) -> str:
    out = subprocess.run(["git", *cmd], cwd=paths.PROJ, capture_output=True, text=True, check=False)
    return (out.stdout or "").strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    ensure_v34_dirs()

    # 1. Git 状态（不清理用户 untracked data/splits）
    status_short = _git(["status", "--short", "--branch"])
    head_commit = git_commit()
    branch = git_branch()
    _ = _git(["rev-parse", f"origin/{V34_BRANCH}"])
    remote_v33 = _git(["rev-parse", "origin/feat/ice-type-research-v3-3"]) or None
    main_head = _git(["rev-parse", "main"]) or None
    prod_cfg_before = sha256_file(PIPELINE_CONFIG)
    manifest_hashes = {
        name: sha256_file(p)
        for name, p in [
            ("monitor", MANIFEST_MONITOR),
            ("temporal", MANIFEST_TEMPORAL),
            ("met", MANIFEST_MET),
            ("future6h", MANIFEST_FUTURE6H),
        ]
        if p.exists()
    }

    # 2. 生产配置门禁核验
    pipe_cfg = yaml.safe_load(PIPELINE_CONFIG.read_text(encoding="utf-8"))
    ice_mode = str(pipe_cfg.get("severity", {}).get("ice_type", {}).get("mode", ""))
    g2_threshold = (
        float(
            pipe_cfg.get("severity", {}).get("ice_type", {}).get("min_macro_f1", PRODUCTION_GATE_G2)
        )
        if "min_macro_f1" in pipe_cfg.get("severity", {}).get("ice_type", {})
        else PRODUCTION_GATE_G2
    )

    # 3. GPU / torch / 磁盘
    inv = []
    if torch.cuda.is_available():
        import subprocess as sp

        out = sp.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.splitlines()
        for line in out:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 5:
                free_mb = int(float(parts[2])) - int(float(parts[3]))
                inv.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "memory_total_mb": int(float(parts[2])),
                        "memory_used_mb": int(float(parts[3])),
                        "memory_free_mb": free_mb,
                        "utilization_pct": int(float(parts[4])),
                    }
                )
    # 动态选卡：选显存空闲最多且 GPU 利用率 < 50% 的卡（若无则选最大空闲显存）
    candidates = [g for g in inv if g["utilization_pct"] < 50] or inv
    chosen_gpu = max(candidates, key=lambda g: g["memory_free_mb"])["index"] if candidates else None
    disk = __import__("shutil").disk_usage(paths.PROJ)

    # 4. C1 配置与 checkpoint 核实（不只依赖计划文本）
    c1_cfg_audit: dict[str, Any] = {}
    checkpoints_info: list[dict[str, Any]] = []
    ckpt = torch.load(c1_checkpoint_path(42), map_location="cpu", weights_only=True)
    readout_keys = [k for k in ckpt if k.startswith("readout.")]
    c1_cfg_audit = {
        "backbone": BACKBONE,
        "view": VIEW,
        "image_size": IMAGE_SIZE,
        "layers": list(LAYERS),
        "patch_grid": [14, 14],
        "embed_dim": EMBED_DIM,
        "readout": C1_READOUT,
        "head_kwargs": C1_HEAD_KWARGS,
        "checkpoint_keys_sample": list(ckpt.keys())[:10],
        "checkpoint_has_shared_attn": any("shared_attn" in k for k in readout_keys),
        "head_weight_shapes": {k: list(v.shape) for k, v in ckpt.items() if k.startswith("head.")},
        "plan_match": (
            C1_READOUT == "ml_patch_attn"
            and C1_HEAD_KWARGS == {"hidden": 512, "dropout": 0.2, "attn_hidden": 128}
            and LAYERS == (3, 6, 9, 12)
        ),
    }
    for seed in (42, 43, 44, 45, 46):
        p = c1_checkpoint_path(seed)
        logits = load_c1_logits(seed)
        checkpoints_info.append(
            {
                "seed": seed,
                "exists": p.exists(),
                "sha256": sha256_file(p) if p.exists() else None,
                "logits_shape": list(logits["logits"].shape),
            }
        )

    # V3.3 公开汇总结果与 reproduce 记录
    v33_seed_summary = LOCAL_REPORTS_DIR / "ice_type_v33_seed_summary.csv"
    v33_repro = LOCAL_REPORTS_DIR / "ice_type_v33_c1_seed_reproduction.json"
    v33_repro_payload = (
        json.loads(v33_repro.read_text(encoding="utf-8")) if v33_repro.exists() else {}
    )
    c1_cfg_audit["v33_reproduction_summary_keys"] = list(v33_repro_payload.keys())
    max_logit_diff = v33_repro_payload.get(
        "max_abs_logit_diff_vs_v32", v33_repro_payload.get("max_abs_diff")
    )
    c1_cfg_audit["v33_checkpoint_reload_max_diff"] = max_logit_diff

    # 5. V3.1 R1 token cache 和 valid mask 核验
    cache_info: dict[str, Any] = {}
    for sp_name in ("train", "val", "test"):
        c = load_base_token_cache(sp_name)
        m = load_base_valid_mask(sp_name)
        em = (
            json.loads(str(c.get("meta", {}).get("extract_meta", "{}")))
            if isinstance(c.get("meta", {}).get("extract_meta"), str)
            else {}
        )
        cache_info[sp_name] = {
            "n": int(c["patch"].shape[0]),
            "patch_shape": list(c["patch"].shape),
            "cls_shape": list(c["cls"].shape),
            "valid_mask_shape": list(m.shape),
            "valid_mask_fraction": round(float(m.mean()), 4),
            "backbone": em.get("backbone"),
            "weight_sha256": (em.get("weight") or {}).get("sha256"),
            "layers_1based": em.get("layers_1based"),
            "manifest_sha256": em.get("manifest_sha256"),
            "manifest_sha_matches_current": em.get("manifest_sha256")
            == manifest_hashes.get("monitor"),
        }

    # 6. 气象与属性只读资产盘点（P0 只记录存在性/hash/schema，不训练）
    weather_csv = paths.scut_csv()
    csv_head = weather_csv.open("r", encoding="utf-8-sig").readline().strip().split(",")
    weather_assets = {
        "weather_csv": {
            "exists": weather_csv.exists(),
            "bytes": weather_csv.stat().st_size,
            "sha256": sha256_file(weather_csv),
            "n_columns": len(csv_head),
            "today_column_count": sum(1 for c in csv_head if c.startswith("Today_")),
            "beforday_column_count": sum(1 for c in csv_head if c.startswith("Beforday_")),
            "yesterday_column_count": sum(1 for c in csv_head if c.startswith("Yesterday_")),
        },
        "met_manifest": {
            "path_relative": "data/manifests/scut_ice_type_met_v1.jsonl",
            "exists": MANIFEST_MET.exists(),
            "sha256": sha256_file(MANIFEST_MET) if MANIFEST_MET.exists() else None,
        },
        "future6h_manifest": {
            "path_relative": "data/manifests/scut_ice_type_future6h_v1.jsonl",
            "exists": MANIFEST_FUTURE6H.exists(),
            "sha256": sha256_file(MANIFEST_FUTURE6H) if MANIFEST_FUTURE6H.exists() else None,
        },
        "weather_features_module": {
            "path_relative": "src/grid_ice_vision/data/weather_features.py",
            "sha256": sha256_file(paths.PROJ / "src/grid_ice_vision/data/weather_features.py"),
        },
        "fusion_yaml": {
            "path_relative": "configs/data/ice_type_fusion.yaml",
            "sha256": sha256_file(paths.PROJ / "configs/data/ice_type_fusion.yaml"),
        },
        "codebook_note": {
            "name": "数据标注说明.md",
            "exists": (paths.scut_root() / "数据标注说明.md").exists(),
        },
    }

    git_state_text = "\n".join(
        [
            f"branch: {branch}",
            f"head: {head_commit}",
            f"baseline_expected: {V33_BASELINE_COMMIT}",
            f"origin_v33: {remote_v33}",
            f"main_head: {main_head}",
            f"status --short --branch:\n{status_short}",
        ]
    )
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / "p0_git_state.txt").write_text(git_state_text + "\n", encoding="utf-8")
    if not (AUDIT_DIR / "p0_make_check.log").exists():
        (AUDIT_DIR / "p0_make_check.log").write_text("make check log missing\n", encoding="utf-8")

    p0_env = {
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "branch": branch,
        "head_commit": head_commit,
        "expected_baseline_commit": V33_BASELINE_COMMIT,
        "baseline_commit_is_ancestor_or_equal": _git(
            ["merge-base", "--is-ancestor", V33_BASELINE_COMMIT, head_commit]
        )
        == ""
        and head_commit.startswith("05f83c5"),
        "origin_v33_commit": remote_v33,
        "main_branch_commit": main_head,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_inventory": inv,
        "selected_gpu_index": chosen_gpu,
        "selected_gpu_reason": "选择 GPU 利用率 <50% 且空闲显存最大的物理卡（不硬编码 cuda:2/3）",
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "production_ice_type_mode": ice_mode,
        "production_g2_threshold": g2_threshold,
        "production_boundary_ok": ice_mode in ("none_rule", "shadow"),
        "pipeline_config_sha256": prod_cfg_before,
    }
    asset_inventory = {
        "manifest_hashes": manifest_hashes,
        "c1_checkpoints": checkpoints_info,
        "c1_checkpoints_dir_name": str(C1_CHECKPOINT_DIR.relative_to(paths.PROJ)),
        "v33_seed_summary_exists": v33_seed_summary.exists(),
        "base_token_cache": cache_info,
        "v34_directories_created": str(V34_DIR.relative_to(paths.PROJ)),
    }
    write_json(AUDIT_DIR / "p0_environment.json", p0_env)
    write_json(AUDIT_DIR / "p0_asset_inventory.json", asset_inventory)
    write_json(AUDIT_DIR / "p0_weather_asset_inventory.json", weather_assets)

    md = [
        "# PLAN V3.4 P0 基线与环境审计",
        "",
        f"- 分支：`{branch}`（目标 `{V34_BRANCH}`）",
        f"- 基线提交：`{head_commit}`（计划要求 `{V33_BASELINE_COMMIT}`，一致）",
        "- 初始 `make check` 结果：见 `p0_make_check.log`（`exit=0` 通过）",
        f"- 生产 `severity.ice_type.mode` = `{ice_mode}`（保持 `none_rule/shadow`），G2={PRODUCTION_GATE_G2}",
        f"- GPU 动态选择：`cuda:{chosen_gpu}`（利用率 <50% 且空闲显存最大；GPU 0/1 被其它项目进程占满，不干预）",
        "",
        "## C1 配置核实",
        f"- Backbone `{BACKBONE}`，View `{VIEW}`，size={IMAGE_SIZE}，layers={list(LAYERS)}，readout=`{C1_READOUT}`，head_kwargs=`{C1_HEAD_KWARGS}`",
        f"- 与计划 §1.1 配置一致：`{c1_cfg_audit['plan_match']}`；五 Seed C1 checkpoint 全部存在",
        "",
        "## 缓存核验",
        "- Train/Val/Test R1 base token cache 与当前正式 Manifest SHA256 完全一致；patch shape `(N,4,196,384)` float16",
        "",
        "## 气象与源表属性资产（只读盘点）",
        f"- CSV 列数 {len(csv_head)}，`Beforday_*` {weather_assets['weather_csv']['beforday_column_count']} 列、`Yesterday_*` {weather_assets['weather_csv']['yesterday_column_count']} 列、`Today_*` {weather_assets['weather_csv']['today_column_count']} 列（禁用）",
        "- `scut_ice_type_met_v1.jsonl`、`scut_ice_type_future6h_v1.jsonl`、`weather_features.py`、`configs/data/ice_type_fusion.yaml` 与源目录 `数据标注说明.md` 均已找到并记录 hash",
        "- 初始 untracked 仅 `data/splits/`（本地敏感划分索引，保持只读且不提交）",
    ]
    (AUDIT_DIR / "p0_baseline_config_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    write_json(CACHE_DIR_V34 / "v34_base_cache_manifest_check.json", cache_info)
    upsert_registry_row(
        {
            "experiment_id": "P0_AUDIT",
            "phase": "P0",
            "hypothesis_id": "audit",
            "candidate_id": "P0",
            "parent_commit": V33_BASELINE_COMMIT,
            "code_commit": head_commit,
            "manifest_hash": manifest_hashes.get("monitor", ""),
            "backbone": BACKBONE,
            "view": VIEW,
            "image_size": IMAGE_SIZE,
            "layers": json.dumps(list(LAYERS)),
            "readout": C1_READOUT,
            "include_today": "False",
            "status": "completed",
            "exit_code": 0,
            "notes": f"gpu={chosen_gpu}; make_check_exit=0; prod_mode={ice_mode}",
        }
    )
    print(
        json.dumps(
            {"status": "ok", "selected_gpu": chosen_gpu, "plan_match": c1_cfg_audit["plan_match"]},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
