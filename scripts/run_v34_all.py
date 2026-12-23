# ruff: noqa: E501
"""PLAN V3.4 统一主入口（支持完整流水线或单阶段运行）。

用法示例：
    uv run python scripts/run_v34_all.py --phase P2b --device auto --seeds 42,43,44
    uv run python scripts/run_v34_all.py --phase all --device auto
    uv run python scripts/run_v34_all.py --phase P4b --dry-run --aux-targets insulator_shape_h --sampler-strategy empirical
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _run_script(script: str, args: list[str]) -> None:
    import subprocess

    proj = Path(__file__).resolve().parents[1]
    full = [sys.executable, str(proj / "scripts" / script), *args]
    print(f"[v34-all] running {' '.join(full)}", flush=True)
    subprocess.run(full, cwd=proj, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        default="all",
        choices=[
            "all",
            "P0",
            "P1",
            "W0",
            "P2",
            "W1",
            "P2b",
            "P3",
            "P4a",
            "P4b",
            "P5",
            "P6",
            "W2",
            "W3",
            "P7",
            "P8",
        ],
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--fold-id", type=int, default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument(
        "--sampler-strategy",
        choices=["empirical", "class_balanced", "class_camera_balanced"],
        default=None,
    )
    ap.add_argument(
        "--aux-targets",
        default=None,
        help="逗号分隔的 Shape 辅助 target（只接受 P1 Train-only eligible 名称）",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--output-dir", default=None, help="仅记录用输出目录标签（默认 artifacts/ice_type/v34）"
    )
    ap.add_argument("--weather-manifest", default="data/manifests/scut_ice_type_met_v1.jsonl")
    ap.add_argument("--weather-feature-set", choices=["causal18"], default="causal18")
    ap.add_argument("--include-today", default="false", choices=["false", "False"])
    args = ap.parse_args(argv)

    if str(args.include_today).lower() != "false":
        raise SystemExit("禁止 include_today=true")
    if args.weather_feature_set != "causal18":
        raise SystemExit("只允许 causal18 气象特征集")

    # `--aux-targets` 强校验：必须在 P1 Train-only eligible 列表内
    if args.aux_targets:
        from grid_ice_vision.training.ice_type.v34_protocol import AUDIT_DIR

        elig_p = AUDIT_DIR / "v34_shape_task_eligibility.json"
        if not elig_p.exists():
            raise SystemExit("--aux-targets 需要在 P1 冻结 eligibility 后使用")
        elig = json.loads(elig_p.read_text(encoding="utf-8"))
        allowed = set(elig.get("eligible_targets_all", []))
        req = [t.strip() for t in str(args.aux_targets).split(",") if t.strip()]
        bad = [t for t in req if t not in allowed]
        if bad:
            raise SystemExit(
                f"辅助 target {bad} 不在 P1 冻结 Train-only eligible 集合 {sorted(allowed)} 中"
            )

    phases = (
        ["P0", "P1", "P2", "P2b", "P3", "P4a", "P4b", "P5", "P6", "W2", "W3", "P7", "P8"]
        if args.phase == "all"
        else [args.phase]
    )

    seeds_arg = str(args.seed) if args.seed is not None else args.seeds
    for ph in phases:
        if args.dry_run and ph not in ("P2", "P2b"):
            print(
                f"[v34-all dry-run] would run phase {ph} device={args.device} seeds={seeds_arg} (no training started)"
            )
            continue
        if ph == "P0":
            _run_script("audit_v34.py", [])
        elif ph == "W0":
            _run_script("audit_v34_weather.py", [])
        elif ph == "P1":
            _run_script("audit_v34_p1.py", [])
            _run_script("build_v34_group_folds.py", [])
        elif ph == "P2":
            extra = ["--no-resume"] if not args.resume else []
            if args.dry_run:
                extra.append("--dry-run")
            _run_script(
                "run_v34_group_cv_baseline.py",
                ["--device", args.device, "--seeds", seeds_arg, *extra],
            )
        elif ph == "W1":
            _run_script(
                "run_v34_weather_baseline.py", ["--seeds", seeds_arg, "--include-today", "false"]
            )
        elif ph == "P2b":
            extra = ["--no-resume"] if not args.resume else []
            if args.dry_run:
                extra.append("--dry-run")
            if args.config:
                extra += ["--config", args.config]
            _run_script(
                "run_v34_sampling_ablation.py",
                ["--device", args.device, "--seeds", seeds_arg, *extra],
            )
        elif ph == "P3":
            if args.resume is False:
                pass
            extra = ["--fold-id", str(args.fold_id)] if args.fold_id is not None else []
            _run_script(
                "run_v34_invariant_ablation.py",
                ["--device", args.device, "--seeds", seeds_arg, *extra],
            )
        elif ph == "P4a":
            _run_script("run_v34_mixed_aux.py", ["--device", args.device, "--seeds", seeds_arg])
        elif ph == "P4b":
            extra = []
            if args.sampler_strategy:
                extra += ["--sampler-strategy", args.sampler_strategy]
            if args.config:
                cfg_d = json.loads(Path(args.config).read_text(encoding="utf-8"))
                if "sampler_strategy" in cfg_d and not args.sampler_strategy:
                    extra += ["--sampler-strategy", str(cfg_d["sampler_strategy"])]
            _run_script(
                "run_v34_attribute_aux.py", ["--device", args.device, "--seeds", seeds_arg, *extra]
            )
        elif ph == "P5":
            _run_script("run_v34_disentangle.py", ["--device", args.device, "--seeds", seeds_arg])
        elif ph == "P6":
            _run_script("run_v34_context.py", ["--device", args.device, "--seeds", seeds_arg])
        elif ph == "W2":
            _run_script(
                "run_v34_weather_fusion.py", ["--device", args.device, "--seeds", seeds_arg]
            )
        elif ph == "W3":
            _run_script(
                "run_v34_weather_analysis.py", ["--device", args.device, "--seeds", seeds_arg]
            )
        elif ph == "P7":
            _run_script("run_v34_candidate_selection.py", ["--device", args.device])
        elif ph == "P8":
            _run_script("run_v34_final_audit.py", ["--device", args.device])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
