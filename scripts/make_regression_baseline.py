"""由评估报告生成入库的回归基线（v2.2 T13）。

基线写进 `configs/regression/`（入库）：只有指标、模型目录、样本数与清单哈希，不含任何台账内容。
`tests/e2e/test_regression_baseline.py` 用它比对 `artifacts/current_metrics.json`。

用法：每个协议给一个 test split 的报告。

    uv run python scripts/make_regression_baseline.py \
        --report artifacts/reports/ice_type_p2_rbf_monitor_test.json \
        --report artifacts/reports/ice_type_p2_rbf_temporal_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.data.manifest import sha256_file
from grid_ice_vision.evaluation.regression import (
    DEFAULT_TOLERANCE,
    HIGHER_IS_BETTER,
    REGRESSION_SCHEMA,
    protocol_entry,
)


def _manifest_path(cfg: dict[str, Any], protocol: str) -> Path:
    data_cfg = cfg.get("data", {}) or {}
    key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
    p = Path(str(data_cfg.get(key, "data/manifests/scut_ice_type_v1.jsonl")))
    return p if p.is_absolute() else paths.PROJ / p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="由 evaluate_ice_type.py 的报告生成入库回归基线")
    ap.add_argument("--config", default="configs/train/ice_type_cpu.yaml")
    ap.add_argument(
        "--report",
        action="append",
        required=True,
        help="evaluate_ice_type.py 的报告 JSON；每个协议给一个 test split 的报告",
    )
    ap.add_argument("--out", default="configs/regression/ice_type_baseline_v1.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    protocols: dict[str, Any] = {}
    sources: list[str] = []
    for rel in args.report:
        report_path = Path(rel)
        if not report_path.is_absolute():
            report_path = paths.PROJ / report_path
        report = json.loads(report_path.read_text(encoding="utf-8"))
        protocol = str(report.get("protocol", ""))
        if not protocol:
            print(f"[baseline] 报告缺 protocol 字段：{report_path}")
            return 1
        if str(report.get("split")) != "test":
            print(f"[baseline] 只接受 test split 的报告，得到 split={report.get('split')!r}")
            return 1
        entry = protocol_entry(report, sha256_file(_manifest_path(cfg, protocol)))
        missing = [k for k in HIGHER_IS_BETTER if k not in entry["metrics"]]
        if missing:
            print(f"[baseline] {protocol} 的报告缺指标 {missing}")
            return 1
        protocols[protocol] = entry
        sources.append(paths.rel_posix(report_path))

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = paths.PROJ / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "schema": REGRESSION_SCHEMA,
                "created": datetime.now(UTC).strftime("%Y-%m-%d"),
                "tolerance": DEFAULT_TOLERANCE,
                "source_reports": sources,
                "protocols": {k: protocols[k] for k in sorted(protocols)},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"[baseline] 容差 {DEFAULT_TOLERANCE}；写出 {paths.rel_posix(out_path)}")
    for protocol, entry in sorted(protocols.items()):
        metrics = ", ".join(f"{k}={v:.4f}" for k, v in entry["metrics"].items())
        manifest = entry["manifest_sha256"][:12]
        print(f"[baseline] {protocol}: n={entry['n_samples']} 清单 {manifest} {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
