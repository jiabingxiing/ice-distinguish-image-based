"""回归基线测试（§15.5；v2.2 T13 重写）。

设计：入库基线 `configs/regression/ice_type_baseline_v1.json` 对比本机最近一次评估写出的
`artifacts/current_metrics.json`。任一「越高越好」指标相对基线下降超过容差、缺协议、
缺指标、清单哈希变了，都判失败。

路径一律经 `paths.PROJ` 解析，不依赖当前工作目录。没有本机评估产物时跳过并给出产出命令；
在本机必须实际比对。基线入库且随提交评审，不允许「悄悄更新基线」。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grid_ice_vision.common import paths
from grid_ice_vision.evaluation.regression import REGRESSION_SCHEMA, find_regressions

BASELINE = paths.CONFIG_DIR / "regression" / "ice_type_baseline_v1.json"
CURRENT = paths.ARTIFACTS_DIR / "current_metrics.json"


def _load(path: Path, what: str) -> dict:
    assert path.exists(), f"{what}不存在：{path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_baseline_file_schema() -> None:
    baseline = _load(BASELINE, "回归基线")
    assert baseline["schema"] == REGRESSION_SCHEMA
    assert set(baseline["protocols"]) == {"monitor_holdout", "temporal_holdout"}, (
        "两个协议都要有基线"
    )
    for protocol, entry in baseline["protocols"].items():
        assert entry["manifest_sha256"], "基线必须绑定清单哈希，否则不可复现"
        assert entry["n_samples"] > 0
        assert entry["split"] == "test"
        assert entry["metrics"]["macro_f1"] > 0, protocol


def test_no_metric_regression() -> None:
    baseline = _load(BASELINE, "回归基线")
    if not CURRENT.exists():
        pytest.skip(
            f"未产出 {paths.rel_posix(CURRENT)}：先对两个协议各跑一次 "
            "`scripts/evaluate_ice_type.py --split test`"
        )
    current = _load(CURRENT, "本次指标")
    issues = find_regressions(baseline, current, tolerance=float(baseline.get("tolerance", 0.02)))
    assert not issues, "指标退化或不可比：" + "; ".join(issues)
