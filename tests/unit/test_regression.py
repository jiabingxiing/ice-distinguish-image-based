"""T13（v2.2）：回归基线比对规则。

回归背景：e2e 回归测试自建立以来一直跳过——基线路径依赖当前工作目录，且文件不存在
（2026-12-06 审阅发现）。本文件锁定四条规则：降 3 个点必失败、容差内不失败、
缺协议或缺指标算失败、换了清单也算失败。
"""

from __future__ import annotations

import copy

from grid_ice_vision.evaluation.regression import (
    DEFAULT_TOLERANCE,
    REGRESSION_SCHEMA,
    find_regressions,
    protocol_entry,
)

REPORT: dict[str, object] = {
    "protocol": "monitor_holdout",
    "split": "test",
    "model_dir": "artifacts/ice_type/v1_p2_rbf",
    "n_samples": 1517,
    "macro_f1": 0.5539,
    "balanced_accuracy": 0.5627,
    "accuracy": 0.5682,
    "pr_auc_macro": 0.5597,
    "ece": 0.0617,
}


def _pair() -> tuple[dict, dict]:
    entry = protocol_entry(REPORT, "sha-a")  # type: ignore[arg-type]
    baseline = {"schema": REGRESSION_SCHEMA, "protocols": {"monitor_holdout": entry}}
    return baseline, copy.deepcopy(baseline)


def test_entry_keeps_only_higher_is_better_metrics() -> None:
    entry = protocol_entry(REPORT, "sha-a")  # type: ignore[arg-type]
    assert entry["metrics"] == {
        "macro_f1": 0.5539,
        "balanced_accuracy": 0.5627,
        "accuracy": 0.5682,
        "pr_auc_macro": 0.5597,
    }
    assert "ece" not in entry["metrics"]
    assert entry["manifest_sha256"] == "sha-a"
    assert entry["n_samples"] == 1517


def test_identical_results_pass() -> None:
    baseline, current = _pair()
    assert find_regressions(baseline, current) == []


def test_drop_of_three_points_fails() -> None:
    baseline, current = _pair()
    current["protocols"]["monitor_holdout"]["metrics"]["macro_f1"] = 0.5539 - 0.03
    issues = find_regressions(baseline, current)
    assert len(issues) == 1
    assert "monitor_holdout/macro_f1" in issues[0]


def test_drop_inside_tolerance_passes() -> None:
    baseline, current = _pair()
    current["protocols"]["monitor_holdout"]["metrics"]["macro_f1"] = (
        0.5539 - DEFAULT_TOLERANCE + 0.005
    )
    assert find_regressions(baseline, current) == []


def test_tolerance_is_configurable() -> None:
    baseline, current = _pair()
    current["protocols"]["monitor_holdout"]["metrics"]["macro_f1"] = 0.5539 - 0.03
    assert find_regressions(baseline, current, tolerance=0.05) == []


def test_missing_protocol_or_metric_fails() -> None:
    baseline, _current = _pair()
    empty = {"schema": REGRESSION_SCHEMA, "protocols": {}}
    issues = find_regressions(baseline, empty)
    assert len(issues) == 1
    assert "缺本次结果" in issues[0]

    _baseline, current = _pair()
    del current["protocols"]["monitor_holdout"]["metrics"]["accuracy"]
    issues = find_regressions(baseline, current)
    assert len(issues) == 1
    assert "缺指标 accuracy" in issues[0]


def test_changed_manifest_fails_even_when_metrics_hold() -> None:
    baseline, current = _pair()
    current["protocols"]["monitor_holdout"]["manifest_sha256"] = "sha-b"
    issues = find_regressions(baseline, current)
    assert len(issues) == 1
    assert "清单哈希" in issues[0]


def test_foreign_schema_fails() -> None:
    baseline, _current = _pair()
    assert find_regressions(baseline, {"metrics": {"macro_f1": 0.9}})
