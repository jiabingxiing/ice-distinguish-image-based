"""回归基线比对（v2.2 T13）：只做字典比对，不读写文件。

基线与本次结果用同一种结构：

    {"schema": "ice_type_regression_v1", "protocols": {<协议>: <条目>}}

条目 = `protocol_entry()` 的返回值。只有「越高越好」的指标进回归比较；
ECE 越低越好，不在此列。
"""

from __future__ import annotations

from typing import Any, Final

REGRESSION_SCHEMA: Final[str] = "ice_type_regression_v1"
HIGHER_IS_BETTER: Final[tuple[str, ...]] = (
    "macro_f1",
    "balanced_accuracy",
    "accuracy",
    "pr_auc_macro",
)
DEFAULT_TOLERANCE: Final[float] = 0.02


def protocol_entry(report: dict[str, Any], manifest_sha256: str) -> dict[str, Any]:
    """由一次评估报告生成某个协议的回归条目。"""
    return {
        "manifest_sha256": manifest_sha256,
        "model_dir": str(report.get("model_dir", "")),
        "n_samples": int(report.get("n_samples", 0)),
        "split": str(report.get("split", "")),
        "metrics": {k: float(report[k]) for k in HIGHER_IS_BETTER if k in report},
    }


def find_regressions(
    baseline: dict[str, Any],
    current: dict[str, Any],
    tolerance: float | None = None,
) -> list[str]:
    """返回全部退化与不一致的说明；空列表表示通过。

    三类问题都算失败：本次结果缺协议或缺指标、清单哈希与基线不一致、指标降幅超过容差。
    """
    if current.get("schema") != REGRESSION_SCHEMA:
        return [f"本次结果的 schema 不是 {REGRESSION_SCHEMA!r}：{current.get('schema')!r}"]
    tol = DEFAULT_TOLERANCE if tolerance is None else tolerance
    issues: list[str] = []
    base_protocols: dict[str, Any] = baseline.get("protocols") or {}
    cur_protocols: dict[str, Any] = current.get("protocols") or {}
    for protocol, base in base_protocols.items():
        cur = cur_protocols.get(protocol)
        if cur is None:
            issues.append(
                f"{protocol}: 缺本次结果，先跑 scripts/evaluate_ice_type.py "
                f"--protocol {protocol} --split test"
            )
            continue
        base_sha = str(base.get("manifest_sha256", ""))
        cur_sha = str(cur.get("manifest_sha256", ""))
        if base_sha != cur_sha:
            issues.append(
                f"{protocol}: 清单哈希与基线不一致（基线 {base_sha[:12]}，本次 {cur_sha[:12]}）；"
                "清单变了就要重跑评估并更新基线"
            )
        base_metrics: dict[str, Any] = base.get("metrics") or {}
        cur_metrics: dict[str, Any] = cur.get("metrics") or {}
        for name, base_val in base_metrics.items():
            cur_val = cur_metrics.get(name)
            if cur_val is None:
                issues.append(f"{protocol}: 缺指标 {name}")
            elif float(cur_val) < float(base_val) - tol:
                issues.append(
                    f"{protocol}/{name}: {float(base_val):.4f} → {float(cur_val):.4f}"
                    f"（降 {float(base_val) - float(cur_val):.4f}，容差 {tol:.2f}）"
                )
    return issues
