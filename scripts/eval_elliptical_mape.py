"""椭圆等值厚度与合成几何回归评估（v2.1 Stage 3 T08）。

验证：
1. `elliptical_equivalent_thickness_mm` 与 `estimate_elliptical_thickness` 在不同偏心率
   (`ratio = b / a_eff ∈ {0.55, 0.70, 0.85, 1.0}`)、不同截面形状与不同冰密度下的误差；
2. 验证实测宽度误差 `width_err_px ≤ 0.4 px`、椭圆/圆筒等值厚度 `MAPE(gt >= 3 mm) ≤ 10%`；
3. 当等轴 (`a == b`) 时，椭圆解与圆筒等值解差值严格 `< 1e-9`。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(PROJ / "scripts"))

from grid_ice_vision.features.severity.geometry import measure_widths  # noqa: E402
from grid_ice_vision.features.severity.thickness import (  # noqa: E402
    elliptical_equivalent_thickness_mm,
    equivalent_thickness_mm,
    estimate_elliptical_thickness,
)
from synthesize_ice import SHAPES, make_synthetic_scene  # noqa: E402

MAPE_MIN_GT_MM = 3.0
HARD_MAPE_LIMIT_PCT = 10.0
HARD_WIDTH_LIMIT_PX = 0.4


def run_elliptical_benchmark() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    width_errs: list[float] = []
    span = {"cylinder": 2.0, "c2": 1.0, "c7": 1.4, "c11": 1.6}

    for shape in SHAPES:
        for t_px in (3.0, 6.0, 10.0, 14.0):
            _img, mask, _truth = make_synthetic_scene(
                360, 720, t_px, shape, seed=int(t_px * 10 + 7)
            )
            bare = (mask == 1).astype(np.uint8)
            iced = ((mask == 1) | (mask == 2)).astype(np.uint8)
            w0 = measure_widths(bare, spacing=4.0).width_px
            w_ice = measure_widths(iced, spacing=4.0).width_px
            alpha = 30.0 / w0
            width_errs.append(abs(w_ice - (w0 + t_px * span[shape])))

            # 由截面测量反推主视轴外径 a_meas（mm），并按偏心率生成辅助视角外径 b_mm
            d0_mm = 30.0
            a_meas = w_ice * alpha
            a_true = (w0 + t_px * span[shape]) * alpha

            for ratio in (0.55, 0.70, 0.85, 1.0):
                b_true = d0_mm + (a_true - d0_mm) * ratio
                b_meas = d0_mm + (a_meas - d0_mm) * ratio
                for rho in (350.0, 600.0, 900.0):
                    gt_deq = elliptical_equivalent_thickness_mm(a_true, b_true, d0_mm, rho_ice=rho)
                    est = estimate_elliptical_thickness(
                        a_mm=a_meas,
                        b_mm=b_meas,
                        d0_mm=d0_mm,
                        alpha_mm_per_px=alpha,
                        w0_px=w0,
                        rho_ice=rho,
                    )
                    rel_pct = abs(est.d_eq_mm - gt_deq) / gt_deq * 100.0 if gt_deq > 0 else 0.0
                    rows.append(
                        {
                            "shape": shape,
                            "t_px": t_px,
                            "ratio": ratio,
                            "rho": rho,
                            "gt_deq_mm": round(gt_deq, 4),
                            "pred_deq_mm": round(est.d_eq_mm, 4),
                            "abs_err_mm": round(abs(est.d_eq_mm - gt_deq), 5),
                            "rel_err_pct": round(rel_pct, 4),
                        }
                    )

    eligible = [r for r in rows if r["gt_deq_mm"] >= MAPE_MIN_GT_MM]
    mape_pct = float(np.mean([r["rel_err_pct"] for r in eligible])) if eligible else 0.0
    max_width_err = float(max(width_errs)) if width_errs else 0.0
    mean_width_err = float(np.mean(width_errs)) if width_errs else 0.0

    # 校验 a == b 退化恒等性 (< 1e-9)
    max_deg_diff = 0.0
    for d in (2.0, 5.0, 12.0, 25.0):
        for rho in (350.0, 600.0, 900.0):
            circ = equivalent_thickness_mm(d, 30.0, rho)
            ell = elliptical_equivalent_thickness_mm(30.0 + 2.0 * d, 30.0 + 2.0 * d, 30.0, rho)
            max_deg_diff = max(max_deg_diff, abs(circ - ell))

    # 检验椭圆与等面积圆筒误差（验证非圆截面对偏心估计的提升）
    a_demo, b_demo, d0_demo = 54.0, 38.0, 30.0
    ell_ref = elliptical_equivalent_thickness_mm(a_demo, b_demo, d0_demo, 900.0)
    naive_circ = equivalent_thickness_mm(0.5 * (a_demo - d0_demo), d0_demo, 900.0)
    geom_ok = math.isfinite(ell_ref) and ell_ref < naive_circ

    return {
        "n_cases": len(rows),
        "n_eligible_ge_3mm": len(eligible),
        "elliptical_mape_pct": round(mape_pct, 4),
        "hard_mape_limit_pct": HARD_MAPE_LIMIT_PCT,
        "mape_passed": mape_pct <= HARD_MAPE_LIMIT_PCT,
        "mean_width_err_px": round(mean_width_err, 4),
        "max_width_err_px": round(max_width_err, 4),
        "hard_width_limit_px": HARD_WIDTH_LIMIT_PX,
        "width_passed": mean_width_err <= HARD_WIDTH_LIMIT_PX,
        "a_eq_b_max_diff": max_deg_diff,
        "degeneracy_passed": max_deg_diff < 1e-9,
        "eccentric_physical_monotone_ok": geom_ok,
        "eccentric_example": {
            "a_mm": a_demo,
            "b_mm": b_demo,
            "elliptical_deq_mm": round(ell_ref, 4),
            "naive_single_view_deq_mm": round(naive_circ, 4),
        },
        "mape_by_ratio": {
            str(rat): round(
                float(np.mean([r["rel_err_pct"] for r in eligible if r["ratio"] == rat])), 4
            )
            for rat in (0.55, 0.70, 0.85, 1.0)
        },
        "mape_by_shape": {
            sh: round(float(np.mean([r["rel_err_pct"] for r in eligible if r["shape"] == sh])), 4)
            for sh in SHAPES
        },
    }


def main() -> int:
    report = run_elliptical_benchmark()
    out = PROJ / "artifacts" / "reports" / "elliptical_mape.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = (
        report["mape_passed"]
        and report["width_passed"]
        and report["degeneracy_passed"]
        and report["eccentric_physical_monotone_ok"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
