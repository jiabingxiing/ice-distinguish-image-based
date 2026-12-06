"""T31（v2.2）：主站标注图的纯函数部分（掩码叠加、结论面板）。不落盘。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from grid_ice_vision.application.evidence import (
    _ICE_COLOR,
    annotate_result,
    draw_banner,
    overlay_mask,
)
from grid_ice_vision.common.schemas import (
    Asset,
    AssetClass,
    IceType,
    IcingResult,
    SeverityResult,
    VisualGrade,
)


def test_overlay_mask_colors_only_ice_inside_roi_and_keeps_input() -> None:
    canvas = np.full((40, 60, 3), 200, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 2  # 覆冰
    before = canvas.copy()

    out = overlay_mask(canvas, mask, (10, 10, 30, 30), alpha=1.0)

    np.testing.assert_array_equal(canvas, before)  # 入参不被修改
    assert (out[15:25, 15:25] == _ICE_COLOR).all()
    np.testing.assert_array_equal(out[12, 12], before[12, 12])  # ROI 内的背景不着色
    np.testing.assert_array_equal(out[:10], before[:10])  # ROI 外不动


def test_overlay_mask_resizes_mask_to_roi_and_ignores_empty_roi() -> None:
    canvas = np.zeros((30, 30, 3), dtype=np.uint8)
    mask = np.ones((10, 10), dtype=np.uint8) * 3
    out = overlay_mask(canvas, mask, (0, 0, 20, 20), alpha=1.0)
    assert (out[:20, :20] != 0).all()
    np.testing.assert_array_equal(overlay_mask(canvas, mask, (0, 0, 0, 20)), canvas)


def test_annotate_result_same_shape_with_panel_and_boxes() -> None:
    image = np.full((120, 160, 3), 240, dtype=np.uint8)  # 亮背景
    assets = [
        Asset(cls=AssetClass.CONDUCTOR, bbox=(20.0, 60.0, 140.0, 80.0), score=0.87, roi_id="r1")
    ]
    icing = IcingResult(present=True, ice_type=IceType.GLAZE, ice_type_conf=0.62)
    severity = SeverityResult(visual_grade=VisualGrade.G2, requires_review=True)
    mask = np.zeros((20, 120), dtype=np.uint8)
    mask[:, 60:] = 2

    out = annotate_result(image, assets, icing, severity, mask, (20, 60, 140, 80))

    assert out.shape == image.shape
    assert out[8, 8].mean() < 200  # 左上角面板压暗，白字可读
    np.testing.assert_array_equal(image, np.full_like(image, 240))  # 入参不被修改
    # 没有掩码、没有资产时只画面板
    bare = annotate_result(image, [], IcingResult(), SeverityResult())
    assert bare.shape == image.shape
    assert bare[8, 8].mean() < 200


def test_draw_banner_on_empty_lines_returns_copy() -> None:
    canvas = np.zeros((10, 10, 3), dtype=np.uint8)
    out = draw_banner(canvas, [])
    assert out is not canvas
    np.testing.assert_array_equal(out, canvas)


def test_banner_text_is_drawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """面板上确实写了字；移除 putText 后本测试必须失败。"""
    calls: list[tuple[tuple[int, ...], str]] = []
    real_put_text = cv2.putText

    def _spy(
        image: np.ndarray,
        text: str,
        org: tuple[int, int],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        calls.append((org, text))
        return real_put_text(image, text, org, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy)
    annotate_result(
        np.zeros((80, 80, 3), dtype=np.uint8),
        [],
        IcingResult(ice_type=IceType.WET_SNOW),
        SeverityResult(visual_grade=VisualGrade.G1),
    )
    assert any("wet_snow" in text for _, text in calls)
    assert any("G1" in text for _, text in calls)
