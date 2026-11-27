"""v2.1 级联后端、DeepLabV3PlusCASP 对照、面积比校验与椭圆截面端到端集成测试。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

from grid_ice_vision.application.pipeline import InferencePipeline, PipelineConfig
from grid_ice_vision.common.config import load_config
from grid_ice_vision.common.schemas import (
    AssetClass,
    CalibInput,
    MeasurementStatus,
    SourceInfo,
)
from grid_ice_vision.features.detection.model import DetectionNet
from grid_ice_vision.features.detection.yolo_backend import (
    YoloDetectorBackend,
    YoloDetectorConfig,
)
from grid_ice_vision.features.ice.model import DeepLabV3PlusCASP, UNetLite
from grid_ice_vision.features.ice.yolo_seg_backend import YoloSegBackend, YoloSegConfig
from grid_ice_vision.features.precipitation.model import PrecipitationNet
from grid_ice_vision.features.severity.geometry import area_ratio_width_px, width_area_consistency
from grid_ice_vision.features.severity.thickness import elliptical_equivalent_thickness_mm


class _FakeBoxes:
    def __init__(
        self,
        conf: torch.Tensor,
        cls: torch.Tensor,
        xyxy: torch.Tensor | None = None,
    ) -> None:
        self.conf = conf
        self.cls = cls
        self.xyxy = xyxy

    def __len__(self) -> int:
        return int(self.conf.shape[0])


class _FakeYoloDetModel:
    names: ClassVar[dict[int, str]] = {0: "conductor", 1: "insulator_string"}

    def predict(self, img: np.ndarray, **kwargs: Any) -> list[Any]:
        boxes = _FakeBoxes(
            xyxy=torch.tensor([[40.0, 120.0, 440.0, 200.0]]),
            conf=torch.tensor([0.92]),
            cls=torch.tensor([0]),
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class _FakeYoloSegModel:
    names: ClassVar[dict[int, str]] = {0: "exposed_asset", 1: "ice_accretion", 2: "icicle_bridge"}

    def predict(self, crop: np.ndarray, **kwargs: Any) -> list[Any]:
        ch, cw = crop.shape[:2]
        m0 = np.zeros((ch, cw), dtype=np.float32)
        m0[36:44, :] = 1.0  # exposed_asset (8 px)
        m1 = np.zeros((ch, cw), dtype=np.float32)
        m1[32:36, :] = 1.0  # ice top (4 px)
        m1[44:48, :] = 1.0  # ice bottom (4 px)
        masks = SimpleNamespace(data=torch.from_numpy(np.stack([m0, m1], axis=0)))
        boxes = _FakeBoxes(
            conf=torch.tensor([0.85, 0.90]),
            cls=torch.tensor([0, 1]),
        )
        return [SimpleNamespace(masks=masks, boxes=boxes, names=self.names)]


def _scene(h: int = 320, w: int = 480) -> np.ndarray:
    rng = np.random.default_rng(12)
    return rng.integers(80, 180, (h, w, 3), dtype=np.uint8)


def test_yolo_detector_and_seg_backends_emit_contract_objects() -> None:
    det = YoloDetectorBackend(_FakeYoloDetModel(), YoloDetectorConfig())
    assets = det.predict(_scene())
    assert len(assets) == 1
    assert assets[0].cls is AssetClass.CONDUCTOR
    assert assets[0].score == pytest.approx(0.92)

    seg = YoloSegBackend(_FakeYoloSegModel(), YoloSegConfig())
    pred = seg.predict(_scene(), roi_bbox=(40.0, 120.0, 440.0, 200.0))
    assert pred.mask.shape == (80, 400)
    assert pred.ice_present is True
    assert pred.coverage == pytest.approx(0.5)


def test_deeplabv3plus_casp_forward_and_backward() -> None:
    model = DeepLabV3PlusCASP(pretrained=False)
    x = torch.randn(1, 3, 256, 256, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 4, 256, 256)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_area_ratio_width_and_consistency() -> None:
    base = np.zeros((40, 100), dtype=np.uint8)
    base[16:24, 10:90] = 1  # 8 px
    cur = np.zeros((40, 100), dtype=np.uint8)
    cur[12:28, 10:90] = 1  # 16 px
    w_area = area_ratio_width_px(cur, base, w0_px=8.0)
    assert w_area == pytest.approx(16.0)
    ok, rel = width_area_consistency(16.0, w_area)
    assert ok is True and rel == pytest.approx(0.0)


def test_pipeline_cascade_with_elliptical_calib() -> None:
    cfg = load_config("configs/model/pipeline.yaml")
    pc = PipelineConfig.from_dict(cfg)
    det_backend = YoloDetectorBackend(_FakeYoloDetModel(), YoloDetectorConfig())
    seg_backend = YoloSegBackend(_FakeYoloSegModel(), YoloSegConfig())
    pipe = InferencePipeline(
        PrecipitationNet(pretrained=False),
        DetectionNet(pretrained=False),
        UNetLite(pretrained=False, use_casp=True),
        pc,
        detector_backend=det_backend,
        seg_backend=seg_backend,
    )
    src = SourceInfo(site_id="S01", camera_id="C01", timestamp="2026-01-15T08:30:12+08:00")
    calib = CalibInput(
        d0_mm=30.0,
        w0_px=8.0,
        d_ref_mm=30.0,
        w_ref_px=8.0,
        design_ice_mm=20.0,
        a_mm=48.0,
        b_mm=36.0,
    )
    res = pipe.run(_scene(), "ell_001", src, calib, write_evidence=False)
    assert res.severity.measurement_status is MeasurementStatus.MEASURED
    expected_d_eq = elliptical_equivalent_thickness_mm(48.0, 36.0, 30.0, 900.0)
    assert res.severity.d_eq_mm == pytest.approx(round(expected_d_eq, 2), abs=0.02)
    assert res.provenance.model_version["detector"] == "ultralytics_yolo_detect"
    assert res.provenance.model_version["seg"] == "ultralytics_yolo_seg"


def test_pipeline_uncalibrated_still_locks_null_with_ab() -> None:
    cfg = load_config("configs/model/pipeline.yaml")
    pc = PipelineConfig.from_dict(cfg)
    pipe = InferencePipeline(
        PrecipitationNet(pretrained=False),
        DetectionNet(pretrained=False),
        UNetLite(pretrained=False, use_casp=True),
        pc,
        detector_backend=YoloDetectorBackend(_FakeYoloDetModel(), YoloDetectorConfig()),
        seg_backend=YoloSegBackend(_FakeYoloSegModel(), YoloSegConfig()),
    )
    src = SourceInfo(site_id="S01", camera_id="C01", timestamp="2026-01-15T08:30:12+08:00")
    res = pipe.run(
        _scene(), "ell_null", src, CalibInput(a_mm=48.0, b_mm=36.0), write_evidence=False
    )
    assert res.severity.measurement_status is MeasurementStatus.NOT_CALIBRATED
    assert res.severity.d_eq_mm is None
    assert res.severity.alarm_level is None


def test_onnx_seg_inferencer_contract() -> None:
    from grid_ice_vision.deployment.seg_runtime import OnnxSegInferencer
    from grid_ice_vision.features.ice.infer import SegInferConfig

    class _FakeOrt:
        def __call__(self, x: np.ndarray) -> list[np.ndarray]:
            assert x.shape == (1, 3, 64, 64)
            logits = np.full((1, 4, 64, 64), -4.0, dtype=np.float32)
            logits[:, 0, :, :] = 3.0
            logits[:, 1, 24:40, 8:56] = 4.0
            logits[:, 2, 18:24, 8:56] = 4.0
            logits[:, 2, 40:46, 8:56] = 4.0
            return [logits]

    inf = OnnxSegInferencer(
        _FakeOrt(),
        SegInferConfig(input_size=64, min_coverage=0.05),
        model_name="onnx:mobilenetv4_conv_small+casp",
    )
    pred = inf.predict(_scene(), roi_bbox=(40.0, 120.0, 440.0, 200.0))
    assert pred.mask.shape == (80, 400)
    assert pred.probs.shape == (4, 80, 400)
    assert pred.ice_present is True
    assert pred.coverage is not None and pred.coverage > 0.2


def test_pipeline_v21_optimal_with_local_weights() -> None:
    from pathlib import Path

    from grid_ice_vision.deployment.seg_runtime import OnnxSegInferencer

    det_w = Path("artifacts/yolo/ttpla_yolo11n_det/weights/best.pt")
    seg_w = Path("artifacts/onnx/unetlite_casp_v21.onnx")
    if not (det_w.exists() and seg_w.exists()):
        pytest.skip("本地尚未生成 Stage 1/3 实测权重")

    cfg = load_config("configs/model/pipeline_v21_optimal.yaml")
    cfg["evidence_dir"] = None
    pipe = InferencePipeline.from_config(cfg, device="cpu", load_weights=True)
    assert isinstance(pipe.seg, OnnxSegInferencer)
    assert pipe.detector.cfg.imgsz == 512
    assert pipe.detector.cfg.score_thr == pytest.approx(0.30)
    assert pipe.seg.cfg.input_size == 384
    assert pipe.seg.model_name == "onnx:mobilenetv4_conv_small+casp"

    src = SourceInfo(site_id="S01", camera_id="C01", timestamp="2026-01-15T08:30:12+08:00")
    res = pipe.run(
        _scene(480, 640),
        "v21_opt_smoke",
        src,
        CalibInput(d0_mm=30.0, w0_px=8.0, d_ref_mm=30.0, w_ref_px=8.0, a_mm=42.0, b_mm=34.0),
        write_evidence=False,
    )
    assert res.provenance.model_version["detector"] == f"yolo:{det_w.as_posix()}"
    assert res.provenance.model_version["seg"] == "onnx:mobilenetv4_conv_small+casp"
