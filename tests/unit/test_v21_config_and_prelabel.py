"""v2.1 后端配置、YOLO 标签映射与 SCUT 预标注核心逻辑单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from grid_ice_vision.application.pipeline import InferencePipeline  # noqa: E402
from grid_ice_vision.common.config import load_config  # noqa: E402
from grid_ice_vision.data.manifest import ManifestRecord  # noqa: E402
from grid_ice_vision.features.detection.yolo_backend import (  # noqa: E402
    YoloDetectorBackend,
    YoloDetectorConfig,
)
from grid_ice_vision.features.ice.yolo_seg_backend import YoloSegBackend, YoloSegConfig  # noqa: E402
from prelabel_scut import _refine_four_class_with_ignore_ring, stratified_select_test  # noqa: E402


def test_pipeline_from_config_v21_switches() -> None:
    cfg = load_config("configs/model/pipeline.yaml")
    pipe_default = InferencePipeline.from_config(cfg, load_weights=False)
    assert getattr(pipe_default.seg.model, "use_casp", False) is False

    cfg["model"]["seg"]["use_casp"] = True
    pipe_casp = InferencePipeline.from_config(cfg, load_weights=False)
    assert getattr(pipe_casp.seg.model, "use_casp", False) is True

    bad_cfg = load_config("configs/model/pipeline.yaml")
    bad_cfg["model"]["detector"]["backend"] = "ultralytics"
    bad_cfg["weights"]["detector"] = None
    with pytest.raises(ValueError, match=r"weights\.detector"):
        InferencePipeline.from_config(bad_cfg, load_weights=False)


def test_yolo_detector_backend_class_mapping() -> None:
    class _FakeBoxes:
        xyxy = torch.tensor([[10.0, 20.0, 110.0, 40.0], [5.0, 5.0, 30.0, 80.0]])
        conf = torch.tensor([0.9, 0.7])
        cls = torch.tensor([0.0, 1.0])

        def __len__(self) -> int:
            return len(self.conf)

    class _FakeRes:
        boxes = _FakeBoxes()
        names: ClassVar[dict[int, str]] = {0: "cable", 1: "insulator"}

    class _FakeModel:
        def predict(self, *args: object, **kwargs: object) -> list[_FakeRes]:
            return [_FakeRes()]

    backend = YoloDetectorBackend(_FakeModel(), YoloDetectorConfig())
    boxes, scores, labels = backend.predict_boxes(np.zeros((100, 120, 3), dtype=np.uint8))
    assert boxes.shape == (2, 4)
    assert len(scores) == 2
    assert scores[0].item() == pytest.approx(0.9, abs=1e-5)
    assert labels.tolist() == [0, 1]


def test_yolo_seg_backend_class_and_mask_fusion() -> None:
    class _FakeBoxes:
        conf = torch.tensor([0.85, 0.80])
        cls = torch.tensor([0.0, 1.0])

        def __len__(self) -> int:
            return len(self.conf)

    class _FakeMasks:
        def __init__(self) -> None:
            m0 = torch.zeros((64, 64), dtype=torch.float32)
            m0[20:26, 5:60] = 1.0
            m1 = torch.zeros((64, 64), dtype=torch.float32)
            m1[16:30, 5:60] = 1.0
            self.data = torch.stack([m0, m1])

    class _FakeRes:
        boxes = _FakeBoxes()
        masks = _FakeMasks()
        names: ClassVar[dict[int, str]] = {0: "exposed_asset", 1: "ice_accretion"}

    class _FakeSeg:
        def predict(self, *args: object, **kwargs: object) -> list[_FakeRes]:
            return [_FakeRes()]

    backend = YoloSegBackend(_FakeSeg(), YoloSegConfig(input_size=64, min_coverage=0.05))
    pred = backend.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert pred.mask.shape == (64, 64)
    assert int((pred.mask == 1).sum()) > 0
    assert int((pred.mask == 2).sum()) > 0
    assert pred.ice_present is True


def test_prelabel_stratified_select_and_four_class_ignore_ring() -> None:
    recs: list[ManifestRecord] = []
    for i in range(60):
        recs.append(
            ManifestRecord(
                image_id=f"img_{i:03d}",
                path=f"2014/img_{i:03d}.jpg",
                sha256="x",
                site_id="S1",
                camera_id=f"C{i % 6:02d}",
                weather_event_id=f"W{i % 6:02d}",
                timestamp="2014-01-01",
                split="test" if i < 40 else "train",
                is_synthetic=False,
                scene_group="field",
                labels={"ice_type": "rime" if i % 2 == 0 else "glaze", "noise_candidate": i == 0},
            )
        )
    picked = stratified_select_test(recs, n_target=20, seed=42)
    assert len(picked) == 20
    assert all(r.split == "test" and not r.labels.get("noise_candidate") for r in picked)
    # 排除 1 张噪声图后，test 池为 19 张 rime、20 张 glaze
    assert sum(r.labels["ice_type"] == "rime" for r in picked) == 10
    assert sum(r.labels["ice_type"] == "glaze" for r in picked) == 10

    img = np.full((60, 80, 3), 50, dtype=np.uint8)
    fg = np.zeros((60, 80), dtype=bool)
    fg[20:40, 15:65] = True
    img[20:30, 15:65] = (230, 235, 240)  # 高亮低饱和冰层
    sem = _refine_four_class_with_ignore_ring(img, fg)
    vals = set(np.unique(sem).tolist())
    assert {0, 1, 2, 255}.issubset(vals)
