"""Stage 2/3 新增数据增强、合成/TTPLA 掩码转换与几何一致性辅助单测。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from convert_ttpla_seg import rasterize_ttpla_mask  # noqa: E402
from grid_ice_vision.data.datasets.segmentation import SegmentationDataset  # noqa: E402
from grid_ice_vision.data.manifest import ManifestRecord  # noqa: E402
from grid_ice_vision.data.transforms.ice_aug import IceAugment  # noqa: E402
from grid_ice_vision.features.ice.model import DeepLabV3PlusCASP  # noqa: E402
from grid_ice_vision.features.severity.geometry import (  # noqa: E402
    area_ratio_width_px,
    width_area_consistency,
)
from synthesize_ice import make_synthetic_scene  # noqa: E402


def test_ice_augment_v21_degrade_hsv_letterbox_preserves_labels() -> None:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[100:120, 40:280] = 1
    mask[120:140, 40:280] = 2
    mask[99:100, 40:280] = 255

    aug = IceAugment(
        out_size=128,
        hsv_p=1.0,
        degrade_p=1.0,
        letterbox_p=1.0,
        seed=7,
    )
    out_img, out_msk = aug(img, mask)
    assert out_img.shape == (128, 128, 3)
    assert out_msk.shape == (128, 128)
    assert set(np.unique(out_msk).tolist()).issubset({0, 1, 2, 3, 255})


def test_segmentation_dataset_accepts_aug_options(tmp_path: Path) -> None:
    import cv2

    img, mask, _truth = make_synthetic_scene(
        180,
        320,
        5.0,
        "cylinder",
        seed=3,
        bare_radius_px=2,
        include_icicle=True,
        ignore_border=True,
    )
    assert {0, 1, 2, 3, 255}.issubset(set(np.unique(mask).tolist()))

    cv2.imwrite(str(tmp_path / "s.jpg"), img)
    cv2.imwrite(str(tmp_path / "s_m.png"), mask)
    rec = ManifestRecord(
        image_id="s1",
        path="s.jpg",
        sha256="x",
        site_id="SYN",
        camera_id="c0",
        weather_event_id="w0",
        timestamp="synthetic",
        split="train",
        is_synthetic=True,
        scene_group="normal",
        labels={"mask_path": "s_m.png"},
    )
    ds = SegmentationDataset(
        [rec],
        tmp_path,
        size=128,
        train=True,
        seed=5,
        hsv_p=0.5,
        degrade_p=0.5,
        letterbox_p=0.5,
    )
    item = ds[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["mask"].shape == (128, 128)


def test_rasterize_ttpla_mask_maps_cable_and_void(tmp_path: Path) -> None:
    jp = tmp_path / "sample.json"
    jp.write_text(
        json.dumps(
            {
                "shapes": [
                    {"label": "cable", "points": [[10, 10], [90, 10], [90, 20], [10, 20]]},
                    {"label": "void", "points": [[5, 5], [20, 5], [20, 25], [5, 25]]},
                    {"label": "tower_lattice", "points": [[60, 40], [80, 40], [80, 80]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    mask, cnt = rasterize_ttpla_mask(jp, 100, 100)
    assert cnt == 1
    assert int((mask == 1).sum()) > 100
    assert int((mask == 255).sum()) > 100
    assert 2 not in mask and 3 not in mask


def test_deeplabv3plus_casp_batch1_forward_and_backward() -> None:
    model = DeepLabV3PlusCASP(pretrained=False, num_classes=4, decoder_channels=32)
    model.train()
    x = torch.randn(1, 3, 128, 128)
    out = model(x)
    assert out.shape == (1, 4, 128, 128)
    out.sum().backward()
    assert model.cls_conv.weight.grad is not None
    assert model.ca.conv_h.weight.grad is not None


def test_area_ratio_width_and_consistency() -> None:
    bare = np.zeros((40, 100), dtype=np.uint8)
    bare[18:22, 10:90] = 1
    iced = np.zeros((40, 100), dtype=np.uint8)
    iced[14:26, 10:90] = 1

    w_area = area_ratio_width_px(iced, bare, w0_px=4.0)
    assert w_area == pytest.approx(12.0, abs=1e-6)
    ok_flag, rel_ok = width_area_consistency(12.2, w_area, max_rel_diff=0.5)
    assert ok_flag is True
    assert rel_ok < 0.05
    bad_flag, rel_bad = width_area_consistency(28.0, w_area, max_rel_diff=0.5)
    assert bad_flag is False
    assert rel_bad > 0.5
