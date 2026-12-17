from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.train_ice_classifier_gpu import SamTargetedIceDataset, TargetedIceDataset

from grid_ice_vision.data.manifest import ManifestRecord


def _record(
    path: str, *, object_type: str = "两者均包含", line_shape: str = "none"
) -> ManifestRecord:
    return ManifestRecord(
        image_id=Path(path).stem,
        path=path,
        sha256="a" * 64,
        site_id="site",
        camera_id="CC0001",
        weather_event_id="2014",
        timestamp="2014-01-01 00:00",
        split="train",
        is_synthetic=False,
        scene_group="field",
        labels={
            "ice_type": "rime",
            "object_type": object_type,
            "line_shape_h": line_shape,
            "line_shape_v": "none",
            "insulator_shape_h": "none",
            "insulator_shape_v": "none",
        },
        label_version="test",
        width=32,
        height=32,
    )


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:24, 8:24] = 180
    assert cv2.imwrite(str(path), image)


def test_targeted_dataset_filters_no_line_and_replaces_label(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    records = [
        _record("a.jpg", object_type="未包含线路"),
        _record("a.jpg", line_shape="near_circular"),
    ]
    ds = TargetedIceDataset(records, target="line_icing", root=tmp_path, train=False)
    assert len(ds) == 1
    assert int(ds[0]["label"]) == 1


def test_sam_dataset_crops_and_masks_without_changing_label(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    sam_root = tmp_path / "sam"
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    mask_path = sam_root / "foreground_masks/a_fg.png"
    mask_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(mask_path), mask)
    entry = {
        "image_id": "a",
        "rel_path": "a.jpg",
        "source_sha256": "a" * 64,
        "status": "ok",
        "n_instances": 1,
        "foreground_mask": "foreground_masks/a_fg.png",
    }
    (sam_root / "prelabel_inventory.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    for mode in ("sam_crop", "sam_mask"):
        ds = SamTargetedIceDataset(
            [_record("a.jpg", line_shape="near_circular")],
            target="line_icing",
            sam_mode=mode,
            sam_root=sam_root,
            root=tmp_path,
            train=False,
        )
        item = ds[0]
        assert tuple(item["image"].shape) == (3, 224, 224)
        assert int(item["label"]) == 1


def test_sam_dataset_rejects_source_identity_mismatch(tmp_path: Path) -> None:
    _write_image(tmp_path / "a.jpg")
    sam_root = tmp_path / "sam"
    mask_path = sam_root / "foreground_masks/a_fg.png"
    mask_path.parent.mkdir(parents=True)
    assert cv2.imwrite(str(mask_path), np.full((32, 32), 255, dtype=np.uint8))
    entry = {
        "image_id": "a",
        "rel_path": "a.jpg",
        "source_sha256": "b" * 64,
        "status": "ok",
        "n_instances": 1,
        "foreground_mask": "foreground_masks/a_fg.png",
    }
    (sam_root / "prelabel_inventory.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    ds = SamTargetedIceDataset(
        [_record("a.jpg")],
        target="line_icing",
        sam_mode="sam_crop",
        sam_root=sam_root,
        root=tmp_path,
        train=False,
    )
    with pytest.raises(ValueError, match="身份不一致"):
        _ = ds[0]
