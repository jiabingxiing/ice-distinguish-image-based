from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scripts import prelabel_scut_sam3 as sam


def _items(n: int = 12) -> list[sam.PrelabelItem]:
    return [
        sam.PrelabelItem(
            global_index=i + 1,
            rel_path=f"2014/img_{i:03d}.jpg",
            image_id=f"img_{i:03d}",
            camera_id="CC0002",
            source_sha256="a" * 64,
            record=None,
        )
        for i in range(n)
    ]


def test_normalized_box_clamps_and_converts_to_center_format() -> None:
    center, pixel = sam._normalized_box((-0.1, 0.2, 1.2, 0.8), 641, 481)
    assert np.allclose(center, [0.5, 0.5, 1.0, 0.6])
    assert pixel == [0, 96, 640, 384]


def test_shards_are_disjoint_and_complete() -> None:
    items = _items()
    shard0 = sam._select_shard(items, 0, 2, 0)
    shard1 = sam._select_shard(items, 1, 2, 0)
    assert {i.global_index for i in shard0}.isdisjoint(i.global_index for i in shard1)
    assert {i.global_index for i in shard0 + shard1} == {i.global_index for i in items}
    assert all((i.global_index - 1) % 2 == 0 for i in shard0)
    assert all((i.global_index - 1) % 2 == 1 for i in shard1)


def test_smoke_sample_is_subset_of_full_shards() -> None:
    items = _items(100)
    full0 = {i.rel_path for i in sam._select_shard(items, 0, 2, 0)}
    full1 = {i.rel_path for i in sam._select_shard(items, 1, 2, 0)}
    smoke0 = sam._select_shard(items, 0, 2, 7)
    smoke1 = sam._select_shard(items, 1, 2, 7)
    assert len(smoke0) + len(smoke1) == 7
    assert all(i.rel_path in full0 for i in smoke0)
    assert all(i.rel_path in full1 for i in smoke1)


def test_mask_paths_preserve_year_and_avoid_basename_collisions() -> None:
    fg, semantic = sam._mask_paths(Path("/tmp/out"), "2014/same.jpg")
    assert fg == Path("/tmp/out/foreground_masks/2014/same_fg.png")
    assert semantic == Path("/tmp/out/semantic_masks/2014/same_mask.png")


def test_polygon_is_flat_coco_coordinate_list() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:10, 3:12] = 1
    polygon = sam._polygon(mask)
    assert len(polygon) % 2 == 0
    assert len(polygon) >= 6


def test_process_item_writes_unreviewed_masks_and_coco(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    image = np.zeros((32, 40, 3), dtype=np.uint8)
    image[8:24, 10:30] = 180
    import cv2 as cv

    cv.imwrite(str(source / "2014.jpg"), image)
    out = tmp_path / "out"
    item = sam.PrelabelItem(1, "2014.jpg", "2014", "CC0002", "a" * 64, None)

    class FakePredictor:
        def predict(self, image_rgb: np.ndarray, roi: object, prompts: list[str]) -> list[dict]:
            mask = np.zeros(image_rgb.shape[:2], dtype=bool)
            mask[8:24, 10:30] = True
            return [
                {
                    "mask": mask,
                    "bbox_xyxy": [10, 8, 30, 24],
                    "score": 0.9,
                    "prompt_source": "monitor_roi",
                    "prompt": "insulator",
                    "category": "insulator_string",
                }
            ]

    cfg = {"data": {"source_root": str(source)}, "prompts": {"text": ["insulator"]}}
    entry, coco = sam._process_item(
        item,
        cfg=cfg,
        predictor=FakePredictor(),  # type: ignore[arg-type]
        rois={},
        out_root=out,
        signature="sig",
        model_metadata={"model_name": "sam3.1", "weight_sha256": "b" * 64},
    )
    assert entry["status"] == "ok"
    assert entry["reviewed"] is False
    assert (out / entry["foreground_mask"]).is_file()
    assert (out / entry["semantic_mask"]).is_file()
    assert coco["annotations"][0]["reviewed"] is False
    assert len(coco["annotations"][0]["segmentation"][0]) % 2 == 0


def test_finalize_merges_inventory_and_keeps_unmatched_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    monkeypatch.setattr(sam.paths, "PROJ", tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.jpg").write_bytes(b"a")
    (source / "b.jpg").write_bytes(b"b")
    manifest = tmp_path / "splits.jsonl"
    manifest.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"model_name": "sam3.1", "weight_sha256": "b" * 64}))
    entries = []
    for index, rel in enumerate(("a.jpg", "b.jpg"), start=1):
        fg = out / "foreground_masks" / f"{index}_fg.png"
        semantic = out / "semantic_masks" / f"{index}_mask.png"
        sam._atomic_png(fg, np.zeros((4, 4), dtype=np.uint8))
        sam._atomic_png(semantic, np.zeros((4, 4), dtype=np.uint8))
        entries.append(
            {
                "rel_path": rel,
                "image_id": rel,
                "status": "no_mask",
                "n_instances": 0,
                "prompt_sources": [],
                "foreground_mask": fg.relative_to(out).as_posix(),
                "semantic_mask": semantic.relative_to(out).as_posix(),
                "run_signature": "sig",
                "model_sha256": "b" * 64,
                "reviewed": False,
                "manifest": None,
                "coco_image": {"id": index, "file_name": rel, "width": 4, "height": 4},
                "coco_annotations": [],
            }
        )
    entries[1]["status"] = "error"
    entries[1]["error"] = "ValueError: 无法读取图片: b.jpg"
    inventory = out / "inventory_shard0.jsonl"
    inventory.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    cfg = {
        "data": {"source_root": str(source), "splits_manifest": str(manifest)},
        "output": {"root": str(out)},
        "model": {"metadata": str(metadata)},
    }
    assert sam._finalize(argparse.Namespace(num_shards=1), cfg) == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_images"] == 2
    assert summary["n_unmatched"] == 2
    assert summary["n_seg_manifest"] == 0
    assert summary["status_counts"] == {"no_mask": 1, "error": 1}
    coco_images = json.loads((out / "annotations_prelabel.json").read_text())["images"]
    assert [image["file_name"] for image in coco_images] == ["a.jpg"]
    unmatched = [
        json.loads(line) for line in (out / "unmatched_inventory.jsonl").read_text().splitlines()
    ]
    assert {entry["rel_path"] for entry in unmatched} == {"a.jpg", "b.jpg"}
    assert {entry["status"] for entry in unmatched} == {"no_mask", "error"}


def test_load_jsonl_tolerates_one_truncated_tail_line(tmp_path: Path) -> None:
    path = tmp_path / "inventory.jsonl"
    path.write_text('{"rel_path": "a.jpg"}\n{"rel_path":', encoding="utf-8")
    assert sam._load_jsonl(path) == [{"rel_path": "a.jpg"}]


def test_resume_skips_only_valid_same_signature_entries(tmp_path: Path) -> None:
    inventory = tmp_path / "inventory.jsonl"
    entries = [
        {
            "rel_path": "2014/a.jpg",
            "status": "ok",
            "run_signature": "sig",
            "foreground_mask": "foreground_masks/2014/a_fg.png",
            "semantic_mask": "semantic_masks/2014/a_mask.png",
        },
        {
            "rel_path": "2014/b.jpg",
            "status": "error",
            "run_signature": "sig",
        },
    ]
    inventory.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    for rel in ("foreground_masks/2014/a_fg.png", "semantic_masks/2014/a_mask.png"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
    done = sam._load_resume(inventory, tmp_path, "sig")
    assert set(done) == {"2014/a.jpg"}
