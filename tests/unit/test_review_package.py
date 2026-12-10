"""T32（v2.2）：人工复核任务包的生成与回收。

锁定的约束：重标任务不能泄露原标签；框的像素与百分比换算可逆；没复核的图不能混进 mAP 用的文件。
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scripts.import_review_results import import_prelabel, import_relabel
from scripts.label_agreement import encode_labels
from scripts.label_agreement import main as agreement_main

from grid_ice_vision.data.manifest import ManifestRecord, sha256_file, write_manifest
from grid_ice_vision.data.review_package import (
    RELABEL_FIELDS,
    apply_reviewed_boxes,
    build_prelabel_tasks,
    build_relabel_tasks,
    coco_box_to_ls_result,
    local_files_url,
    ls_box_to_coco,
    parse_label_studio_export,
    pick_second_pass,
    prelabel_config_xml,
    relabel_config_xml,
)
from grid_ice_vision.evaluation.label_agreement import NONE_LABEL, UNCERTAIN, agreement_report

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def _rec(i: str, **labels: Any) -> ManifestRecord:
    base: dict[str, Any] = {
        "ice_type": "rime",
        "insulator_shape_h": "uniform",
        "insulator_shape_v": "all",
        "line_shape_h": "none",
        "line_shape_v": "none",
        "object_type": "两者均包含",
    }
    base.update(labels)
    return ManifestRecord(
        image_id=i,
        path=f"2017/{i}.jpg",
        site_id="S1",
        camera_id="C1",
        weather_event_id="2017",
        timestamp="2017-01-01 00:00:00",
        split="test",
        labels=base,
    )


def _choices_by_name(xml: str) -> dict[str, list[str]]:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    return {c.get("name", ""): [ch.get("value", "") for ch in c] for c in root.iter("Choices")}


def test_relabel_tasks_are_blind_and_answer_key_holds_original_labels() -> None:
    recs = [
        _rec("a", ice_type="glaze", line_shape_h="elliptical"),
        _rec("b", ice_type="mixed", object_type="未包含线路"),
        _rec("c"),
    ]
    tasks, key = build_relabel_tasks(
        recs, image_url=lambda r: f"img/{r.image_id}.jpg", second_pass_ids=frozenset({"b"})
    )

    dumped = json.dumps(tasks, ensure_ascii=False)
    assert "rime" not in dumped and "glaze" not in dumped  # 任务里不出现任何原标签
    assert [t["data"]["second_pass"] for t in tasks] == [False, True, False]
    assert [t["data"]["image"] for t in tasks] == ["img/a.jpg", "img/b.jpg", "img/c.jpg"]
    assert [row["seq"] for row in key] == ["0001", "0002", "0003"]
    assert (key[0]["ice_type"], key[0]["line_icing"]) == ("glaze", "yes")
    assert key[1]["line_icing"] == ""  # 画面里没有导线：目标不适用


def test_relabel_config_lists_every_field_value_and_parses() -> None:
    choices = _choices_by_name(relabel_config_xml())
    for field, values in RELABEL_FIELDS.items():
        assert choices[field] == list(values)
    assert _choices_by_name(prelabel_config_xml()) == {
        "box_verdict": ["ok", "fixed"],
        "mask_verdict": ["ok", "needs_fix"],
    }


def test_pick_second_pass_is_deterministic_and_bounded() -> None:
    recs = [_rec(f"i{k}") for k in range(10)]
    assert pick_second_pass(recs, 0, seed=1) == frozenset()
    assert len(pick_second_pass(recs, 3, seed=1)) == 3
    assert pick_second_pass(recs, 3, seed=1) == pick_second_pass(recs, 3, seed=1)
    assert len(pick_second_pass(recs, 99, seed=1)) == 10
    assert pick_second_pass(recs, 3, seed=1) != pick_second_pass(recs, 3, seed=2)


def test_box_coordinates_round_trip_and_clamp() -> None:
    result = coco_box_to_ls_result([10, 20, 30, 40], 200, 100, "conductor", "box_1", 0.9)
    value = result["value"]
    assert (value["x"], value["y"], value["width"], value["height"]) == (5.0, 20.0, 15.0, 40.0)
    assert value["rectanglelabels"] == ["conductor"] and result["score"] == 0.9
    np.testing.assert_allclose(ls_box_to_coco(value, 200, 100), [10.0, 20.0, 30.0, 40.0])
    # 越界的框裁回图内，宽高至少 1 像素
    assert ls_box_to_coco({"x": 95, "y": 95, "width": 50, "height": 50}, 200, 100) == [
        190.0,
        95.0,
        10.0,
        5.0,
    ]
    assert ls_box_to_coco({"x": 0, "y": 0, "width": 0, "height": 0}, 200, 100) == [
        0.0,
        0.0,
        1.0,
        1.0,
    ]


def _coco() -> dict[str, Any]:
    return {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100},
            {"id": 3, "file_name": "c.jpg", "width": 200, "height": 100},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 10, 10],
                "area": 100,
                "iscrowd": 0,
                "reviewed": False,
                "score": 0.8,
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 2,
                "bbox": [0, 0, 5, 5],
                "area": 25,
                "iscrowd": 0,
                "reviewed": False,
                "score": 0.7,
            },
        ],
        "categories": [{"id": 1, "name": "conductor"}, {"id": 2, "name": "insulator_string"}],
    }


def test_build_prelabel_tasks_converts_boxes_and_checks_order() -> None:
    recs = [_rec("a"), _rec("b"), _rec("c")]
    for r in recs:
        r.path = f"{r.image_id}.jpg"
    tasks = build_prelabel_tasks(
        _coco(),
        recs,
        image_url=lambda r: f"{r.image_id}.jpg",
        overlay_url=lambda r: f"{r.image_id}_o.jpg",
    )
    assert len(tasks) == 3
    box = tasks[0]["predictions"][0]["result"][0]
    assert box["value"]["rectanglelabels"] == ["conductor"]
    assert tasks[2]["predictions"][0]["result"] == []  # 没有预标注框的图给空预测
    with pytest.raises(ValueError, match="顺序不一致") as caught:
        build_prelabel_tasks(
            _coco(), recs[::-1], image_url=lambda r: "x", overlay_url=lambda r: "y"
        )
    message = str(caught.value)
    assert "a.jpg" not in message
    assert "c.jpg" not in message
    assert "第 1 条" in message


def _export() -> list[dict[str, Any]]:
    return [
        {
            "id": 1,
            "data": {"image_id": "a", "image": "a.jpg"},
            "annotations": [
                {
                    "was_cancelled": False,
                    "completed_by": {
                        "id": 7,
                        "email": "expert1@example.com",
                        "first_name": "M",
                        "last_name": "X",
                    },
                    "result": [
                        {
                            "type": "choices",
                            "from_name": "box_verdict",
                            "value": {"choices": ["fixed"]},
                        },
                        {
                            "type": "choices",
                            "from_name": "mask_verdict",
                            "value": {"choices": ["ok"]},
                        },
                        {
                            "type": "rectanglelabels",
                            "from_name": "box",
                            "to_name": "photo",
                            "original_width": 200,
                            "original_height": 100,
                            "value": {
                                "x": 10.0,
                                "y": 20.0,
                                "width": 30.0,
                                "height": 40.0,
                                "rotation": 0,
                                "rectanglelabels": ["conductor"],
                            },
                        },
                    ],
                }
            ],
            "predictions": [],
        },
        {
            "id": 2,
            "data": {"image_id": "b"},
            "annotations": [{"was_cancelled": True, "completed_by": 7, "result": []}],
        },
        {"id": 3, "data": {"image_id": "c"}, "annotations": []},
    ]


def test_reviewed_boxes_go_to_eval_file_and_unreviewed_stay_out() -> None:
    rows = parse_label_studio_export(_export())

    assert len(rows) == 1  # 被跳过的标注与没标注的图都不计
    assert rows[0]["reviewer"] == "expert1@example.com"
    assert (rows[0]["box_verdict"], rows[0]["mask_verdict"]) == ("fixed", "ok")

    only, merged, summary = apply_reviewed_boxes(_coco(), rows, {"a": 1, "b": 2, "c": 3})

    assert [im["file_name"] for im in only["images"]] == ["a.jpg"]
    assert only["info"]["reviewed"] is True
    assert len(only["annotations"]) == 1 and only["annotations"][0]["reviewed"] is True
    np.testing.assert_allclose(only["annotations"][0]["bbox"], [20.0, 20.0, 60.0, 40.0])
    # merged 里：已复核的图换成复核框，其余保留预标注框
    assert [(a["image_id"], a["reviewed"]) for a in merged["annotations"]] == [
        (2, False),
        (1, True),
    ]
    assert summary == [
        {
            "image_id": "a",
            "reviewer": "expert1@example.com",
            "n_boxes_prelabel": 1,
            "n_boxes_reviewed": 1,
            "box_verdict": "fixed",
            "mask_verdict": "ok",
        }
    ]


def test_none_counts_as_change_but_stays_out_of_kappa() -> None:
    original = np.array([0, 1, 2, 3])
    report = agreement_report(original, np.array([0, 1, NONE_LABEL, 3]), CLASSES)

    assert (report["n_none"], report["n_compared"], report["n_changed"]) == (1, 4, 1)
    assert report["noise_rate"] == 0.25
    assert report["per_class"]["wet_snow"]["changed_rate"] == 1.0
    assert report["per_class"]["wet_snow"]["most_changed_to"] is None
    assert np.asarray(report["confusion"]).sum() == 3
    with pytest.raises(ValueError, match="未知类别下标"):
        agreement_report(original, np.array([0, 1, 7, 3]), CLASSES)


def test_encode_labels_handles_none_not_in_frame_and_real_none_class() -> None:
    encoded = encode_labels(["none", "not_in_frame", "Rime", "uncertain"], CLASSES)
    assert encoded.tolist() == [NONE_LABEL, UNCERTAIN, 1, UNCERTAIN]
    assert encode_labels(["none", "top"], ("none", "top")).tolist() == [0, 1]
    with pytest.raises(ValueError, match="未知类别名"):
        encode_labels([""], CLASSES)


def test_import_relabel_writes_per_target_files_and_agreement_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 测试目录在项目外，绕开「项目外路径不入档」的护栏
    monkeypatch.setattr("scripts.label_agreement.paths.rel_posix", lambda p: str(p))
    answer_key = tmp_path / "answer_key.csv"
    with answer_key.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "seq", "camera_id", "second_pass", *RELABEL_FIELDS])
        writer.writerow(["a", "0001", "C1", "false", "rime", "yes", "yes", "all", "uniform"])
        writer.writerow(["b", "0002", "C1", "false", "glaze", "", "yes", "none", "uniform"])
    rows = [
        {
            "image_id": "a",
            "reviewer": "expert1@example.com",
            "ice_type": "rime",
            "line_icing": "yes",
            "insulator_icing": "yes",
            "insulator_dist_v": "all",
            "insulator_dist_h": "uniform",
        },
        {
            "image_id": "b",
            "reviewer": "expert1@example.com",
            "ice_type": "none",
            "line_icing": "not_in_frame",
            "insulator_icing": "yes",
            "insulator_dist_v": "top",
            "insulator_dist_h": "uniform",
        },
    ]

    assert import_relabel(tmp_path / "export.json", rows, answer_key) == 0
    with (tmp_path / "reviewed.csv").open(encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == 2

    with (tmp_path / "reviewed_ice_type.csv").open(encoding="utf-8-sig", newline="") as f:
        per_target = list(csv.DictReader(f))
    assert [(r["image_id"], r["reviewed_label"], r["original_label"]) for r in per_target] == [
        ("a", "rime", "rime"),
        ("b", "none", "glaze"),
    ]
    with (tmp_path / "reviewed_line_icing.csv").open(encoding="utf-8-sig", newline="") as f:
        line_rows = list(csv.DictReader(f))
    assert [r["image_id"] for r in line_rows] == ["a"]  # b 的导线目标不适用，不进统计

    out = tmp_path / "agreement.json"
    assert (
        agreement_main(["--review", str(tmp_path / "reviewed_ice_type.csv"), "--out", str(out)])
        == 0
    )
    report = json.loads(out.read_text(encoding="utf-8"))["by_reviewer"]["expert1@example.com"]
    assert (report["n_compared"], report["n_none"], report["n_changed"]) == (2, 1, 1)

    bad = [{**rows[0], "ice_type": "maybe"}]
    assert import_relabel(tmp_path / "export.json", bad, answer_key) == 1
    unfinished = [{**rows[0], "ice_type": ""}]
    assert import_relabel(tmp_path / "export.json", unfinished, answer_key) == 1
    unknown = [{**rows[0], "image_id": "outside-package"}]
    assert import_relabel(tmp_path / "export.json", unknown, answer_key) == 1


def test_stratified_quotas_do_not_drop_small_class() -> None:
    from grid_ice_vision.data.sampling import stratified_select_test

    recs = (
        [_rec(f"r{i:03d}", ice_type="rime") for i in range(60)]
        + [_rec(f"g{i:03d}", ice_type="glaze") for i in range(25)]
        + [_rec(f"w{i:03d}", ice_type="wet_snow") for i in range(15)]
    )
    picked = stratified_select_test(recs, n_target=6, seed=42)
    counts = Counter(r.labels["ice_type"] for r in picked)
    assert counts == {"rime": 4, "glaze": 1, "wet_snow": 1}


def test_same_camera_cross_type_keeps_stratified_quota() -> None:
    from grid_ice_vision.data.sampling import stratified_select_test

    records = [_rec(f"g{i:03d}", ice_type="glaze") for i in range(3)]
    records += [_rec(f"r{i:03d}", ice_type="rime") for i in range(97)]
    picked = stratified_select_test(records, n_target=30, seed=0)
    counts = Counter(r.labels["ice_type"] for r in picked)
    assert len(picked) == len({r.image_id for r in picked}) == 30
    assert counts == {"glaze": 1, "rime": 29}


def test_review_ok_with_empty_boxes_does_not_replace_prelabel() -> None:
    rows = [
        {
            "image_id": "a",
            "reviewer": "expert",
            "boxes": "[]",
            "box_verdict": "ok",
            "mask_verdict": "ok",
        }
    ]
    only, merged, summary = apply_reviewed_boxes(_coco(), rows, {"a": 1})
    assert only["images"] == [] and summary == []
    assert [(a["image_id"], a["reviewed"]) for a in merged["annotations"]] == [
        (1, False),
        (2, False),
    ]


def test_stratified_sampling_rejects_duplicate_ids() -> None:
    from grid_ice_vision.data.sampling import stratified_select_test

    records = [
        _rec("dup", ice_type="glaze"),
        _rec("dup", ice_type="glaze"),
        _rec("rime", ice_type="rime"),
    ]
    with pytest.raises(ValueError, match="重复 image_id"):
        stratified_select_test(records, n_target=2)


def test_write_readme_command_keeps_scripts_prefix(tmp_path: Path) -> None:
    """README 里的生成命令必须带 `scripts/` 前缀，否则在仓根目录复制粘贴跑不起来。"""
    from scripts import export_review_package as export

    out_dir = tmp_path / "relabel"
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = ["scripts/export_review_package.py", "--task", "relabel"]
    export._write_readme(out_dir, "relabel", argv)

    body = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "生成命令：`uv run python scripts/export_review_package.py --task relabel`" in body, body


def test_write_readme_quotes_paths_with_spaces(tmp_path: Path) -> None:
    from scripts import export_review_package as export

    out_dir = tmp_path / "package with spaces" / "relabel"
    out_dir.mkdir(parents=True)
    argv = ["scripts/export_review_package.py", "--task", "relabel", "--out", "package with spaces"]
    export._write_readme(out_dir, "relabel", argv)

    body = (out_dir / "README.md").read_text(encoding="utf-8")
    command_line = next(line for line in body.splitlines() if line.startswith("生成命令："))
    command = command_line.removeprefix("生成命令：").strip("`")
    assert shlex.split(command) == ["uv", "run", "python", *argv]

    env_line = next(line for line in body.splitlines() if "LOCAL_FILES_DOCUMENT_ROOT=" in line)
    assignment = env_line.strip().removesuffix("label-studio start").strip()
    assert shlex.split(assignment) == [f"LOCAL_FILES_DOCUMENT_ROOT={out_dir.as_posix()}"]


def test_export_prelabel_records_detect_manifest_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import export_review_package as export

    monkeypatch.setattr(export.paths, "rel_posix", lambda p: str(p))
    records = [_rec("a"), _rec("b"), _rec("c")]
    manifest = tmp_path / "detect.jsonl"
    write_manifest(records, manifest)
    seg_manifest = tmp_path / "seg.jsonl"
    write_manifest(records, seg_manifest)
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(_coco()), encoding="utf-8")
    out = tmp_path / "package"
    args = argparse.Namespace(
        detect_manifest=str(manifest),
        seg_manifest=str(seg_manifest),
        coco=str(coco_path),
        n=3,
        no_copy_images=True,
        out=str(out),
        url_prefix="/data/local-files/?prefix=",
    )

    assert export.export_prelabel(args) == 0
    index = json.loads((out / "prelabel_review" / "index.json").read_text(encoding="utf-8"))
    assert index["detect_manifest_sha256"] == sha256_file(manifest)
    assert index["seg_manifest_sha256"] == sha256_file(seg_manifest)


def test_export_prelabel_rejects_mismatched_seg_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import export_review_package as export

    monkeypatch.setattr(export.paths, "rel_posix", lambda p: str(p))
    records = [_rec("a")]
    manifest = tmp_path / "detect.jsonl"
    write_manifest(records, manifest)
    mismatched = [_rec("a")]
    mismatched[0].camera_id = "SYN_OTHER_CAMERA"
    seg_manifest = tmp_path / "seg.jsonl"
    write_manifest(mismatched, seg_manifest)
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(_coco()), encoding="utf-8")
    out = tmp_path / "package"
    args = argparse.Namespace(
        detect_manifest=str(manifest),
        seg_manifest=str(seg_manifest),
        coco=str(coco_path),
        n=1,
        no_copy_images=True,
        out=str(out),
        url_prefix="/data/local-files/?prefix=",
    )

    assert export.export_prelabel(args) == 1
    assert not (out / "prelabel_review" / "tasks.json").exists()
    captured = capsys.readouterr()
    assert "SYN_OTHER_CAMERA" not in captured.out
    assert "不对应" in captured.out


def test_unfinished_prelabel_review_stays_unreviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scripts.import_review_results.paths.rel_posix", lambda p: str(p))
    records = [_rec("a")]
    manifest = tmp_path / "detect.jsonl"
    write_manifest(records, manifest)
    seg_manifest = tmp_path / "seg.jsonl"
    write_manifest(records, seg_manifest)
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(_coco()), encoding="utf-8")
    index_path = tmp_path / "index.json"
    index = {
        "coco": str(coco_path),
        "detect_manifest": str(manifest),
        "seg_manifest": str(seg_manifest),
        "n_selected": 1,
        "coco_sha256": sha256_file(coco_path),
        "detect_manifest_sha256": sha256_file(manifest),
        "seg_manifest_sha256": sha256_file(seg_manifest),
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")
    rows = [
        {
            "image_id": "a",
            "reviewer": "expert",
            "boxes": "[]",
            "box_verdict": "",
            "mask_verdict": "",
        }
    ]

    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 0
    only = json.loads((tmp_path / "annotations_reviewed_only.json").read_text(encoding="utf-8"))
    merged = json.loads((tmp_path / "annotations_merged.json").read_text(encoding="utf-8"))
    assert only["images"] == [] and only["annotations"] == []
    assert merged["annotations"][0]["reviewed"] is False
    assert merged["info"]["reviewed"] == "mixed"

    completed = [{**rows[0], "box_verdict": "fixed", "mask_verdict": "needs_fix"}]
    assert import_prelabel(tmp_path / "export.json", completed, index_path) == 0
    only = json.loads((tmp_path / "annotations_reviewed_only.json").read_text(encoding="utf-8"))
    merged = json.loads((tmp_path / "annotations_merged.json").read_text(encoding="utf-8"))
    assert len(only["images"]) == 1 and only["annotations"] == []
    assert [(a["image_id"], a["reviewed"]) for a in merged["annotations"]] == [(2, False)]


def test_export_prelabel_logs_no_manifest_identifiers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import export_review_package as export

    monkeypatch.setattr(export.paths, "rel_posix", lambda p: str(p))
    records = [_rec("a")]
    manifest = tmp_path / "private-manifest.jsonl"
    write_manifest(records, manifest)
    seg_manifest = tmp_path / "private-seg.jsonl"
    write_manifest(records, seg_manifest)
    coco_path = tmp_path / "private-coco.json"
    coco_path.write_text(
        json.dumps({"images": _coco()["images"][:1], "annotations": [], "categories": []}),
        encoding="utf-8",
    )
    out = tmp_path / "package"
    args = argparse.Namespace(
        detect_manifest=str(manifest),
        seg_manifest=str(seg_manifest),
        coco=str(coco_path),
        n=1,
        no_copy_images=True,
        out=str(out),
        url_prefix="/data/local-files/?prefix=",
    )

    assert export.export_prelabel(args) == 0
    captured = capsys.readouterr()
    assert "detect_manifest_sha256" not in captured.out
    assert sha256_file(manifest) not in captured.out
    assert sha256_file(coco_path) in captured.out


def test_import_prelabel_rejects_mismatched_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 测试目录在项目外，绕开「项目外路径不入档」的护栏
    monkeypatch.setattr("scripts.import_review_results.paths.rel_posix", lambda p: str(p))
    records = [_rec("a"), _rec("b"), _rec("c")]
    manifest = tmp_path / "detect.jsonl"
    write_manifest(records, manifest)
    seg_manifest = tmp_path / "seg.jsonl"
    write_manifest(records, seg_manifest)
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(_coco()), encoding="utf-8")
    index_path = tmp_path / "index.json"
    index = {
        "coco": str(coco_path),
        "detect_manifest": str(manifest),
        "seg_manifest": str(seg_manifest),
        "n_selected": 3,
        "coco_sha256": sha256_file(coco_path),
        "detect_manifest_sha256": sha256_file(manifest),
        "seg_manifest_sha256": sha256_file(seg_manifest),
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")
    rows = parse_label_studio_export(_export())

    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 0
    assert (tmp_path / "annotations_reviewed_only.json").exists()

    # 任务包只导出 COCO 前 n_selected 张图；回收也只处理这部分
    larger_coco = _coco()
    larger_coco["images"].append({"id": 4, "file_name": "d.jpg", "width": 200, "height": 100})
    coco_path.write_text(json.dumps(larger_coco), encoding="utf-8")
    index["coco_sha256"] = sha256_file(coco_path)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 0
    merged = json.loads((tmp_path / "annotations_merged.json").read_text(encoding="utf-8"))
    assert len(merged["images"]) == 4  # 未参与复核的图仍保留
    only = json.loads((tmp_path / "annotations_reviewed_only.json").read_text(encoding="utf-8"))
    assert len(only["images"]) == 1

    # 检测清单变化后必须拒绝，即使 COCO 与标注结果没变
    write_manifest([_rec("a"), _rec("b"), _rec("c")], manifest)
    changed_records = [_rec("a"), _rec("b"), _rec("c")]
    changed_records[0].site_id = "CHANGED"
    write_manifest(changed_records, manifest)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 1
    write_manifest(records, manifest)

    # 文件名顺序必须与清单一致，不能只靠数量配对
    reversed_coco = {**_coco(), "images": _coco()["images"][::-1]}
    coco_path.write_text(json.dumps(reversed_coco), encoding="utf-8")
    index["coco_sha256"] = sha256_file(coco_path)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 1

    # 任务包记录的文件哈希必须仍然有效
    coco_path.write_text(json.dumps(_coco()), encoding="utf-8")
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 1

    index["coco_sha256"] = sha256_file(coco_path)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    unknown = [{**rows[0], "image_id": "outside-package"}]
    assert import_prelabel(tmp_path / "export.json", unknown, index_path) == 1
    assert "outside-package" not in capsys.readouterr().out

    # 分割清单字段缺失时不能跳过校验
    del index["seg_manifest"]
    del index["seg_manifest_sha256"]
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert import_prelabel(tmp_path / "export.json", rows, index_path) == 1


def test_local_files_url_quotes_and_uses_forward_slashes() -> None:
    assert (
        local_files_url("/data/local-files/?prefix=", "images\\0001.jpg")
        == "/data/local-files/?prefix=images/0001.jpg"
    )
    assert local_files_url("/root/", "images/a b.jpg") == "/root/images/a%20b.jpg"
