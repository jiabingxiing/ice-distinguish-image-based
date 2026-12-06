"""T33 基准帧索引脚本单测：只使用临时目录中的合成图像与清单。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_baseline_index  # noqa: E402
from grid_ice_vision.application.baseline_matcher import load_index  # noqa: E402
from grid_ice_vision.data.manifest import ManifestRecord, write_manifest  # noqa: E402
from grid_ice_vision.data.transforms.common import imwrite_unicode  # noqa: E402


def _record(
    image_id: str,
    monitor_id: str,
    timestamp: str,
    labels: dict[str, object],
) -> ManifestRecord:
    return ManifestRecord(
        image_id=image_id,
        path=f"frames/{image_id}.png",
        site_id="SYNTHETIC",
        camera_id=monitor_id,
        weather_event_id="SYN_EVENT",
        timestamp=timestamp,
        split="train",
        is_synthetic=True,
        labels=labels,
    )


def _make_frames(
    root: Path, records: list[ManifestRecord], size: tuple[int, int] = (80, 40)
) -> None:
    image = np.full((size[1], size[0], 3), 127, dtype=np.uint8)
    for record in records:
        path = root / Path(record.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        assert imwrite_unicode(path, image)


def _write_roi(path: Path, rows: dict[str, tuple[float, float, float, float]]) -> None:
    lines = ["monitor_id,x1,y1,x2,y2"]
    lines.extend(f"{mid},{x1},{y1},{x2},{y2}" for mid, (x1, y1, x2, y2) in rows.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_builds_earliest_clean_frame_and_loads_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "frames"
    manifest = tmp_path / "baseline_frames.jsonl"
    roi = tmp_path / "roi.csv"
    out = tmp_path / "index" / "baselines.jsonl"
    records = [
        _record("late", "SYN_A", "20260102T000000", {"is_clean": True}),
        _record("early", "SYN_A", "20260101T000000", {"is_clean": True}),
        _record("other", "SYN_B", "20260103T000000", {"is_clean": True}),
    ]
    _make_frames(root, records)
    write_manifest(records, manifest)
    _write_roi(
        roi,
        {
            "SYN_A": (0.25, 0.10, 0.80, 0.80),
            "SYN_B": (0.0, 0.0, 1.0, 1.0),
        },
    )

    code = build_baseline_index.main(
        [
            "--manifest",
            str(manifest),
            "--baseline-root",
            str(root),
            "--out",
            str(out),
            "--roi-csv",
            str(roi),
        ]
    )

    assert code == 0
    index = load_index(out)
    assert set(index) == {"SYN_A", "SYN_B"}
    entry = index["SYN_A"][0]
    assert entry.image_ref == "frames/early.png"
    assert entry.timestamp == "20260101T000000"
    assert entry.is_clean is True
    assert entry.bbox == pytest.approx((20.0, 4.0, 64.0, 32.0))
    captured = capsys.readouterr()
    assert captured.out == "[baseline] 已写出 2 条人工确认基准\n"
    assert captured.err == ""


def test_requires_explicit_boolean_clean_confirmation(tmp_path: Path, capsys) -> None:
    root = tmp_path / "frames"
    manifest = tmp_path / "baseline_frames.jsonl"
    roi = tmp_path / "roi.csv"
    out = tmp_path / "baselines.jsonl"
    records = [
        _record("none_label", "SYN_A", "20260101T000000", {"ice_type": "none"}),
        _record("missing_flag", "SYN_A", "20260102T000000", {}),
        _record("string_flag", "SYN_A", "20260103T000000", {"is_clean": "true"}),
        _record("false_flag", "SYN_A", "20260104T000000", {"is_clean": False}),
    ]
    _make_frames(root, records)
    write_manifest(records, manifest)
    _write_roi(roi, {"SYN_A": (0.0, 0.0, 1.0, 1.0)})

    code = build_baseline_index.main(
        [
            "--manifest",
            str(manifest),
            "--baseline-root",
            str(root),
            "--out",
            str(out),
            "--roi-csv",
            str(roi),
        ]
    )

    assert code == 1
    assert "labels.is_clean=true" in capsys.readouterr().err
    assert not out.exists()


def test_reads_unicode_paths(tmp_path: Path) -> None:
    root = tmp_path / "中文基准目录"
    record = _record("无冰帧", "SYN_A", "20260101T000000", {"is_clean": True})
    record.path = "中文子目录/无冰帧.png"
    _make_frames(root, [record])
    roi = tmp_path / "中文ROI.csv"
    _write_roi(roi, {"SYN_A": (0.0, 0.0, 1.0, 1.0)})

    entries = build_baseline_index.build_index([record], root, roi)

    assert entries[0]["image_ref"] == "中文子目录/无冰帧.png"
    assert entries[0]["bbox"] == [0.0, 0.0, 80.0, 40.0]


def _cli_args(*, manifest: Path, root: Path, roi: Path, out: Path) -> list[str]:
    return [
        "--manifest",
        str(manifest),
        "--baseline-root",
        str(root),
        "--roi-csv",
        str(roi),
        "--out",
        str(out),
    ]


def test_missing_roi_logs_only_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = [
        _record("frame_one", "PRIVATE_MONITOR_A", "20260101T000000", {"is_clean": True}),
        _record("frame_two", "PRIVATE_MONITOR_B", "20260101T000000", {"is_clean": True}),
    ]
    root = tmp_path / "private_frames"
    _make_frames(root, records)
    manifest = tmp_path / "private_manifest.jsonl"
    write_manifest(records, manifest)
    roi = tmp_path / "roi.csv"
    _write_roi(roi, {"PUBLIC_MONITOR": (0.0, 0.0, 1.0, 1.0)})

    code = build_baseline_index.main(
        _cli_args(manifest=manifest, root=root, roi=roi, out=tmp_path / "out.jsonl")
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "[baseline] 建立索引失败: ROI 表缺少 2 个终端\n"


@pytest.mark.parametrize(
    "failure",
    [
        "invalid_roi",
        "duplicate_roi",
        "missing_columns",
        "missing_image",
        "invalid_manifest",
        "missing_manifest",
    ],
)
def test_failure_logs_hide_monitor_ids_and_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    private_monitor = "PRIVATE_MONITOR_SECRET"
    private_image = "private_image_secret.png"
    records = [_record(private_image, private_monitor, "20260101T000000", {"is_clean": True})]
    root = tmp_path / "private_frames"
    if failure != "missing_image":
        _make_frames(root, records)
    manifest = tmp_path / "private_manifest.jsonl"
    if failure == "invalid_manifest":
        manifest.write_text("{not valid json}\n", encoding="utf-8")
    else:
        write_manifest(records, manifest)
    roi = tmp_path / "roi.csv"
    if failure == "invalid_roi":
        _write_roi(roi, {private_monitor: (0.8, 0.0, 0.2, 1.0)})
    elif failure == "duplicate_roi":
        lines = [
            "monitor_id,x1,y1,x2,y2",
            f"{private_monitor},0,0,1,1",
            f"{private_monitor},0,0,1,1",
        ]
        roi.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif failure == "missing_columns":
        roi.write_text("monitor_id,x1,y1,x2\n", encoding="utf-8")
    else:
        _write_roi(roi, {private_monitor: (0.0, 0.0, 1.0, 1.0)})
    if failure == "missing_manifest":
        manifest.unlink()
    out = tmp_path / "private_index.jsonl"

    code = build_baseline_index.main(_cli_args(manifest=manifest, root=root, roi=roi, out=out))

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert private_monitor not in captured.err
    assert private_image not in captured.err
    assert str(root) not in captured.err
    assert str(manifest) not in captured.err
    assert str(roi) not in captured.err
    assert str(out) not in captured.err


def test_clamps_roi_to_image(tmp_path: Path) -> None:
    root = tmp_path / "frames"
    records = [_record("edge", "SYN_A", "20260101T000000", {"is_clean": True})]
    _make_frames(root, records, size=(64, 32))
    roi = tmp_path / "roi.csv"
    _write_roi(roi, {"SYN_A": (0.0, 0.0, 1.0, 1.0)})

    entries = build_baseline_index.build_index(records, root, roi)
    assert entries[0]["bbox"] == [0.0, 0.0, 64.0, 32.0]


@pytest.mark.parametrize(
    "bounds",
    [
        (-0.01, 0.0, 1.0, 1.0),
        (0.0, -0.01, 1.0, 1.0),
        (0.0, 0.0, 1.01, 1.0),
        (0.0, 0.0, 1.0, 1.01),
        (0.5, 0.0, 0.5, 1.0),
        (0.0, 0.5, 1.0, 0.5),
        (0.6, 0.0, 0.4, 1.0),
        (0.0, 0.6, 1.0, 0.4),
    ],
)
def test_rejects_invalid_normalized_roi(
    tmp_path: Path, bounds: tuple[float, float, float, float]
) -> None:
    roi = tmp_path / "roi.csv"
    _write_roi(roi, {"SYN_A": bounds})

    with pytest.raises(ValueError, match="坐标越界或顺序错误"):
        build_baseline_index._load_roi_csv(roi)


def test_accepts_roi_at_normalized_boundaries(tmp_path: Path) -> None:
    roi = tmp_path / "roi.csv"
    _write_roi(roi, {"SYN_A": (0.0, 0.0, 1.0, 1.0)})

    loaded = build_baseline_index._load_roi_csv(roi)

    assert loaded["SYN_A"] == {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}


def test_per_monitor_limit_keeps_earliest_frames(tmp_path: Path) -> None:
    root = tmp_path / "frames"
    records = [
        _record("a3", "SYN_A", "20260103T000000", {"is_clean": True}),
        _record("a1", "SYN_A", "20260101T000000", {"is_clean": True}),
        _record("a2", "SYN_A", "20260102T000000", {"is_clean": True}),
        _record("b1", "SYN_B", "20260102T000000", {"is_clean": True}),
    ]
    _make_frames(root, records)
    roi = tmp_path / "roi.csv"
    _write_roi(
        roi,
        {"SYN_A": (0.0, 0.0, 1.0, 1.0), "SYN_B": (0.0, 0.0, 1.0, 1.0)},
    )

    entries = build_baseline_index.build_index(records, root, roi, per_monitor=2)

    by_monitor = {
        mid: sorted(e["image_ref"] for e in entries if e["monitor_id"] == mid)
        for mid in ("SYN_A", "SYN_B")
    }
    assert by_monitor == {
        "SYN_A": ["frames/a1.png", "frames/a2.png"],
        "SYN_B": ["frames/b1.png"],
    }
