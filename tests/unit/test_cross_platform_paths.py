"""跨平台路径回归：配置、manifest 与脚本根目录在 Ubuntu/Windows 下行为一致。"""

from __future__ import annotations

import os

import pytest

from grid_ice_vision.common import paths
from grid_ice_vision.common.config import resolve_config_path
from grid_ice_vision.data.manifest import ManifestRecord


def _record(path: str) -> ManifestRecord:
    return ManifestRecord(
        image_id="img-1",
        path=path,
        site_id="site",
        camera_id="camera",
        weather_event_id="event",
        timestamp="2026-01-01T00:00:00",
    )


def test_manifest_path_normalizes_backslashes() -> None:
    assert _record(r"2014\images\img-1.jpg").path == "2014/images/img-1.jpg"


def test_manifest_path_keeps_posix_separators() -> None:
    assert _record("2014/images/img-1.jpg").path == "2014/images/img-1.jpg"


@pytest.mark.parametrize("value", [r"configs\model\pipeline.yaml", r"model\pipeline.yaml"])
def test_resolve_config_path_accepts_backslashes(value: str) -> None:
    assert resolve_config_path(value) == paths.PROJ / "configs" / "model" / "pipeline.yaml"


@pytest.mark.skipif(os.name == "nt", reason="Windows 盘符在 Windows 上是本机绝对路径")
def test_resolve_config_path_rejects_foreign_absolute_on_posix() -> None:
    with pytest.raises(ValueError, match="其他平台的绝对路径"):
        resolve_config_path(r"C:\old\configs\model\pipeline.yaml")


def test_probe_annotation_effort_uses_code_repo_root() -> None:
    from scripts import probe_annotation_effort

    assert probe_annotation_effort.PROJ == paths.PROJ
