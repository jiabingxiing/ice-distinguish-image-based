"""T25：视觉 + 微气象晚期融合的合成数据单测；不读取 SCUT 图像或真实 CSV。"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import exp_met_fusion as fusion
from grid_ice_vision.data.manifest import ManifestRecord


def _records(n: int, split: str, year: int) -> list[ManifestRecord]:
    return [
        ManifestRecord(
            image_id=f"{split}_{i}",
            path=f"{year}/{split}_{i}.jpg",
            site_id=f"site_{split}",
            camera_id=f"cam_{split}",
            weather_event_id=str(year),
            timestamp=f"{year}-01-{i + 1:02d} 03:04:05",
            split=split,
            labels={"ice_season": str(year), "near_dup_group": f"nd_{i // 2:03d}"},
        )
        for i in range(n)
    ]


def _weather_df(records: list[ManifestRecord]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        year, name = rec.path.removesuffix(".jpg").split("/")
        rows.append(
            {
                "Year": int(year),
                "Image_Name": name,
                "Bureau": "private_bureau",
                "Tower": "private_tower",
                "monitorId": "private_monitor",
                "Longitude": 999.0,
                "Latitude": 999.0,
                "Beforday_Avg_Windspeed": 0.0,
                "Yesterday_Avg_Windspeed": 0.0,
                "Today_Avg_Windspeed": 0.0,
                "Beforday_Avg_Temperature": float(i % 4),
                "Yesterday_Avg_Humidity": 50.0 + i,
                "Today_Min_Temperature": -float(i % 4),
            }
        )
    return pd.DataFrame(rows)


def test_weather_columns_and_frozen_wind_mapping() -> None:
    records = _records(4, "val", 2017)
    df = _weather_df(records)
    names = fusion.weather_feature_names(df.columns)
    assert names == [
        "Beforday_Avg_Windspeed",
        "Yesterday_Avg_Windspeed",
        "Today_Avg_Windspeed",
        "Beforday_Avg_Temperature",
        "Yesterday_Avg_Humidity",
        "Today_Min_Temperature",
    ]
    aligned, frozen = fusion.align_weather_rows(df, records)
    assert frozen == 4
    assert aligned["Beforday_Avg_Windspeed"].isna().all()
    assert aligned["Yesterday_Avg_Windspeed"].isna().all()
    assert aligned["Today_Avg_Windspeed"].isna().all()
    assert not {"Bureau", "Tower", "monitorId", "Longitude", "Latitude"} & set(aligned.columns)


def test_non_frozen_wind_is_not_nan() -> None:
    records = _records(2, "test", 2018)
    df = _weather_df(records)
    df.loc[0, "Today_Avg_Windspeed"] = 2.5
    aligned, frozen = fusion.align_weather_rows(df, records)
    assert frozen == 1
    assert aligned.loc[0, "Today_Avg_Windspeed"] == 2.5
    assert np.isnan(aligned.loc[1, "Today_Avg_Windspeed"])


def test_mapping_rejects_wrong_image_id() -> None:
    records = _records(1, "val", 2017)
    df = _weather_df(records)
    df.loc[0, "Image_Name"] = "other"
    with pytest.raises(ValueError, match="未匹配到 CSV") as exc:
        fusion.align_weather_rows(df, records)
    assert "other" not in str(exc.value)


def test_fit_fusion_head_uses_only_val(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    X_val = rng.normal(size=(32, 6))
    y_val = np.arange(32) % 4
    X_test = rng.normal(size=(8, 6))
    y_test = np.arange(8) % 4
    calls: list[tuple[np.ndarray, np.ndarray]] = []

    class FakeHead:
        classes_ = np.arange(4)

        def fit(self, X: np.ndarray, y: np.ndarray) -> FakeHead:
            calls.append((X.copy(), y.copy()))
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full((len(X), 4), 0.25)

    monkeypatch.setattr(fusion, "HistGradientBoostingClassifier", lambda **_: FakeHead())
    head, stratify = fusion.fit_fusion_head(X_val, y_val)
    assert isinstance(head, FakeHead)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], X_val)
    np.testing.assert_array_equal(calls[0][1], y_val)
    assert not np.shares_memory(calls[0][0], X_test)
    assert stratify is not None
    head.predict_proba(X_test)
    assert len(calls) == 1
    assert not np.shares_memory(calls[0][1], y_test)


def test_drop_constant_features_handles_nan_and_missing_constants() -> None:
    X = np.array(
        [
            [1.0, 1.0, np.nan, 2.0, np.nan],
            [1.0, np.nan, np.nan, 3.0, 2.0],
            [1.0, 1.0, np.nan, np.nan, np.nan],
        ]
    )
    kept, mask = fusion._drop_constant_features(X)
    assert mask.tolist() == [False, False, False, True, True]
    np.testing.assert_array_equal(kept, X[:, [3, 4]])


def test_drop_constant_features_rejects_empty_or_non_matrix() -> None:
    with pytest.raises(ValueError, match="二维矩阵"):
        fusion._drop_constant_features(np.array([]))
    with pytest.raises(ValueError, match="二维矩阵"):
        fusion._drop_constant_features(np.zeros((0, 3)))


def test_stratify_disabled_for_singleton_class() -> None:
    assert fusion._fit_stratify(np.array([0, 0, 1, 1, 2])) is None


def test_run_fusion_schema_and_test_labels_not_used_for_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recs_val = _records(16, "val", 2017)
    recs_test = _records(12, "test", 2018)
    df = pd.concat([_weather_df(recs_val), _weather_df(recs_test)], ignore_index=True)
    csv_path = tmp_path / "weather.csv"
    df.to_csv(csv_path, index=False)
    (tmp_path / "model_config.yaml").write_text(
        "protocol: monitor_holdout\nfeature_tag: toy\nimage_size: 224\n", encoding="utf-8"
    )
    rng = np.random.default_rng(11)
    p_val = rng.dirichlet(np.ones(4), size=len(recs_val))
    p_test = rng.dirichlet(np.ones(4), size=len(recs_test))
    y_val = np.arange(len(recs_val)) % 4
    y_test = np.arange(len(recs_test)) % 4
    fit_y: list[np.ndarray] = []

    VisualResult = tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, list[str]],
        list[Path],
        list[ManifestRecord],
    ]

    def fake_eval(
        cfg: dict[str, Any],
        model_dir: Path,
        protocol: str,
        split: str,
        stage: str,
    ) -> VisualResult:
        assert protocol == "temporal_holdout"
        assert model_dir == tmp_path
        if split == "val":
            return p_val, y_val, np.ones(len(y_val)), {}, [], recs_val
        assert split == "test"
        return p_test, y_test, np.ones(len(y_test)), {}, [], recs_test

    real_fit = fusion.fit_fusion_head

    def spy_fit(X_val: np.ndarray, labels: np.ndarray) -> tuple[Any, np.ndarray | None]:
        fit_y.append(labels.copy())
        return real_fit(X_val, labels)

    monkeypatch.setattr(fusion, "_eval_from_cache_or_model", fake_eval)
    monkeypatch.setattr(fusion.paths, "scut_csv", lambda: csv_path)
    monkeypatch.setattr(fusion, "fit_fusion_head", spy_fit)
    thread_limits: list[int] = []

    @contextlib.contextmanager
    def fake_threadpool_limits(*, limits: int) -> Iterator[None]:
        thread_limits.append(limits)
        yield

    monkeypatch.setattr(fusion, "threadpool_limits", fake_threadpool_limits)
    report = fusion.run_fusion(
        cfg={"training": {"cpu_threads": 3}},
        model_dir=tmp_path,
        protocol="temporal_holdout",
        feature_tag=None,
        image_size=None,
    )
    assert thread_limits == [3]
    assert report["fusion"]["cpu_threads"] == 3
    assert len(fit_y) == 1
    np.testing.assert_array_equal(fit_y[0], y_val)
    assert report["fit_split"] == "val"
    assert report["n_samples"] == len(recs_test)
    assert set(fusion.DELTA_METRICS) <= set(report["delta_vs_visual_only"])
    assert report["frozen_wind_rows"] == {"val": 16, "test": 12}
    assert report["fusion"]["input"] == ["visual_probs_4", "weather"]
    assert report["fusion"]["n_features"] == 4 + len(report["weather_features"])
    assert report["fusion"]["stratify_used"] is False
    assert "Bureau" not in report["weather_features"]
    assert set(report["aggregation"]) == {"image", "terminal_day", "terminal_season", "cluster"}
    assert len(report["recall_per_class"]) == 4
    assert "visual_only" in report
    assert "matrix" in report["confusion"]
    assert "per_class" in report


def test_report_suffix_matches_transfer() -> None:
    assert fusion._report_suffix("monitor_holdout", "monitor_holdout") == "monitor_holdout"
    assert fusion._report_suffix("temporal_holdout", "monitor_holdout") == "temporal_transfer"
    assert fusion._report_suffix("temporal_holdout", "temporal_holdout") == "temporal_holdout"


def test_main_writes_json_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_config.yaml").write_text(
        "protocol: monitor_holdout\nfeature_tag: toy\nimage_size: 224\n", encoding="utf-8"
    )
    out_path = tmp_path / "report.json"
    report = {
        "report_protocol": "temporal_transfer",
        "fit_split": "val",
        "n_samples": 3,
        "macro_f1": 0.5,
        "balanced_accuracy": 0.5,
        "accuracy": 0.5,
        "pr_auc_macro": 0.5,
        "ece": 0.5,
        "visual_only": {"macro_f1": 0.4},
        "delta_vs_visual_only": {"macro_f1": 0.1},
    }
    monkeypatch.setattr(fusion, "load_config", lambda _: {})
    monkeypatch.setattr(fusion, "run_fusion", lambda **_: report)
    rc = fusion.main(
        [
            "--id",
            "E10_met",
            "--model-dir",
            str(model_dir),
            "--protocol",
            "temporal_holdout",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["id"] == "E10_met"
    assert payload["fit_split"] == "val"
    assert payload["delta_vs_visual_only"]["macro_f1"] == 0.1
    assert "visual-only Macro-F1=0.4000" in capsys.readouterr().out


def test_run_fusion_accepts_matching_overrides(tmp_path: Path) -> None:
    mcfg = {"feature_tag": "toy", "image_size": 224}
    assert fusion._validate_overrides(mcfg, cfg={}, feature_tag="toy", image_size=224) == (
        "toy",
        224,
    )
    assert fusion._validate_overrides(mcfg, cfg={}, feature_tag=None, image_size=None) == (
        "toy",
        224,
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"feature_tag": "other", "image_size": None}, "--feature-tag"),
        ({"feature_tag": None, "image_size": 256}, "--image-size"),
        ({"feature_tag": "other", "image_size": 256}, "--feature-tag"),
    ],
)
def test_run_fusion_rejects_conflicting_overrides_before_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object], message: str
) -> None:
    (tmp_path / "model_config.yaml").write_text(
        "protocol: monitor_holdout\nfeature_tag: toy\nimage_size: 224\n", encoding="utf-8"
    )

    def fail_eval(*args: object, **kwargs: object) -> None:
        raise AssertionError("冲突参数应在视觉评估前被拒绝")

    monkeypatch.setattr(fusion, "_eval_from_cache_or_model", fail_eval)
    with pytest.raises(ValueError, match=message):
        fusion.run_fusion(
            cfg={},
            model_dir=tmp_path,
            protocol="monitor_holdout",
            feature_tag=overrides["feature_tag"],  # type: ignore[arg-type]
            image_size=overrides["image_size"],  # type: ignore[arg-type]
        )


def test_main_rejects_conflicting_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_config.yaml").write_text(
        "protocol: monitor_holdout\nfeature_tag: toy\nimage_size: 224\n", encoding="utf-8"
    )

    def fail_run(**kwargs: object) -> None:
        raise AssertionError("CLI 应在调用 run_fusion 前拒绝冲突参数")

    monkeypatch.setattr(fusion, "load_config", lambda _: {})
    monkeypatch.setattr(fusion, "run_fusion", fail_run)
    with pytest.raises(ValueError, match="--image-size"):
        fusion.main(
            [
                "--model-dir",
                str(model_dir),
                "--image-size",
                "256",
                "--out",
                str(tmp_path / "report.json"),
            ]
        )
