"""PLAN V3.4 气象支线单元测试（对应计划 §7.6 必测清单）。"""

from __future__ import annotations

import csv
import json
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from grid_ice_vision.common import paths
from grid_ice_vision.data.manifest import ManifestRecord
from grid_ice_vision.data.weather_features import (
    TODAY_FEATURE_INDICES,
    WEATHER_CSV_COLUMNS,
    WEATHER_FEATURE_NAMES,
    clean_weather_values,
)
from grid_ice_vision.evaluation.ice_type_v34_weather import (
    mask_shortcut_diagnostics,
    run_w1_xgboost_configs,
    w3_missingness_strata,
    weather_oof_metrics,
)
from grid_ice_vision.training.ice_type.v34_weather import (
    CAUSAL18_CSV_COLUMNS,
    CAUSAL18_FEATURE_NAMES,
    CAUSAL18_INDICES,
    CausalWeatherScaler,
    WeatherFusionModel,
    WeatherHMAC,
    WeatherMLP,
    assert_causal_feature_names,
    compute_weather_record_consistency,
    connected_components_for_groups,
    extract_causal18,
    hmac_hex,
    join_weather_to_records,
    load_or_create_hmac_key,
    reject_today_fields,
    weather_record_key,
)

MANIFEST_MET = paths.PROJ / "data" / "manifests" / "scut_ice_type_met_v1.jsonl"
REAL_CSV = paths.scut_csv(must_exist=False)


def _make_record(
    idx: int,
    camera_id: str = "CC001",
    timestamp: str = "2015-01-05 12:00",
    image_name: str | None = None,
) -> ManifestRecord:
    name = image_name or f"img_{idx:04d}"
    return ManifestRecord(
        image_id=name,
        path=f"2014/{name}.jpg",
        site_id="test_site",
        camera_id=camera_id,
        weather_event_id="2014",
        timestamp=timestamp,
        split="train",
        labels={"ice_type": "glaze"},
    )


# ---------------------------------------------------------------------------
# 1. Today_* 拒绝
# ---------------------------------------------------------------------------


def test_today_fields_rejected_in_assert_and_reject() -> None:
    assert_causal_feature_names(CAUSAL18_FEATURE_NAMES)

    # 长度恰好 18 但含 1 个 today_ 内部字段：必须拒绝
    bad18 = [*CAUSAL18_FEATURE_NAMES[:-1], "today_avg_temperature"]
    with pytest.raises(ValueError):
        assert_causal_feature_names(bad18)
    with pytest.raises(ValueError):
        reject_today_fields(bad18)

    # 长度为 18 但含 CSV 风格 Today_* 字段
    bad_csv18 = [*CAUSAL18_CSV_COLUMNS[:-1], "Today_Avg_Temperature"]
    with pytest.raises(ValueError):
        reject_today_fields(bad_csv18)
    with pytest.raises(ValueError):
        assert_causal_feature_names(bad_csv18)

    # 其它 today 大小写 / 子串形式
    for bad in (["Today_humidity"], ["x_today_wind"], ["TODAY_Min_Windspeed"], ["today_"]):
        with pytest.raises(ValueError):
            reject_today_fields(bad)

    # 长度非 18 或不在白名单
    with pytest.raises(ValueError):
        assert_causal_feature_names(list(CAUSAL18_FEATURE_NAMES)[:17])
    with pytest.raises(ValueError):
        assert_causal_feature_names([*CAUSAL18_FEATURE_NAMES[:-1], "year"])
    # CSV 风格 Beforday 名称不在内部白名单（须用内部 18 名）
    with pytest.raises(ValueError):
        assert_causal_feature_names(CAUSAL18_CSV_COLUMNS)


# ---------------------------------------------------------------------------
# 2. T-2/T-1 日期映射与列索引对齐
# ---------------------------------------------------------------------------


def test_causal18_indices_and_csv_header_alignment(tmp_path: Path) -> None:
    assert len(CAUSAL18_INDICES) == 18
    assert CAUSAL18_INDICES == (
        0,
        1,
        2,
        3,
        4,
        5,
        9,
        10,
        11,
        12,
        13,
        14,
        18,
        19,
        20,
        21,
        22,
        23,
    )
    for name in CAUSAL18_FEATURE_NAMES:
        assert name.startswith(("day_before_", "yesterday_"))
        assert not name.startswith("today_")
    for col in CAUSAL18_CSV_COLUMNS:
        assert col.startswith(("Beforday_", "Yesterday_"))

    # 构造值等于索引的 27 数组，验证 causal18 取出的正是对应 CSV 列的位置
    row = np.arange(27, dtype=np.float64)[None, :]
    vals18, mask18 = extract_causal18(row)
    assert vals18.shape == (1, 18) and mask18.shape == (1, 18)
    assert mask18.dtype == np.bool_ and vals18.dtype == np.float32
    for j, csv_col in enumerate(CAUSAL18_CSV_COLUMNS):
        canonical_idx27 = WEATHER_CSV_COLUMNS.index(csv_col)
        assert j in range(18)
        assert CAUSAL18_INDICES[j] == canonical_idx27
        assert float(vals18[0, j]) == float(canonical_idx27)

    # 值=CSV 物理列号的合成数组（通过列名映射到内部 27 列，证明不依赖 CSV 物理列序）
    if REAL_CSV.is_file():
        with REAL_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh))
        assert len(header) == 44
        phys_pos = {name: pos for pos, name in enumerate(header)}
        vals27_named = np.full((1, 27), np.nan)
        for j, csv_col in enumerate(WEATHER_CSV_COLUMNS):
            vals27_named[0, j] = float(phys_pos[csv_col])
        v18, m18 = extract_causal18(vals27_named)
        assert all(bool(m18[0, j]) for j in range(18) if "windspeed" not in CAUSAL18_CSV_COLUMNS[j])
        for j, csv_col in enumerate(CAUSAL18_CSV_COLUMNS):
            assert float(v18[0, j]) == float(phys_pos[csv_col])


def test_year_is_ice_season_label_not_calendar_date() -> None:
    # 冰季 Year=2014，但 Image_Time 落在公历 2015 年 1 月
    key1 = weather_record_key("CC123", "2015-01-03 08:30:00")
    assert key1 == "CC123|2015-01-03"
    key2 = weather_record_key("CC123", "2015/01/03 08:30")
    assert key2 == key1
    key3 = weather_record_key("CC123", "20150103T083000")
    assert key3 == key1

    # 与 CSV Image_Time 的真实 2015 年 1 月样例一致（若本地 CSV 可用）
    if REAL_CSV.is_file():
        with REAL_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["Year"].strip() == "2014" and row["Image_Time"].startswith(
                    ("2015/01", "2015-01")
                ):
                    dt_key = weather_record_key(row["monitorId"], row["Image_Time"])
                    assert dt_key.startswith(f"{row['monitorId']}|2015-01-")
                    assert "|2014-" not in dt_key
                    break


# ---------------------------------------------------------------------------
# 3. HMAC 密钥与伪匿名稳定性
# ---------------------------------------------------------------------------


def test_hmac_key_stability_permissions_and_no_plaintext(tmp_path: Path) -> None:
    key_file = tmp_path / "nested" / "hmac.key"
    k1 = load_or_create_hmac_key(key_file)
    k2 = load_or_create_hmac_key(key_file)
    assert k1 == k2 and len(k1) == 32
    mode = stat.S_IMODE(key_file.stat().st_mode)
    assert mode == 0o600

    plain = weather_record_key("CC0024", "2014-12-12 16:09")
    digest = hmac_hex(k1, plain)
    assert len(digest) == 64
    assert digest != plain and plain not in digest
    assert WeatherHMAC(key_path=key_file).hex(plain) == digest

    # 跨进程重载同一密钥文件，结果一致
    code = (
        "import sys; from pathlib import Path; "
        "from grid_ice_vision.training.ice_type.v34_weather import "
        "load_or_create_hmac_key, hmac_hex; "
        "k = load_or_create_hmac_key(Path(sys.argv[1])); "
        "print(hmac_hex(k, sys.argv[2]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(key_file), plain],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert proc.stdout.strip() == digest

    # 不同明文产生不同 HMAC；默认密钥路径在仓库外
    assert hmac_hex(k1, plain + "x") != digest
    from grid_ice_vision.training.ice_type.v34_weather import default_hmac_key_path

    assert not default_hmac_key_path().is_relative_to(paths.PROJ)

    # 密钥禁止放在 git 仓库内
    with pytest.raises(ValueError):
        load_or_create_hmac_key(paths.PROJ / ".tmp_test_hmac_forbidden.key")


# ---------------------------------------------------------------------------
# 4. weather_record_key 不跨 fold（连通分量）
# ---------------------------------------------------------------------------


def test_connected_components_and_fold_isolation() -> None:
    # cam A 与 cam B 共享 weather key W1 -> 合并；cam A 另一条样本共享 cam A -> 合并；
    # cam C 与独立 W3 -> 独立组件；空 weather key 不合并不同 camera
    cams = ["A", "B", "A", "C", "D", "E"]
    keys = ["W1", "W1", "W2_other", "W3", "", ""]
    groups = connected_components_for_groups(cams, keys)
    assert groups.shape == (6,)
    assert groups[0] == groups[1], "共享 weather key 的不同 camera 必须同组"
    assert groups[0] == groups[2], "共享 camera 的样本必须同组"
    assert groups[3] not in (groups[0], groups[4])
    assert groups[4] != groups[5], "空 weather key 不得合并无关 camera"

    # 模拟真实数据：分配折标签后检查同一 camera / 同一 weather key 不跨折
    rng = np.random.default_rng(0)
    n = 200
    cams_sim = np.array([f"cam{i % 17}" for i in range(n)])
    keys_sim = np.array([f"key{i % 53}" for i in range(n)])
    comp = connected_components_for_groups(cams_sim.tolist(), keys_sim.tolist())
    uniq = sorted(set(comp.tolist()))
    fold_of_comp = {g: int(rng.integers(0, 4)) for g in uniq}
    folds = np.array([fold_of_comp[g] for g in comp])
    for cam in set(cams_sim.tolist()):
        assert len(set(folds[cams_sim == cam].tolist())) == 1
    for k in set(keys_sim.tolist()):
        assert len(set(folds[keys_sim == k].tolist())) == 1


# ---------------------------------------------------------------------------
# 5. 同一 monitor-day 多图一致性 / 注入冲突
# ---------------------------------------------------------------------------


def test_same_monitor_day_consistency_and_conflict(tmp_path: Path) -> None:
    key_file = tmp_path / "hmac.key"
    load_or_create_hmac_key(key_file)
    vals = np.full((3, 18), 2.0, dtype=np.float32)
    vals[:2, 0] = np.nan
    masks = np.ones((3, 18), dtype=bool)
    masks[:2, 0] = False
    key = hmac_hex(load_or_create_hmac_key(key_file), "CC1|2015-01-02")
    records = [
        _make_record(0, timestamp="2015-01-02 08:00"),
        _make_record(1, timestamp="2015-01-02 10:00"),
        _make_record(2, camera_id="CC2", timestamp="2015-01-02 08:00"),
    ]
    ok = compute_weather_record_consistency(records, vals, masks, [key, key, "other"])
    assert ok["consistent"] and ok["conflicting_key_count"] == 0
    assert ok["shared_key_count"] == 1 and ok["max_images_per_key"] == 2

    # 注入冲突：同 key 第二张图某个数值不同
    bad_vals = vals.copy()
    bad_vals[1, 5] = 99.0
    bad = compute_weather_record_consistency(records, bad_vals, masks, [key, key, "other"])
    assert bad["has_conflicts"] and bad["conflicting_key_count"] == 1
    assert bad["conflicts"][0]["value_mismatch_cells_vs_first"] == 1

    # 注入 mask 冲突（仅改 mask 或同步改值使其数值不同）
    bad_masks = masks.copy()
    bad_masks[1, 5] = False
    bad2 = compute_weather_record_consistency(records, vals, bad_masks, [key, key, "other"])
    assert bad2["has_conflicts"] and bad2["conflicts"][0]["mask_mismatch_cells_vs_first"] == 1


# ---------------------------------------------------------------------------
# 6. 冻杯规则、越界清洗与 valid_mask 极性
# ---------------------------------------------------------------------------


def test_frozen_cup_and_out_of_range_cleaning_and_mask_polarity() -> None:
    raw = np.zeros((2, 27), dtype=np.float64)
    # 第 0 行：9 个风速全 0（冻杯），温度/湿度设为合法非零
    for j, name in enumerate(WEATHER_FEATURE_NAMES):
        if name.endswith("_temperature"):
            raw[0, j] = 3.5
        elif name.endswith("_humidity"):
            raw[0, j] = 85.0
        else:
            raw[0, j] = 0.0
    # 第 1 行：正常风 + 越界温湿度
    raw[1, :] = 1.0
    # day_before_avg_temperature (idx 0) 温度越界 99；humidity idx 1 = 0 越界；wind idx 2 = 80 越界
    raw[1, 0] = 99.0
    raw[1, 1] = 0.0
    raw[1, 2] = 80.0

    cleaned27, mask27 = clean_weather_values(raw, include_today=True)
    v18, m18 = extract_causal18(raw)
    v18_from_mask, m18_from_mask = extract_causal18(raw, mask27)
    np.testing.assert_allclose(v18, v18_from_mask, equal_nan=True)
    np.testing.assert_array_equal(m18, m18_from_mask)

    # 6 个因果风速全为 NaN 且 valid_mask False
    wind_positions = [j for j, n in enumerate(CAUSAL18_FEATURE_NAMES) if n.endswith("windspeed")]
    assert len(wind_positions) == 6
    assert np.isnan(v18[0, wind_positions]).all()
    assert (~m18[0, wind_positions]).all()
    # 温度/湿度保留
    non_wind = [j for j in range(18) if j not in wind_positions]
    assert np.isfinite(v18[0, non_wind]).all()
    assert m18[0, non_wind].all()

    # 越界列被屏蔽，其它正常列保留
    assert np.isnan(v18[1, 0]) and not m18[1, 0]  # temp 99
    assert np.isnan(v18[1, 1]) and not m18[1, 1]  # hum 0
    assert np.isnan(v18[1, 2]) and not m18[1, 2]  # wind 80
    # valid_mask=True 当且仅当值为有限数
    assert np.array_equal(m18, np.isfinite(v18))
    assert np.array_equal(mask27, np.isfinite(cleaned27))
    # caller 提供的更严格 mask 会进一步屏蔽
    strict_mask = np.ones_like(mask27)
    strict_mask[0, 0] = False
    v_strict, m_strict = extract_causal18(raw, strict_mask)
    assert not m_strict[0, 0] and np.isnan(v_strict[0, 0])

    # values18 与 valid_mask18 的第 j 个位置严格对应 CAUSAL18_CSV_COLUMNS[j]
    unique_row = np.zeros(27, dtype=np.float64) + 10.0
    # 给每个变量设不同合法常量避免冻杯干扰（风非全零）
    for j in range(27):
        unique_row[j] = float(j + 1)
    vv, mm = extract_causal18(unique_row[None, :])
    for j in range(18):
        col = CAUSAL18_CSV_COLUMNS[j]
        k27 = WEATHER_CSV_COLUMNS.index(col)
        assert mm[0, j] and float(vv[0, j]) == float(unique_row[k27])


# ---------------------------------------------------------------------------
# 7. Fold-only preprocessing（scaler 不受 held-out 极端值影响）+ roundtrip
# ---------------------------------------------------------------------------


def test_causal_weather_scaler_fold_only_and_roundtrip() -> None:
    rng = np.random.default_rng(7)
    vals_a = rng.normal(loc=5.0, scale=2.0, size=(50, 18)).astype(np.float32)
    mask_a = np.ones((50, 18), dtype=bool)
    vals_a[0, 0] = np.nan
    mask_a[0, 0] = False

    scaler_a = CausalWeatherScaler().fit(vals_a, mask_a)
    params_before = (scaler_a.median.copy(), scaler_a.lower.copy(), scaler_a.scale.copy())

    # 在 held-out B 放入极端值并转换：A 的拟合参数不变，B 被截尾到 A 的边界
    vals_b = np.full((10, 18), 1e6, dtype=np.float32)
    mask_b = np.ones((10, 18), dtype=bool)
    out_b = scaler_a.transform(vals_b, mask_b)
    np.testing.assert_allclose(out_b, scaler_a.transform(vals_b, np.ones_like(mask_b)))
    np.testing.assert_array_equal(scaler_a.median, params_before[0])
    np.testing.assert_array_equal(scaler_a.lower, params_before[1])
    np.testing.assert_array_equal(scaler_a.scale, params_before[2])

    # 反序列化 roundtrip 完全一致
    restored = CausalWeatherScaler.from_dict(json.loads(json.dumps(scaler_a.to_dict())))
    np.testing.assert_allclose(restored.transform(vals_b, mask_b), out_b, atol=1e-6)
    assert restored.feature_names == CAUSAL18_FEATURE_NAMES
    # 全部无效的列 median=0, scale=1
    empty_scaler = CausalWeatherScaler().fit(np.full((4, 18), np.nan), np.zeros((4, 18), bool))
    assert np.all(empty_scaler.median == 0.0) and np.all(empty_scaler.scale == 1.0)


# ---------------------------------------------------------------------------
# 8. W2 融合模型：全缺失硬回退、梯度与 autocast、不需要形态标签
# ---------------------------------------------------------------------------


def test_weather_mlp_and_fusion_modes_shapes() -> None:
    torch.manual_seed(0)
    mlp = WeatherMLP(in_dim=36, hidden=32, dropout=0.0, n_classes=4)
    assert mlp(torch.randn(5, 36)).shape == (5, 4)
    b = 6
    for mode in ("concat", "residual", "gated_residual", "weather_only"):
        model = WeatherFusionModel(mode=mode, visual_dim=16, weather_hidden=16, dropout=0.0)
        vl = torch.randn(b, 4)
        vf = torch.randn(b, 16)
        wv = torch.randn(b, 18)
        vm = torch.ones(b, 18, dtype=torch.bool)
        out = model(vl, vf, wv, vm)
        assert out.shape == (b, 4)


def test_gated_residual_all_missing_hard_fallback_exact() -> None:
    torch.manual_seed(123)
    model = WeatherFusionModel(mode="gated_residual", visual_dim=32, weather_hidden=32, dropout=0.2)
    # 训练模式（带 dropout）与 eval 模式都必须严格回退
    for training in (False, True):
        model.train(training)
        # 非零化 residual 权重，确保测试不是因全零初始化而虚假通过
        with torch.no_grad():
            last = model.residual_mlp.net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, mean=0.0, std=1.0)
            nn.init.normal_(last.bias, mean=0.0, std=1.0)
            # 给门控层偏置一个正偏，证明没有 has_valid 硬约束就会打开
            gate_last = model.gate_net[-1]
            assert isinstance(gate_last, nn.Linear)
            nn.init.constant_(gate_last.bias, 5.0)

        for _ in range(100):
            visual_logits = torch.randn(4, 4) * 10.0
            visual_feat = torch.randn(4, 32)
            extreme_w = torch.randn(4, 18) * 1e4
            all_false_mask = torch.zeros(4, 18, dtype=torch.bool)
            out = model(visual_logits, visual_feat, extreme_w, all_false_mask)
            assert torch.max(torch.abs(out - visual_logits)).item() == 0.0
            assert model.last_gate is not None
            assert torch.all(model.last_gate == 0.0)

        # 部分有效（哪怕只有 1 个 True）时不强制归零，证明硬约束针对全缺失
        partial_mask = torch.zeros(4, 18, dtype=torch.bool)
        partial_mask[:, 3] = True
        out_partial = model(torch.randn(4, 4), torch.randn(4, 32), torch.randn(4, 18), partial_mask)
        assert out_partial.shape == (4, 4)


def test_fusion_gradients_and_autocast_without_metadata() -> None:
    torch.manual_seed(1)
    for mode in ("concat", "residual", "gated_residual", "weather_only"):
        model = WeatherFusionModel(mode=mode, visual_dim=32, weather_hidden=16, dropout=0.0)
        # 使 residual 层非零以便观测上游梯度
        if mode in ("residual", "gated_residual"):
            with torch.no_grad():
                last = model.residual_mlp.net[-1]
                assert isinstance(last, nn.Linear)
                nn.init.normal_(last.weight, std=0.1)
        vl = torch.randn(8, 4)
        vf = torch.randn(8, 32)  # 不需要 requires_grad（模拟冻结视觉分支）
        wv = torch.randn(8, 18, requires_grad=True)
        vm = torch.rand(8, 18) > 0.3

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = model(vl, vf, wv, vm)
            assert logits.shape == (8, 4)
        # 在 autocast 外用 float32 反向传播验证气象分支参数梯度
        out = model(vl, vf, wv, vm)
        loss = out.float().square().mean()
        loss.backward()
        assert wv.grad is not None and torch.isfinite(wv.grad).all()
        has_param_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for n, p in model.named_parameters()
            if "residual_mlp" in n or "joint_mlp" in n or "weather_mlp" in n or "gate_net" in n
        )
        assert has_param_grad, f"{mode} 的气象分支参数未收到梯度"


# ---------------------------------------------------------------------------
# 9. W1 配置、OOF 指标、W3 分层与捷径诊断（小规模合成测试）
# ---------------------------------------------------------------------------


def test_w1_configs_and_metrics_and_strata() -> None:
    rng = np.random.default_rng(11)
    n_tr, n_va = 160, 40
    vals_tr = rng.normal(size=(n_tr, 18)).astype(np.float32)
    mask_tr = rng.random((n_tr, 18)) > 0.25
    vals_tr[~mask_tr] = np.nan
    vals_va = rng.normal(size=(n_va, 18)).astype(np.float32)
    mask_va = rng.random((n_va, 18)) > 0.25
    vals_va[~mask_va] = np.nan
    y_tr = (vals_tr[:, 0] > 0).astype(np.int64)
    y_tr[y_tr == 0] = rng.integers(1, 4, size=int((y_tr == 0).sum()))
    y_va = rng.integers(0, 4, size=n_va)

    fit_idx = np.arange(0, 120)
    es_idx = np.arange(120, n_tr)
    out = run_w1_xgboost_configs(
        vals_tr,
        mask_tr,
        y_tr,
        vals_va,
        mask_va,
        fit_idx,
        es_idx,
        y_val=y_va,
        cameras_val=[f"c{i % 5}" for i in range(n_va)],
        seed=3,
        n_estimators=20,
        early_stopping_rounds=5,
    )
    assert set(out) == {"W1-A", "W1-B", "W1-C", "W1-D", "W1-E"}
    dims = {"W1-A": 18, "W1-B": 36, "W1-C": 24, "W1-D": 18}
    for cfg, d in dims.items():
        assert out[cfg]["feature_dim"] == d
        assert len(out[cfg]["input_features"]) == d
        assert all("today" not in f.lower() for f in out[cfg]["input_features"])
    # W1-D 固定 valid_mask 极性 1.0=有效
    assert "1.0 = valid" in out["W1-D"]["mask_polarity"]

    m = weather_oof_metrics(y_va, out["W1-B"]["y_pred"], [f"c{i % 5}" for i in range(n_va)])
    for key in (
        "macro_f1",
        "accuracy",
        "per_class",
        "camera_macro_f1",
        "worst_camera_macro_f1",
        "worst_camera_hash",
        "worst_camera_sample_count",
        "confusion_matrix",
    ):
        assert key in m
    assert len(m["confusion_matrix"]) == 4

    # W3 分层固定边界
    vmask = np.ones((5, 18), dtype=bool)
    vmask[1, :2] = False  # 2 missing -> low_missing
    vmask[2, :5] = False  # 5 missing -> moderate_missing
    vmask[3, :10] = False  # 10 missing -> high_missing
    vmask[4] = True
    w_cols = [j for j, n in enumerate(CAUSAL18_FEATURE_NAMES) if n.endswith("windspeed")]
    vmask[4, w_cols] = False  # 6 missing -> moderate_missing, wind_all_missing=True
    s = w3_missingness_strata(vmask)
    assert s["strata"] == [
        "complete",
        "low_missing",
        "moderate_missing",
        "high_missing",
        "moderate_missing",
    ]
    assert s["wind_all_missing"].tolist() == [False, False, False, False, True]

    diag = mask_shortcut_diagnostics(
        vals_tr, mask_tr, y_tr, [f"cam{i % 4}" for i in range(n_tr)], ["b0", "b1"] * (n_tr // 2)
    )
    assert "mean_mi_mask_bit_with_class_nats" in diag
    assert "camera_predictability_from_mask" in diag


# ---------------------------------------------------------------------------
# 10. 真实数据 join（CSV + met manifest）与极性实证
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_CSV.is_file() or not MANIFEST_MET.is_file(),
    reason="本地 SCUT 气象 CSV 或气象清单不存在",
)
def test_real_join_weather_polarity_and_consistency(tmp_path: Path) -> None:
    records = [
        ManifestRecord(**json.loads(line))
        for line in MANIFEST_MET.read_text(encoding="utf-8").splitlines()[:150]
    ]
    key_file = tmp_path / "hmac.key"
    res = join_weather_to_records(records, csv_path=REAL_CSV, key_path=key_file)
    rep = res.report
    assert rep["include_today"] is False
    assert rep["matched_count"] == len(records)
    assert rep["join_coverage"] == 1.0
    assert rep["camera_mapping_status"] == "1:1"
    assert rep["mask_polarity_consistent"] is True
    assert rep["csv_manifest_causal18_value_mismatches"] == 0
    assert rep["causal_features_valid"] is True
    assert rep["csv_col_count"] == 44
    assert res.values18.shape == (len(records), 18)
    assert res.valid_mask18.shape == (len(records), 18)
    assert np.array_equal(np.isfinite(res.values18), res.valid_mask18)
    assert all(len(h) == 64 for h in res.weather_key_hmacs)
    # 报告中不含明文 monitorId|date
    assert "CC0024|" not in json.dumps(rep, ensure_ascii=False)

    cons = compute_weather_record_consistency(
        records, res.values18, res.valid_mask18, res.weather_key_hmacs
    )
    assert cons["consistent"] is True
    assert "Today" not in json.dumps(rep["feature_names"])


@pytest.mark.skipif(not REAL_CSV.is_file(), reason="本地 SCUT 气象 CSV 不存在")
def test_join_mismatch_statuses(tmp_path: Path) -> None:
    # 用前 3 行构造：第 0 行正常匹配，第 1 行 camera 不符，第 2 行 timestamp 不符，第 3 行无 CSV
    with REAL_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))[:3]
    recs = []
    for i, r in enumerate(rows[:2]):
        recs.append(
            _make_record(
                i,
                camera_id=r["monitorId"] if i == 0 else "WRONG_CAM",
                timestamp=r["Image_Time"],
                image_name=r["Image_Name"],
            )
        )
        # path 对齐 Year/Image_Name.jpg（第 1 个样本改为 CSV 对应路径）
        recs[i].path = f"{int(float(r['Year']))}/{r['Image_Name']}.jpg"
    r3 = rows[2]
    bad_ts = _make_record(
        2, camera_id=r3["monitorId"], timestamp="2019-05-01 00:00", image_name=r3["Image_Name"]
    )
    bad_ts.path = f"{int(float(r3['Year']))}/{r3['Image_Name']}.jpg"
    recs.append(bad_ts)
    recs.append(_make_record(99, image_name="NON_EXISTENT_IMAGE"))

    res = join_weather_to_records(recs, csv_path=REAL_CSV, key_path=tmp_path / "k.key")
    assert res.match_status == ["matched", "camera_mismatch", "timestamp_mismatch", "unmatched_key"]
    assert res.report["match_status_counts"]["matched"] == 1
    assert not res.valid_mask18[1:].any()
    assert np.isnan(res.values18[1:]).all()
    assert TODAY_FEATURE_INDICES == (6, 7, 8, 15, 16, 17, 24, 25, 26)
