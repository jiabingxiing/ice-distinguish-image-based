"""覆冰类型 GPU 能力层单测：Patch Token 接口、设备流、AMP 策略与缓存 meta 校验。

不依赖 CUDA：所有 GPU 专用断言在无卡时自动跳过，但**设备解析、AMP 回退与 meta
完整性校验必须在任何机器上都能跑**，否则 CI 上等于没有保护。
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
from grid_ice_vision.training.ice_type import gpu_extractor as gx

CUDA = torch.cuda.is_available()


# --------------------------------------------------------------- 设备与精度解析
def test_normalize_device_variants() -> None:
    assert gx.normalize_device("cpu") == "cpu"
    assert gx.normalize_device("CUDA:3") == "cuda:3"
    assert gx.normalize_device("gpu") == "cuda"
    assert gx.normalize_device("auto") in ("cpu", "cuda")
    with pytest.raises(ValueError):
        gx.normalize_device("tpu")


def test_normalize_precision_accepts_legacy_bools() -> None:
    assert gx.normalize_precision(True) == "auto"
    assert gx.normalize_precision(False) == "off"
    assert gx.normalize_precision("bf16") == "bf16"
    assert gx.normalize_precision("fp32") == "fp32"
    with pytest.raises(ValueError):
        gx.normalize_precision("int8")


def test_device_config_validation() -> None:
    cfg = gx.DeviceConfig(device="cpu", batch_size=4, num_workers=0)
    cfg.validate()
    with pytest.raises(ValueError):
        gx.DeviceConfig(device="cpu", batch_size=0).validate()
    with pytest.raises(ValueError):
        gx.DeviceConfig(device="cpu", num_workers=0, persistent_workers=True).validate()
    with pytest.raises(ValueError):
        gx.DeviceConfig(device="cpu", num_workers=0, prefetch_factor=4).validate()
    if not CUDA:
        with pytest.raises(RuntimeError):
            gx.DeviceConfig(device="cuda:0").validate()


def test_device_config_from_config_prefers_training_block() -> None:
    cfg = {
        "device": "cpu",
        "training": {
            "device": "cuda:3",
            "precision": "bf16",
            "batch_size": 64,
            "num_workers": 8,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 4,
        },
    }
    d = gx.DeviceConfig.from_config(cfg)
    assert d.device == "cuda:3"
    assert d.precision == "bf16"
    assert d.batch_size == 64
    assert d.num_workers == 8
    assert d.pin_memory and d.persistent_workers and d.prefetch_factor == 4


def test_build_amp_policy_cpu_is_explicit_about_bf16() -> None:
    """CPU 上 bf16 是否可用取决于硬件；无论哪种结果，理由必须写清楚。"""
    from grid_ice_vision.training.engine import cpu_bf16_available

    p = gx.build_amp_policy("bf16", "cpu")
    assert p.reason, "AMP 策略必须给出理由（计划 §4.2 要求 precision 选择可审计）"
    if cpu_bf16_available():
        assert p.enabled is True and p.dtype == torch.bfloat16
        assert p.use_scaler is False
    else:
        assert p.enabled is False, "无 bf16 能力时必须显式回退 fp32，不能假装用了 bf16"
    # fp16 在 CPU 上永远不可用
    assert gx.build_amp_policy("fp16", "cpu").enabled is False


@pytest.mark.skipif(not CUDA, reason="需要 CUDA")
def test_build_amp_policy_cuda_bf16_supported() -> None:
    if not torch.cuda.is_bf16_supported():
        pytest.skip("该 GPU 不支持 bf16")
    p = gx.build_amp_policy("bf16", "cuda:0")
    assert p.enabled is True
    assert p.dtype == torch.bfloat16
    assert p.use_scaler is False, "bf16 不需要 GradScaler"
    off = gx.build_amp_policy("off", "cuda:0")
    assert off.enabled is False


# --------------------------------------------------------------- Patch Token 接口
def _tiny_vit() -> IceTypeBackbone:
    return IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)


def test_forward_tokens_shapes_and_grid() -> None:
    bb = _tiny_vit()
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        prefix, patch = bb.forward_tokens(x)
    # 64/16 = 4 → 16 个 patch；ViT 只有 1 个 prefix token（CLS）
    assert prefix.shape == (2, 1, 192)
    assert patch is not None
    assert patch.shape == (2, 16, 192)

    grid, (gh, gw) = bb.forward_patch_grid(x)
    assert (gh, gw) == (4, 4)
    assert grid.shape == (2, 192, 4, 4)
    # 网格必须与展平序列逐位置对应（打乱会破坏空间语义）
    assert torch.allclose(grid.flatten(2).transpose(1, 2), patch)


def test_forward_tokens_matches_forward_single_cls() -> None:
    bb = _tiny_vit()
    x = torch.randn(3, 3, 64, 64)
    with torch.inference_mode():
        prefix, _ = bb.forward_tokens(x)
        pooled = bb.forward_single(x)
    assert torch.allclose(prefix[:, 0], pooled)


def test_forward_tokens_token_mean_matches() -> None:
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="token_mean", image_size=64)
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        _, patch = bb.forward_tokens(x)
        pooled = bb.forward_single(x)
    assert patch is not None
    assert torch.allclose(patch.mean(dim=1), pooled)


def test_forward_tokens_cnn_degrades_to_pooled() -> None:
    """CNN 骨干没有 patch token：必须降级为池化特征 + None，而不是报错或造假。"""
    bb = IceTypeBackbone("mobilenetv3_small_100", pretrained=False, pool="gap")
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        prefix, patch = bb.forward_tokens(x)
        pooled = bb.forward_single(x)
    assert patch is None
    assert prefix.shape == (2, 1, 576)
    assert torch.allclose(prefix[:, 0], pooled)


def test_forward_patch_grid_cnn_falls_back_to_feature_map() -> None:
    bb = IceTypeBackbone("mobilenetv3_small_100", pretrained=False, pool="gap")
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        fmap, (h, w) = bb.forward_patch_grid(x)
    assert fmap.shape == (2, 576, h, w)
    assert h > 1 and w > 1


def test_forward_patch_grid_rejects_non_square_tokens() -> None:
    """非完全平方的 token 数无法还原二维网格，必须报错而不是猜一个形状。"""
    bb = _tiny_vit()

    class _Weird(torch.nn.Module):
        pass

    original = bb.body.forward_features

    def fake(x: torch.Tensor) -> torch.Tensor:
        # 15 个 patch：不是完全平方
        return torch.randn(x.shape[0], 16, 192)

    bb.body.forward_features = fake  # type: ignore[method-assign]
    try:
        with pytest.raises(ValueError, match="完全平方"):
            bb.forward_patch_grid(torch.randn(1, 3, 64, 64))
    finally:
        bb.body.forward_features = original  # type: ignore[method-assign]


def test_legacy_pooling_api_unchanged() -> None:
    """旧接口（forward_single / forward_dual / forward）行为必须完全不变。"""
    bb = _tiny_vit()
    x = torch.randn(2, 3, 64, 64)
    roi = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        single = bb.forward_single(x)
        dual = bb.forward_dual(x, roi)
        plain = bb.forward(x)
        with_roi = bb.forward(x, roi)
    assert single.shape == (2, 192)
    assert dual.shape == (2, 384)
    assert torch.allclose(plain, single)
    assert torch.allclose(with_roi, dual)


# --------------------------------------------------------------- 预处理一致性
def test_check_transform_consistency_reports_gap() -> None:
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    res = gx.check_transform_consistency(bb, 64)
    assert "matches_imagenet" in res
    assert set(res["used"]) == {"mean", "std", "input_size"}
    assert isinstance(res["note"], str)


def test_environment_fingerprint_has_versions() -> None:
    env = gx.environment_fingerprint()
    for key in ("python", "torch", "timm", "torch_cuda", "cuda_available", "platform"):
        assert key in env


# --------------------------------------------------------------- 缓存 meta
def test_build_cache_meta_contains_required_fields() -> None:
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    meta = gx.build_cache_meta(
        backbone=bb,
        extra={"split": "train", "manifest_sha256": "deadbeef", "backbone": "vit_tiny_patch16_224"},
        precision="bf16",
        device="cpu",
        image_size=64,
        output_tokens=True,
    )
    for key in (
        "cache_schema",
        "precision",
        "device",
        "image_size",
        "output_tokens",
        "env",
        "transform",
        "backbone_detail",
    ):
        assert key in meta, f"缓存 meta 缺少 {key}"
    assert meta["cache_schema"] == gx.CACHE_SCHEMA_VERSION
    assert meta["backbone_detail"]["pool"] == "cls"
    assert meta["backbone_detail"]["patch_size"] == [16, 16]
    assert gx.cache_meta_problems(meta) == []


def test_cache_meta_problems_detects_gaps() -> None:
    problems = gx.cache_meta_problems({})
    assert any("cache_schema" in p for p in problems)
    assert any("manifest_sha256" in p for p in problems)


def test_build_cache_meta_without_backbone_for_classical() -> None:
    meta = gx.build_cache_meta(
        backbone=None,
        extra={"manifest_sha256": "abc", "backbone": None},
        precision="fp32",
        device="cpu",
        image_size=224,
        output_tokens=False,
    )
    assert "backbone_detail" not in meta
    assert gx.cache_meta_problems(meta) == []


def test_json_safe_keeps_unicode() -> None:
    s = gx.json_safe(name="雨凇")
    assert "雨凇" in s
    assert json.loads(s)["name"] == "雨凇"


# --------------------------------------------------------------- GPU 抽取路径
@pytest.mark.skipif(not CUDA, reason="需要 CUDA")
def test_gpu_extract_matches_cpu_extract(tmp_path) -> None:
    """同一骨干、同一批图，GPU 与 CPU 抽取的特征必须在数值容差内一致。"""
    import cv2

    from grid_ice_vision.data.manifest import ManifestRecord

    root = tmp_path / "imgs"
    root.mkdir()
    recs: list[ManifestRecord] = []
    rng = np.random.default_rng(0)
    for i in range(4):
        img = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        rel = f"img_{i}.png"
        cv2.imwrite(str(root / rel), img)
        recs.append(
            ManifestRecord(
                image_id=f"img_{i}",
                path=rel,
                split="train",
                sha256="",
                timestamp="2020-01-01T00:00:00",
                labels={"ice_type": ["glaze", "rime", "wet_snow", "mixed"][i]},
                site_id="s1",
                camera_id="c1",
                weather_event_id="e1",
                width=96,
                height=96,
            )
        )

    def build() -> IceTypeBackbone:
        return IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)

    bb_cpu = build()
    out_cpu = gx.extract_split_features_gpu(
        recs,
        root=root,
        backbone=bb_cpu,
        image_size=64,
        roi_size=64,
        view_mode="full",
        dcfg=gx.DeviceConfig(device="cpu", precision="off", batch_size=2),
    )

    bb_gpu = build()
    bb_gpu.load_state_dict(bb_cpu.state_dict())
    out_gpu = gx.extract_split_features_gpu(
        recs,
        root=root,
        backbone=bb_gpu,
        image_size=64,
        roi_size=64,
        view_mode="full",
        dcfg=gx.DeviceConfig(device="cuda:0", precision="fp32", batch_size=2),
    )

    assert out_cpu["X_full"].shape == out_gpu["X_full"].shape
    assert list(out_cpu["image_ids"]) == list(out_gpu["image_ids"])
    assert np.allclose(out_cpu["X_full"], out_gpu["X_full"], atol=1e-3, rtol=1e-3)
    assert np.allclose(out_cpu["quality_scores"], out_gpu["quality_scores"], atol=1e-6)
    assert out_gpu["device_stats"]["device"] == "cuda:0"
    assert out_gpu["device_stats"]["peak_vram_MB"] >= 0.0


def test_cpu_extract_records_device_stats() -> None:
    """无卡也要能正常抽取，并如实记录 device（不允许假装在 GPU 上跑过）。"""
    import cv2

    from grid_ice_vision.data.manifest import ManifestRecord

    tmp = pytest.importorskip("tempfile").mkdtemp()
    from pathlib import Path

    root = Path(tmp)
    rng = np.random.default_rng(1)
    recs: list[ManifestRecord] = []
    for i in range(3):
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        rel = f"a_{i}.png"
        cv2.imwrite(str(root / rel), img)
        recs.append(
            ManifestRecord(
                image_id=f"a_{i}",
                path=rel,
                split="train",
                sha256="",
                timestamp="2020-01-01T00:00:00",
                labels={"ice_type": "rime"},
                site_id="s",
                camera_id="c",
                weather_event_id="e",
                width=64,
                height=64,
            )
        )
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    out = gx.extract_split_features_gpu(
        recs,
        root=root,
        backbone=bb,
        image_size=64,
        roi_size=64,
        dcfg=gx.DeviceConfig(device="cpu", precision="off", batch_size=2),
        output_tokens=True,
    )
    assert out["X_full"].shape == (3, 192)
    assert out["device_stats"]["device"] == "cpu"
    assert out["device_stats"]["amp_enabled"] is False
    assert out["device_stats"]["n_patch_tokens"] == 16


@pytest.mark.skipif(not CUDA, reason="需要 CUDA")
def test_smoke_test_reports_gradients_and_vram() -> None:
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    res = gx.smoke_test(bb, device="cuda:0", precision="bf16", image_size=64, batch_size=4)
    assert res["ok"] is True
    assert np.isfinite(res["loss"])
    assert res["peak_vram_MB"] > 0
    assert res["n_head_params"] > 0


def test_augment_views_mark_view_index_and_never_pollute_splits(tmp_path) -> None:
    """增强视图必须复用 image_id 并标记 view_index>0；不得改变独立样本数语义。"""
    import cv2

    from grid_ice_vision.data.manifest import ManifestRecord

    root = tmp_path / "imgs"
    root.mkdir()
    rng = np.random.default_rng(4)
    recs: list[ManifestRecord] = []
    for i in range(4):
        img = rng.integers(30, 220, size=(72, 72, 3), dtype=np.uint8)
        rel = f"v_{i}.png"
        cv2.imwrite(str(root / rel), img)
        recs.append(
            ManifestRecord(
                image_id=f"v_{i}",
                path=rel,
                split="train",
                sha256="",
                timestamp="2020-01-01T00:00:00",
                labels={"ice_type": ["glaze", "rime", "wet_snow", "mixed"][i]},
                site_id="s",
                camera_id="c",
                weather_event_id="e",
                width=72,
                height=72,
            )
        )
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    base = gx.extract_split_features_gpu(
        recs,
        root=root,
        backbone=bb,
        image_size=64,
        roi_size=64,
        dcfg=gx.DeviceConfig(device="cpu", precision="off", batch_size=2),
    )
    assert base["view_index"].tolist() == [0, 0, 0, 0]

    aug = gx.extract_split_features_gpu(
        recs,
        root=root,
        backbone=bb,
        image_size=64,
        roi_size=64,
        dcfg=gx.DeviceConfig(device="cpu", precision="off", batch_size=2),
        augment_group="A2",
        augment_views=2,
        augment_seed=42,
    )
    # 4 张 × (1 原图 + 2 视图) = 12 行
    assert aug["X_full"].shape[0] == 12
    assert aug["view_index"].tolist() == [0] * 4 + [1] * 4 + [2] * 4
    # image_id 是重复的：这正是「不是新样本」的证据
    ids = [str(v) for v in aug["image_ids"].tolist()]
    assert ids[:4] == ids[4:8] == ids[8:12]
    assert len(set(ids)) == 4
    # 标签与质量分随原图复制
    assert aug["y"].tolist()[:4] == aug["y"].tolist()[4:8]
    assert np.allclose(aug["quality_scores"][:4], aug["quality_scores"][4:8])


def test_augment_views_none_when_group_a0(tmp_path) -> None:
    """A0 组不得产生任何额外视图。"""
    import cv2

    from grid_ice_vision.data.manifest import ManifestRecord

    root = tmp_path / "imgs2"
    root.mkdir()
    img = np.random.default_rng(5).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "a.png"), img)
    rec = ManifestRecord(
        image_id="a",
        path="a.png",
        split="train",
        sha256="",
        timestamp="2020-01-01T00:00:00",
        labels={"ice_type": "rime"},
        site_id="s",
        camera_id="c",
        weather_event_id="e",
    )
    bb = IceTypeBackbone("vit_tiny_patch16_224", pretrained=False, pool="cls", image_size=64)
    out = gx.extract_split_features_gpu(
        [rec],
        root=root,
        backbone=bb,
        image_size=64,
        roi_size=64,
        dcfg=gx.DeviceConfig(device="cpu", precision="off", batch_size=1),
        augment_group="A0",
        augment_views=3,
    )
    assert out["X_full"].shape[0] == 1
    assert out["view_index"].tolist() == [0]
