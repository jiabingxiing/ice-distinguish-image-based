"""命令行入口（`giv`）。

命令只做装配：读配置 → 建数据/模型 → 调对应模块。不含算法逻辑。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from grid_ice_vision.common.config import config_hash, get, load_config
from grid_ice_vision.common.logging import get_logger

app = typer.Typer(no_args_is_help=True, help="Grid ice vision CLI")
console = Console()
log = get_logger("cli")


def _cfg(path: str) -> dict[str, Any]:
    cfg = load_config(path)
    log.info("配置 %s（hash=%s）", path, config_hash(cfg)[:12])
    return cfg


def _loader(dataset: Any, batch: int, workers: int, shuffle: bool, collate: Any) -> Any:
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate,
        # Windows 下 spawn 每轮重启进程代价高；workers>0 时常驻
        persistent_workers=workers > 0,
    )


def _build_loaders(cfg: dict[str, Any], task: str, eval_split: str = "val") -> tuple[Any, Any, Any]:
    """构建 (train_loader, eval_loader, dataset_module)。

    `eval_split` 让 `evaluate --split test` 真正取 test 集；早前实现忽略了这个参数，
    评估的是 val，只是把 "test" 写进了输出 JSON。
    """
    from grid_ice_vision.data.datasets import detection as det_ds
    from grid_ice_vision.data.datasets import segmentation as seg_ds
    from grid_ice_vision.data.datasets import weather as wx_ds
    from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest

    records = load_manifest(get(cfg, "data.manifest"))
    if task == "seg":
        _validate_sampler_scenes(cfg, records)
    try:
        assert_no_leakage(records)
    except AssertionError as exc:
        raise typer.BadParameter(f"manifest 分组泄漏：{exc}") from exc

    root = get(cfg, "data.root", "data/processed")
    size = int(get(cfg, "data.size", 384))
    bs = int(get(cfg, "train.batch", 4))
    nw = int(get(cfg, "data.num_workers", 0))
    tr = [r for r in records if r.split == "train"]
    ev = [r for r in records if r.split == eval_split]
    if not ev:
        raise typer.BadParameter(
            f"split={eval_split!r} 为空（共 {len(records)} 条，"
            f"分布 {sorted({r.split for r in records})}）"
        )

    if task == "precip":
        return (
            _loader(wx_ds.WeatherDataset(tr, root, size, True), bs, nw, True, wx_ds.collate),
            _loader(wx_ds.WeatherDataset(ev, root, size, False), bs, nw, False, wx_ds.collate),
            wx_ds,
        )
    if task == "seg":
        from grid_ice_vision.training.engine import build_train_loader

        tr_records = [r for r in records if r.split == "train"]
        _validate_sampler_scenes(cfg, tr_records)
        seg_train = seg_ds.SegmentationDataset(tr_records, root, size, True)
        return (
            build_train_loader(
                tr_records,
                seg_train,
                cfg,
                batch_size=bs,
                num_workers=nw,
                collate_fn=seg_ds.collate,
            ),
            _loader(
                seg_ds.SegmentationDataset(ev, root, size, False), bs, nw, False, seg_ds.collate
            ),
            seg_ds,
        )
    if task == "detector":
        coco = get(cfg, "data.coco")
        min_ratio = float(get(cfg, "data.min_annotated_ratio", 0.5))
        return (
            _loader(
                det_ds.DetectionDataset(tr, root, coco, size, True, min_annotated_ratio=min_ratio),
                bs,
                nw,
                True,
                det_ds.collate,
            ),
            _loader(
                det_ds.DetectionDataset(ev, root, coco, size, False, min_annotated_ratio=min_ratio),
                bs,
                nw,
                False,
                det_ds.collate,
            ),
            det_ds,
        )
    raise typer.BadParameter(f"未知任务: {task}")


def _validate_sampler_scenes(cfg: dict[str, Any], records: list[Any] | None = None) -> None:
    """拒绝为训练集中未配置的场景静默使用默认权重。"""
    if records is None:
        from grid_ice_vision.data.manifest import load_manifest

        records = load_manifest(get(cfg, "data.manifest"))
    train_cfg = cfg.get("train")
    if not isinstance(train_cfg, Mapping):
        train_cfg = {}
    sampler_cfg = train_cfg.get("sampler")
    if sampler_cfg is None:
        training_cfg = cfg.get("training")
        sampler_cfg = training_cfg.get("sampler") if isinstance(training_cfg, Mapping) else None
    if not isinstance(sampler_cfg, Mapping) or sampler_cfg.get("enabled") is not True:
        return
    scenes = {r.scene_group for r in records if r.split == "train"}
    raw_weights = sampler_cfg.get("weights")
    if not isinstance(raw_weights, Mapping):
        raise typer.BadParameter("train.sampler.weights 必须是场景权重映射")
    missing = scenes - {str(scene) for scene in raw_weights}
    if missing:
        raise typer.BadParameter(
            f"train.sampler.weights 缺少 {len(missing)} 个训练集场景；拒绝静默使用权重 1"
        )


@app.command()
def train(
    task: str = typer.Argument(..., help="precip | seg | detector | ice_type"),
    config: str = typer.Option(..., "--config"),
    stage: str = typer.Option(
        "p2_frozen", "--stage", help="ice_type 阶段：p1_classical | p2_frozen | p3_finetune"
    ),
) -> None:
    """训练单个任务。"""
    from grid_ice_vision.common.config import configure_hf_mirror, configure_torch_cache

    cfg = _cfg(config)
    configure_hf_mirror(str(get(cfg, "hf_endpoint", "https://hf-mirror.com")))
    configure_torch_cache()

    if task == "ice_type":
        from pathlib import Path

        from grid_ice_vision.common import paths
        from grid_ice_vision.training.ice_type.trainer import run_training

        data_cfg = cfg.get("data", {})
        if stage == "p3_finetune":
            from grid_ice_vision.data.manifest import load_manifest

            protocol = str(data_cfg.get("protocol", "monitor_holdout"))
            manifest_key = "temporal_manifest" if protocol == "temporal_holdout" else "manifest"
            manifest_path = Path(
                str(data_cfg.get(manifest_key, "data/manifests/scut_ice_type_v1.jsonl"))
            )
            if not manifest_path.is_absolute():
                manifest_path = paths.PROJ / manifest_path
            _validate_sampler_scenes(cfg, load_manifest(str(manifest_path)))
        res = run_training(cfg, stage=stage)  # type: ignore[arg-type]
        console.print_json(json.dumps(res, ensure_ascii=False))
        return

    from grid_ice_vision.features.detection.model import DetectionNet
    from grid_ice_vision.features.ice.model import UNetLite
    from grid_ice_vision.features.precipitation.model import PrecipitationNet
    from grid_ice_vision.training.engine import TrainConfig, fit
    from grid_ice_vision.training.steps import det_step, make_seg_step, precip_step

    train_loader, val_loader, _ = _build_loaders(cfg, task)
    backbone = str(get(cfg, "model.backbone", "mobilenetv4_conv_small"))
    pretrained = bool(get(cfg, "model.pretrained", False))
    try:
        if task == "precip":
            model: Any = PrecipitationNet(
                backbone, pretrained, use_film=bool(get(cfg, "model.precip.use_film", True))
            )
            step: Any = precip_step
            monitor, mode = "macro_f1_micro", "max"
        elif task == "seg":
            model = UNetLite(
                backbone,
                pretrained,
                decoder_channels=int(get(cfg, "model.seg.decoder_channels", 64)),
                use_casp=bool(get(cfg, "model.seg.use_casp", False)),
            )
            raw_ign = get(cfg, "loss.ignore_index", None)
            step = make_seg_step(
                ignore_index=int(raw_ign) if raw_ign is not None else None,
                lambda_dice=float(get(cfg, "loss.lambda_dice", 1.0)),
                lambda_focal=float(get(cfg, "loss.lambda_focal", 1.0)),
                lambda_bnd=float(get(cfg, "loss.lambda_bnd", 0.5)),
                fn_weight=float(get(cfg, "loss.fn_weight", 2.0)),
            )
            monitor, mode = "dice_ice", "max"
        else:
            model = DetectionNet(backbone, pretrained)
            step = det_step
            monitor, mode = "loss", "min"
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc

    raw_amp = get(cfg, "train.amp", "auto")
    amp: bool | str = raw_amp if isinstance(raw_amp, str) else bool(raw_amp)
    tcfg = TrainConfig(
        epochs=int(get(cfg, "train.epochs", 30)),
        lr=float(get(cfg, "train.lr", 1e-3)),
        weight_decay=float(get(cfg, "train.weight_decay", 1e-4)),
        amp=amp,
        patience=int(get(cfg, "train.patience", 8)),
        out_dir=str(get(cfg, "train.out_dir", "artifacts")),
        task=task,
        version=str(get(cfg, "train.version", "0.1.0")),
        backbone_lr_mult=float(get(cfg, "train.backbone_lr_mult", 1.0)),
    )
    best = fit(
        model,
        train_loader,
        val_loader,
        step,
        tcfg,
        monitor=monitor,
        mode=mode,
        device=str(get(cfg, "train.device", get(cfg, "device", "cpu"))),
    )
    console.print_json(json.dumps(best, ensure_ascii=False))


@app.command()
def evaluate(
    config: str = typer.Option(..., "--config"),
    split: str = typer.Option("test"),
    stage: str = typer.Option(
        "p2_frozen", "--stage", help="ice_type 阶段：p1_classical | p2_frozen | p3_finetune"
    ),
    model_dir: str = typer.Option(None, "--model-dir", help="仅 ice_type 模型目录"),
) -> None:
    """在指定 split 上评估并输出指标 JSON。"""
    cfg = _cfg(config)
    task = str(get(cfg, "task", "seg"))
    if task == "ice_type":
        import subprocess
        import sys

        from grid_ice_vision.common import paths

        cmd = [
            sys.executable,
            str(paths.PROJ / "scripts" / "evaluate_ice_type.py"),
            "--config",
            config,
            "--split",
            split,
            "--stage",
            stage,
        ]
        if model_dir:
            cmd.extend(["--model-dir", model_dir])
        raise typer.Exit(subprocess.call(cmd))
    _, loader, _ = _build_loaders(cfg, task, eval_split=split)
    from grid_ice_vision.training.engine import evaluate as run_eval
    from grid_ice_vision.training.steps import det_step, make_seg_step, precip_step

    ckpt = get(cfg, "model.weights")
    if task == "precip":
        from grid_ice_vision.features.precipitation.model import PrecipitationNet

        model: Any = PrecipitationNet(str(get(cfg, "model.backbone", "mobilenetv4_conv_small")))
        step: Any = precip_step
    elif task == "seg":
        from grid_ice_vision.features.ice.model import UNetLite

        model = UNetLite(
            str(get(cfg, "model.backbone", "mobilenetv4_conv_small")),
            decoder_channels=int(get(cfg, "model.seg.decoder_channels", 64)),
            use_casp=bool(get(cfg, "model.seg.use_casp", False)),
        )
        raw_ign = get(cfg, "loss.ignore_index", None)
        step = make_seg_step(ignore_index=int(raw_ign) if raw_ign is not None else None)
    else:
        from grid_ice_vision.features.detection.model import DetectionNet

        model = DetectionNet(str(get(cfg, "model.backbone", "mobilenetv4_conv_small")))
        step = det_step

    if ckpt:
        from grid_ice_vision.training.checkpoint import load_into

        load_into(model, ckpt, strict=False)
    metrics = run_eval(model, loader, step, device=str(get(cfg, "device", "cpu")))
    out = {"split": split, "loss": metrics.loss, **metrics.metrics}
    console.print_json(json.dumps(out, ensure_ascii=False))


@app.command()
def infer(
    image: str = typer.Option(..., "--image"),
    config: str = typer.Option("configs/model/pipeline.yaml", "--config"),
    out: str = typer.Option("out.json", "--out"),
    site_id: str = typer.Option("S00"),
    camera_id: str = typer.Option("C00"),
    d0_mm: float = typer.Option(None, help="导线外径 mm"),
    w0_px: float = typer.Option(None, help="裸导线像素宽度"),
) -> None:
    """单图推理，输出契约 JSON + 证据图。"""
    from grid_ice_vision.application.pipeline import InferencePipeline
    from grid_ice_vision.common.schemas import CalibInput, SourceInfo
    from grid_ice_vision.data.transforms.common import load_image

    cfg = _cfg(config)
    try:
        img = load_image(image)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    pipe = InferencePipeline.from_config(cfg, device=str(get(cfg, "device", "cpu")))
    src = SourceInfo(site_id=site_id, camera_id=camera_id, timestamp="2026-01-15T08:30:12+08:00")
    result = pipe.run(img, Path(image).stem, src, CalibInput(d0_mm=d0_mm, w0_px=w0_px))
    Path(out).write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), "utf-8")
    console.print(f"[green]已写出 {out}[/green]")


@app.command()
def export(
    task: str = typer.Option("seg", help="precip | seg | detector | ice_type"),
    config: str = typer.Option("configs/deploy/onnx_cpu.yaml", "--config"),
    weights: str = typer.Option(None, "--weights", help="ice_type 模型产物目录"),
    out: str = typer.Option(None, "--out"),
) -> None:
    """导出 ONNX 并做数值一致性校验。"""
    from grid_ice_vision.deployment.export import export_and_verify

    target = out or f"artifacts/onnx/{task}.onnx"
    if task == "ice_type":
        from grid_ice_vision.common.constants import ICE_TYPE_FOUR_CLASSES
        from grid_ice_vision.features.ice_type.backbone import IceTypeBackbone
        from grid_ice_vision.features.ice_type.classifier import IceTypeLinearHead
        from grid_ice_vision.features.ice_type.infer import IceTypeTorchModel
        from grid_ice_vision.training.ice_type.trainer import build_exportable_torch_model

        if weights and Path(weights).is_dir():
            ice_model, mcfg = build_exportable_torch_model(weights)
            sz = int(mcfg.get("image_size", 224))
            roi_sz = int(mcfg.get("roi_size", sz))
            vm = str(mcfg.get("view_mode", "full"))
            roi_shape = (1, 3, roi_sz, roi_sz) if vm == "dual" else None
            res = export_and_verify(ice_model, target, (1, 3, sz, sz), roi_shape=roi_shape)
            wdir = Path(weights)
            temp_d = json.loads((wdir / "temperature.json").read_text("utf-8"))
            rej_d = json.loads((wdir / "reject_thresholds.json").read_text("utf-8"))
            meta = {
                "model_name": str(mcfg.get("backbone", "mobilenetv3_small_100")),
                "model_version": str(mcfg.get("version", wdir.name)),
                "view_mode": vm,
                "image_size": sz,
                "roi_size": roi_sz,
                "pad_value": int(mcfg.get("pad_value", 114)),
                "classes": list(ICE_TYPE_FOUR_CLASSES),
                "exported_temperature_baked": float(temp_d.get("temperature", 1.0)),
                "temperature": 1.0,
                "reject": rej_d,
            }
            Path(target).with_suffix(".meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), "utf-8"
            )
        else:
            smoke = IceTypeTorchModel(
                IceTypeBackbone(pretrained=False), IceTypeLinearHead(576, 4, dropout=0.0)
            )
            res = export_and_verify(smoke, target, (1, 3, 224, 224))
        console.print_json(json.dumps(res, ensure_ascii=False))
        return

    from grid_ice_vision.features.detection.model import DetectionNet
    from grid_ice_vision.features.ice.model import UNetLite
    from grid_ice_vision.features.precipitation.model import PrecipitationNet

    cfg = _cfg(config)
    backbone = str(get(cfg, "model.backbone", "mobilenetv4_conv_small"))
    size = int(get(cfg, "deploy.input_size", 512))
    if task == "precip":
        model: Any = PrecipitationNet(backbone)
        keys = ("weather_logits", "intensity_logits")
    elif task == "seg":
        model = UNetLite(
            backbone,
            decoder_channels=int(get(cfg, "model.seg.decoder_channels", 64)),
            use_casp=bool(get(cfg, "model.seg.use_casp", False)),
        )
        keys = None
    else:
        model = DetectionNet(backbone)
        keys = None
    res = export_and_verify(model, target, (1, 3, size, size), keys=keys)
    console.print_json(json.dumps(res, ensure_ascii=False))


@app.command()
def serve(
    config: str = typer.Option("configs/model/pipeline.yaml", "--config"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """启动 FastAPI 服务。"""
    import uvicorn

    from grid_ice_vision.service.api import create_app

    uvicorn.run(create_app(config=_cfg(config)), host=host, port=port)


@app.command()
def validate(manifest: str = typer.Option(..., "--manifest")) -> None:
    """校验 manifest 的分组划分是否泄漏。"""
    from grid_ice_vision.data.manifest import assert_no_leakage, load_manifest, summarize

    records = load_manifest(manifest)
    try:
        assert_no_leakage(records)
    except AssertionError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps(summarize(records), ensure_ascii=False))
    console.print("[green]✓ 无分组泄漏[/green]")


@app.command()
def quality(image: str = typer.Option(..., "--image")) -> None:
    """只跑质量门控，用于现场排查摄像头。"""
    from grid_ice_vision.data.transforms.common import load_image
    from grid_ice_vision.features.quality.gate import assess_quality

    try:
        img = load_image(image)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print_json(json.dumps(assess_quality(img).model_dump(mode="json"), ensure_ascii=False))


if __name__ == "__main__":
    app()
