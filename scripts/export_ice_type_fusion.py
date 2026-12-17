"""导出覆冰融合模型为 ONNX，并写出归一化/温度元数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from grid_ice_vision.common import paths
from grid_ice_vision.deployment.ice_type_fusion_runtime import IceTypeFusionRuntime


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="导出覆冰图像+微气象融合 ONNX")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = paths.PROJ / checkpoint_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = paths.PROJ / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runtime = IceTypeFusionRuntime(checkpoint_path, device=args.device)
    model = runtime.model.eval()
    dummy_image = torch.zeros(1, 3, runtime.image_size, runtime.image_size, device=args.device)
    dummy_weather = torch.zeros(1, 27, device=args.device)
    dummy_mask = torch.zeros(1, 27, device=args.device)
    torch.onnx.export(
        model,
        (dummy_image, dummy_weather, dummy_mask),
        str(out_path),
        input_names=["image", "weather", "weather_mask"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={
            "image": {0: "batch"},
            "weather": {0: "batch"},
            "weather_mask": {0: "batch"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_abs_err = 0.0
    for _ in range(5):
        image = torch.randn(1, 3, runtime.image_size, runtime.image_size)
        weather = torch.randn(1, 27)
        mask = torch.randint(0, 2, (1, 27)).float()
        with torch.no_grad():
            reference = model(image, weather, mask).cpu().numpy()
        got = session.run(
            None,
            {
                "image": image.numpy(),
                "weather": weather.numpy(),
                "weather_mask": mask.numpy(),
            },
        )[0]
        max_abs_err = max(max_abs_err, float(np.max(np.abs(reference - got))))
    if max_abs_err > 1e-4:
        raise RuntimeError(f"ONNX 数值一致性失败: max_abs_err={max_abs_err}")
    meta = {
        "classes": list(runtime.classes),
        "task": runtime.task,
        "variant": runtime.variant,
        "image_size": runtime.image_size,
        "temperature": runtime.temperature,
        "weather_normalizer": runtime.checkpoint["weather_normalizer"],
        "checkpoint_sha256": _sha(checkpoint_path),
        "onnx_sha256": _sha(out_path),
        "opset": 17,
        "onnx_max_abs_err": max_abs_err,
    }
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"onnx": str(out_path), "meta": str(meta_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
