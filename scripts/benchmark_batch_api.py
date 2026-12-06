"""批量接口性能基准（v2.2 T31）：合成图、随机权重，不读取 SCUT 数据。

依次测 16 次单图请求与 16 张一批的请求，比较单张 P95 增量。
结果只代表本机 CPU 的接口与状态隔离开销，不代表生产模型精度或时延。

    uv run python scripts/benchmark_batch_api.py --rounds 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.application.pipeline import InferencePipeline
from grid_ice_vision.common import paths
from grid_ice_vision.common.config import load_config
from grid_ice_vision.service.api import create_app


def _png(width: int, height: int) -> bytes:
    image = np.random.default_rng(42).integers(60, 200, (height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("合成图编码失败")
    return buf.tobytes()


def _p95(values: list[float]) -> float:
    return float(np.percentile(np.asarray(values), 95))


def run_benchmark(*, rounds: int, n_images: int, width: int, height: int) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    cfg = load_config("configs/model/pipeline.yaml")
    cfg["infer"]["detector"]["tile"] = 320
    cfg["evidence_dir"] = None
    pipeline = InferencePipeline.from_config(cfg, device="cpu")
    client = TestClient(create_app(pipeline=pipeline))
    raw = _png(width, height)
    files = [("images", (f"synthetic_{i}.png", raw, "image/png")) for i in range(n_images)]
    payload = json.dumps(
        {
            "image_id": "SYNTHETIC_BATCH",
            "source": {"site_id": "SYN_SITE", "camera_id": "SYN_CAM", "timestamp": ""},
        }
    )

    # 预热模型与线程池，不计入样本
    warm_files = [("image", ("warmup.png", raw, "image/png"))]
    for _ in range(2):
        single_warmup = client.post("/v1/infer", files=warm_files, data={"payload": payload})
        batch_warmup = client.post("/v1/infer/batch", files=files, data={"payload": payload})
        assert single_warmup.status_code == 200
        assert batch_warmup.status_code == 200

    single_ms: list[float] = []
    batch_ms: list[float] = []
    for _ in range(rounds):
        for i in range(n_images):
            one = [("image", (f"synthetic_{i}.png", raw, "image/png"))]
            t0 = time.perf_counter()
            response = client.post("/v1/infer", files=one, data={"payload": payload})
            single_ms.append((time.perf_counter() - t0) * 1000.0)
            if response.status_code != 200:
                raise RuntimeError(f"单图请求失败：HTTP {response.status_code}")
        t0 = time.perf_counter()
        response = client.post("/v1/infer/batch", files=files, data={"payload": payload})
        elapsed = (time.perf_counter() - t0) * 1000.0
        if response.status_code != 200:
            raise RuntimeError(f"批量请求失败：HTTP {response.status_code}")
        body = response.json()
        if body["failed"] or len(body["results"]) != n_images:
            raise RuntimeError("批量请求存在失败项")
        batch_ms.append(elapsed / n_images)

    single_p95 = _p95(single_ms)
    batch_p95 = _p95(batch_ms)
    delta = batch_p95 - single_p95
    return {
        "status": "passed" if delta <= 10.0 else "failed",
        "model_weights": "random_initialized_not_production",
        "device": "cpu",
        "n_images_per_batch": n_images,
        "rounds": rounds,
        "image_size": [width, height],
        "single": {
            "n": len(single_ms),
            "p50_ms": round(statistics.median(single_ms), 3),
            "p95_ms": round(single_p95, 3),
        },
        "batch_per_image": {
            "n": len(batch_ms),
            "p50_ms": round(statistics.median(batch_ms), 3),
            "p95_ms": round(batch_p95, 3),
        },
        "p95_increment_ms": round(delta, 3),
        "threshold_ms": 10.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合成图批量接口性能基准")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--images", type=int, default=16)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--out", default="artifacts/reports/api_batch_benchmark.json")
    args = parser.parse_args(argv)
    if not 1 <= args.rounds <= 20 or not 1 <= args.images <= 16:
        parser.error("rounds 需在 1–20，images 需在 1–16")

    report = run_benchmark(
        rounds=args.rounds, n_images=args.images, width=args.width, height=args.height
    )
    out = Path(args.out)
    if not out.is_absolute():
        out = paths.PROJ / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[batch-bench] 写出 {out}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
