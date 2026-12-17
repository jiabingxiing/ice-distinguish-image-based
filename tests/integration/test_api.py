"""服务契约测试（§16.3）。

只验证 IO 层：状态码、错误码、契约字段。模型用随机权重。
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from grid_ice_vision import __version__
from grid_ice_vision.application.pipeline import InferencePipeline
from grid_ice_vision.common.config import load_config
from grid_ice_vision.service.api import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    cfg = load_config("configs/model/pipeline.yaml")
    cfg["infer"]["detector"]["tile"] = 320
    cfg["evidence_dir"] = None
    pipe = InferencePipeline.from_config(cfg, device="cpu")
    app = create_app(pipeline=pipe)
    return TestClient(app)


def _image_b64(h: int = 240, w: int = 320) -> str:
    rng = np.random.default_rng(0)
    img = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _payload() -> dict[str, Any]:
    return {
        "image_id": "S01_C01_20260115T083012",
        "source": {
            "site_id": "S01",
            "camera_id": "C01",
            "asset_id": "LINE_220kV_01",
            "timestamp": "2026-01-15T08:30:12+08:00",
            "ptz": {"zoom": 12.0, "pan": 0.0, "tilt": -3.5},
        },
        "calib": {"d0_mm": 30.0, "design_ice_mm": 20.0},
        "history_d_eq_mm": [3.0, 3.2],
    }


def test_health(client: TestClient) -> None:
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["models_loaded"] is True


def test_openapi_version_matches_package(client: TestClient) -> None:
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert r.json()["info"]["version"] == __version__


def test_model_info(client: TestClient) -> None:
    r = client.get("/v1/model/info")
    assert r.status_code == 200
    body = r.json()
    assert "config_hash" in body
    assert body["rule_version"] == "1.0.0"


def test_infer_json_ok(client: TestClient) -> None:
    body = {**_payload(), "image_b64": _image_b64()}
    r = client.post("/v1/infer/json", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["schema_version"] == "1.0.0"
    assert out["image_id"] == body["image_id"]
    assert "quality" in out and "severity" in out


def test_infer_json_missing_image(client: TestClient) -> None:
    r = client.post("/v1/infer/json", json=_payload())
    assert r.status_code == 400
    assert r.json()["error"] == "bad_request"


def test_infer_json_bad_contract(client: TestClient) -> None:
    body = {"image_id": "x", "image_b64": _image_b64()}
    r = client.post("/v1/infer/json", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_contract"


def test_infer_json_bad_base64(client: TestClient) -> None:
    body = {**_payload(), "image_b64": "@@@not-base64@@@"}
    r = client.post("/v1/infer/json", json=body)
    assert r.status_code == 400


def test_metrics(client: TestClient) -> None:
    client.get("/v1/health")
    r = client.get("/v1/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["requests"] >= 1
    assert 0.0 <= body["error_rate"] <= 1.0


def test_schema_endpoint(client: TestClient) -> None:
    r = client.get("/v1/schema")
    assert r.status_code == 200
    assert "request" in r.json()


def test_multipart_infer(client: TestClient) -> None:
    img = np.full((160, 200, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    files = {"image": ("test.png", buf.tobytes(), "image/png")}
    data = {"payload": __import__("json").dumps(_payload())}
    r = client.post("/v1/infer", files=files, data=data)
    assert r.status_code == 200, r.text


# ---- v2.2 T31：主站适配接口与批量接口（字段协议未确认，见 docs/api_csg_adapter.md）----


def _png_bytes(h: int = 240, w: int = 320) -> bytes:
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_csg_infer_rejects_bmp(client: TestClient) -> None:
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".bmp", image)
    assert ok
    body = _csg_body(image=base64.b64encode(buf.tobytes()).decode())
    response = client.post("/api/v1/csg/infer", json=body)
    assert response.status_code == 415
    assert response.json()["code"] == 1004


def test_csg_infer_malformed_data_url_returns_bad_base64(client: TestClient) -> None:
    body = _csg_body(image="data:image/png;base64")
    response = client.post("/api/v1/csg/infer", json=body)
    assert response.status_code == 400
    assert response.json()["code"] == 1002
    assert response.json()["uuid"] == "A1B2C3"


def test_csg_infer_huge_content_length_returns_too_large(client: TestClient) -> None:
    response = client.post(
        "/api/v1/csg/infer",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "9" * 400},
    )
    assert response.status_code == 413
    assert response.json()["code"] == 1003


def test_csg_infer_rejects_uuid_path_traversal_with_evidence(
    client: TestClient, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(client.app.state.store["pipeline"].cfg, "evidence_dir", str(evidence))
    response = client.post("/api/v1/csg/infer", json=_csg_body(uuid="../escaped"))
    assert response.status_code == 422
    assert response.json()["code"] == 1005
    assert not (tmp_path / "escaped_mask.png").exists()


def test_batch_infer_rejects_oversized_body_before_form_parsing(client: TestClient) -> None:
    from grid_ice_vision.service import api

    original = api.BATCH_MAX_REQUEST_BYTES
    api.BATCH_MAX_REQUEST_BYTES = 1024
    try:
        response = client.post(
            "/v1/infer/batch",
            files=[("images", ("a.png", _png_bytes(), "image/png"))],
        )
    finally:
        api.BATCH_MAX_REQUEST_BYTES = original
    assert response.status_code == 413


def test_batch_infer_rejects_non_multipart(client: TestClient) -> None:
    response = client.post("/v1/infer/batch", json={})
    assert response.status_code == 415


def test_batch_infer_rejects_non_file_images_field(client: TestClient) -> None:
    response = client.post(
        "/v1/infer/batch",
        files={"images": (None, "not a file")},
    )
    assert response.status_code == 400


def test_batch_infer_accepts_payload_with_filename(client: TestClient) -> None:
    response = client.post(
        "/v1/infer/batch",
        files=[
            ("images", ("a.png", _png_bytes(64, 64), "image/png")),
            ("payload", ("meta.txt", '{"image_id": "B01"}', "text/plain")),
        ],
    )
    assert response.status_code == 200, response.text
    assert response.json()["failed"] == []
    assert response.json()["results"][0]["result"]["image_id"] == "B01"


def test_csg_infer_rejects_uuid_with_trailing_dot_or_space(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(
        client.app.state.store["pipeline"].cfg,
        "evidence_dir",
        str(tmp_path / "evidence"),
    )
    for uuid in ("...", ".. ", " .", "abc."):
        response = client.post("/api/v1/csg/infer", json=_csg_body(uuid=uuid))
        assert response.status_code == 422, uuid
        assert response.json()["code"] == 1005


def _csg_body(uuid: str = "A1B2C3", image: str | None = None) -> dict[str, Any]:
    return {
        "uuid": uuid,
        "image": image if image is not None else base64.b64encode(_png_bytes()).decode(),
        "site_id": "S01",
        "camera_id": "C01",
        "timestamp": "2026-01-15T08:30:12+08:00",
    }


def test_csg_infer_ok_returns_uuid_code_result_and_annotated_image(client: TestClient) -> None:
    raw = _png_bytes(240, 320)
    body = _csg_body(image=base64.b64encode(raw).decode())
    r = client.post("/api/v1/csg/infer", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["uuid"] == body["uuid"]
    assert out["code"] == 0
    assert out["annotated_status"] == "ok"
    assert out["result"]["schema_version"] == "1.0.0"
    assert out["result"]["image_id"] == body["uuid"]
    assert out["result"]["source"]["camera_id"] == "C01"
    annotated = cv2.imdecode(
        np.frombuffer(base64.b64decode(out["annotated_image"]), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert annotated is not None and annotated.shape == (240, 320, 3)


def test_csg_infer_accepts_data_url_prefix(client: TestClient) -> None:
    body = _csg_body()
    body["image"] = "data:image/png;base64," + body["image"]
    body["extra_field_from_master_station"] = 1  # 未知字段忽略
    r = client.post("/api/v1/csg/infer", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["code"] == 0


def test_csg_infer_bad_json(client: TestClient) -> None:
    r = client.post(
        "/api/v1/csg/infer", content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 400
    assert r.json()["code"] == 1001
    assert r.json()["uuid"] == ""


def test_csg_infer_field_errors_are_422(client: TestClient) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({**_csg_body(), "uuid": ""}, "uuid"),
        ({**_csg_body(), "uuid": "x" * 65}, "uuid"),
        ({k: v for k, v in _csg_body().items() if k != "image"}, "image"),
        ({**_csg_body(), "calib": {"d0_mm": -1.0}}, "calib.d0_mm"),
    ]
    for body, where in cases:
        r = client.post("/api/v1/csg/infer", json=body)
        assert r.status_code == 422, (where, r.text)
        out = r.json()
        assert out["code"] == 1005
        assert where in out["message"]


def test_csg_infer_bad_base64(client: TestClient) -> None:
    r = client.post("/api/v1/csg/infer", json=_csg_body(image="@@not-base64@@"))
    assert r.status_code == 400
    out = r.json()
    assert (out["code"], out["uuid"]) == (1002, "A1B2C3")


def test_csg_infer_too_large_image(client: TestClient) -> None:
    big = base64.b64encode(bytes(8 * 1024 * 1024 + 1)).decode()
    r = client.post("/api/v1/csg/infer", json=_csg_body(image=big))
    assert r.status_code == 413
    assert r.json()["code"] == 1003


def test_csg_infer_not_an_image(client: TestClient) -> None:
    r = client.post("/api/v1/csg/infer", json=_csg_body(image=base64.b64encode(b"hello").decode()))
    assert r.status_code == 415
    assert r.json()["code"] == 1004


def test_csg_infer_model_not_ready() -> None:
    bare = TestClient(create_app(pipeline=None))  # 不进 lifespan，模型不加载
    r = bare.post("/api/v1/csg/infer", json=_csg_body())
    assert r.status_code == 503
    assert r.json()["code"] == 1006


def test_csg_infer_rejects_content_length_before_reading_body(client: TestClient) -> None:
    r = client.post(
        "/api/v1/csg/infer",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "999999999"},
    )
    assert r.status_code == 413, r.text
    assert r.json()["code"] == 1003


def test_csg_infer_stream_limit_blocks_unknown_length() -> None:
    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"x" * 32, "more_body": True}

    from starlette.requests import Request

    from grid_ice_vision.service import api

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/csg/infer",
            "headers": [],
            "query_string": b"",
        },
        _receive,
    )
    old_limit = api.CSG_MAX_REQUEST_BYTES
    api.CSG_MAX_REQUEST_BYTES = 16
    try:
        endpoint = next(
            route.endpoint
            for route in api.create_app(pipeline=None).routes
            if getattr(route, "path", None) == "/api/v1/csg/infer"
        )
        response = asyncio.run(endpoint(request))
    finally:
        api.CSG_MAX_REQUEST_BYTES = old_limit
    assert response.status_code == 413
    assert json.loads(response.body)["code"] == 1003


def test_csg_annotation_generation_failure_keeps_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("PRIVATE_IMAGE_ID_SHOULD_NOT_APPEAR")

    monkeypatch.setattr("grid_ice_vision.application.pipeline.annotate_result", _fail)
    r = client.post("/api/v1/csg/infer", json=_csg_body())
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["code"] == 0
    assert out["result"]["schema_version"] == "1.0.0"
    assert out["annotated_image"] is None
    assert out["annotated_status"] == "failed"
    assert "标注图生成失败：RuntimeError" in caplog.text
    assert "PRIVATE_IMAGE_ID_SHOULD_NOT_APPEAR" not in caplog.text


def test_csg_annotation_encoding_failure_keeps_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from grid_ice_vision.service import api

    def _fail(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("PRIVATE_IMAGE_ID_SHOULD_NOT_APPEAR")

    monkeypatch.setattr(api, "_jpeg_b64", _fail)
    r = client.post("/api/v1/csg/infer", json=_csg_body())
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["code"] == 0
    assert out["result"]["schema_version"] == "1.0.0"
    assert out["annotated_image"] is None
    assert out["annotated_status"] == "failed"
    assert "标注图编码失败：RuntimeError" in caplog.text
    assert "PRIVATE_IMAGE_ID_SHOULD_NOT_APPEAR" not in caplog.text


def test_csg_annotation_missing_keeps_result_and_logs_type_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "grid_ice_vision.application.pipeline._attach_annotated",
        lambda attachments, *a, **kw: attachments.clear(),
    )
    r = client.post("/api/v1/csg/infer", json=_csg_body())
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["code"] == 0
    assert out["annotated_image"] is None
    assert out["annotated_status"] == "failed"
    assert "主站接口标注图未生成" in caplog.text
    assert "PRIVATE_IMAGE_ID_SHOULD_NOT_APPEAR" not in caplog.text


def test_batch_infer_ok_keeps_input_order(client: TestClient) -> None:
    files = [("images", (f"shot{i}.png", _png_bytes(200 + i, 300), "image/png")) for i in range(3)]
    r = client.post("/v1/infer/batch", files=files, data={"payload": '{"image_id": "B01"}'})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["failed"] == []
    assert [e["index"] for e in out["results"]] == [0, 1, 2]
    assert [e["result"]["image_id"] for e in out["results"]] == ["B01#00", "B01#01", "B01#02"]
    assert out["results"][0]["result"]["source"] == {
        "site_id": "",
        "camera_id": "",
        "timestamp": "",
        "asset_id": "",
        "ptz": None,
        "weather_sensor": None,
        "weather_history": None,
    }


def test_batch_infer_reports_failed_index_and_continues(client: TestClient) -> None:
    files = [
        ("images", ("good.png", _png_bytes(), "image/png")),
        ("images", ("bad.png", b"not an image", "image/png")),
        ("images", ("also_good.png", _png_bytes(), "image/png")),
    ]
    r = client.post("/v1/infer/batch", files=files)
    assert r.status_code == 200, r.text
    out = r.json()
    assert [e["index"] for e in out["results"]] == [0, 2]
    assert out["results"][0]["result"]["image_id"] == "good"
    assert out["failed"] == [
        {"index": 1, "error": "image_decode_failed", "message": "图像解码失败"}
    ]


def test_batch_infer_rejects_wrong_count_and_bad_payload(client: TestClient) -> None:
    one = [("images", ("a.png", _png_bytes(), "image/png"))]
    many = one * 17
    assert client.post("/v1/infer/batch", files=many).status_code == 400
    assert client.post("/v1/infer/batch", files=one, data={"payload": "{bad"}).status_code == 422
    assert (
        client.post("/v1/infer/batch", files=one, data={"payload": '{"image_id": "x"}'}).status_code
        == 200
    )


def test_batch_oversized_image_fails_only_that_item(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from grid_ice_vision.service import api

    files = [
        ("images", ("small.png", b"12345678", "image/png")),
        ("images", ("large.png", b"x" * 24, "image/png")),
        ("images", ("small2.png", b"12345678", "image/png")),
    ]

    def _decode_valid(data: bytes) -> np.ndarray:
        return np.zeros((8, 8, 3), dtype=np.uint8)

    original_pipeline_run = client.app.state.store["pipeline"].run

    def _run_fake(*args: Any, **kwargs: Any) -> Any:
        return original_pipeline_run(
            np.zeros((8, 8, 3), dtype=np.uint8),
            image_id=kwargs.get("image_id", "synthetic"),
            source=kwargs.get("source"),
        )

    monkeypatch.setattr(api, "CSG_MAX_IMAGE_BYTES", 16)
    monkeypatch.setattr(api, "_decode_image", _decode_valid)
    monkeypatch.setattr(client.app.state.store["pipeline"], "run", _run_fake)
    r = client.post("/v1/infer/batch", files=files)
    assert r.status_code == 200, r.text
    out = r.json()
    assert [item["index"] for item in out["results"]] == [0, 2]
    assert out["results"][0]["result"]["image_id"] == "small"
    assert out["failed"] == [{"index": 1, "error": "image_too_large", "message": "图像超过 8 MB"}]


def test_batch_pipeline_state_is_isolated_per_image(client: TestClient) -> None:
    from grid_ice_vision.service import api

    pipe = client.app.state.store["pipeline"]
    original_lens = pipe.lens_tracker
    original_alarms = pipe.alarms
    sentinel = object()
    pipe.lens_tracker = sentinel  # type: ignore[assignment]
    pipe.alarms = sentinel  # type: ignore[assignment]
    files = [("images", (f"shot{i}.png", _png_bytes(), "image/png")) for i in range(2)]
    old_limit = api.CSG_MAX_IMAGE_BYTES
    try:
        api.CSG_MAX_IMAGE_BYTES = 16
        r = client.post("/v1/infer/batch", files=files)
        assert r.status_code == 200, r.text
        assert len(r.json()["failed"]) == 2
        assert pipe.lens_tracker is sentinel
        assert pipe.alarms is sentinel

        api.CSG_MAX_IMAGE_BYTES = 8 * 1024 * 1024
        r = client.post("/v1/infer/batch", files=files)
        assert r.status_code == 200, r.text
        assert r.json()["failed"] == []
    finally:
        api.CSG_MAX_IMAGE_BYTES = old_limit
        pipe.lens_tracker = original_lens
        pipe.alarms = original_alarms

    isolated = api._IsolatedPipeline(pipe)
    shared_lens = pipe.lens_tracker
    shared_alarms = pipe.alarms
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    req = api.InferenceRequest(
        image_id="synthetic",
        source=api.SourceInfo(site_id="SYNTHETIC", camera_id="SYNTHETIC", timestamp=""),
    )
    first = isolated.run(image=image, image_id=req.image_id, source=req.source)
    second = isolated.run(image=image, image_id=req.image_id, source=req.source)
    assert first.image_id == second.image_id == req.image_id
    assert pipe.lens_tracker is shared_lens
    assert pipe.alarms is shared_alarms


def test_single_csg_pipeline_state_persists_across_calls(client: TestClient) -> None:
    pipe = client.app.state.store["pipeline"]
    original_lens = pipe.lens_tracker
    original_alarms = pipe.alarms
    try:
        r1 = client.post("/api/v1/csg/infer", json=_csg_body())
        r2 = client.post("/api/v1/csg/infer", json=_csg_body())
        assert r1.status_code == 200 and r2.status_code == 200
        assert pipe.lens_tracker is original_lens
        assert pipe.alarms is original_alarms
    finally:
        pipe.lens_tracker = original_lens
        pipe.alarms = original_alarms


def test_multipart_infer_does_not_block_event_loop(client: TestClient) -> None:
    """`/v1/infer` 的推理必须在线程池里跑，否则会卡住同进程的其它请求。

    断言的是「事件循环可响应」，不断言具体时延：本机 CPU 负载会让绝对耗时抖动。
    直接驱动 ASGI 应用，避免 TestClient 自己的线程调度掩盖问题。
    """
    import threading

    pipe = client.app.state.store["pipeline"]
    original_run = pipe.run
    entered = threading.Event()
    release = threading.Event()

    def _slow_run(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        # 模拟同步推理：足够长，能观察事件循环是否被占住
        release.wait(timeout=5.0)
        return original_run(*args, **kwargs)

    img = np.full((160, 200, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    body_png = buf.tobytes()
    payload = json.dumps(_payload())
    boundary = "----dsh-boundary"
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="payload"\r\n\r\n'
            f"{payload}\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="test.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + body_png
        + f"\r\n--{boundary}--\r\n".encode()
    )
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/infer",
        "raw_path": b"/v1/infer",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }
    messages: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        if not messages:
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def _send(message: dict[str, Any]) -> None:
        messages.append(message)

    async def _scenario() -> tuple[int, int]:
        """返回 (推理窗口内心跳次数, 推理窗口内其它请求完成数)。"""
        app = client.app
        ticks = 0
        done = 0
        stop = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        async def _ping() -> None:
            """一个轻量请求：只要事件循环还能调度，它就该很快返回。"""
            nonlocal done
            ping_scope = {
                **scope,
                "path": "/v1/health",
                "raw_path": b"/v1/health",
                "method": "GET",
                "headers": [],
            }

            async def _recv() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _snd(message: dict[str, Any]) -> None:
                return None

            while not stop.is_set():
                try:
                    await asyncio.wait_for(app(ping_scope, _recv, _snd), timeout=2.0)
                    done += 1
                except Exception:
                    return
                await asyncio.sleep(0.01)

        heartbeat = asyncio.create_task(_heartbeat())
        ping = asyncio.create_task(_ping())
        request_task = asyncio.create_task(app(scope, _receive, _send))
        for _ in range(500):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), "请求没有进入推理阶段"
        # 推理阻塞窗口：心跳与 ping 都应继续推进
        ticks_before, done_before = ticks, done
        await asyncio.sleep(0.15)
        window_ticks = ticks - ticks_before
        window_done = done - done_before
        release.set()
        await asyncio.wait_for(request_task, timeout=30.0)
        stop.set()
        await asyncio.gather(heartbeat, ping)
        return window_ticks, window_done

    pipe.run = _slow_run  # type: ignore[method-assign]
    try:
        window_ticks, window_done = asyncio.run(_scenario())
        # 0.15 s 内 10 ms 心跳，正常约 15 次；被阻塞时接近 0
        assert window_ticks >= 5, f"推理期间事件循环只调度了 {window_ticks} 次心跳，说明被阻塞"
        assert window_done >= 1, "推理期间其它请求无法完成，说明事件循环被阻塞"
        status = next(m["status"] for m in messages if m["type"] == "http.response.start")
        assert status == 200
    finally:
        release.set()
        pipe.run = original_run  # type: ignore[method-assign]
