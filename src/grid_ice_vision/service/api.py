"""FastAPI 服务（§16.3）。

只做 IO：校验 → 调 pipeline → 返回契约 JSON。不做任何算法。
错误码语义固定，不泄露堆栈。
"""

from __future__ import annotations

import base64
import binascii
import copy
import inspect
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as email_policy
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from grid_ice_vision import __version__
from grid_ice_vision.application.pipeline import InferencePipeline
from grid_ice_vision.common.config import load_config
from grid_ice_vision.common.logging import get_logger
from grid_ice_vision.common.schemas import (
    CalibInput,
    InferenceRequest,
    InferenceResult,
    SourceInfo,
)
from grid_ice_vision.service.errors import (
    ErrorCode,
    ImageDecodeError,
    ModelNotReadyError,
    ServiceError,
)

log = get_logger("service")

CSG_MAX_IMAGE_BYTES = 8 * 1024 * 1024
CSG_MAX_UUID_LEN = 64
CSG_MAX_REQUEST_BYTES = (
    4 * ((CSG_MAX_IMAGE_BYTES + 2) // 3) + 64 * 1024
)  # base64 膨胀、JSON 转义与元数据余量
_READ_CHUNK_BYTES = 64 * 1024
BATCH_MAX_IMAGES = 16
BATCH_MAX_REQUEST_BYTES = BATCH_MAX_IMAGES * CSG_MAX_IMAGE_BYTES + 64 * 1024
_BATCH_META_DEFAULTS: dict[str, Any] = {
    "image_id": "",
    "source": {"site_id": "", "camera_id": "", "timestamp": ""},
}

# 主站接口的业务码（响应体 `code`），HTTP 状态码另算。协议未确认，见 docs/api_csg_adapter.md。
CSG_CODE_OK = 0
CSG_CODE_BAD_JSON = 1001
CSG_CODE_BAD_BASE64 = 1002
CSG_CODE_TOO_LARGE = 1003
CSG_CODE_NOT_IMAGE = 1004
CSG_CODE_INVALID_FIELD = 1005
CSG_CODE_MODEL_NOT_READY = 1006
CSG_CODE_INTERNAL = 1500


class CsgInferRequest(BaseModel):
    """主站适配接口的请求体。未知字段忽略，便于主站附带自己的扩展字段。"""

    uuid: str = Field(min_length=1, max_length=CSG_MAX_UUID_LEN)
    image: str = Field(min_length=1, description="base64，JPEG 或 PNG，解码后不超过 8 MB")
    site_id: str = ""
    camera_id: str = ""
    timestamp: str = ""
    calib: CalibInput = Field(default_factory=CalibInput)


class _Metrics:
    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.latencies: list[float] = []

    def record(self, ms: float, ok: bool) -> None:
        self.requests += 1
        self.errors += int(not ok)
        self.latencies.append(ms)
        if len(self.latencies) > 1000:
            self.latencies = self.latencies[-1000:]

    def snapshot(self) -> dict[str, Any]:
        lat = np.asarray(self.latencies) if self.latencies else np.zeros(1)
        return {
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": self.errors / max(self.requests, 1),
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
        }


_IMAGE_MAGIC = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
)


def _decode_image(
    data: bytes, *, allowed: tuple[tuple[bytes, str], ...] | None = None
) -> np.ndarray:
    if allowed is not None and not any(data.startswith(sig) for sig, _ in allowed):
        raise ImageDecodeError()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError()
    return img


def _decode_base64_image(text: str) -> bytes:
    """解出 base64 图像的原始字节。允许带 `data:image/...;base64,` 前缀。"""
    if text.startswith("data:"):
        header, separator, payload = text.partition(",")
        if not separator or ";base64" not in header.lower():
            raise ValueError("data URL 缺少 base64 内容")
        text = payload
    return base64.b64decode(text, validate=True)


def _jpeg_b64(image_bgr: np.ndarray) -> str:
    try:
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    except cv2.error:
        ok, buf = False, None
    if not ok or buf is None:
        raise RuntimeError("标注图编码失败")
    return base64.b64encode(buf.tobytes()).decode()


def _request_too_large(request: Request, limit: int) -> bool:
    raw_length = request.headers.get("content-length")
    if raw_length is None:
        return False
    try:
        length = int(raw_length)
    except ValueError:
        return True
    return length < 0 or length > limit


def _safe_image_id(image_id: str) -> str:
    """证据文件名只用标识符本身；路径分隔符、控制符与点段统一拒绝。"""
    if (
        not image_id
        or image_id != image_id.strip()
        or image_id.endswith(".")
        or image_id in (".", "..")
        or re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', image_id)
    ):
        raise ValueError("image_id 含不安全路径字符")
    return image_id


async def _read_limited(stream: Any, limit: int) -> bytes:
    """分块读取；未知长度或伪造 Content-Length 也不能越过硬上限。"""
    chunks: list[bytes] = []
    total = 0
    if hasattr(stream, "read"):
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if inspect.isawaitable(chunk):
                chunk = await chunk
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise _PayloadTooLargeError()
            chunks.append(chunk)
    else:
        async for chunk in stream:
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                raise _PayloadTooLargeError()
            chunks.append(chunk)
    return b"".join(chunks)


async def _read_upload_limited(upload: Any, limit: int) -> bytes:
    file = upload.file
    if hasattr(file, "seek") and hasattr(file, "tell"):
        try:
            file.seek(0, 2)
            size = file.tell()
            file.seek(0)
        except OSError:
            size = None
        if size is not None and size > limit:
            raise _PayloadTooLargeError()
    return await _read_limited(file, limit)


class _PayloadTooLargeError(Exception):
    """请求或上传字节超过上限；消息不含任何请求数据。"""


@dataclass
class _UploadData:
    filename: str
    content_type: str
    file: BytesIO


def _parse_multipart(body: bytes, content_type: str) -> Any:
    """用受限字节流解析表单，避免框架在进入处理函数前整批暂存。"""
    from starlette.datastructures import FormData

    prefix = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = BytesParser(policy=email_policy).parsebytes(prefix + body)
    if not message.is_multipart():
        raise ServiceError(ErrorCode.BAD_REQUEST, "批量请求必须是 multipart/form-data", 415)
    items: list[tuple[str, Any]] = []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        raw_payload = part.get_payload(decode=True)
        payload = raw_payload if isinstance(raw_payload, bytes) else b""
        filename = part.get_filename()
        if str(name) == "payload":
            items.append((str(name), payload.decode(part.get_content_charset() or "utf-8")))
        elif filename is None:
            field = str(name)
            if field == "images":
                raise ServiceError(ErrorCode.BAD_REQUEST, "images 必须是文件字段", 400)
            items.append((field, payload.decode(part.get_content_charset() or "utf-8")))
        else:
            items.append(
                (
                    str(name),
                    _UploadData(
                        filename=filename,
                        content_type=part.get_content_type(),
                        file=BytesIO(payload),
                    ),
                )
            )
    return FormData(items)


class _IsolatedPipeline:
    """共享模型，隔离跨帧状态；仅在批量请求内使用。"""

    def __init__(self, pipeline: InferencePipeline) -> None:
        self.pipeline = pipeline

    def __getattr__(self, name: str) -> Any:
        return getattr(self.pipeline, name)

    def run(self, *args: Any, **kwargs: Any) -> InferenceResult:
        from grid_ice_vision.application.decision import AlarmStateMachine
        from grid_ice_vision.features.quality.gate import LensIcingTracker

        pipeline = copy.copy(self.pipeline)
        pipeline.lens_tracker = LensIcingTracker()
        pipeline.alarms = AlarmStateMachine(pipeline.alarm_rules)
        return pipeline.run(*args, **kwargs)


def _csg_error(uuid: str, code: int, message: str, status: int) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"uuid": uuid, "code": code, "message": message}
    )


def create_app(
    pipeline: InferencePipeline | None = None, config: dict[str, Any] | None = None
) -> FastAPI:
    state: dict[str, Any] = {"pipeline": pipeline, "metrics": _Metrics(), "started_at": time.time()}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state["pipeline"] is None:
            cfg = config or load_config("model/pipeline.yaml")
            log.info("加载模型（device=%s）", cfg.get("device", "cpu"))
            state["pipeline"] = InferencePipeline.from_config(
                cfg, device=str(cfg.get("device", "cpu"))
            )
        yield

    app = FastAPI(title="grid-ice-vision", version=__version__, lifespan=lifespan)
    app.state.store = state

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status, content={"error": exc.code.value, "message": exc.message}
        )

    @app.exception_handler(Exception)
    async def _internal_error(_: Request, exc: Exception) -> JSONResponse:
        log.error("未捕获异常：%s", exc)
        return JSONResponse(
            status_code=500, content={"error": ErrorCode.INTERNAL.value, "message": "内部错误"}
        )

    def _pipe() -> InferencePipeline:
        p = state["pipeline"]
        if p is None:
            raise ModelNotReadyError()
        return p

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        p = state["pipeline"]
        return {
            "status": "ok" if p is not None else "loading",
            "models_loaded": p is not None,
            "uptime_s": round(time.time() - state["started_at"], 1),
        }

    @app.get("/v1/model/info")
    def model_info() -> dict[str, Any]:
        p = _pipe()
        det_backbone = getattr(p.detector, "model_name", None)
        if det_backbone is None:
            det_backbone = p.detector.model.backbone.spec.name
        seg_backbone = getattr(p.seg, "model_name", None)
        if seg_backbone is None:
            seg_backbone = p.seg.model.backbone.spec.name
        return {
            "precip_backbone": p.precip.model.backbone.spec.name,
            "detector_backbone": str(det_backbone),
            "seg_backbone": str(seg_backbone),
            "ice_type_mode": p.rho.mode,
            "ice_type_model": p.ice_type_service.model_version if p.ice_type_service else None,
            "config_hash": p._cfg_hash[:16],
            "rule_version": p.alarm_rules.version,
            "schema_version": "1.0.0",
        }

    @app.get("/v1/metrics")
    def metrics() -> dict[str, Any]:
        return state["metrics"].snapshot()

    def _run_with_contract_guard(
        image: np.ndarray,
        req: InferenceRequest,
        attachments: dict[str, Any] | None = None,
        pipeline: Any = None,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        try:
            target = pipeline or _pipe()
            if getattr(target.cfg, "evidence_dir", None) and req.image_id:
                try:
                    _safe_image_id(req.image_id)
                except ValueError as exc:
                    raise ServiceError(
                        ErrorCode.INVALID_CONTRACT, "image_id 含不安全路径字符", 422
                    ) from exc
            result = target.run(
                image=image,
                image_id=req.image_id,
                source=req.source,
                calib=req.calib,
                history_d_eq_mm=req.history_d_eq_mm,
                attachments=attachments,
            )
            state["metrics"].record((time.perf_counter() - t0) * 1000, True)
            return result
        except Exception:
            state["metrics"].record((time.perf_counter() - t0) * 1000, False)
            raise

    def _decode_and_run(data: bytes, req: InferenceRequest) -> InferenceResult:
        """解码与推理都在线程池里跑：两者都是 CPU 密集的同步调用。"""
        return _run_with_contract_guard(_decode_image(data), req)

    @app.post("/v1/infer")
    async def infer(
        image: UploadFile = File(...),  # noqa: B008 - FastAPI 依赖注入惯用法
        payload: str = Form(..., description="InferenceRequest 的 JSON 字符串"),
    ) -> dict[str, Any]:
        try:
            req = InferenceRequest(**json.loads(payload))
        except Exception as exc:
            raise ServiceError(
                ErrorCode.INVALID_CONTRACT, "请求契约校验失败", 422
            ) from exc
        try:
            data = await _read_upload_limited(image, CSG_MAX_IMAGE_BYTES)
        except _PayloadTooLargeError as exc:
            raise ServiceError(ErrorCode.BAD_REQUEST, "图像超过 8 MB", 413) from exc
        # 推理耗时约 0.1 s 量级；直接在事件循环里调用会阻塞同进程的其它请求。
        return (await run_in_threadpool(_decode_and_run, data, req)).to_json_dict()

    @app.post("/v1/infer/json")
    def infer_json(body: dict[str, Any]) -> dict[str, Any]:
        b64 = body.pop("image_b64", None)
        if not b64:
            raise ServiceError(ErrorCode.BAD_REQUEST, "缺少 image_b64", 400)
        try:
            InferenceRequest(**body)
        except Exception as exc:
            raise ServiceError(
                ErrorCode.INVALID_CONTRACT, "请求契约校验失败", 422
            ) from exc
        try:
            raw = base64.b64decode(b64)
        except Exception as exc:
            raise ServiceError(ErrorCode.BAD_REQUEST, "image_b64 解码失败", 400) from exc
        if len(raw) > CSG_MAX_IMAGE_BYTES:
            raise ServiceError(ErrorCode.BAD_REQUEST, "图像超过 8 MB", 413)
        return _run_with_contract_guard(_decode_image(raw), InferenceRequest(**body)).to_json_dict()

    @app.post("/api/v1/csg/infer")
    async def csg_infer(request: Request) -> JSONResponse:
        """主站适配接口（v2.2 T31）。字段协议未确认，见 docs/api_csg_adapter.md。"""
        if _request_too_large(request, CSG_MAX_REQUEST_BYTES):
            return _csg_error("", CSG_CODE_TOO_LARGE, "请求体超过大小上限", 413)
        try:
            raw_body = await _read_limited(request.stream(), CSG_MAX_REQUEST_BYTES)
        except _PayloadTooLargeError:
            return _csg_error("", CSG_CODE_TOO_LARGE, "请求体超过大小上限", 413)
        try:
            body = json.loads(raw_body or b"{}")
        except Exception:
            return _csg_error("", CSG_CODE_BAD_JSON, "请求体不是合法的 JSON", 400)
        if not isinstance(body, dict):
            return _csg_error("", CSG_CODE_INVALID_FIELD, "请求体必须是 JSON 对象", 422)
        uuid = str(body.get("uuid", ""))
        try:
            req = CsgInferRequest(**body)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(loc) for loc in first["loc"])
            return _csg_error(
                uuid, CSG_CODE_INVALID_FIELD, f"字段校验失败: {where}: {first['msg']}", 422
            )

        try:
            raw = await run_in_threadpool(_decode_base64_image, req.image)
        except (binascii.Error, ValueError):
            return _csg_error(req.uuid, CSG_CODE_BAD_BASE64, "image 不是合法的 base64", 400)
        if len(raw) > CSG_MAX_IMAGE_BYTES:
            return _csg_error(req.uuid, CSG_CODE_TOO_LARGE, "图像解码后超过 8 MB", 413)
        try:
            image = _decode_image(raw, allowed=_IMAGE_MAGIC)
        except ImageDecodeError:
            return _csg_error(
                req.uuid, CSG_CODE_NOT_IMAGE, "image 解不出图像（仅支持 JPEG、PNG）", 415
            )

        infer_req = InferenceRequest(
            image_id=req.uuid,
            source=SourceInfo(
                site_id=req.site_id, camera_id=req.camera_id, timestamp=req.timestamp
            ),
            calib=req.calib,
        )
        attachments: dict[str, Any] = {}
        try:
            result = await run_in_threadpool(
                _run_with_contract_guard, image, infer_req, attachments
            )
        except ModelNotReadyError as exc:
            return _csg_error(req.uuid, CSG_CODE_MODEL_NOT_READY, exc.message, exc.status)
        except ServiceError as exc:
            return _csg_error(req.uuid, CSG_CODE_INVALID_FIELD, exc.message, exc.status)
        except Exception as exc:  # 不回传堆栈，也不回传图像内容
            log.error("主站接口推理失败：%s", type(exc).__name__)
            return _csg_error(req.uuid, CSG_CODE_INTERNAL, "内部错误", 500)

        annotated_b64: str | None = None
        if attachments.get("annotation_status", "failed") == "ok" and "annotated" in attachments:
            try:
                annotated_b64 = await run_in_threadpool(_jpeg_b64, attachments["annotated"])
            except Exception as exc:
                log.error("主站接口标注图编码失败：%s", type(exc).__name__)
        else:
            log.error("主站接口标注图未生成")

        return JSONResponse(
            content={
                "uuid": req.uuid,
                "code": CSG_CODE_OK,
                "message": "ok",
                "result": result.to_json_dict(),
                "annotated_image": annotated_b64,
                "annotated_status": "ok" if annotated_b64 is not None else "failed",
            }
        )

    @app.post("/v1/infer/batch")
    async def infer_batch(request: Request) -> dict[str, Any]:
        """批量推理（v2.2 T31）。单张失败不影响其余，失败项进 `failed`，整体仍返回 200。"""
        if _request_too_large(request, BATCH_MAX_REQUEST_BYTES):
            raise ServiceError(ErrorCode.BAD_REQUEST, "批量请求超过大小上限", 413)
        try:
            body = await _read_limited(request.stream(), BATCH_MAX_REQUEST_BYTES)
        except _PayloadTooLargeError as exc:
            raise ServiceError(ErrorCode.BAD_REQUEST, "批量请求超过大小上限", 413) from exc
        content_type = request.headers.get("content-type", "")
        media_type = content_type.partition(";")[0].strip().lower()
        if media_type != "multipart/form-data":
            raise ServiceError(ErrorCode.BAD_REQUEST, "批量请求必须是 multipart/form-data", 415)
        form = await run_in_threadpool(_parse_multipart, body, content_type)
        images = form.getlist("images")
        payload_value = form.get("payload")
        payload = "" if payload_value is None else str(payload_value)
        if not 1 <= len(images) <= BATCH_MAX_IMAGES:
            raise ServiceError(
                ErrorCode.BAD_REQUEST, f"images 需要 1 到 {BATCH_MAX_IMAGES} 个文件", 400
            )
        try:
            meta = json.loads(payload or "{}")
            if not isinstance(meta, dict):
                raise TypeError("payload 必须是 JSON 对象")
            # payload 是可选的元数据：缺 image_id 时用文件名，缺 source 时留空
            req = InferenceRequest(
                **{**_BATCH_META_DEFAULTS, **{k: v for k, v in meta.items() if v is not None}}
            )
        except Exception as exc:
            raise ServiceError(
                ErrorCode.INVALID_CONTRACT, "请求契约校验失败", 422
            ) from exc

        results: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        isolated_pipeline = _IsolatedPipeline(_pipe())
        for index, upload in enumerate(images):
            if req.image_id:
                image_id = req.image_id if len(images) == 1 else f"{req.image_id}#{index:02d}"
            else:
                image_id = Path(upload.filename or "").stem or f"image#{index:02d}"
            per_req = req.model_copy(update={"image_id": image_id})
            try:
                image = _decode_image(await _read_upload_limited(upload, CSG_MAX_IMAGE_BYTES))
                result = await run_in_threadpool(
                    _run_with_contract_guard, image, per_req, pipeline=isolated_pipeline
                )
                results.append({"index": index, "result": result.to_json_dict()})
            except _PayloadTooLargeError:
                failed.append(
                    {"index": index, "error": "image_too_large", "message": "图像超过 8 MB"}
                )
            except ServiceError as exc:
                failed.append({"index": index, "error": exc.code.value, "message": exc.message})
            except Exception as exc:
                log.error("批量推理第 %d 张失败：%s", index, type(exc).__name__)
                failed.append(
                    {"index": index, "error": ErrorCode.INTERNAL.value, "message": "内部错误"}
                )
        return {"results": results, "failed": failed}

    @app.get("/v1/schema")
    def schema() -> dict[str, Any]:
        return {
            "request": InferenceRequest.model_json_schema(),
            "source": SourceInfo.model_json_schema(),
        }

    return app


app = create_app()
