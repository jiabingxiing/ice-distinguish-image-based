---
doc_type: reference
status: active
topic: api-csg-adapter
canonical: true
scope: project
---
# 主站适配接口与批量接口（v2.2 T31）

> **状态：接口已实现并通过测试；字段协议未确认。**
> 主站接口文档尚未拿到。本文写的是按计划约定的默认契约。
> 确认方法：拿到主站接口文档后，对照 §1 和 §2 逐字段核对，差异只改 `src/grid_ice_vision/service/api.py` 里的 `CsgInferRequest` 与 `csg_infer`。
> 本服务当前**没有生产权重**，这两个接口只用于联调与阴影评估，不能作为「可用于生产」的依据。

## 1. `POST /api/v1/csg/infer`

单张推理。请求体是 JSON。

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `uuid` | string | 是 | 主站侧的唯一标识，1–64 字符。服务端把它当作 `image_id` 原样回传 |
| `image` | string | 是 | 图像的 base64，JPEG 或 PNG。解码后不超过 8 MB。允许带 `data:image/...;base64,` 前缀 |
| `site_id` | string | 否 | 站点编号，缺省为空串 |
| `camera_id` | string | 否 | 终端编号，缺省为空串。给了才会做镜头异常检测 |
| `timestamp` | string | 否 | 拍摄时间，缺省为空串 |
| `calib` | object | 否 | 标定输入，字段同 `CalibInput`（`d0_mm`、`design_ice_mm`、`w0_px` 等） |

未知字段一律忽略，主站可以附带自己的扩展字段。

成功时返回 HTTP 200：

```json
{
  "uuid": "A1B2C3",
  "code": 0,
  "message": "ok",
  "result": { "schema_version": "1.0.0", "image_id": "A1B2C3", "quality": {}, "precipitation": {},
              "assets": [], "icing": {}, "severity": {}, "evidence": {}, "provenance": {} },
  "annotated_image": "<base64 JPEG，质量 90；失败时为 null>",
  "annotated_status": "ok"
}
```

`result` 与 `/v1/infer/json` 的返回体是同一个 `InferenceResult` 契约。

`annotated_image` 是给值班人员看的标注图，尺寸与输入一致。图上有三样内容：

- 检测到的资产框，带类别与得分；
- 覆冰掩码的半透明叠加（蓝 = 裸露导线，红 = 覆冰，橙 = 冰凌）；
- 左上角的结论面板：等级、冰型与置信度、等值冰厚、预警等级、「需复核」标记。

面板文字只用 ASCII，因为 OpenCV 画不了中文。

标注图生成或 JPEG 编码失败时，识别结果仍返回。此时 `annotated_image=null`、`annotated_status="failed"`，HTTP 仍为 200。日志只记异常类型，不写图像内容。

请求体先按 `Content-Length` 预检，再流式读取。硬上限按 base64 膨胀、JSON 转义与元数据余量计算。伪造或缺失长度也不能越过上限。批量单图与 multipart 单图同样限量读取。

`uuid` 会进入证据文件名。服务拒绝点段、路径分隔符、控制字符与 Windows 文件名禁用字符。开启证据落盘时，越界标识返回 422 / 1005。

失败时返回非 200，响应体统一为 `{ "uuid": "...", "code": <非 0>, "message": "..." }`：

| HTTP | `code` | 触发条件 |
|---:|---:|---|
| 400 | 1001 | 请求体不是合法的 JSON |
| 400 | 1002 | `image` 不是合法的 base64 |
| 413 | 1003 | 图像解码后超过 8 MB |
| 415 | 1004 | 字节流解不出图像 |
| 422 | 1005 | 字段校验失败（`uuid` 缺失或超长、`calib` 取值非法、`uuid` 含证据文件名禁用字符等） |
| 503 | 1006 | 模型未就绪 |
| 500 | 1500 | 内部错误。不回传堆栈 |

## 2. `POST /v1/infer/batch`

批量推理。请求是 multipart：`images` 是 1–16 个文件，`payload` 是可选的 JSON 字符串。

`payload` 是对整批生效的元数据，字段同 `InferenceRequest`。`image_id` 缺省时用上传文件名；`source` 缺省时各字段留空。

- 只传 1 个文件时，`image_id` 不加后缀。
- 传多个文件时，`image_id` 变成 `<image_id>#00`、`#01`……

成功时返回 HTTP 200：

```json
{
  "results": [ { "index": 0, "result": { "...": "InferenceResult" } } ],
  "failed":  [ { "index": 1, "error": "image_decode_failed", "message": "图像解码失败" } ]
}
```

- 单张失败不影响其余，整体仍是 200。调用方必须检查 `failed`。
- `results` 与 `failed` 里的 `index` 是文件在请求里的序号，从 0 开始。
- 每张图使用独立管线副本，重建镜头与预警状态。相同 `camera_id` 不会串状态。模型权重共享。
- 整批被拒绝时走服务统一错误体：文件数不在 1–16 → 400；`payload` 不是合法的 `InferenceRequest` → 422。
- 请求进入处理函数前先限量读取整批字节。上限为 16 × 8 MB 加 64 KiB 元数据余量。未知长度或伪造长度也不能越过上限。超过上限返回 413。

## 3. 与现有接口的关系

| 接口 | 用途 | 错误体 |
|---|---|---|
| `POST /v1/infer/json` | 内部契约接口，`image_b64` 加 `InferenceRequest` | `{ "error": "<code>", "message": "..." }` |
| `POST /v1/infer` | 内部契约接口，multipart | 同上 |
| `POST /api/v1/csg/infer` | 主站适配，带 `uuid` 与标注图 | `{ "uuid", "code", "message" }` |
| `POST /v1/infer/batch` | 批量 | 200 时 `{ "results", "failed" }`；整批被拒时同内部契约 |

主站接口的业务码 `1001`–`1006`、`1500` 是本项目自定的，**不是**主站规范里的码值。

## 4. 联调命令

```bash
uv run giv serve --config configs/model/pipeline.yaml --port 8000
# 另开一个终端。<UUID> 换成 1–64 字符的标识，a.jpg 换成测试图
uv run python -c "import base64,json,sys;print(json.dumps({'uuid':sys.argv[1],'image':base64.b64encode(open(sys.argv[2],'rb').read()).decode()}))" <UUID> a.jpg > body.json
curl -s -X POST http://127.0.0.1:8000/api/v1/csg/infer -H "Content-Type: application/json" --data-binary @body.json | head -c 600
curl -s -X POST http://127.0.0.1:8000/v1/infer/batch -F "images=@a.jpg" -F "images=@b.jpg"
```

测试在 `tests/integration/test_api.py`。覆盖两个接口、请求限流、标注失败降级和批量状态隔离；模型用随机权重。

## 5. 未确认项

| 项 | 当前做法 | 确认方法 |
|---|---|---|
| 请求字段名与必填性 | `uuid`、`image`、`site_id`、`camera_id`、`timestamp`、`calib` | 对照主站接口文档 |
| 业务码取值 | 自定 0 与 1001–1006、1500 | 对照主站接口文档的错误码表 |
| 图像大小上限 | 解码后 8 MB | 对照主站的相机分辨率与压缩率 |
| 批量上限 | 16 张 | 按主站的并发与超时要求调整 |
| 标注图内容 | 资产框、掩码、结论面板 | 请主站值班人员看样例图后定 |
| `annotated_status` 字段 | 新增 `ok` / `failed` | 联调时与主站确认是否允许新增字段 |
| 线上是否启用 | 未启用 | 没有 Set-D 现场精标集之前，只做阴影评估 |
