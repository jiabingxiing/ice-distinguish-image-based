# Ubuntu 24.04 迁移验证记录（2026-12-10）

本记录对应计划 `../../plans/Ubuntu移植-Windows项目迁移到Ubuntu24.04-实施计划.md`。
记录的是**把 Windows 上的项目环境在远程 Ubuntu 24.04 上重建并跑通全部检查**的一次完整实测。

## 1. 结论

全部 10 项验收标准（A1–A10）在远程 Ubuntu 24.04 上**通过，退出码均为 0**。
本次迁移只暴露了 3 处问题，均已修复，且修复范围限定在「Ubuntu 上实际失败」的项。

## 2. 执行环境

| 项 | 实测值 |
|---|---|
| 操作系统 | Ubuntu 24.04.5 LTS |
| 内核 | 7.0.0-31-generic |
| CPU / 内存 | 104 核 / 251 GB |
| GPU | 4 × NVIDIA RTX PRO 5000 72GB（Blackwell），驱动 620.73.04 |
| Python | 3.12.3（`.venv/bin/python`） |
| uv | 0.13.13（安装在 `~/.local/bin`，不在 PATH，用全路径或 `export PATH="$HOME/.local/bin:$PATH"`） |
| torch | 2.15.0+cu132（CUDA 13.2） |
| `.venv` 体积 | 6.5 GB |
| 项目根 | `<工作区根>/grid-ice-vision`（工作区根含中文与空格，命令中必须加引号） |

## 3. 验收结果

全部命令在代码仓根目录执行。

| # | 检查 | 命令 | 结果 |
|---|---|---|---|
| A1 | 环境自检 | `uv run python scripts/preflight.py` | **通过**：editable、import、external 三项均 OK；退出码 0 |
| A2 | 代码规范 | `.venv/bin/python -m ruff check src scripts tests` | **通过**：`All checks passed!` |
| A3 | 格式检查 | `.venv/bin/python -m ruff format --check src scripts tests` | **通过**：`202 files already formatted` |
| A4 | 类型检查 | `.venv/bin/python -m mypy src` | **通过**：退出码 0 |
| A5 | 全部测试 | `.venv/bin/python -m pytest tests -q` | **通过**：单元 685 通过、集成 79 通过、e2e 2 通过；0 失败、0 错误 |
| A6 | 合成自检 | `.venv/bin/python scripts/demo_synthetic.py` | **通过**：宽度误差 mean 0.155 px / p95 0.377 px |
| A7 | 健康检查 | `.venv/bin/python scripts/health_check.py --json` | **通过**：`ok: true`、`stale_editable_count: 0`、清单 sha256 全匹配 |
| A8 | CLI 可用 | `.venv/bin/giv --help` 与 `.venv/bin/python -m grid_ice_vision.cli --help` | **通过**：两个入口均退出码 0 |
| A9 | GPU 可用 | `uv run python -c "import torch; ..."` | **通过**：`cuda_available True`、`device_count 4`、CUDA 13.2 |
| A10 | 服务启动 | `.venv/bin/python -m grid_ice_vision.cli serve` + `/v1/health` | **通过**：4 秒内返回 200，`{"status":"ok","models_loaded":true}`；已停止进程，端口已释放 |

### A5 用例数说明

本机单元测试 685 项、集成 79 项、e2e 2 项。Windows 端 2026-12-08 记录为 753 项。
差异来自 pytest 版本与参数化展开，计划 §1 已声明「不要求用例数与 Windows 相等，只要求 0 失败」。

### A10 端点提示

健康检查端点是 **`/v1/health`**，不是 `/health`（后者返回 404）。
服务默认绑定 `127.0.0.1:8000`，只监听回环地址。

## 4. 迁移中暴露的问题与修复

只修在 Ubuntu 上实际失败的项；每处修改对应一个已复现的失败。

### 4.1 旧 `.venv` 为 Windows 版

- **现象**：`pyvenv.cfg` 的 `home` 指向 `C:\Users\...\cpython-3.12-windows-x86_64-none`，目录为 `Lib/`、`Scripts/`，无法执行。
- **处理**：改名保留为 `.venv.windows-backup`（1.5 GB），再用 `uv sync --locked --extra dev --extra serve --extra deploy` 重建。
- **结果**：140 个包全部解析到 Linux cp312 轮子；`.venv` 重建为 6.5 GB，`pyvenv.cfg` 不再含 `C:\`。
- **耗时**：约 47 分钟（下载 torch 514 MB、cudnn 495 MB、triton 272 MB 等，链路约 1.8 MB/s）。

### 4.2 `test_license_guard` 把旧环境备份当成未登记模块（A5 失败）

- **现象**：`AssertionError: 未登记模块导入了 ultralytics`，命中路径全部在 `.venv.windows-backup/Lib/site-packages/` 下。
- **根因**：测试用 `ROOT.rglob("*.py")` 扫描仓库，只用 `".venv" in p.parts` 排除环境目录。
  该判据是**精确匹配目录名**，`.venv.windows-backup` 不是 `.venv`，因此没被排除。
  Windows 上没有这个备份目录，所以问题只在迁移期出现。
- **修复**（`tests/unit/test_license_guard.py:29-32`）：改为按前缀排除，覆盖一切 `.venv*` 备份目录。

```python
if any(part.startswith(".venv") or part == "build" for part in p.parts):
    continue
```

- **说明**：这只修测试的目录排除判据，不放宽 `ultralytics` 的实际审计范围；
  `ALLOWED_ULTRALYTICS` 白名单未改动。
- **保留理由**：旧备份删除后该用例已能通过，但判据本身是缺陷——任何 `.venv*` 备份目录
  （如 `.venv.bak-2026…`）都会再次触发同样误报，故保留前缀判定而不是回退成精确匹配。

### 4.3 `test_external_local_relative_backslashes` 断言比较了两个不同路径（A5 失败）

- **现象**：`ExternalDataMissingError: paths.local.yaml 中 SCUT_ROOT=external\data 指向的目录不存在`。
- **根因**：测试建目录 `tmp_path / "external data"`（带空格），但被测值写的是 `external\data`。
  `native_path()` 会把反斜杠规范成 `/`，得到 `external/data`（不是 `external data`），
  两者永远不相等。这是测试自身笔误，与平台无关——在 Windows 上同样会失败（该用例此前未被跑到）。
- **修复**（`tests/unit/test_paths.py:136-142`）：把目录改为 `tmp_path / "external" / "data"`，与反斜杠规范化的结果一致。

### 4.4 `ruff format --check` 不通过（A3 失败）

- **现象**：16 个文件待格式化，典型差异是「本可放在一行 100 列内，却已被拆成多行」，是 88 列风格残留。
- **判定**：**不是迁移引入的回归**。三条证据：
  1. 对 `HEAD` 的干净导出树运行同一条命令，同样报这 16 个文件；
  2. 这 16 个文件的最后修改提交都在迁移之前的 `b4f2a1a` / `1ca59cd` / `4a5aeeb`；
  3. `docs/m3_severity_report.md:33` 在 2026-11-25 就已记录「`ruff format --check` 目前不通过（16 个文件待格式化）」。
- **处理**：执行 `ruff format src scripts tests`。该工具只调整空白与换行，不改语义；
  结果 `16 files reformatted, 186 files left unchanged`，A3 转为通过，A2 仍通过。
- **注意**：这次格式化使 16 个文件的改动进入本次提交。它们是纯格式变更，不含逻辑修改。

## 5. 边界与清理

按计划 §5 的边界**保持原样**的项：

- `NW_data/`、`data/splits/`、`data/manifests/`：只读数据，未修改。
- `uv.lock`：未因依赖版本问题改动（`uv sync --locked` 直接通过）。
- 系统级配置：未使用管理员权限，未改系统目录与启动项。

旧环境备份 `.venv.windows-backup`：**已于 2026-12-10 按项目负责人指示删除**，回收 1.5 GB。

删除前四项确认全部通过：

| 确认项 | 结果 |
|---|---|
| 目标是确切路径（非通配、非父目录） | `readlink -f` 与预期路径逐字符相等 |
| 无进程占用 | 遍历 `/proc/*/cwd` 与 `cmdline`，命中数 0 |
| 已有可用替代 | `.venv/bin/python` 为 3.12.3，可 `import grid_ice_vision` |
| 可随时重建 | `uv.lock` 在位，`uv 0.13.13` 可用 |

删除后复测：`ruff check` 通过、`pytest tests/unit` 685 项通过、`health_check.py` 返回 `ok: true`。
该备份只是 Windows 版 110 个 `dist-info` 的旧环境，删掉不影响任何代码或数据；
Windows 端如需重建，在 Windows 上执行一次 `uv sync --locked` 即可。

## 6. 复现步骤

```bash
cd "<工作区根>/grid-ice-vision"   # 路径含中文与空格，必须加引号
export PATH="$HOME/.local/bin:$PATH"

# 1) 重建环境（若 .venv 为其他平台版本，先改名保留）
uv sync --locked --extra dev --extra serve --extra deploy

# 2) 全套检查
.venv/bin/python -m ruff check src scripts tests
.venv/bin/python -m ruff format --check src scripts tests
.venv/bin/python -m mypy src
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/demo_synthetic.py
.venv/bin/python scripts/health_check.py --json

# 3) GPU 与服务
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
.venv/bin/python -m grid_ice_vision.cli serve --host 127.0.0.1 --port 8000
# 另开一个终端验证，然后停止服务
curl -s http://127.0.0.1:8000/v1/health
```

## 7. 已知事项：集成测试耗时

`tests/integration` 在本机实测 920 秒（约 15 分 20 秒），是全套检查里最慢的一段。
主要是 ONNX 数值一致性等用例。跑 `pytest tests -q` 时按 20 分钟以上预留时间；
可用 `tmux` 后台执行并轮询日志。
