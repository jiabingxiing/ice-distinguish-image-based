# AGENTS.md —— 仓库契约（写给所有参与的人与 Agent）

> 本文件是**硬规则**。
> 远程仓库：<https://github.com/jiabingxiing/ice-distinguish-image-based>（公开，默认分支 `main`）。
> 计划依据：`../plans/IMPLEMENTATION_PLAN.md` §9.2、§12、§15（v1.0 归档）；
> 现行实施计划是工作区根 `../plans/电网覆冰智能识别_v2.2-真实基线与类型分类提升-实现计划.md`（v2.2），
> 上一版为 `../plans/电网覆冰智能识别_v2.1-性能寻优与DTL-IceNet融合-实现计划.md`（v2.1），
> 再上一版为 `../plans/电网覆冰智能识别_v2.0-实现计划.md`（v2.0）。冲突时以版本新者为准。
> `plans/` 是计划唯一真源，`docs/` 不再保留计划副本（见 `../plans/README.md`）。
> ⚠️ 本机**未安装** pre-commit 钩子，`.github/workflows/` 在本机不执行。
> 规则靠提交前自己跑 §5 的检查落实，不要假设「CI 会拦」。

## 1. 模块边界（不可越界）

| 规则 | 原因 | 检查方式 |
|---|---|---|
| `features/*` 不读写文件、不解析配置、不打印日志 | 保证可单测、可复用 | code review + 单测 |
| `features/severity/` 不 import 任何模型代码 | 物理量算必须能脱离模型独立验证 | `tests/unit/test_thickness.py` 无 torch 依赖 |
| 阈值一律走 `configs/`，`features/` 内禁止魔法数字 | 业务阈值必须可审计、可回滚 | code review |
| `service/` 不 import `training/` | 训练依赖不得进入生产镜像 | code review |
| 跨模块传递必须用 `common/schemas.py` 的 Pydantic 对象 | 契约变更即报错 | `tests/unit/test_schemas.py` |
| `ultralytics` 只可在 6 个已登记模块 import | v2.1 寻优期放开许可限制，但依赖范围必须可审计 | `tests/unit/test_license_guard.py::ALLOWED_ULTRALYTICS` |

依赖方向：`common → data → features → training → evaluation → application → service`，禁止反向。

## 2. 数据红线

1. **分组键 = `site_id | camera_id | weather_event_id`**，同一 group 不得跨 split。
2. **合成数据只进 train**，`test` 中 `is_synthetic` 必须全为 false。
3. **许可未确认的资源只能进 `data/external/`**（只读、不参与训练）。
4. 每次训练必须绑定一个 manifest；正式训练集必须逐条带 `sha256`（`build_scut_manifest.py --with-sha` 生成；`data/manifests/scut_v2_*.jsonl` 与 `scut_ice_type_*.jsonl` 已带 sha，改动划分后须复核）。
5. 改动划分逻辑后必须跑 `scripts/validate_dataset.py`。

## 3. 指标口径

- 三栏制：**硬门槛 / 软目标 / 文献参考**。文献值只能作对照，写进报告时必须标注"不可比"。
- 覆冰厚度 MAPE 只在 `gt ≥ 3 mm` 样本上计算（`scripts/eval_thickness_mape.py::MAPE_MIN_GT_MM`）；不足 3 mm 的样本与 0 厚度样本必须剔除并单独报数量。
- 没有 Set-D（现场精标集）之前，**禁止**在任何材料中写"可用于生产"。

## 4. 目录与命名

- 包名 `snake_case`；仓库名 `kebab-case`；目录嵌套 ≤ 4 层。
- 根目录禁止 `train.py` / `test.py` / `utils.py` 等裸脚本；入口统一 `src/grid_ice_vision/cli.py`。
- 禁止 `temp/`、`runs/`、`exp2_final/`、`old_code/` 等噪音目录；实验产物写 `artifacts/`（gitignore）。
- 依赖单一事实来源：`pyproject.toml`。**禁止**同时存在 `setup.py` / `requirements.txt` / `poetry.lock`。
- 权重只放 `artifacts/<task>/<version>/`，不进 `src/`。

## 5. 提交前

```bash
just check     # Windows 推荐：ruff + mypy + pytest（justfile 已适配）
make check     # 需 Git Bash / WSL 提供 make，本机默认没有 make
```

> ⚠️ `just check` 在本机**间歇性可用**（2026-12-08 实测 5 次：2 次失败、3 次通过）。
> 失败原因是 `justfile` 用 `bash -c`，本机 `bash` 解析到 `C:\Windows\system32\bash.exe`（WSL），
> WSL 启动时偶发 `Failed to start the systemd user session` 与 `UtilAcceptVsock: accept4 failed 110`。
> 失败时用等价命令代替（2026-12-08 实测全部通过）：
>
> ```bash
> .venv/Scripts/python.exe -m ruff check src scripts tests
> .venv/Scripts/python.exe -m mypy src
> .venv/Scripts/python.exe -m pytest tests -q
> ```
>
> ⚠️ 不要用裸 `python`：本机 PATH 上是 Miniconda 3.13.13，`ruff`、`mypy`、`pytest` 均报 `No module named …`。

- 单独跑：`just lint` / `just type` / `just test`。
- 新增业务阈值 → 同时改 `configs/` 与文档，并在 PR 描述里说明依据。
- 新增字段到契约 → 给默认值；删改字段 → 升主版本并保留一个版本的兼容解析。
- 修改 `features/severity/` → 必须同时补/改单测（恒等、零、单调、密度四条不可删）。

## 6. 已知取舍（不要"顺手优化"掉）

- **Ultralytics 分层治理**（ADR-0001 交付约束 + ADR-0005 寻优期放开）：
  寻优期允许 6 个已登记模块 import；**对外交付物不得含 Ultralytics**，
  必须能回退 `timm backbone + 自建 GFLHead` 链路。详见 `docs/decisions/ADR-0005-*.md`。
- **不做端到端多任务共享骨干**：小样本下负迁移风险 > 收益，留作 P4 消融。
- **不承诺 INT8**：量化对覆冰边缘 IoU 的损伤未实测，先 FP16。
- **不做 LRP**：运维人员看不懂；卡尺叠加图才是有效解释。
- **不用伪标签**：无现场数据时伪标签无意义。
