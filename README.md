# grid-ice-vision

面向**输电线路固定监控与无人机巡检图像**的覆冰 / 降水视觉识别系统。

输出三类结构化结果：**降水相态（视觉）** + **部件覆冰状态** + **覆冰程度（含物理量纲）**，
以统一 JSON 契约接入电网运维平台。

> 远程仓库：<https://github.com/jiabingxiing/ice-distinguish-image-based>（公开，默认分支 `main`）。
> 本仓库是 `../plans/IMPLEMENTATION_PLAN.md`（合并版 v1.0）的代码落地，
> 当前实施基线为 `../plans/电网覆冰智能识别_v2.2-真实基线与类型分类提升-实现计划.md`（v2.2）。
> 上一版为 v2.1。计划与调研文档的唯一真源是工作区根 `../plans/`，本仓库 `docs/` 只放验证记录与设计文档。
> 本文件只描述**怎么跑**与**边界在哪**。

---

## 1. 先说清楚不做什么

这一节比后面的技术细节都重要。任何对外交付都必须带上这几条。

| # | 不承诺 | 原因 |
|---|---|---|
| 1 | 不承诺从单张 RGB 判定「正在下冻雨」 | 冻雨与普通雨在可见光下表观高度相似；系统只输出「视觉相态」与「疑似 glaze 证据」 |
| 2 | 不承诺无标定条件下的绝对冰厚 | 无尺度参考时 `d_eq_mm = null`，只给覆盖率与视觉等级 |
| 3 | 不承诺冰雹类别的自动化精度 | 样本近乎不可获取；策略为「检测到即告警 + 人工确认」 |
| 4 | 不承诺夜间 / 红外性能 | 无夜间标注数据；夜间 `quality.status` 直接置 `unusable` |
| 5 | 不用图像模型替代运行管理判断 | I–IV 级预警必须人工复核后才可下发处置指令 |
| 6 | MVP 阶段不做端到端多任务共享骨干 | 小样本下负迁移风险高于收益，留作 P4 消融 |
| 7 | 不承诺「无现场数据也能达到生产精度」 | 公开数据只能建立方法与基线；生产精度以现场数据到位为前提 |

**没有 Set-D（现场精标集）之前，不得宣称「可用于生产」。**

---

## 2. 安装

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,serve,deploy]"
```

Linux / macOS 把 `.venv/Scripts/python.exe` 换成 `.venv/bin/python`。

> 仓库带 `uv.lock`（当前锁 torch 2.15.0 / torchvision 0.29.2 / timm 1.0.31 / numpy 2.5.5）。
> 本机遗留的 `_editable_impl_grid_ice_vision.pth` 记录的是**当前**绝对路径；
> 项目整体换盘或换目录后必须先跑 `uv run python scripts/preflight.py` 核对，否则解释器启动失败。
> 注意用 `uv run` 或 `.venv/Scripts/python.exe`，不要用裸 `python`（本机 PATH 上是 3.13 全局解释器）。

## 3. 跑起来

```bash
# 单元测试（不需要任何数据与权重）
uv run pytest tests/unit -q

# 全量检查（ruff + mypy + 全部测试）；本机没有 make，用 just
# ⚠️ just check 在本机间歇性可用（2026-12-08 实测 5 次：2 次失败、3 次通过）；
#    失败原因是 WSL 偶发启动异常，改用下面三项等价命令（已实测通过）：
#    .venv/Scripts/python.exe -m ruff check src scripts tests
#    .venv/Scripts/python.exe -m mypy src
#    .venv/Scripts/python.exe -m pytest tests -q
just check

# 合成数据自检：验证几何量算链路（不需要真实数据）
uv run python scripts/demo_synthetic.py

# 单图推理（`--image` 必须指向真实存在的文件；configs/model/pipeline.yaml 的 weights 默认全 null，
# 即模型用随机初始化权重，只用于验契约，不产生任何有意义的精度）
uv run giv infer --image <你的图.jpg> --config configs/model/pipeline.yaml

# 启动服务
uv run giv serve --config configs/model/pipeline.yaml --port 8000
```

> `giv infer` 目前**没有** `--random-weights` 选项，仓库内也**没有** `samples/demo.jpg`；
> 自带的合成自检是 `scripts/demo_synthetic.py`。

### 真实基线、标签审计与回归（v2.2，需要本机 SCUT 清单与特征缓存）

```bash
# 7 个形状目标（覆冰有无、偏冰分布、导线覆冰形状）在冻结特征上的真实基线
# 默认按目标选分类头；结果与读法见 docs/cpu_ice_type_baseline.md §6
uv run python scripts/eval_shape_targets.py --protocol monitor_holdout

# 标签噪声审计：训练行只在 train 内做折外预测，输出自置信度排序表
uv run python scripts/audit_label_noise.py --protocol monitor_holdout

# 评估冰型四分类并写出回归指标；再对照入库基线（configs/regression/）跑 e2e 回归
uv run python scripts/evaluate_ice_type.py --protocol monitor_holdout --split test
uv run pytest tests/e2e -q

# 换骨干抽特征。换骨干、换池化或开背景抑制时必须带 --feature-tag，否则脚本拒绝运行
uv run python scripts/extract_ice_type_features.py --backbone convnext_tiny.in12k_ft_in1k --feature-tag cnxt
uv run python scripts/derive_protocol_cache.py --feature-tag cnxt   # 同一批图只前向一次，派生 Temporal 协议

# 人工复核任务包（图像含客户信息，只留本机内网）
uv run python scripts/export_review_package.py --task relabel --n 300
uv run python scripts/export_review_package.py --task prelabel_review --n 300

# 批量接口性能基准：只使用合成图和随机权重
uv run python scripts/benchmark_batch_api.py --rounds 5

# 业务方人工确认无冰帧后，再建基准索引；不会根据 ice_type=none 自动认定无冰
uv run python scripts/build_baseline_index.py --manifest data/manifests/baseline_frames.jsonl
```

服务接口与批量接口见 `docs/api_csg_adapter.md`。主站字段协议**未确认**，只用于联调。
标注任务包的操作步骤见 `docs/annotation_guide.md` §9。两个任务包各 300 个任务，最终版在 `artifacts/review_package_v2/`。

### 天气分类（P1，WEAPD / CC0）

```bash
# 1. 下载并解压 WEAPD（DOI 10.7910/DVN/M8JQCR，约 620 MB）
#    Windows 无 7-Zip 时可用 conda 自带的 bsdtar：bsdtar -xf weapd.rar

# 2. 建 manifest：11 类 → 8 类，丢 4 类，pHash 近重复聚类分组
uv run python scripts/build_weather_manifest.py \
    --src data/raw/weapd/dataset --out data/manifests/weather_v1.jsonl

# 3. 校验（分组泄漏 + 哈希）
uv run python scripts/validate_dataset.py --manifest data/manifests/weather_v1.jsonl

# 4. 训练（CPU 约 6 min/epoch）
uv run giv train precip --config configs/train/precip.yaml

# 5. 评估：逐类 P/R/F1 + 混淆矩阵 + ECE
uv run python scripts/eval_weather.py --config configs/train/precip.yaml --split test
```

> 预训练权重需经镜像：`configure_hf_mirror()` 已在 `train` 入口自动调用。
> 若手动跑脚本，先 `export HF_ENDPOINT=https://hf-mirror.com`。

## 4. 目录约定

```
configs/     所有阈值与超参（features/ 内禁止魔法数字）
src/grid_ice_vision/
  common/        契约（Pydantic）、配置、日志、常量
  data/          manifest、分组划分、Dataset、增强、采样器
  features/      quality | precipitation | detection | ice | severity  ← 只做算法
  training/      引擎、损失、回调、checkpoint
  evaluation/    分类 / 检测 / 分割 / 厚度指标
  application/   pipeline 编排、EKF、预警规则、证据图
  deployment/    ONNX 导出、运行时、benchmark
  service/       FastAPI
scripts/      数据转换、合成、校验、导出
docs/         架构、标注规范、等级 rubric、许可台账、ADR、模型卡、公开数据验证矩阵、CPU 训练预算
tests/        unit（每次提交）/ integration（每次 PR）/ e2e（每日回归）
configs/regression/   入库的回归基线：只有指标、模型目录与清单哈希，不含台账内容
```

硬规则见 `AGENTS.md`。远程为 <https://github.com/jiabingxiing/ice-distinguish-image-based>；
本机未安装 pre-commit 钩子，提交前必须自己执行 `just check` 落实。

## 5. 模块边界（摘要）

- `features/severity/` **不 import 任何模型代码**，只接受 mask + 标定参数 —— 物理量算必须能脱离模型独立测试。
- `features/*` 不读写文件、不解析配置、不打印日志。
- 所有跨模块传递使用 `common/schemas.py` 的 Pydantic 对象。
- 阈值全部走 `configs/`，业务阈值必须可审计、可回滚。

## 6. 许可与合规

- **Ultralytics 分层治理**（ADR-0001 交付约束 + ADR-0005 寻优期放开）：寻优期允许 **6 个已登记模块** import `ultralytics`
  （`scripts/prelabel.py`、`scripts/prelabel_scut.py`、`scripts/train_yolo.py`、`scripts/run_ablation_v21.py`、
  `features/detection/yolo_backend.py`、`features/ice/yolo_seg_backend.py`）。**对外交付物不得含 Ultralytics**，
  必须能回退 `timm backbone + 自建 GFLHead` 链路；范围由 `tests/unit/test_license_guard.py` 守住。
- 生产链路的检测器为 `timm backbone + 自建 GFL 头`（Apache-2.0 / MIT 依赖链）。YOLO11n 后端只在寻优配置
  `configs/model/pipeline_v21_optimal.yaml` 里启用。
- 外部数据集的许可状态见 `docs/data_license_ledger.md`；**许可未确认的资源只能进 `data/external/`（只读、不参与训练）**。

## 7. 版本

- `0.2.0` — v2.2 基线、类型分类提升与工程缺口（方法 + 合成验证）。生产精度未验证。
- 覆冰类型主线仍为 v1。E1-cls 等新模型未通过采纳规则，不替换产品权重。
- `pyproject.toml` 与 `src/grid_ice_vision/__init__.py` 的 `__version__` 当前都是 `0.2.0`。
- 服务版本从 `grid_ice_vision.__version__` 读取，与包版本一致。
- `SCHEMA_VERSION` 保持 `1.0.0`，响应与清单 schema 未发生破坏性变更。
- **标签现状（2026-12-08 实测）**：本仓库**不留任何标签**。`git show-ref --tags` 为空。
  2026-12-07 打的本地标签 `archive/tmp-merged-2026-12-07`（历史可达敏感划分与未脱敏局名）
  已于 2026-12-08 删除；记录见 `docs/records/tag-cleanup-2026-12-08.md`。
- **分支现状（2026-12-07 实测）**：
  - 本地与远程统一为 `main`，完全同步（0 ahead / 0 behind）。
  - 2026-12-07 前本地分支名为 `master`、远程默认分支为 `main`，每次推送都要手写 `origin master:main`。
    现已改名对齐并设置上游追踪，`git push` / `git pull` 不再需要参数。
  - 2026-12-06 已把 v2.1 Stage 0 基础层与 v2.2 的 M1–M3 快进合入并推送。
  - v2.2 功能分支 `feat/v2.2-baseline-ice-type` 保留在 `b4f2a1a`。
  - `feat/dtl-icenet-casp-ellipse` 已完全合入 `main`，不再新增提交。
  - `feat/m0-paths-preflight` 与 `feat/v2-scut-upgrade` 两个分支已删除；其内容（`b708335`、`18d9110`）
    已被 `main` 包含。
- 远程仓库：<https://github.com/jiabingxiing/ice-distinguish-image-based>。
