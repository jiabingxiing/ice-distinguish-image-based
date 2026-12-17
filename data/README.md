# data/

四级数据流（§11.2），目录骨架入库，内容不入库：

| 目录 | 内容 | 规则 |
|---|---|---|
| `raw/` | 原始下载/采集 | **只读，永不修改** |
| `external/` | 第三方数据集（许可待确认） | 只读，**不参与训练** |
| `interim/` | 去重、裁切、格式转换中间产物 | 可重建 |
| `processed/` | 训练就绪（图像 + 掩码 + COCO） | 由脚本生成 |
| `manifests/` | 版本化清单（JSONL） | 每次训练绑定一个 |
| `splits/` | 划分索引（JSONL） | **不入库**：含客户台账信息；seed 固定，由脚本重建 |

生成方式：

```bash
uv run python scripts/build_manifests.py --root data/processed/icing --out data/manifests/icing_v1.jsonl
uv run python scripts/split_manifest.py --manifest data/manifests/icing_v1.jsonl
uv run python scripts/validate_dataset.py --manifest data/manifests/icing_v1.jsonl --check-sha
```

> 用 `uv run`（或 `.venv/Scripts/python.exe`）。裸 `python` 在本机是 3.13 全局解释器，导入不到本项目包。

## SCUT 实测库登记台账（P0 清洗建集结果，2026-11-25）

外部库经 `common/paths.py::scut_root()` 解析（环境变量 → `configs/paths.local.yaml` → 项目外约定位点），
**不入库**。审计脚本：`scripts/audit_scut.py`；完整报告写 `artifacts/reports/scut_audit.json`。

| 项目 | 实测值 | 备注 |
|---|---|---|
| CSV 行数 / 磁盘图数 | 7,297 / 7,296 | 缺 1 图：`2018/8ab1536997a848e68697cdf781c181dd` |
| 可解码 / **损坏** | **7,244** / **52** | 损坏图为 JPEG 截断或 SOS 非法，已由 `build_scut_manifest.py` 100% 剔除 |
| 四类纯净分布（可解码） | `rime` 3,235 / `glaze` 1,523 / `wet_snow` 1,469 / `mixed` 1,017 | 移除 `<50 并入 mixed` 污染规则 |
| SHA-256 / pHash 去重 | 唯一 SHA-256 7,134（94 组精确重复）；pHash 簇 3,943（跨终端 1 组已并入同原子组） | `Monitor-Holdout` 跨终端零近重复泄漏 |
| 低清（≤704 px 宽）占比 | **93.2%** | 分母为可解码 7,244 张：640×480: 5,395；704×576: 1,142；320×240: 206；352×288: 6 |
| 高分辨率 | 1280×720: 455；1920×1080: 25；1024×768: 15 | 与旧方案「≥1080P」假设差距大 |
| 终端 / 局 / 跨年终端 | 382 / 24 / **179** | 跨年终端必须整终端留出，否则背景泄漏 |
| 冻杯（三天风速全 0） | **1,411 行（19.3%）** | 风速置 `NaN`，交给原生支持缺失值的梯度提升树（v2.2 T25 用 scikit-learn 的 `HistGradientBoostingClassifier`；本仓不依赖 CatBoost） |
| 双无冰噪声候选 | **18 张** | 已复核含标签冲突/无冰噪声，打标 `noise_candidate=true`（训练默认排除），详见 `artifacts/reports/scut_noise_candidates.json` |

划分索引（`scripts/build_scut_manifest.py --seed 42 --with-sha`，纯净 7,244 张）**不入库**：
产物逐图带 `bureau` / `tower` 等客户台账字段，不适合随公开仓库分发。需要时本地重建：

```bash
uv run python scripts/build_scut_manifest.py --seed 42 --with-sha
# 产出 data/splits/{scut_monitor_v2,scut_temporal_v2}.jsonl
```

重建结果应与下表一致（用于校验脚本未漂移）：

| 协议 | train | val | test |
|---|---|---|---|
| A · Monitor-Holdout | 4,970（472 组） | 747（93 组） | 1,527（98 组） |
| B · Temporal-Holdout | 4,473（≤2016） | 2,295（2017） | 476（2018） |

协议 A 的 382 个终端及跨终端近重复簇互斥，无跨 split 泄漏；四类覆冰在三个 split 中均有覆盖，已过 `assert_no_leakage` 与 `sha256` 校验。

> 校验清单要**按协议分别**跑 `scripts/validate_dataset.py`。把两个协议的清单放进同一次校验，
> 会把「同一终端在协议 A 是 val、在协议 B 是 train」误报成泄漏（2026-12-06 实测）。

## 形状标签词表（v2.2 T11，2026-12-06）

清单 `labels` 里四列形状标签各有两个字段：英文映射值与 CSV 原文（`*_shape_raw`）。映射表在
`scripts/build_scut_manifest.py` 的 `SHAPE_FIELDS`；出现词表外的取值时构建直接失败，不再静默写成 `unknown`。
词表报告写 `artifacts/reports/scut_shape_vocab.json`。

| CSV 列 → 英文字段 | 英文取值 | 取值与计数（可解码 7,244 张） |
|---|---|---|
| `InsulatorShapeV` → `insulator_shape_v` | `all` `top` `middle` `bottom` `none` | 全部覆冰 5,497、上端覆冰 659、无覆冰 551、下端覆冰 356、中部覆冰 181 |
| `InsulatorShapeH` → `insulator_shape_h` | `uniform` `left_heavy` `right_heavy` `none` | 两侧覆冰较均匀 3,723、覆冰左侧轻右侧重 1,696、覆冰左侧重右侧轻 1,275、无覆冰 550 |
| `LineShapeH` → `line_shape_h` | `near_circular` `polygonal` `flake` `polygonal_needle` `fan` `elliptical` `none` | 无覆冰 4,366、近圆形 830、多棱形 801、片状形 667、多棱针状形 347、扇形 196、椭圆形 37 |
| `LineShapeV` → `line_shape_v` | `serrated` `saw_shaped` `none` | 无覆冰 4,379、锯齿状 1,771、锯形 1,094 |

- 导线两列的中文取值是覆冰的**形状**，不是分布。按取值推断 `LineShapeH` 是截面形状、`LineShapeV` 是沿导线方向的形状；字段含义**未确认**，确认方法：向数据提供方索取字段定义。
- `ObjectType` 为「未包含线路」的行（CSV 口径 632 行）没有导线：导线三项目标对它们不适用，评估时剔除，不记成「无覆冰」。
- 可评估的目标共 7 个，定义在 `src/grid_ice_vision/data/shape_targets.py` 的 `SHAPE_TARGETS`；评估脚本是 `scripts/eval_shape_targets.py`。

## 图像 + 微气象融合清单（2026-12-14）

融合清单由 `scripts/build_ice_type_fusion_manifest.py` 生成，沿用 Monitor-Holdout 的整终端划分。
当前状态清单 7,244 行；future6h 清单 1,199 对（train/val/test=843/92/264）。
默认 `include_today=false`：CSV 的 `Today_*` 是整日统计，可能包含图像拍摄后的信息，
因此严格因果变体只使用前日/昨日 18 列；27 列中的当日 9 列写 `null` 且 mask=false。
18 列总体缺失率 9.43%，其中风速缺失较多；缺失值保留 mask，标准化参数只在 train 拟合。

| 产物 | SHA-256 |
|---|---|
| `data/manifests/scut_ice_type_met_v1.jsonl` | `c41e47268a1ea1e9ccaaed01e86f6a10335a153139528232552bfa37d3bc9393` |
| `data/manifests/scut_ice_type_future6h_v1.jsonl` | `da5558eed78730616b26c44a954ac687e10191d6e4883c0ae6d5e86f70ce5f3c` |

```bash
uv run --extra fusion python scripts/build_ice_type_fusion_manifest.py --config configs/data/ice_type_fusion.yaml
uv run --extra fusion python scripts/validate_dataset.py --manifest data/manifests/scut_ice_type_met_v1.jsonl --check-sha
uv run --extra fusion python scripts/validate_dataset.py --manifest data/manifests/scut_ice_type_future6h_v1.jsonl --check-sha
```
