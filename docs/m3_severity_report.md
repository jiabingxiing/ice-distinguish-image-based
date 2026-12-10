---
doc_type: record
status: active
topic: m3-severity
canonical: false
scope: project
---
# M3 双轨严重程度：CPU 可交付部分的实现与验证报告

> **范围**：计划 §5.1 里程碑 M3 中**不依赖训练权重**的部分。
> **环境**：本机 Ryzen 7 4800U（8C/16T）/ 16 GB / 无 GPU / 当时 torch 2.14.1+cpu（现役版本见 `uv.lock`）。
> **结论先行**：Track A 的**计算链路已打通并可用**；偏冰分布的**阈值判别力尚未验证**
> （本轮实测低于多数类基线），必须等 M2 分割权重到位后校准，**不得**对外宣称精度。

---

## 1. 本轮交付物

| 组件 | 文件 | 状态 |
|---|---|---|
| 绝缘子面积变化率 `Pa` / 桥接率 / 偏冰分布 | `src/grid_ice_vision/features/severity/insulator_pa.py` | ✅ 已实现 + 27 项单测 |
| 同终端基准检索与 ECC 配准 | `src/grid_ice_vision/application/baseline_matcher.py` | ✅ 已实现 + 22 项单测 |
| 变步长 EKF（支持 1–6 h 真实采样） | `src/grid_ice_vision/application/temporal.py` | ✅ 已升级 + 11 项新单测 |
| 管线接线（`bridge=None` 缺陷修复） | `src/grid_ice_vision/application/pipeline.py:349` | ✅ 已修复 |
| 契约扩展（Track A 字段） | `src/grid_ice_vision/common/schemas.py::SeverityResult` | ✅ 向后兼容（全部带默认值） |
| 阈值配置 | `configs/model/pipeline.yaml`（`insulator_pa` / `baseline`） | ✅ 已登记 |
| 端到端验证脚本 | `scripts/eval_insulator_pa.py` | ✅ 可复现 |
| 合成厚度 MAPE 回归 | `scripts/eval_thickness_mape.py` | ✅ **MAPE 1.60%，超软目标** |
| 几何量算性能优化（55×） | `src/grid_ice_vision/features/severity/geometry.py` | ✅ 已修复 + 性能回归测试 |

**质量门禁（2026-11-25 复测，torch 2.15.0+cpu）**：`ruff check` 通过；`mypy --strict` 68 文件通过；
`pytest` **437 passed / 2 skipped**（skip 的是缺 `artifacts/baseline.json` 的 e2e 回归）。
注意 `ruff format --check` 当时**不通过**（16 个文件待格式化），与 `ruff check` 无关。
2026-12-10 的 Ubuntu 24.04 迁移已执行 `ruff format src scripts tests`，该项现已通过；详见 [`records/ubuntu-migration-2026-12-10.md`](records/ubuntu-migration-2026-12-10.md)。

---

## 2. 关键修复：`bridge_ratio` 硬编码 None

计划 §3.4.4 指出 `pipeline.py:349` 存在 `bridge=None` 缺陷，导致桥接率永远不参与告警定级。
本轮修复后：

- 绝缘子 ROI 的 `bridge_ratio` 由 `compute_insulator_pa()` 实算，并**同时**写入
  `SeverityResult.bridge_ratio` 与 `IcingResult.bridge_ratio`；
- `classify_level(..., bridge=bridge)` 现在能真正参与 I–IV 级判定；
- 非绝缘子 ROI（导线/杆塔）仍为 `None` —— 桥接率对它们没有物理定义，不虚构数值。

---

## 3. 变步长 EKF：修正一个系统性失真

原实现固定 `dt_minutes=15`。实测 SCUT 真实采样间隔分布（6,888 个相邻间隔）：

| 间隔区间 | 占比 |
|---|---|
| ≤ 15 min | 5.2% |
| 15 min – 1 h | 16.7% |
| **1 – 6 h** | **45.3%** |
| 6 – 24 h | 16.2% |
| 1 – 7 天 | 6.4% |
| > 7 天 | 10.3% |

**中位间隔 = 2.0 小时。** 固定 15 min 意味着多数情况下步长偏差达 8 倍。

实测失真量（每步观测 +1 mm，7 步）：

| 步长 | 收敛增长率 |
|---|---|
| 15 min（原硬编码） | **3.915 mm/h** |
| 120 min（真实） | **0.499 mm/h** |
| 360 min | 0.167 mm/h |

**高估 7.8 倍。** 这会直接把 I 级误升到 III 级。修复后：
- `update(z, dt_minutes=Δ)` 支持真实间隔，`None` 时退回配置默认值（向后兼容）；
- `replay(history, timestamps=[...])` 按 ISO 时间串自动求间隔；
- 步长夹取到 `[1 min, 24 h]`，超界视为序列断裂；
- `EKFState.dt_minutes` 回写实际步长，`SeverityResult.dt_minutes` 可审计。

---

## 4. 端到端验证结果（真实 SCUT 数据）

脚本：`scripts/eval_insulator_pa.py` → `artifacts/reports/m3_track_a_smoke.json`

| 指标 | 结果 | 判读 |
|---|---|---|
| 参与终端 | 40（各 ≥3 帧） | — |
| 基准匹配成功 | **121 / 158（76.6%）** | 链路可用 |
| ECC 相关不足被拒 | 22 | fail-closed 生效 |
| 配准失败 | 13 | — |
| IoU 不足被拒 | 2 | — |
| Pa 样本数 | 143 | — |
| Pa 中位数 | **−4.11%** | 有信号，非恒零 |
| Pa 负值占比 | 60.8% | 见下方归因 |

### 4.1 Pa 为负的归因（诚实说明）

60.8% 的 Pa 为负，即「当前帧设备轮廓比基准帧更小」。这不是算法错误，而是**基准选择不当**：

- SCUT **没有**「同机位无冰期」的显式标签；本轮用「每个终端的最早一帧」近似基准；
- 但 SCUT 76.0% 的绝缘子标注本身就是「全部覆冰」——最早一帧往往**已经覆冰**；
- 因此基准并不"无冰"，Pa 的物理含义被削弱，负值反映的是取景/姿态抖动而非融冰。

**正确做法**（需业务方配合）：从 23.6 万张未清洗归档池中，按 `monitorId` 检索**晴好天气、
标签为无覆冰**的帧建立真正的基准库。本轮不具备该数据。

### 4.2 偏冰分布判别力：**未通过验证**

| 维度 | 本轮一致率 | 多数类基线 | 是否优于基线 |
|---|---|---|---|
| 纵向（`InsulatorShapeV`） | 46.9% | **76.0%**（全部覆冰） | ❌ 否 |
| 横向（`InsulatorShapeH`） | 31.5% | **51.2%**（两侧均匀） | ❌ 否 |

**必须说清楚**：这**不能**归因为算法设计错误，也**不能**归因为算法已验证可用。真实原因是
本轮没有分割权重，掩码由确定性启发式（Otsu + 最大连通域）生成，该掩码不具备区分伞裙
上下/左右冰分布的能力。

因此：
- 阈值（`band_all_min` / `uniform_tol` 等）目前只是**初值**，已在 YAML 中标注「未经有效验证」；
- 计划 §1.3 的「分布状态准确率 ≥ 0.80」硬门槛：**未验证**；
- 该指标只有在 M2 分割 Dice ≥ 0.70 之后才有意义。

---

## 5. 性能：发现并修复一个 55× 的隐藏瓶颈

### 5.1 根因

`measure_widths()` 对**每个截面**各调用一次 `map_coordinates(order=3)`。scipy 在该参数下
默认每次都会对**整幅图**重做 `spline_filter`。400×400 竖向设备、95 个截面：

| 实现 | 耗时 |
|---|---|
| 逐截面隐式滤波（原实现） | **427 ms** |
| 预滤波一次 + `prefilter=False` | **7.8 ms** |

**55× 加速，且宽度数值逐位一致**（同一插值核，只是把可复用计算提出来做一次）。
这正是单帧 CPU P95 能否满足 180 ms 的关键。

### 5.2 附带修复：碎片化掩码的退化保护

BFS 是纯 Python 逐像素迭代，复杂度 O(骨架像素数)。真实设备骨架仅数百像素，
但**碎片化掩码**（如随机权重分割头）可生成 88,075 px 骨架，单次测量 **992 ms**。

新增 `MAX_SKEL_PX = 20_000` 上限：超限抛 `ValueError`，由 `pipeline.py` 既有的
`except ValueError` 分支降级为 `visual_only + requires_review=True`。
病态输入耗时从 992 ms 降至 **19.6 ms**，且不会静默输出可疑厚度。

### 5.3 优化后实测

| 项目 | 结果 | 门槛 | 判定 |
|---|---|---|---|
| `measure_widths` 512×512 真实形态 | **57.8 ms** | — | — |
| `compute_insulator_pa` 512×512 | **2.7 ms** | — | — |
| 全链路 480×640 p50 | **113.2 ms** | — | — |
| 全链路 480×640 **p95** | **122.7 ms** | ≤ 180 ms | ✅ **达标** |
| 200 帧长稳 | **0 异常**，8.38 fps | 0 异常 | ✅ **达标** |

> 注：本次压测为**随机权重**，管线在执行到 T2 后无资产命中，故**未覆盖 Track A 内部路径**。
> Track A 各算子的独立耗时已单列于上表，但「资产命中 + Track A 全开」的端到端 p95
> 仍需在 M2 权重到位后重测。

---

## 6. 与计划验收标准的对照

| 计划 M3 验收项 | 本轮状态 | 实测 |
|---|---|---|
| 绝缘子横/纵分布准确率 ≥ 0.80 | **未验证** | 缺分割权重；本轮一致率低于多数类基线 |
| **合成厚度 MAPE ≤ 12%** | ✅ **已验证（1.604%）** | 优于 8% 软目标；n=20（`gt≥3mm`），MAE 0.207 mm |
| **宽度误差 ≤ 0.5 px** | ✅ **已验证（0.155 px）** | 优化后复测未退化 |
| **`640×480` CPU 端到端 P95 ≤ 180 ms** | ✅ **已验证** | 两个数都出自本机：`artifacts/benchmark.json` 为 **132.4 ms**（n=3），§5.3 的 **122.7 ms** 为优化后复测；均用随机权重，Track A 全开路径待 M2 后复测 |
| **1,000 帧压测 0 异常** | ✅ **已验证（0 异常 / 7.99 fps）** | 125.1 s 完成 |
| 异盘复制实跑回归 100% 一致 | ✅ **已完成** | M0 迁移演练退出码 0 |

### 6.1 合成厚度 MAPE 明细

`scripts/eval_thickness_mape.py`，4 种截面 × 6 档厚度。**MAPE 只在 `gt ≥ 3 mm` 上统计**
（`AGENTS.md` §3 口径），4 个 `gt < 3 mm` 样本已剔除并单列。

| 截面模板 | MAPE |
|---|---|
| 圆筒形 `cylinder` | 0.957% |
| C2 薄新月 | 1.111% |
| C7 厚新月 | 3.063% |
| C11 D 形 | 1.286% |
| **合计（n=20）** | **1.604%** |

**MAE = 0.207 mm。** 最大单项误差出现在 `c7` 的细厚度端（`t_px=1`，`gt=1.92 mm`，误差 31.4%），
该样本因 `gt < 3 mm` 已按口径剔除，不影响 MAPE，但说明**薄冰段相对误差偏大**，
现场应用需对 `d_eq < 3 mm` 的结论加 `requires_review`。

---

## 7. 下一步（GPU 到位前的剩余可做项）

1. ~~合成真值回归~~ —— **已完成**，MAPE 1.604%。
2. ~~1,000 帧压测~~ —— **已完成**，0 异常。
3. ~~基准库索引脚本~~ —— **已完成**（`scripts/build_baseline_index.py`，合成帧单测通过）。等业务方提供无冰帧并人工确认后，再生成正式索引。

---

## 8. 未验证事项汇总

- 偏冰分布判定的判别力（需 M2 分割权重）
- `Pa` 在真正无冰基准下的数值合理性（需无冰期基准库）
- 资产命中 + Track A 全开的端到端 p95（需 M2 检测权重）
- 与力学 `Fm` 的互校相关系数 `r ≥ 0.80`（需业务方拉力台账）