# docs/ 索引

远程仓库：<https://github.com/jiabingxiing/ice-distinguish-image-based>（公开，默认分支 `main`）。

本目录承载验证记录与设计文档。**计划文档不在本目录**，唯一真源是工作区根
[`../../plans/`](../../plans/README.md)。代码本身见仓库根 `src/`。

## 计划与需求（链接到 `../../plans/`）

> 2026-11-27 起，5 份计划副本已从本目录删除，避免双真源漂移。恢复方式见
> [`../../plans/README.md`](../../plans/README.md) §4。

| 文档 | 内容 | 状态 |
|---|---|---|
| [`v2.2 真实基线与类型分类提升`](../../plans/电网覆冰智能识别_v2.2-真实基线与类型分类提升-实现计划.md) | v2.2 真实基线、类型分类提升、工程缺口 | **现役** |
| [`v2.1 性能寻优与 DTL-IceNet 融合`](../../plans/电网覆冰智能识别_v2.1-性能寻优与DTL-IceNet融合-实现计划.md) | v2.1 算法寻优与 DTL-IceNet 融合 | 有效 |
| [`v2.0 实现计划`](../../plans/电网覆冰智能识别_v2.0-实现计划.md) | v2.0 实现计划（架构、里程碑、验收口径） | 有效 |
| [`纯 CPU 代码改进`](../../plans/电网覆冰类型识别_纯CPU代码改进-实现计划.md) | 纯 CPU 冰型识别改进实施计划 | 有效 |
| [`数据可行性需求调研报告 v1.0`](../../plans/数据可行性需求调研报告_v1.0.md) | 数据可得性、许可与体量调研 | 有效 |
| [`IMPLEMENTATION_PLAN.md`](../../plans/IMPLEMENTATION_PLAN.md) | 合并版实现计划 v1.0 | 归档 |
| [`1125 思考.md`](../../plans/1125%20思考.md) | 纯 CPU 路线前期思考与数据观察 | 参考 |
| `数据需求清单_v1.0.xlsx` | 逐项数据字段与来源清单（二进制，不入 git） | 配套表格 |
| `current-alternative-plans/plan1.md`、`plan2.md`、`plan3.md`、`plan5.md` | 早期候选方案（已归档；`plan4.md` 为 0 字节空文件，2026-11-27 已删除） | 归档 |
| `_data_inventory_build/` | 生成上面 xlsx 的构建脚本 | 工具 |

## 技术决策与验证

| 文档 | 内容 |
|---|---|
| `architecture.md` | 分层架构与依赖方向 |
| `acceptance_targets.md` | 验收指标口径（硬门槛 / 软目标 / 文献参考） |
| `severity_rubric.md` | 覆冰程度分级标准 |
| `annotation_guide.md` | 标注规范（§9 为 SCUT 专家复核任务包） |
| `api_csg_adapter.md` | 主站适配接口与批量接口的默认契约（字段协议未确认） |
| `annotation_effort_estimate.md` | 标注工作量实测估算 |
| `decisions/ADR-*.md` | 架构决策记录 |
| `model_cards/` | 模型卡片 |

## 实测报告

| 文档 | 内容 |
|---|---|
| `cpu_fallback_assessment.md` | CPU 回退可行性与实测时延 |
| `cpu_training_budget.md` | CPU 训练预算 |
| `cpu_ice_type_baseline.md` | SCUT 真实基线、形状目标与类型分类实验 |
| `m3_severity_report.md` | M3 严重程度 Track A 验证 |
| `p2_smoke_report.md` | P2 检测冒烟结果 |
| `perf_ablation_v21_report.md` | v2.1 Stage 2 受控性能寻优与消融对比 |
| `public_validation_matrix.md` | 公开数据验证矩阵与许可状态 |
| `weather_p1_report.md` | 天气侧 P1 基线 |
| `field_domain_check.md` | 现场域差检查 |
| `data_license_ledger.md` | 数据许可台账（含待确认项） |

> 说明：`data/splits/*.jsonl` 不入库（含客户台账信息），由
> `scripts/build_scut_manifest.py` 以固定 seed=42 重建，详见 [`../data/README.md`](../data/README.md)。
>
> 计划引用一律用 `../../plans/<文件名>`（两个 `../`：先出 `docs/`，再出仓根）。
> 旧的 `../plans/…` 写法已全部修正。
