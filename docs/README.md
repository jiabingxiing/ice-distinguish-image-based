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
| `decisions/ADR-0001-detector-license.md` | 检测器不用 Ultralytics，改自建 GFL 头（部分被 ADR-0005 修订） |
| `decisions/ADR-0002-measurement-tristate.md` | 厚度输出采用三态可信度，而不是「总是给个数」 |
| `decisions/ADR-0003-ice-type-head-gating.md` | 覆冰类型头（IceTypeGradeNet）冻结，不接线 |
| `decisions/ADR-0004-ice-type-cpu-unfreeze.md` | SCUT 纯 CPU 覆冰类型末端选择性微调回退与 Shadow 联调治理 |
| `decisions/ADR-0005-ultralytics-optimization-phase.md` | 放开 Ultralytics 用于算法寻优（修订 ADR-0001 的适用范围） |
| `model_cards/README.md` | 模型卡目录说明与模板 |
| `model_cards/ice_type_v1.md` | 覆冰类型四分类纯 CPU 基线模型卡（`ice_type_v1`） |
| `records/sensitive-branch-cleanup-2026-11-27.md` | 敏感分支清理记录（2026-11-27） |
| `records/tag-cleanup-2026-12-08.md` | 敏感标签清理记录（2026-12-08） |
| `records/ubuntu-migration-2026-12-10.md` | Windows → Ubuntu 24.04 迁移验证记录（A1–A10 全部通过） |
| `records/push-workflow-2026-12-10.md` | 推送流程：部署密钥从服务器直推 GitHub（凭据不入共享机） |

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

## 文档检查的已知例外

文档结构检查（`documentation-standard` 的 `lint_docs.py`）把「文档正文里出现某个决策编号」
计为「该文档持有这个编号」。同一个编号出现在 2 个以上文件时，报 `duplicate-id` 错误。
架构决策之间的互相修订是正常引用，所以下面 3 组报错**已登记为已知例外**，不修改文档，也不修改共享的检查工具。
下表与检查输出逐项对应。「计入的文件」只列检查实际登记的持有者。
写在代码块或行内代码里的编号不计入（检查会先屏蔽这些内容），例如 `architecture.md` 的架构图与 2 份模型配置的注释。

| 编号 | 计入的文件（检查输出） | 原因 |
|---|---|---|
| 检测器许可决策（`decisions/` 下第 1 份） | `AGENTS.md`、`README.md`、第 1 份决策、第 5 份决策 | 第 5 份决策修订了它的适用范围；交付规则要同时引用两者 |
| 覆冰类型头冻结决策（`decisions/` 下第 3 份） | `cpu_training_budget.md`、第 3 份决策 | 训练预算表引用它说明类型头为何不启动 |
| 寻优期放开 Ultralytics 的决策（`decisions/` 下第 5 份） | `AGENTS.md`、`README.md`、`data_license_ledger.md`、第 1 份决策、第 5 份决策 | 许可台账与交付规则都要指向它；第 1 份决策顶部注明自己被它修订 |

判定时间：2026-12-07。除这 3 组外，若检查再报 `duplicate-id`，按新问题处理。

复现命令（在代码仓根目录）：

```powershell
uv run --no-project --python 3.12 python D:/SharedSkills/documentation-standard/scripts/lint_docs.py . --json artifacts/reports/docs_lint.json
```

退出码为 1 属于预期（只含上面 3 组）。`links.broken` 必须为 0。
