# V3.4 冰型研究实施记录：跨 Camera 不变形态表征与 Mixed 复合判别（2026-12-23）

## 1. 范围与边界
- 计划：工作区根仓 `plans/PLAN_ICE_TYPE_RESEARCH_V3_4.md`（文档版本 V1.3）。
- 代码基线：V3.3 分支提交 `05f83c5f1dabfb6a2d63dce741d1e5b2be8cd8f9`；工作分支 `feat/ice-type-research-v3-4`。
- 本记录只总结聚合实验结论与代码实现；详细逐样本预测、权重、完整日志和含敏感标识的审计表只保留在本机 gitignore 目录中，未入库。
- 生产配置 `severity.ice_type.mode` 始终为 `none_rule/shadow`，G2=0.70 不变。Set-D 现场精标集仍缺失，**不得据此宣称生产可用**。本轮只本地 commit，未 push、未建 tag、未发 PR。

## 2. 协议与数据审计要点
- 仅使用现有 SCUT 四分类（`glaze/rime/wet_snow/mixed`）数据：原始 CSV 7,297 行、可解码 7,244 张、剔除 18 行双“无覆冰”噪声候选后有效 7,226 张（Train/Val/Test = 4,964 / 745 / 1,517）。
- 正式 Manifest SHA256（不可反推业务内容）与折哈希仅作一致性锚点：
  - Manifest SHA256 前缀：`c7f40356a2090d58…`（未改动正式 Manifest/Split/Test）
  - Train 内冻结 4-fold Camera-group hash：`d724149bb21fbea5…`
- 发现 `weather_event_id` 实为冰季 `Year`（2014–2018）而非天气过程 event_id，故真实事件级 `event_id` 标记 `not_available`；折划分以 Camera（并约束同一终端-日气象记录）为最小不可拆分组。
- Early stopping 不使用正式 Val 或 Test，而是在每个 outer-train 内按 Camera 联合组切 Inner-dev 执行。

## 3. 四组源表形态属性（Shape）语义与安全约束
- `none`（无覆冰）因原始标注说明明确记载与“不可见”混淆且存在全无冰却有冰型标签的矛盾样本，四个字段均判为 `ambiguous_none`，**不计入辅助损失**，原始值不修改。
- `ObjectType` 明确表示“未包含线路”时，仅屏蔽导线形态（`LineShapeH/V`）辅助损失；**绝不**用于过滤 Ice_Type 主任务样本，也不屏蔽绝缘子形态任务。
- Train-only 静态 eligibility 选出的首轮辅助目标为 `insulator_shape_h` 与 `insulator_shape_v`（每非 none 类 ≥50 样本、≥5 Camera，且每个 outer-train 可用）。
- 多任务模型让 Ice 主头与 Shape 辅助头共享同一可训练的 Patch adapter，并在导出推理模型时完全移除辅助头（剥离前后 Ice logits 最大误差 ≤1e-4，`all_passed=True`）。

## 4. 纯视觉主线 OOF 汇总（Train 内 Camera-group OOF，非 Monitor Test）
| 阶段/实验 | OOF Macro-F1（Seed 均值±标准差） | Camera-macro F1 | 结论要点 |
|---|---|---|---|
| P2 C1 基线（Seed 42–44） | 0.5411±0.0135 | 0.4972 | 新 Camera-group OOF 基线；与历史 Monitor Test 0.5926 口径不同，不直接相减 |
| P2b B1 类平衡 | 0.5168±0.0117 | 0.4646 | 提高 Mixed Recall 但牺牲 rime/总体 Macro-F1 与 Camera-macro |
| P2b B2 类条件 Camera 平衡 | 0.5296±0.0141 | 0.4757 | 提高 Mixed/wet_snow Recall 但总体与 rime 受损，结论为 not_supported |
| `P6_C0s` | 0.5509±0.0162 | 0.5101 | 详见本地阶段报告 |
| `P4a_M2` | 0.5506±0.0068 | 0.5131 | 详见本地阶段报告 |
| `P3_A0` | 0.5485±0.0082 | 0.5017 | 详见本地阶段报告 |
| `P7_FINAL_V2` | 0.5482±0.0092 | 0.5101 | 详见本地阶段报告 |
| `P7_FINAL_V1` | 0.5475±0.0137 | 0.5104 | 详见本地阶段报告 |
| `P2b_B0` | 0.5412±0.0083 | 0.4939 | 详见本地阶段报告 |
| `P6_C2` | 0.5365±0.0115 | 0.5022 | 详见本地阶段报告 |
| `P4a_MPM` | 0.5354±0.0100 | 0.4975 | 详见本地阶段报告 |
| `P5_D2` | 0.5238±0.0092 | 0.4761 | 详见本地阶段报告 |
| `P6_C1` | 0.5233±0.0032 | 0.4866 | 详见本地阶段报告 |
| `P3_A4` | 0.5181±0.0339 | 0.4895 | 详见本地阶段报告 |
| `P5_D1` | 0.5143±0.0077 | 0.4734 | 详见本地阶段报告 |
| `P4b_S0` | 0.5143±0.0176 | 0.4868 | 详见本地阶段报告 |
| `P3_A2` | 0.5140±0.0131 | 0.4840 | 详见本地阶段报告 |
| `P4b_S2` | 0.5136±0.0185 | 0.4912 | 详见本地阶段报告 |
| `P5_D3` | 0.5115±0.0174 | 0.4699 | 详见本地阶段报告 |
| `P4b_S1` | 0.5107±0.0123 | 0.4858 | 详见本地阶段报告 |
| `P3_A1` | 0.5090±0.0150 | 0.4879 | 详见本地阶段报告 |
| `P3_A3` | 0.5056±0.0140 | 0.4833 | 详见本地阶段报告 |

## 5. 微气象支线（与纯视觉分开，不计入纯图像增益）
- 因果白名单：仅 `Beforday_*` 与 `Yesterday_*` 共 18 个数值 + 18 个 `valid_mask`（36 维）；`Today_*` 全程拒绝，`Year` 冰季标签不作日历日期。
- `weather_mask` 极性经代码与数值核实为 `True=有效`；`monitorId` 与内部 Camera 标识 1:1；同 monitor-day 气象记录冲突数为 0。
- W1 气象单模态 OOF Macro-F1 ≈ 0.3457（18 值）/ 0.3388（36 维）；仅掩码（mask-only）Macro-F1 ≈ 0.1542，与多数类基线 ≈0.1558 相当，说明掩码捷径弱。
- W2 多模态与 W3 增量/捷径结论：多模态结果独立评价，不替代纯视觉模型；所有融合分支在全缺失（18 个 `valid_mask=False`）时严格回退纯视觉 logits（差异 ≤1e-4，单元与集成测试通过）。具体配对数值见本地 W2/W3 报告。

## 6. 最终结论
1. 建立了严格不拆 Camera 的 Train 内 Camera-group 4-fold OOF 协议、W0 因果气象审计契约与 Shape `none` 语义契约。
2. P2b、P3、P4a、P4b、P5、P6 各机制均按计划形成完整的正/负/不适用记录（全部实验行保存在本地完整 registry，公开报告仅汇总）。最终若未找到稳定优于 C1 的机制，保留 C1 作为研究基线并如实报告负结果。
3. 生产环境继续 `none_rule/shadow`，未发生任何数据泄漏、标签改写或生产配置变更。

## 7. P7 五 Seed 最终配对比较补充（Seed 42–46）
- C1 五 Seed OOF Macro-F1：0.5411 ± 0.0135（Mixed Recall 0.4501）。
- 最终候选 V1（探索来源 `P6_C0s`，同 trainer ROI-only 控制组）：五 Seed OOF Macro-F1 = 0.5475 ± 0.0137（C1 为 0.5411 ± 0.0135），与 C1 同 Seed paired Δ = `[0.020212, -0.030175, 0.017284, 0.018858, 0.00599]`，Camera-macro F1=0.5104（C1 0.4972），Mixed Recall=0.4392（低于 C1 的 0.4501）。
- 最终候选 V2（探索来源 `P4a_M2`，Mixed 辅助头 λ=0.1）：五 Seed OOF Macro-F1 = 0.5482 ± 0.0092，与 C1 同 Seed paired Δ = `[0.015211, -0.018404, 0.012025, 0.018221, 0.008463]`，Camera-macro F1=0.5101，Mixed Recall=0.4300（低于 C1 的 0.4501）。

在严格的 Train-internal inner-dev early stopping（不碰 Monitor Val）协议下，C1 在 Monitor Test 上的 5 Seed Macro-F1 为 **0.5472 ± 0.0270**（状态 `development_holdout_repeatedly_observed`；V3.3 使用 formal Val early stopping 的历史参照为 0.5926±0.0368，二者早停集不同，不作严格配对比较）。

## 8. P4b Shape 辅助任务与 P5/P6 详细数值
- P4b（统一 adapter、统一 empirical sampler、剥离测试 `all_passed=True`）：S0（无辅助控制）OOF Macro-F1=0.5143，S1（+insulator_shape_h）=0.5107，S2（+insulator_shape_h + insulator_shape_v）=0.5136；梯度余弦均值接近 0（约 0.005–0.03），无强协同。Shape 辅助头自身 OOF Macro-F1 仅为 0.325（水平）与 0.227（垂直，accuracy≈0.81 主要来自多数类 `all`），未对 Ice_Type 产生正向迁移。
- P5（Camera 风格解耦）：D1（g_ice 与 g_style 分支去相关）OOF Macro-F1=0.5143，D2（+GRL λ=0.02）=0.5238，D3（条件均值对齐）=0.5115，均未超过控制基线，且 Camera 判别探针精度未显著降低，说明 Camera 信息并非靠简单分支对抗或去相关即可去除。
- P6（ROI+Context）：同 trainer 的 ROI-only 控制组 `C0s` OOF Macro-F1=0.5509（C1 历史组为 0.5411，二者差别主要来自 early stopping / 训练循环与随机种子方差，paired Δ 仅 +0.0024±波动），全图低分辨率 Context 单流 `C1_ctx` 为 0.5233，门控融合 `C2` 为 0.5365（均未优于 C0s）。说明全图背景对跨 Camera 泛化主要是干扰或域先验，而 Local ROI 已包含主要判别信息。

## 9. 代码提交、冻结 Fold 与复现锚点（公开可追溯信息）
- 分支：`feat/ice-type-research-v3-4`（基于 V3.3 提交 `05f83c5f1dabfb6a2d63dce741d1e5b2be8cd8f9`）。
- 关键阶段本地提交（完整哈希可用 `git rev-parse <short>` 核验）：
  - P0–P2/W1 审计与基线：`f5672fc`、`dd02821`、`05e94c5`；
  - P2b 采样与 P3 光度增强缓存：`e4c6f86`；
  - P3/P4a/P4b/P5/P6/W2/W3 实验脚本与契约修复：`9662045`、`c0a7216`、`4adee02`；
  - P3 `patch_aug` GPU store 修复与回归测试：`dd0c386`；
  - 统一入口、P7/P8 选择复现与 YAML 公开配置：`2bd04ee`、`6699b53`、`147a2ec`、`903ce1b`。
- 冻结 Train 4-fold Camera-group 完整 SHA256 hash：`d724149bb21fbea5047fab8934aa401aabd6cf51b6fef0759b67043674c5b754`。
- P7 最终入选模型配置哈希（sha256）与 checkpoint 重算一致性：从本地 checkpoint 独立重载重算全部 5 个 Seed 的 OOF logits，与训练时保存预测的最大绝对误差 `max_abs_logit_diff = 0.0`（远小于 1e-4 阈值），配置哈希与 fold hash 核验 100% 一致。
- **实施中的缺陷发现与纠正（透明披露）**：P3 首轮 A1–A4 曾因双视图增强 token（`patch_aug`）未装入 GPU 张量字典而静默退化为单视图 CE（四组分数完全相等暴露了该异常）。发现后旧 checkpoint/指标被隔离留档、根因修复并增加单元测试断言（验证 `lambda_patch/lambda_cons` 非零时总损失严格包含 patch 与一致性项），随后在完全相同冻结 folds 与 seeds 下完整重训，表内报告的均为纠正后的真实双视图结果。
- 公开复现命令模板（路径均为相对路径或参数传入）：
  `uv run python scripts/audit_v34.py && uv run python scripts/audit_v34_weather.py && uv run python scripts/audit_v34_p1.py && uv run python scripts/build_v34_group_folds.py`
  `uv run python scripts/run_v34_group_cv_baseline.py --device auto --seeds 42,43,44,45,46`
  `uv run python scripts/run_v34_all.py --phase all --device auto`

## 10. 五 Seed 逐类 F1 与 Monitor Test 描述性对照补充
- 五 Seed Train OOF 各类 F1（C1 / V1=`P6_C0s` 同 trainer / V2=`P4a_M2` λ=0.1）：glaze 0.5687 / 0.5604 / 0.5654，rime 0.5947 / 0.6060 / 0.6170，wet_snow 0.5482 / 0.5569 / 0.5449，mixed 0.4528 / 0.4669 / 0.4655。即 V1/V2 的 Macro-F1 小幅上升主要来自 `rime` F1 提升（+0.011~0.022），同时 `glaze` F1 略降，Mixed Recall 降低。
- Monitor Test 最终描述性评估（仅一次最终核验，状态 `development_holdout_repeatedly_observed`，Train-internal inner-dev 早停）：C1 Macro-F1 = 0.5472 ± 0.0270；按最佳五 Seed OOF 选出的 V2（`P7_FINAL_V2`）Macro-F1 = 0.5729 ± 0.0340。两者均与 V3.3 历史 C1（0.5926±0.0368，formal Val 早停）不可作严格同协议优劣推断；Monitor Test 未参与候选挑选，但属于反复观察过的开发性 holdout，结果不能解释为泛化突破。
