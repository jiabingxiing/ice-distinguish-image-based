---
doc_type: record
status: active
topic: setd-shadow-eval
canonical: false
scope: project
---

# 覆冰类型影子评估：视觉-only vs residual 融合（2026-12-14）

> **数据边界（必读）**：现场精标 **Set-D 未到位**（见 `docs/acceptance_targets.md`、
> `docs/public_validation_matrix.md`）。本记录用**仓库内 Monitor-Holdout test 划分**
> 做影子 A/B 对照，回答「residual 融合是否值得替换现役视觉模型」。
> **不能**作为现场精度证据，**不构成**「可用于生产」的结论。

## 1. 结论

**不替换现役视觉模型。** residual 融合相对现役视觉基线 test Macro-F1 仅 +0.0009，
统计上不显著；其原 val 增益主要来自类别先验，不是微气象信息。

| 判据 | 结果 | 判定 |
|---|---|---|
| Δ Macro-F1（融合 − 现役视觉） | +0.000819 | 未达 +0.02 门槛 |
| 聚簇 bootstrap 95% CI | [−0.01450, +0.02256] | 跨 0，不显著 |
| McNemar 精确检验 | 改善 58 / 恶化 54，p = 0.777 | 不显著 |
| 逐图一致率 | 0.9071 | 九成判决相同 |
| 纯气象贡献（test） | +0.0107，CI [−0.0221, +0.0445]，P(>0)=0.740 | 不显著 |

## 2. 影子评估口径

- 划分：`data/manifests/scut_ice_type_met_v1.jsonl` 的 `split=test`，n=1,517，
  整终端互斥（57 个终端簇），已过 `assert_no_leakage`。
- 双模型并行推理、互不影响、不参与训练、不改任何模型产物。
- 视觉基线：`artifacts/ice_type/gpu/original_ice_type_vits384_s42/best.pt`
  （SHA `ddf30b43…`），推理时加 val 拟合的 `class_biases.json = [0, 0.4, −0.5, 0]`。
- 融合候选：`artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/best.pt`
  （SHA `80a66b74…`），residual 变体、冻结骨干、384 gap。
- 脚本：`scripts/run_setd_shadow_eval.py`；统计：`scripts/analyze_shadow_significance.py`；
  消融：`scripts/weather_ablation.py`；同口径后处理：`scripts/fair_postprocess_compare.py`。
- 产物：`data/interim/setd_shadow_eval_20261214/`（`predictions.csv`、`summary.json`、
  `significance.json`、`weather_ablation.json`、`fair_postprocess.json`、`logits.npz`）。
- 设备：GPU 2（RTX PRO 5000 72 GB），`screen` 会话，未触碰 GPU 0/1。

## 3. 主要结果（test，n=1,517）

| 口径 | Macro-F1 | BAcc | Acc |
|---|---:|---:|---:|
| 视觉原始（无偏置） | 0.6177 | 0.6501 | 0.6236 |
| **视觉 + val 类别偏置（现役）** | **0.6302** | 0.6358 | 0.6460 |
| 融合·无气象（只剩类别先验） | 0.6200 | — | 0.6262 |
| **融合·完整** | **0.6311** | 0.6330 | 0.6486 |

逐类召回（融合 vs 视觉）：glaze 0.724 / 0.806、rime 0.663 / 0.624、
wet_snow 0.581 / 0.586、mixed 0.564 / 0.528。
即融合把 glaze 召回换成 rime、mixed 召回，属类别边界平移，不是整体改善。

## 4. 关键发现：增益来自类别先验，不是气象

residual 结构为 `logits = visual_head(视觉) + met_head(气象编码)`。
零掩码时 `met_head(0) = met_head.bias`，是一个**恒定类别先验**。

实测该向量恰好解释全部差异：`fusion_zero_logits − visual_logits` 的逐样本标准差
为 `4.8e-08`，均值精确等于 `met_head.bias = [−0.0640, +0.0663, −0.1148, +0.0854]`。
说明缺失气象时融合严格回退（行为正确），但**有气象时也几乎只平移类别先验**。

消融（test）：

| 对比 | Δ Macro-F1 | 95% CI | P(>0) |
|---|---:|---|---:|
| 纯气象（完整 − 无气象） | +0.0107 | [−0.0221, +0.0445] | 0.740 |
| 融合 vs 现役视觉 | +0.0015 | [−0.0148, +0.0213] | 0.546 |

val 上同一对比：纯气象 +0.0208，CI [−0.0079, +0.0519]，P(>0)=0.928 ——
方向为正但区间跨 0，且验证集只有 745 张。

## 5. 公平性校正

现役视觉用了 val 拟合的类别偏置，融合没有，原对比偏袒视觉。补做同口径后处理
（在 val 上为两模型各自拟合类别偏置，坐标下降最大化 Macro-F1），test 结果：

| 口径 | Macro-F1 |
|---|---:|
| 视觉 + 自拟合偏置 | 0.6255 |
| 融合 + 自拟合偏置 | 0.6284 |
| 配对差（融合 − 视觉） | **+0.0029** |

同口径下融合仍只领先 +0.0029，量级与结论不变：**不构成替换理由**。

## 6. 气象覆盖率（解释为何增益有限）

严格因果 18 特征（屏蔽 `Today_*`）在 test 上的可用数分布：
18 个全有 1,066 张（70.3%）、15～17 个 100 张、12 个 349 张、≤9 个 2 张；
均值 16.47/18。val 有 3 张完全无气象。
即多数样本只有部分气象可用，且风速缺失最多（总体缺失率 9.43%）。

## 7. 决策与后续

**决策：保留现役视觉模型作为主用，residual 融合 checkpoint 作为候选留档，不替换。**
理由：差值不显著（p=0.777）、同口径校正后仍仅 +0.0029、纯气象贡献区间跨 0，
且融合增加一个输入模态的运维成本（气象缺失/时区/单位对齐）。

后续若要继续推进，按收益排序：

1. **获取原始 6 小时微气象时序**，复刻论文 36 特征协议 —— 当前 27 个日统计特征
   信息量不足是主要瓶颈（论文用前 3 天 × 6 h × 12 指标）。
2. **等现场精标 Set-D 到位**，再做一次真正的现场影子评估；本记录不可替代。
3. 若仅需类别先验校正，直接用 val 拟合 `class_biases.json` 成本更低（零新增模态）。

## 8. 复现

```bash
export CUDA_VISIBLE_DEVICES=2
uv run --extra fusion python scripts/run_setd_shadow_eval.py --split test --device cuda
uv run --extra fusion python scripts/run_setd_shadow_eval.py --split val --device cuda \
  --out-dir data/interim/setd_shadow_eval_20261214/val
uv run --extra fusion python scripts/analyze_shadow_significance.py
uv run --extra fusion python scripts/weather_ablation.py
uv run --extra fusion python scripts/fair_postprocess_compare.py
```

## 9. 边界

- 仓库内 test 划分，**不是现场 Set-D**；图像域与现网机位不同。
- 指标基于 SCUT/NW_data 图像标签，标签噪声未量化。
- 未做多 seed 融合集成，未做拒识阈值联合标定。
- 未提交 git；工作树中另有他人未提交改动，本任务未触碰。
