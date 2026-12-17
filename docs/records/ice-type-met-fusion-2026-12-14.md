---
doc_type: record
status: active
topic: ice-type-met-fusion
canonical: false
scope: project
---

# 覆冰类型图像+前三天微气象融合实验（2026-12-14）

> 依据论文《GSM-XGBoost Prediction of Ice Types for Overhead Transmission Lines Driven by
> the Fusion of Images and Micrometeorological Data from the Past Three Days》
> （DOI 10.13648/j.cnki.issn1674-0629.2026.07.014）的思路，在 Monitor-Holdout 协议上
> 做真多模态融合实验。论文的 XGBoost 输入是 36 个 6 小时微气象值，图像只产生标签；
> 本地数据只有 27 个日统计特征，因此本文所有结论都是**日统计变体**，与论文 95.6% 不可比。

## 1. 数据

- 清单：`data/manifests/scut_ice_type_met_v1.jsonl`（7,244 行）与
  `data/manifests/scut_ice_type_future6h_v1.jsonl`（1,199 对，6±0.5h）。
- 因果约束：`Today_*` 是整日统计，包含图像拍摄后信息，默认屏蔽（`include_today=false`），
  严格因果 18 特征缺失率 9.43%。
- 划分：整终端互斥（train/val/test=4,970/747/1,527 组 472/93/98），`assert_no_leakage` 通过。
- SHA-256：CSV `8ca4a29d…`，源清单 `c7f40356…`，两份融合清单见 `data/README.md` 附录。

## 2. 基线（test，冻结评估一次）

| 模型 | Macro-F1 | BAcc | Acc | ECE |
|---|---|---|---|---|
| 视觉-only DINOv2 ViT-S 384（既有） | 0.6302 | 0.6358 | 0.6460 | — |
| 纯微气象 XGBoost 54 维（40 组随机搜索） | 0.3486 | 0.3418 | 0.4316 | 0.2476 |
| future6h persistence（用当前类型预测 +6h） | 0.9394 | — | — | — |

## 3. 融合实验（visual-only 为骨架，冻结骨干，气象分支做修正）

早期融合 Concat/FiLM 从 ImageNet 权重起步在冻结骨干下最高 val MF1 0.468，
远低于 epoch-0 视觉基线 0.666；解冻微调则训练发散（loss 至 92.5）。
改用 **residual 融合**：`logits = visual_head(visual) + met_head(met)`，
`met_head` 零初始化，`met_dropout=0.1` 按样本整模态置零；
epoch-0 先记录视觉基线，best 取「epoch-0 与训练后」的较大者。

| run（GPU2/3，screen，冻结骨干，384 gap） | epoch-0 val MF1 | best val MF1 | delta | test MF1 | test ECE |
|---|---|---|---|---|---|
| residual s42 | 0.6664 | **0.6911** (ep17) | **+0.0248** | **0.6311** | 0.0261 |
| residual s43 | 0.6664 | **0.6910** (ep10) | **+0.0247** | 0.6259 | 0.0309 |

test 逐类（s42）：glaze R=0.724、rime R=0.663、wet_snow R=0.581、mixed R=0.5635。

## 4. 结论

1. **val 采纳门通过**：+0.0248 ≥ +0.02，且两个 seed 一致；ECE 0.0261 ≤ 0.08。
2. **test 未达 ≥0.65 与 +0.02 的双门槛**：0.6311 vs 0.6302 仅 +0.0009；`mixed` 召回 0.5635 ≥ 0.55。
3. **决定：不替换现役视觉模型**；residual checkpoint 作为候选保留
   （`artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/best.pt`，已导出 ONNX，
   数值一致性 ≤1e-4）。生产语义：气象缺失时严格回退视觉-only，已由单测锁定。
4. 微气象信息在当前 27 日统计特征下对**当前状态分类**只有边际收益；
   对**未来 6 小时预测**，persistence 已 0.939，迁移样本极少（严格窗口 1,202 对），
   不建议上模型。

## 5. 产物与复现

```bash
uv run --extra fusion python scripts/build_ice_type_fusion_manifest.py --config configs/data/ice_type_fusion.yaml
uv run --extra fusion python scripts/validate_dataset.py --manifest data/manifests/scut_ice_type_met_v1.jsonl --check-sha
uv run --extra fusion python scripts/run_ice_type_fusion_ablation.py --task met --n-trials 40
uv run --extra fusion python scripts/train_ice_type_fusion.py --config configs/train/ice_type_fusion.yaml \
  --task current --variant residual --seed 42 --pool gap --image-size 384 \
  --init-checkpoint artifacts/ice_type/gpu/original_ice_type_vits384_s42/best.pt \
  --freeze-backbone --out-dir artifacts/ice_type_fusion/current_residual_strong384_frozen_s42
uv run --extra fusion python scripts/evaluate_ice_type_fusion.py \
  --checkpoint artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/best.pt --split test --device cuda
uv run --extra fusion python scripts/export_ice_type_fusion.py \
  --checkpoint artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/best.pt \
  --out artifacts/ice_type_fusion/current_residual_strong384_frozen_s42/model.onnx --device cpu
```

质量门：ruff/format/mypy/pytest 全绿；mypy src 103 文件 0 错误；
全量单测通过（此前唯一失败 `test_batch_infer_ok_keeps_input_order` 已按 additive schema 更新期望，
`weather_history: None` 为新增可选字段）。

## 6. 边界

- 27 特征日统计变体，与论文 36 特征 6 小时输入不可比；原始 6h 时序未确认可得。
- 未做 Set-D 现场精标评估；不承诺生产可用。
- 未提交 git；工作树中另有他人未提交改动（`prelabel_scut.py` 等），本任务未触碰。
