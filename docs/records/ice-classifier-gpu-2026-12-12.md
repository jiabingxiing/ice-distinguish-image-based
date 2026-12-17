# 覆冰分类 GPU 重训与 SAM 对照记录（2026-12-12）

> 状态：本阶段完成。所有结果均为实验口径，不代表生产精度。

## 1. 目标与顺序

1. 在 GPU 2/3 上重训原图分类基线：冰型、导线覆冰有无、绝缘子覆冰有无。
2. 在相同 canonical manifest、标签与 Monitor-Holdout 划分下，评估 SAM3.1 裁剪/去背景输入。
3. 仅当验证集稳定提升时，才在测试集确认并采用 SAM 辅助版本。

## 2. 数据与标签

- 主清单：`data/manifests/scut_ice_type_v1.jsonl`，SHA256 `c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c`。
- Monitor-Holdout：整终端划分，训练 4,970 / 验证 747 / 测试 1,527；默认排除 18 个 noise candidate。
- 冰型：`glaze/rime/wet_snow/mixed` 四分类。
- 导线覆冰有无：由导线形状标签派生；画面无导线为 not-applicable，不当作负样本。
- 绝缘子覆冰有无：由绝缘子形状标签派生；负样本较少。
- SAM 对照统一限制为 7,222 张非空 Mask 样本；4 张 `no_mask` 不参与 SAM 对照。
- SAM Mask 只作为输入预处理，不改变分类标签；语义 Mask 的四类启发式结果不作为分类真值。

## 3. 训练实现

- 配置：`configs/train/ice_classifier_gpu.yaml`
- 训练：`scripts/train_ice_classifier_gpu.py`
- 评估：`scripts/evaluate_ice_classifier_gpu.py`
- 骨干：DINOv2 ViT-S/14 或 ConvNeXt-Tiny，ImageNet 预训练，末端微调。
- 损失：类别逆频加权交叉熵；BF16 autocast；AdamW + cosine；val Macro-F1 早停。
- 二分类阈值只在 val 上选择；多分类类别偏置仅在显式开启时应用。
- 所有训练显式 `CUDA_VISIBLE_DEVICES=2` 或 `3`，不触碰 GPU 0/1。

## 4. 原图基线结果

| 目标 | 骨干 | val Macro-F1 | test Macro-F1 | test BAcc | test Acc |
|---|---|---:|---:|---:|---:|
| 导线覆冰有无 | ConvNeXt-Tiny | 0.8280 | 0.7797 | 0.7811 | 0.7811 |
| 绝缘子覆冰有无 | DINOv2 ViT-S | 0.6689 | 0.7244 | 0.7056 | 0.9328 |
| 冰型 | DINOv2 ViT-S | 0.6310 | 0.5853 | 0.5676 | 0.6236 |
| 冰型 | ConvNeXt-Tiny | 0.5610 | 0.5845 | 0.6096 | 0.5913 |
| 冰型 | DINOv2 ViT-S 384 | 0.6664 | 0.6177 | 0.6501 | 0.6236 |

旧基线参考：导线覆冰 Macro-F1 0.7063，绝缘子覆冰 0.5638，冰型 v1 0.5539。
因此原图重训已改善三个目标，但冰型仍低于 0.70 目标。

高分辨率与稳定性补充：

- ViT-S 518 原图 val Macro-F1 0.6654，略低于 384 的 0.6664，未采用。
- 384 分辨率另训 seed 43/44，val Macro-F1 分别为 0.6576/0.6518，未超过 seed 42。
- 384 seed 42 在 val 上学习类别偏置 `[0, 0.4, -0.5, 0]` 后，val Macro-F1 提升到 0.6906；
  test Macro-F1 提升到 0.6302，Accuracy 0.6460，作为当前冰型候选。

## 5. SAM 对照实验

所有 SAM 臂只在 val 上与原图比较；由于均未超过原图，不读取 test，避免用测试集选模。

| 目标 | SAM 输入 | val Macro-F1 | 原图 val Macro-F1 | 结论 |
|---|---|---:|---:|---|
| 绝缘子覆冰有无 | 前景裁剪 | 0.5862 | 0.6689 | 不采用 |
| 导线覆冰有无 | 前景去背景 | 0.5874 | 0.8280 | 不采用 |
| 冰型 | 前景裁剪 | 0.5818 | 0.6311 | 不采用 |
| 冰型 | 前景去背景 | 0.3698 | 0.6311 | 不采用 |

原因：7,239/7,240 个 SAM 标注是绝缘子串前景，面积中位数仅约 1.98%；
裁剪或去背景会删除导线、杆塔和周边环境上下文，而这些正是冰型与导线覆冰分类的重要证据。
因此本阶段**保留原图分类，不采用 SAM 辅助分类**。

## 6. 当前采用模型与迁移检查

| 目标 | 当前模型 | Monitor test Macro-F1 | Temporal transfer Macro-F1 |
|---|---|---:|---:|
| 导线覆冰有无 | ConvNeXt-Tiny 224 + val 阈值 0.42 | 0.7797 | 0.9396 |
| 绝缘子覆冰有无 | DINOv2 ViT-S 224 + val 阈值 0.80 | 0.7244 | 0.9264 |
| 冰型 | DINOv2 ViT-S 384 + val 类别偏置 | 0.6302 | 0.5987 |

- 冰型 Temporal transfer 与旧 v1 的 0.5985 基本持平，没有证据表明时序迁移同步提升。
- 导线/绝缘子的 Temporal transfer 很高，但现有 Temporal 划分存在近重复泄漏，只能作为迁移参考。
- 选定模型索引：`artifacts/reports/ice_classifier_selected_20261212.json`。

## 7. 诚实边界

- 当前没有现场精标 Set-D，不宣称生产可用。
- 绝缘子负样本少，Macro-F1 对少数类召回敏感。
- 若使用 Temporal 协议，仅作为迁移参考；现有 Temporal 划分存在近重复跨 split，不能作为严格无泄漏结论。
