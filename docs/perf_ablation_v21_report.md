---
doc_type: record
status: active
topic: perf-ablation-v21
canonical: false
scope: project
---
# Stage 2 受控性能寻优与消融对比报告（v2.1 T07）

> 生成时间：`2026-11-27T14:53:48+08:00`  
> 同口径环境：`epochs=6`，`imgsz=384`，损失 `SegmentationLoss(ignore_index=255)`，增强 `IceAugment(degrade_p=0.35, hsv_p=0.5, letterbox_p=0.25)`。

## 1. 检测架构对标（EXP-D1 GFLHead vs EXP-D2 YOLO11n-Detect）

| 实验项 | 参数量 (M) | 原图 mAP@0.50 | mAP@0.5:0.95 | AP@0.50/conductor | AP@0.50/tower | 640×480 CPU P50 (ms) | 640×480 CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EXP-D1_GFLHead` | 1.896 | 0.3259 | 0.1496 | 0.2889 | 0.3629 | 94.6 | 105.5 |
| `EXP-D2_YOLO11n_Detect` | 2.606 | 0.5270 | 0.3201 | 0.4156 | 0.6383 | 58.7 | 68.8 |

## 2. 分割多架构受控消融（同一划分 · 同口径像素评估）

| 实验项 | 参数量 (M) | TTPLA实景细导线 Dice | 合成全切片 mIoU | 合成全切片 Dice_fg | 低清极细切片 (≤480p) Dice_fg | 大视场极细切片 Dice_fg | 冰界 BF1 | 640×480 CPU P50 (ms) | 640×480 CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-S1_UNetLite_base` | 2.148 | 0.1611 | 0.5030 | 0.4105 | 0.4469 | 0.2228 | 0.4954 | 117.2 | 128.2 |
| `EXP-S2_UNetLite_CASP` | 3.565 | 0.1912 | 0.5143 | 0.4290 | 0.4595 | 0.2294 | 0.5654 | 124.5 | 133.7 |
| `EXP-S_DL_DeepLabV3Plus_CASP` | 4.094 | 0.1527 | 0.4864 | 0.3967 | 0.4462 | 0.1919 | 0.5521 | 118.4 | 125.6 |
| `EXP-Cascade_YOLO_UNetLite_CASP` | 6.171 | 0.1279 | 0.3297 | 0.1579 | 0.1379 | 0.2383 | 0.3679 | 173.3 | 191.9 |
| `EXP-S3_YOLO11n_Seg` | 2.858 | 0.0539 | 0.3341 | 0.1656 | 0.1988 | 0.1520 | 0.6635 | 51.5 | 52.9 |

## 3. Pareto 前沿与推荐选型

- **Pareto 非支配前沿（精度 × CPU 速度）**：`EXP-S1_UNetLite_base, EXP-S2_UNetLite_CASP, EXP-S3_YOLO11n_Seg`
- **默认检测推荐**：`EXP-D2_YOLO11n_Detect`
- **默认分割推荐**：`EXP-S2_UNetLite_CASP`
- **诚实边界说明**：TTPLA 测试集仅含 `exposed_asset (1)` 真值无覆冰标签；4 类合成评估与 SCUT 预标注一致性检查（`reviewed=false`）仅作算法消融参考，不可替代人工复核现场测试集精度。
