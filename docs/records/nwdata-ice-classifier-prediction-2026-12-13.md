# NW_data 覆冰分类全量预测记录（2026-12-13）

> 状态：预测与标签对齐完成，测试集指标复现通过。所有结果均为实验口径。

## 1. 预测范围

- 数据根目录：`NW_data/华南理工 整理覆冰图像库-from梁苇和陈思睿`
- 源文件：7,296 张 JPG。
- canonical manifest：`data/manifests/scut_ice_type_v1.jsonl`，7,244 张有效图片。
- 52 张不在 manifest 的图片均为损坏/不可读文件，只记录错误，不生成预测。
- 预测目标：导线覆冰有无、绝缘子覆冰有无、冰型四分类。
- 标签来源：canonical manifest；导线/绝缘子有无由形状标签派生，不适用样本不计入指标。
- 18 个 noise candidate 保留预测结果，但不计入指标。

## 2. 使用权重

| 目标 | 权重目录 |
|---|---|
| 导线覆冰有无 | `artifacts/ice_type/gpu/original_line_icing_cnxt_s42` |
| 绝缘子覆冰有无 | `artifacts/ice_type/gpu/original_insulator_icing_vits_s42` |
| 冰型 | `artifacts/ice_type/gpu/original_ice_type_vits384_s42` |

- 二分类使用 val 上选定的阈值；冰型使用 val 上选定的类别偏置。
- 推理仅使用 GPU 2/3，在 screen `xjb-ice-predict` 中完成。
- 未使用 SAM 预处理。

## 3. 全量预测指标

| 目标 | 全体有效样本 Macro-F1 | train | val | test |
|---|---:|---:|---:|---:|
| 导线覆冰有无 | 0.9356 | 0.9938 | 0.8280 | **0.7797** |
| 绝缘子覆冰有无 | 0.8879 | 0.9410 | 0.6689 | **0.7244** |
| 冰型 | 0.7481 | 0.7885 | 0.6906 | **0.6302** |

注意：全体指标包含训练集，明显偏高，不能作为泛化性能；应以 test 列为准。

测试集详细指标：

| 目标 | n | Macro-F1 | Balanced Accuracy | Accuracy |
|---|---:|---:|---:|---:|
| 导线覆冰有无 | 1,325 | 0.7797 | 0.7811 | 0.7811 |
| 绝缘子覆冰有无 | 1,517 | 0.7244 | 0.7056 | 0.9328 |
| 冰型 | 1,517 | 0.6302 | 0.6358 | 0.6460 |

冰型测试集逐类召回：glaze 0.8060、rime 0.6241、wet_snow 0.5855、mixed 0.5278。
主要混淆仍是 rime/wet_snow/mixed 之间。

## 4. 复现校验

`summary.json` 中三项 `reproduction_check.passed` 均为 true：

- 导线覆冰 Macro-F1：0.7797489 vs 预期 0.7797
- 绝缘子覆冰 Macro-F1：0.7244412 vs 预期 0.7244
- 冰型 Macro-F1：0.6302404 vs 预期 0.6302

样本数也与原测试报告一致。

## 5. 输出文件

- `data/interim/ice_classifier_predictions_20261213/predictions.csv`：逐图真值/预测/概率。
- `data/interim/ice_classifier_predictions_20261213/predictions_all_targets.jsonl`：三目标完整逐图记录。
- `data/interim/ice_classifier_predictions_20261213/summary.json`：全体与分组指标。
- `data/interim/ice_classifier_predictions_20261213/confusion_*.png`：全体和 test 混淆矩阵。
- `data/interim/ice_classifier_predictions_20261213/unmatched_images.jsonl`：52 张损坏/未匹配图片。
- `scripts/predict_ice_classifier_gpu.py`：单目标全量预测入口。
- `scripts/summarize_ice_classifier_predictions.py`：汇总与标签对齐入口。

## 6. 边界

- 没有现场精标 Set-D，不宣称生产可用。
- 绝缘子负样本少，Accuracy 高但少数类召回仍有限。
- 冰型尚未达到 0.70 目标，后续应优先复核 rime/wet_snow/mixed 的标签与失败样本。
