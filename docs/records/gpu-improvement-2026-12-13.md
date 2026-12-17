# GPU 2/3 训练与算法改进记录（2026-12-13）

> 状态：分类训练与最终评估完成；P1 检测同 batch 对照在本轮延期，仅完成 1 epoch 冒烟。  
> 边界：全部为实验口径，不代表生产精度；当前没有现场精标 Set-D。

## 1. 环境与数据

- 只使用物理 GPU 2/3；GPU 0/1 的他人任务未触碰。
- 分类环境：项目 `.venv`，Python 3.12.3、torch 2.15.0+cu132、timm 1.0.31。
- 检测对照环境：`xjb-grid-ice`，与既有 YOLO sweep 同口径。
- SCUT manifest：`data/manifests/scut_ice_type_v1.jsonl`，SHA256 `c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c`。
- Monitor-Holdout：4,970 / 747 / 1,527；排除 18 个 noise candidate 后分类实验为 4,964 / 745 / 1,517。
- 开训前 `preflight.py`、SCUT 与 TTPLA `validate_dataset.py --check-sha` 均通过；leakage=ok、sha_issues=0。

## 2. 代码变更

- `scripts/train_ice_classifier_gpu.py`：新增 pool、学习率、weight decay、dropout、label smoothing、patience、workers、AMP 的 CLI 覆盖；记录完整实验元数据；最佳 epoch 原子写 checkpoint。
- `scripts/evaluate_ice_classifier_gpu.py`：按 `model_config.yaml` 的 pool 构建模型；新增 `--save-logits`。
- 新增 `scripts/evaluate_ice_classifier_ensemble_gpu.py`：成员元数据一致性校验、image_id 对齐、概率平均、val 偏置优化、test 强制复用 val 偏置。
- 新增 `configs/train/ice_classifier_gpu_regularized.yaml`。
- 新增 18 项集成评估单测；既有分类数据集与 pool 单测继续通过。

## 3. 分类实验矩阵

公共参数：batch 32、BF16、AdamW + cosine、30 epochs、patience 8、backbone LR 1e-6、head LR 1e-4、weight decay 0.01、dropout 0.5、label smoothing 0.1。

| ID | GPU | 骨干 | 分辨率 | pool | 解冻末段 | seed | val Macro-F1（调偏置后） |
|---|---:|---|---:|---|---:|---:|---:|
| C1 | 2 | DINOv2 ViT-S/14 | 384 | gap | 4 | 42 | 0.6820 |
| C2 | 3 | DINOv2 ViT-S/14 | 384 | cls | 4 | 42 | 0.6740 |
| C3 | 2 | DINOv2 ViT-S/14 | 384 | cls+token_mean | 4 | 42 | **0.6946** |
| C4 | 3 | EfficientNet-B3 | 384 | gap | 2 | 42 | 0.5607 |
| C5 | 2 | ConvNeXt-Tiny | 384 | gap | 1 | 42 | 0.6029 |
| C6 | 3 | MobileNetV4-Conv-Small | 224 | gap | 2 | 42 | 0.5430 |
| C7 | 2 | C3 配置 | 384 | cls+token_mean | 4 | 45 | 0.6505 |
| C8 | 3 | C3 配置 | 384 | cls+token_mean | 4 | 46 | 0.6662 |

C3 为最佳单模型；C7/C8 未超过 seed 42，说明当前配置对随机种子仍敏感。

## 4. 集成与最终测试

按 val 前三名 C3/C1/C2 构造等权概率平均集成，成员覆盖 gap、cls、cls+token_mean 三种 pool。

| 候选 | val Macro-F1 | test Macro-F1 | test BAcc | test Accuracy |
|---|---:|---:|---:|---:|
| 当前基线（ViT-S 384 + val 偏置） | 0.6906 | **0.6302** | 0.6358 | 0.6460 |
| C3 单模型 | **0.6946** | 0.5584 | 0.5334 | 0.5985 |
| C3/C1/C2 集成 | **0.7073** | 0.6248 | 0.6289 | 0.6421 |

集成 test 逐类召回：glaze 0.8087、rime 0.6271、wet_snow 0.6197、mixed 0.4603。  
当前基线逐类召回：glaze 0.8060、rime 0.6241、wet_snow 0.5855、mixed 0.5278。

**结论：** 集成在 val 上比最佳单模型高 0.0127，达到集成门槛；但 test 比当前基线低 0.0054，且 mixed 召回低于基线，未通过采纳规则。保留当前模型，不替换、不导出生产权重。

val 提升未泛化到 test，且 seed 45/46 明显低于 seed 42，说明当前瓶颈更可能是标签噪声、划分方差与过拟合，而不是单纯骨干容量。后续应优先完成专家重标与失败样本复核，再决定是否继续扩大模型。

## 5. 产物

- 分类汇总：`artifacts/reports/ice_classifier_regularized_summary_20261213.json`
- 集成 val：`artifacts/reports/ice_type_ensemble_wave1_top3_val.json`
- 集成 test：`artifacts/reports/ice_type_ensemble_monitor_holdout_test.json`
- 各模型：`artifacts/ice_type/gpu/reg_c{1..6}_s42/`、`reg_c3_s45/`、`reg_c3_s46/`
- 逐运行日志：`artifacts/logs/reg_c*.log`

## 6. P1 检测对照决策

P0 候选冻结后，TTPLA 检测同 batch 对照的 yolo11s / batch 16 完成 1 epoch 冒烟，双卡 DDP 正常，单卡峰值约 27.6 GB。由于：

1. 该对照只修正 TTPLA 航拍域的实验归因，不直接提升 SCUT 覆冰指标；
2. 本轮分类新候选未提升 SCUT test，继续占用 GPU 2/3 数小时的机会成本较高；

决定取消完整对照，保留 `artifacts/yolo/_INCOMPLETE_yolo11s_det_gpu23_bs16_control/`，不把半成品记作结果。GPU 2/3 已释放。P1 待后续有明确检测归因需求时再运行。

## 7. 质量门禁

- ruff check / format check / mypy：通过。
- 806 项测试（排除耗时 526 秒的 ONNX 集成用例）全部通过。
- 该 ONNX 集成用例在定位运行中已 PASS，耗时 526.56 秒；另一次单独重跑进入网络等待后取消，未产生失败结论。
- 合计 807 项测试均有通过证据（806 项分片通过 + 1 项慢用例通过）。
- 未提交、未推送；工作树原有未提交改动均保留。
