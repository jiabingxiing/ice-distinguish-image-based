---
doc_type: record
status: active
topic: ice-type-research-v33
canonical: false
scope: project
---

# PLAN V3.3 SCUT 冰型四分类错误驱动研究实施记录（2026-12-23）

> 唯一执行依据：`plans/PLAN_ICE_TYPE_RESEARCH_V3_3.md`（根仓，V3.3）。
> 研究阶段结论，**不是**生产准入；`severity.ice_type.mode` 未改（仍 `none_rule`）。
> 全量报告/指标/逐样本台账在 `artifacts/reports/ice_type_v33_*`（gitignore，不入库）；
> 本文件只记录可公开的摘要与复现入口。
> 分支：`feat/ice-type-research-v3-3`（基于 `feat/ice-type-research-v3-2` 的 `510de4b`）。

## 1. 代码与复现入口

- 新增：`src/grid_ice_vision/evaluation/{ice_type_error_analysis,ice_type_attention,ice_type_selective}.py`；
  `src/grid_ice_vision/training/ice_type/{v33_protocol,v33_heads}.py`；
  `scripts/{audit_v33,reproduce_v33_c1,analyze_v33_errors,analyze_v33_attention,analyze_v33_camera,run_v33_head_ablation,run_v33_oof_calibration,run_v33_calibration,run_v33_targeted,build_v33_report}.py`；
  `tests/unit/test_ice_type_v33_diagnostics.py`。
- 复现顺序：`audit_v33.py` → `reproduce_v33_c1.py` → `analyze_v33_errors.py` → `analyze_v33_attention.py` →
  `analyze_v33_camera.py` → `run_v33_head_ablation.py` → `run_v33_oof_calibration.py` → `run_v33_calibration.py` →
  `run_v33_targeted.py` → `build_v33_report.py`（完整命令见 `artifacts/reports/ice_type_v33_reproduction_commands.md`）。
- `make check` 通过（ruff / format / mypy / pytest）。

## 2. 数据与协议

- SCUT 有效四类 7,226；Monitor-Holdout 4964/745/1517；Temporal-Holdout 4468/2290/468。
- P0 复核：Monitor 内 split 交集（image_id / sha256 / near_dup_group / camera）全为 0；
  Temporal test 468 张中 252 张 image_id 已在 Monitor train、67 张在 val → Temporal 全部标记
  exploratory / contaminated，V3.3 不引用其 0.736。
- C1 真实配置核验：DINOv3 ViT-S/16（冻结）+ `ml_patch_attn`，R1/224，layers [3,6,9,12]，
  valid mask（letterbox content coverage ≥ 0.5）；类别顺序 `glaze, rime, wet_snow, mixed`。
- P1 五 Seed 复核：C1 checkpoint 重载重算 logits 与 V3.2 保存一致（max|diff|≤5.7e-6），
  Test Macro-F1 **0.5926 ± 0.0368**（与 V3.2 报告一致）。Monitor Test 标记为重复观测过的开发性 Holdout。

## 3. 主要结果（Monitor-Holdout，Macro-F1）

| 阶段 | 结果 |
|---|---|
| P0 审计 | C1 复算 0.5926±0.0368；split 交集 0；Temporal 252/468 重叠（exploratory） |
| P1 C1 复核 | 五 Seed logits 可核验；统一预测台账（train/val/test）落本地 |
| P2 错误分析 | 每类 F1：glaze 0.6794 / rime 0.6807 / wet_snow 0.5464 / mixed 0.4640；主要去向 mixed→rime 0.530、wet_snow→rime 0.329、glaze→rime 0.234；五 Seed 全错 231/1517（15.2%），占至少错一次样本 24.6% |
| P3 注意力 | 熵 ~3.83 nat，top-20 质量 ~0.65，跨 Seed Pearson 0.686 / Jaccard 0.415；ROI 内质量 99.86%、ROI 外 0.14%；遮挡 TopK-zero true-logit drop 0.207 vs random 0.021 / low 0.019，TopK 遮挡 Macro-F1 0.577 vs 0.588/0.591 |
| P4 Camera×Class | Test H(Y|C)=0.741、H(C|Y)=2.650、Cramér's V=0.615（偏差校正 0.584）；Test 57 Camera 中 6 个四类齐全（≥2 样本）；shared-support(k=2) Test 4 Camera/614 样本；Camera probe 0.993；特征几何同类 cos 0.848 vs 异类 0.825 |
| P5 头/损失（3 Seed） | linear 0.5497、cosine 0.5367、MLP-CE 0.5582、MLP-mildCE 0.5984、MLP-effectiveCE 0.5955、focal 0.5855、logit-adjust 0.5574、label-smoothing 0.5738；原型分类器 0.4491；按 Val 选择规则未超过 C1（Val 0.6247），保留 C1 |
| P6 校准/拒识 | 原始 Test ECE(等宽) 0.0869、NLL 0.9457；主温度 T=1.517 只在 Train 内 Camera-group 4-fold OOF logits 上拟合（OOF Macro-F1 0.5233），应用后 Test NLL 0.9033、ECE(等宽) 0.0553（argmax 不变；个别 Seed NLL 略变差）；confidence AURC 0.2282、AUGRC 0.2402、coverage@risk0.1=0.1313；conformal α=0.1 五 Seed 平均边际覆盖 0.8473 < 名义 0.90（OOF→Test 组间漂移） |
| P7 定向实验（5 Seed） | C1 原读出 + mild CE 0.5913±0.0300（delta -0.0013，2/5 seed 为正）；+ effective CE 0.5764±0.0422（delta -0.0163）；H7-C Camera-conditioned calibration not_applicable（Val∩Test Camera=0）；H7-D/E/F 为 tested_in_P5 / not_applicable |
| P8 最终 | 保留 C1 为研究主候选；0.5926 远低于 G2=0.70 → 保持 `none_rule`/shadow |

## 4. 边界与未完成项

- 未改 `main`，未改生产配置；`severity.ice_type.mode` 仍 `none_rule`；未改 Manifest/split/Test。
- 负结果：P3 无 ROI 外捷径证据（R1 裁切后 ROI 外质量 ≤0.3%）；P5 全部头/损失/原型变体未超过 C1；
  P7 损失替换无稳定增益；H7-C 不可行。
- 五 Seed 不足以支撑强显著性声明。
- P6 校准与拒识阈值/conformal 分位数主结果均只在 **Train 内 Camera-group 4-fold Group-OOF logits** 上拟合
  （`scripts/run_v33_oof_calibration.py`），独立于正式 Val 与 Test；Val 曾在 C1 训练中用于 early stopping，
  不是完全独立的 calibration split，Val 拟合结果只作非独立参考对照。
- 未做：新骨干搜索、复杂双路纹理融合、LoRA/VPT、广泛增强、分割主线、冰厚预测、新增数据/重标。
- 未达生产门槛 G2=0.70 → 保持 none_rule/shadow，不启用自动判定。
- 详细报告：`artifacts/reports/ice_type_v33_final_report.md`、`ice_type_v33_decision_record.md`、
  `ice_type_v33_experiment_registry.csv`、`ice_type_v33_seed_summary.csv`、
  `ice_type_v33_metrics_by_class.csv`、`ice_type_v33_metrics_by_camera.csv`。
