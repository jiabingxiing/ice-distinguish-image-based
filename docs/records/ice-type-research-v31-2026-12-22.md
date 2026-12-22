---
doc_type: record
status: active
topic: ice-type-research-v31
canonical: false
scope: project
---

# PLAN V3.1 SCUT 冰型四分类研究实施记录（2026-12-22）

> 唯一执行依据：`current-alternative-plans/PLAN_ICE_TYPE_RESEARCH_V3_1.md`（根仓，V3.1）。
> 研究阶段结论，**不是**生产准入；`severity.ice_type.mode` 未改（仍 `none_rule`）。
> 全量报告/指标在 `artifacts/reports/`（gitignore，不入库）；本文件只记录可公开的摘要与复现入口。

## 1. 代码与复现入口

- 代码（提交 `feat/ice-type-research-v3-1`）：`scripts/audit_v31.py`、`scripts/extract_v31.py`、
  `scripts/run_v31_p1.py`…`run_v31_p7.py`、`scripts/build_v31_final.py`；
  `src/grid_ice_vision/training/ice_type/v31_cache.py|v31_eval.py|v31_train.py`；
  `src/grid_ice_vision/features/ice_type/tokens.py|peft.py|augment_v31.py`；
  `src/grid_ice_vision/data/datasets/ice_type_v31.py`。
- 复现顺序：`audit_v31.py` → `extract_v31.py`（特征缓存）→ `run_v31_p1.py` → `run_v31_p2.py` /
  `run_v31_p3.py` → `run_v31_p4.py` → `run_v31_p5.py` → `run_v31_p6.py` → `run_v31_p7.py` →
  `build_v31_final.py`。
- `make check` 通过（ruff / format / mypy / pytest）。

## 2. 数据与协议

- SCUT：CSV 7,297 行 / 磁盘 7,296 张 / 可解码 7,244 / 损坏 52；有效四类 7,226（排除 18 noise）。
- Monitor-Holdout 4964/745/1517；Temporal-Holdout 4468/2290/468；near-dup 簇 3,935；
  Temporal 跨 split 近重复 19 组 / 289 对（≈2.8%，历史局限）。
- 类别—camera 混杂：Cramér's V 0.6465；只作诊断，不改标签。
- 未改 manifest/split；未做 VLM 标签审查、专家逐张复核或新数据采集。

## 3. 主结果（Monitor-Holdout，3 seeds，Macro-F1）

| 阶段 | 结果 |
|---|---|
| P1 读出 | 最佳 `ml_patch_attn` **0.6162 ± 0.0135**；固定读出最佳 `ml_cls_concat` 0.5468；单层最佳 L12 CLS 0.5422 |
| P1 分辨率 | 336 `cls_patch_mean_final` 0.5589；224 `cls_final` 0.5422 |
| P2 视图 | R3 0.5683 > R1 0.5468 > R0 0.5090（R3−R1 CI 跨 0） |
| P3 纹理 | GLCM/LBP 单独较弱（最高约 0.44） |
| P4 融合 | gated 0.5533 vs F0 0.5468（CI 跨 0，无稳定增益） |
| P5 PEFT | 最好 partial_block 0.5440；LoRA 0.5095–0.5370，均低于冻结 |
| P6 BiTex 增强 | A2 0.5638 (+0.0256)、A5 0.5595 (+0.0213) 略高；A1/A3/A4 负 |
| P7 跨终端 | camera 组均值 0.4097、worst-10 0.112；temporal_holdout 0.3873；temporal_transfer 0.7902 |

## 4. 边界

- R2（检测器设备 ROI）无 SCUT bbox 产物，未执行；F6 Cross-Attention、VPT/Adapter 未执行。
- P8：覆冰有无沿用独立结果（0.7797 / 0.7244）；覆盖率/等级只给定义与可行性（无 mask 监督）；
  语义分割低优先级、不新训；**不做冰厚**。
- P9 微气象未在本阶段新做。
- 全量 16 项 §20 交付物与 68 条实验注册表见 `artifacts/reports/`（本地）：
  `ice_type_scut_v3_1_final_report.md`、`ice_type_scut_v3_1_experiment_registry.csv`、
  `ice_type_scut_v3_1_decision_record.md` 等。
