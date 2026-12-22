---
doc_type: record
status: active
topic: ice-type-research-v32
canonical: false
scope: project
---

# PLAN V3.2 SCUT 冰型四分类研究实施记录（2026-12-22）

> 唯一执行依据：`plans/PLAN_ICE_TYPE_RESEARCH_V3_2.md`（根仓，V3.2）。
> 研究阶段结论，**不是**生产准入；`severity.ice_type.mode` 未改（仍 `none_rule`）。
> 全量报告/指标在 `artifacts/reports/`（gitignore，不入库）；本文件只记录可公开的摘要与复现入口。
> 分支：`feat/ice-type-research-v3-2`（基于 `feat/ice-type-research-v3-1` 的 `786f86d`）。

## 1. 代码与复现入口

- 新增：`src/grid_ice_vision/features/ice_type/{patch_readout_v32,local_texture,texture_tokens,views_v32,fusion_v32,augmentation_v32}.py`；
  `src/grid_ice_vision/training/ice_type/{v32_protocol,v32_cache,v32_train,v32_eval}.py`；
  `scripts/{audit_v32,prepare_v32_cache,reproduce_v32_baseline,run_v32_patch_readout,run_v32_views,extract_v32_texture,run_v32_texture_baseline,run_v32_texture_fusion,run_v32_fusion_oof,extract_v32_aug_views,run_v32_augmentation,run_v32_domain,run_v32_final,build_v32_report}.py`；
  `configs/train/ice_type_v32_*.yaml`；`tests/unit/test_ice_type_v32_*.py`。
- 复现顺序：`audit_v32.py` → `prepare_v32_cache.py` → `reproduce_v32_baseline.py` → `run_v32_patch_readout.py` →
  `run_v32_views.py`（需先有 v32p3 视角缓存）→ `extract_v32_texture.py` → `run_v32_texture_baseline.py` →
  `run_v32_texture_fusion.py` → `run_v32_fusion_oof.py` → `extract_v32_aug_views.py` → `run_v32_augmentation.py` →
  `run_v32_domain.py` → `run_v32_final.py` → `build_v32_supplement.py` → `eval_v32_temporal_secondary.py` → `build_v32_report.py`。
- `make check` 通过（ruff / format / mypy / pytest）。

## 2. 数据与协议

- SCUT：CSV 7,297 行 / 磁盘 7,296 张 / 可解码 7,244 / 损坏 52；有效四类 7,226（排除 18 noise）。
- Monitor-Holdout 4964/745/1517；Temporal-Holdout 4468/2290/468。
- **P0 新发现（Temporal 交集）**：Temporal test 468 张中，252 张 image_id 已在 Monitor train（67 张在 val），
  同 sha256 / near_dup_group / pHash≤4 / 同 camera±60min 均 252 张（pHash≤4 897 对）；只有 149 张是 clean。
  → 历史 `temporal_transfer=0.7902` 标记 exploratory / potentially contaminated，V3.2 不沿用；不改 manifest。
- 统一 §4.1 协议：seed_everything（Python/NumPy/torch/CUDA）在构造模块之前；valid mask = letterbox 内容覆盖率≥0.5；
  test 只报告不参与选择；统一 cache key / manifest sha / weight sha / split fingerprint。

## 3. 主要结果（Monitor-Holdout，Macro-F1）

| 阶段 | 结果 |
|---|---|
| P1 基线复现 | V3.1 报告 0.6162±0.0135；V3.1 原代码路径重跑 0.612±0.0084（不能逐位复现）；**V3.2 协议 masked M0 = 0.6093±0.0229** |
| P2 Patch readout | M0 0.6093±0.0229；M2a static 0.6079±0.0173；M2b dynamic 0.5666；M1 layer_specific 0.5168；M3 cls_guided 0.5177；M0 仍最好 |
| P3 视角/分辨率 | 224: R1 0.6093 最佳 > R5 0.5951 > R4 0.5644 > R0 0.5558 > R3 0.547；336: R3 0.5939 / R1 0.5792；448: R1 0.5373 |
| P4 Patch 对齐纹理 | 全部远低于视觉 M0：T0 global_glcm MLP 0.4040；T1 local_glcm logreg 0.3736 / mlp 0.2562；T2 local_lbp 0.3454；T3 0.3408（screen best lglcm_l32_w16） |
| P5 双路融合 | 全部低于 F0 0.6093：texture_guided_attn 0.5865 > cross_attention 0.5736 > gated 0.5449 > global 0.5371 > patch_concat 0.5237；负对照 0.5414–0.5696 |
| P6 BiTex 增强 | 全部低于 A0 0.6093：A2 0.5879、A4 0.5858、A3 0.5792、A1 0.5767、A5 0.5727（multi-view cached augmentation；非在线随机） |
| P7 跨 Camera | Cramér's V=0.6465；D1 0.6093、D4 (supcon) 0.6080、D3 0.5294、D5 0.5282、D2 0.5156 → 无稳定提升 |
| P8 最终候选 5 seeds | C1 ml_patch_attn 0.5926±0.0368；C3 D4 0.5916±0.0318；C2 texture_guided_attn 0.5761±0.0154 → C1 最高 |
| P2 注意力诊断 | 熵 3.86 nat，topk20 0.65；Patch Occlusion topk drop 0.0335 vs random −0.0006 / low −0.0003（acc 0.6196 vs 0.6447/0.6454） |
| P5 OOF 互补性 | train 内 4-fold（near_dup_group，camera 泄漏→偏乐观）：visual 0.7547、texture 0.3562、fusion 0.7414；误差 corr 0.0947 |

## 3.1 P8 补充（per-class / 效率 / Temporal 次级）

- C1 5 seeds per-class F1: glaze 0.6794 / rime 0.6807 / wet_snow 0.5464 / mixed 0.4640。
- 效率: C1 可训练参数 249,349（DINOv3 backbone 冻结）；cached-token 推理 5.14 ms/图（1517 张，batch 64）；
  R0/224 v32p3 特征提取 4970 图/100.67s ≈ 49.4 图/s（cuda:3, 8 workers）。
- Temporal-Holdout 次级评价（C1 5 seeds，不重训）：mean 0.736±0.0764（0.608–0.816），
  **因 252/468 image_id 与 Monitor train 重叠 → exploratory，不能当泛化证据**（P0 审计）。

## 4. 边界与未完成项

- 未改 `main`，未改生产配置；`severity.ice_type.mode` 仍 `none_rule`；未改 manifest/split/Test。
- 环境：GPU 0/1 被其它任务占用；本轮用 cuda:2/cuda:3。
- P6 使用 **multi-view cached augmentation**（K=2 确定性 view，epoch 选 view (epoch+seed)%K），
  不是在线随机增强（计划 §10.3 的选项 2；已在报告明示局限）。
- OOF 只按 near_dup_group 分组（未按 camera），存在 camera 泄漏、OOF 数字偏乐观，仅用于相对互补性。
- 负结果：P2 的 M1/M2b/M3、P3 的其它视角/分辨率、P4 全部纹理、P5 F2–F6、P6 A1–A5、P7 D2/D3/D5。
- 未达生产门槛 G2=0.70 → 保持 none_rule/shadow，不启用自动判定。
- 详细报告：`artifacts/reports/ice_type_v32_final_report.md`、`ice_type_v32_decision_record.md`、
  `ice_type_v32_experiment_registry.csv`（119 行）等。
