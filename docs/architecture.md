---
doc_type: explanation
status: active
topic: architecture
canonical: true
scope: project
---
# 系统架构

> 依据 `../../plans/IMPLEMENTATION_PLAN.md` §9、§7 与现役实施计划 `../../plans/电网覆冰智能识别_v2.2-真实基线与类型分类提升-实现计划.md`。本文只描述**已实现**的结构、数据流与控制流。

## 1. 分层与模块边界

```
service/        FastAPI：请求校验、错误码、限流位、CSG 适配      ← 只做 IO（禁 import training/）
application/    pipeline 编排 · EKF · 预警规则 · 基准匹配 · 证据图 ← 只做编排
deployment/     ONNX 导出（opset 17）与 ORT 纯 CPU 运行时封装
features/       quality │ precip │ detection │ ice │ ice_type │ severity ← 只做算法（severity 零 torch）
training/       engine · losses · steps · checkpoint · ice_type(P1-P3)
evaluation/     classification · detection · segmentation · thickness · ice_type · regression
data/           manifest · splits · datasets · transforms · samplers · review_package
common/         schemas(Pydantic v2) · config · logging · constants · paths
```

依赖方向单向：`common → data → features → training/evaluation → application → service`（`deployment/` 由 `application/` 与 `cli.py` 按需调用）。
`service/` 不得 import `training/`；`features/*` 不得读写文件、解析配置或打印日志；`features/severity/` 不得 import 任何模型代码（详见 `../AGENTS.md`）。

## 2. C4 架构视图（Container + Component）

图例约定：**实线箭头（`-->`）**表示张量、图像、契约对象与持久化产物等**数据流**；**虚线箭头（`-.->`）与菱形节点（`{...}`）**表示门控判断、后端路由、降级短路与状态机控制等**控制流**。

### 2.1 C4 Container 视图（系统边界、容器划分与单向依赖）

```mermaid
flowchart TB
  Operator["外部系统与人员: 电网主站平台 / 巡检值班员"]
  Engineer["开发与算法人员: 运维算法工程师"]

  subgraph Workspace["工作区与仓库边界 (grid-ice-vision + 根仓数据/配置)"]
    subgraph OnlineBoundary["在线推理与服务运行时边界"]
      Service["Container: FastAPI 服务容器 (service/api.py, service/errors.py) - IO校验/限流/CSG适配/batch状态隔离"]
      CLI["Container: Typer CLI 入口 (cli.py: giv) - infer/serve/train/evaluate/export/validate/quality"]
      Pipeline["Container: 编排与运行时容器 (application/ + deployment/) - InferencePipeline T0-T5 / EKF / 状态机 / 证据图 / ORT包装"]
      Features["Container: 纯算法内核 (features/*) - quality / precipitation / detection / ice / ice_type / severity(零torch)"]
    end

    subgraph OfflineBoundary["离线数据、训练与验证边界"]
      TrainEval["Container: 离线训练与评估容器 (training/ + evaluation/ + scripts/) - PyTorch Fit / IceType P1-P3 / YOLO寻优 / ONNX导出 / 回归校验"]
      DataGov["Container: 数据治理容器 (data/*) - Manifest防泄漏校验 / group_split / Datasets / 增强与场景采样"]
    end

    subgraph KernelAndStores["契约核与本地存储"]
      Common["Container: 共享契约与配置核 (common/*) - Schema v1 Pydantic / constants / config / paths"]
      CfgStore[("Store: configs/ - YAML阈值 / alarm规则 / monitor_roi_v1.csv / regression基线")]
      DataStore[("Store: NW_data/ + data/manifests/ - SCUT只读实测库 / JSONL带sha256清单(禁入远程)")]
      ArtStore[("Store: artifacts/ - .pt权重 / .onnx+.meta.json / .npz特征缓存 / 证据图")]
    end
  end

  Operator -->|"数据: HTTP JSON/Multipart 图像+SourceInfo+CalibInput"| Service
  Service -->|"数据: InferenceResult JSON + annotated_image base64"| Operator
  Engineer -->|"控制: giv CLI 命令 / scripts/*.py"| CLI
  Engineer -.->|"控制: 离线训练/评估/导出"| TrainEval

  Service -->|"数据: 调用 InferencePipeline.run"| Pipeline
  Service -.->|"控制: _IsolatedPipeline 每帧重置跟踪器与状态机"| Pipeline
  CLI -->|"控制: 加载配置并分发 infer/serve/quality"| Pipeline
  CLI -.->|"控制: 调度 train/evaluate/export/validate"| TrainEval

  Pipeline -->|"数据: BGR图像/张量/掩码/标定参数"| Features
  Pipeline -->|"数据: 读写证据图与加载ONNX权重"| ArtStore
  TrainEval -->|"数据: 读取训练批次与校验清单"| DataGov
  TrainEval -->|"数据: 训练/调优算法网络与分类器"| Features
  TrainEval -->|"数据: 保存 .pt/.onnx/.npz/reports"| ArtStore
  DataGov -->|"数据: 读取图像与JSONL manifest"| DataStore

  Service -.->|"契约: InferenceRequest / InferenceResult"| Common
  Pipeline -.->|"契约与配置: Schemas + YAML阈值"| Common
  Pipeline -.->|"读取阈值与ROI表"| CfgStore
  Features -.->|"仅读取 Schema/常量"| Common
  DataGov -.->|"读取常量与路径"| Common
  TrainEval -.->|"读取超参/基线"| CfgStore
```

### 2.2 C4 Component 视图 A：在线推理与编排主链路（T0–T5 数据流与控制流）

天气分支（`T1`）与覆冰分支（`T2–T5`）**互不阻塞**：检测不到资产时，仍输出天气结论，`icing.present = null`。

```mermaid
flowchart TB
  Req["输入: image(BGR) + SourceInfo(site/camera/ptz/weather_sensor) + CalibInput + 可选history/baseline_mask"]

  subgraph ServiceComp["service/api.py (仅IO, 禁import training/)"]
    SGuard["Component: 请求限流与校验 (_request_too_large 8MB/16图, _safe_image_id, _decode_image)"]
    SIsolate["Component: 批量隔离包装 (_IsolatedPipeline: 重建 LensIcingTracker + AlarmStateMachine)"]
    SAnnot["Component: 主站响应编码 (_jpeg_b64 annotated_image + CSG_CODE_*)"]
  end

  subgraph T0Comp["T0 质量门控 (features/quality/gate.py)"]
    QGate["Component: assess_quality + LensIcingTracker (模糊/过欠曝/6x8块高频平坦度/跨帧结冰)"]
    QCheck{"控制流: quality.status == UNUSABLE?"}
    Deg1["降级路径1: _degraded_result (precip=UNKNOWN/rejected, icing.present=null, severity=not_calibrated)"]
  end

  subgraph T1Comp["T1 降水与天气分支 (features/precipitation/*) - 与覆冰分支互不阻塞"]
    PNet["Component: PrecipitationNet (Backbone -> MetEncoder 4+1维 -> FiLM -> 8类logits + CORAL强度)"]
    PPost["Component: TemperaturePrior.apply(t_amb_c, lam=0.3) + TemperatureScaler + RejectPolicy"]
    PCheck{"控制流: max(p) 低于 tau_reject 或熵高于 h_max?"}
    POut["数据: PrecipResult (labels, intensity, meteorological_input_used)"]
  end

  subgraph T2Comp["T2 部件 ROI 检测 (features/detection/*)"]
    DetSwitch{"控制流: model.detector.backend?"}
    DetGFL["Component: DetectorInferencer (SAHI切片640/0.2 -> DetectionNet FPN+GFLHead -> 逐类NMS)"]
    DetYolo["Component: YoloDetectorBackend (寻优期: Ultralytics YOLO.predict -> 类别映射)"]
    PickROI["控制流: _pick_primary (conductor > insulator_string, 最高分)"]
    ROICheck{"控制流: primary is None?"}
    Deg2["降级路径2: 仅出 T1 PrecipResult + icing.present=null + _null_severity"]
  end

  subgraph T3Comp["T3 覆冰分割与覆盖率 (features/ice/* + deployment/seg_runtime.py)"]
    SegSwitch{"控制流: seg.backend 与 weights.seg 后缀?"}
    SegUnet["Component: IceSegInferencer (UNetLite + 可选CASP) / OnnxSegInferencer (.onnx)"]
    SegYolo["Component: YoloSegBackend (寻优期: YOLO-Seg实例掩码投影4类)"]
    SegPost["Component: finalize_seg_prediction -> SegPrediction (mask 0..3, coverage, bridge, MaskRLE)"]
    Grade["Component: grade_from_coverage -> VisualGrade (G0..G4)"]
    EvWrite["Component: evidence.draw_mask_overlay + draw_heatmap (可选落盘)"]
  end

  subgraph T4T5Comp["T4 覆冰类型 + T5 物理量算与决策"]
    IceTypeGate["Component: T4 冰型三态路由 (resolve_ice_type / OnnxIceTypeService / RhoPolicy)"]
    SevPipe["Component: T5 _severity (Track A 绝缘子Pa / 3级标定 / 骨架法向宽度 / 厚度 / EKF / 预警状态机)"]
  end

  subgraph OutComp["契约组装与标注图输出"]
    BuildRes["Component: InferencePipeline._build_result -> InferenceResult (Schema v1.0.0 + Provenance)"]
    AttachAnn["Component: _attach_annotated -> evidence.annotate_result (资产框+掩码+ASCII结论条)"]
  end

  Req -->|"BGR + 元数据"| SGuard
  SGuard -.->|"batch请求"| SIsolate
  SGuard -->|"单图请求"| QGate
  SIsolate -->|"独立状态副本"| QGate

  QGate -->|"QualityInfo"| QCheck
  QCheck -.->|"是: UNUSABLE"| Deg1
  Deg1 -->|"InferenceResult"| AttachAnn

  QCheck -.->|"否: USABLE / DEGRADED (并行分发)"| PNet
  QCheck -.->|"否: USABLE / DEGRADED (并行分发)"| DetSwitch

  PNet -->|"weather_logits, intensity_logits"| PPost
  PPost -.-> PCheck
  PCheck -.->|"是: 置 intensity=UNKNOWN + rejected注记"| POut
  PCheck -.->|"否: 保留强度与概率"| POut
  POut -->|"PrecipResult"| BuildRes

  DetSwitch -.->|"gfl (交付默认)"| DetGFL
  DetSwitch -.->|"ultralytics (ADR-0005寻优)"| DetYolo
  DetGFL -->|"list[Asset]"| PickROI
  DetYolo -->|"list[Asset]"| PickROI
  PickROI -.-> ROICheck
  ROICheck -.->|"是: 无导线/绝缘子"| Deg2
  Deg2 -->|"InferenceResult"| AttachAnn

  ROICheck -.->|"否: primary Asset + bbox"| SegSwitch
  SegSwitch -.->|"unetlite (.pt / .onnx)"| SegUnet
  SegSwitch -.->|"yolo_seg (寻优)"| SegYolo
  SegUnet -->|"prob_np (4,H,W)"| SegPost
  SegYolo -->|"mask + probs"| SegPost
  SegPost -->|"coverage"| Grade
  SegPost -->|"mask + probs"| EvWrite
  SegPost -->|"seg_mask (0..3)"| SevPipe
  Grade -->|"VisualGrade"| IceTypeGate
  Grade -->|"VisualGrade"| SevPipe
  IceTypeGate -->|"IceType + requires_review"| SevPipe
  IceTypeGate -->|"IcingResult字段"| BuildRes
  SevPipe -->|"SeverityResult"| BuildRes
  EvWrite -->|"evidence paths"| BuildRes

  BuildRes -->|"InferenceResult"| AttachAnn
  AttachAnn -->|"annotated BGR"| SAnnot
```

### 2.3 C4 Component 视图 B：核心算法内部控制流与数据流（T4 冰型门控 + T5 物理量算/时序决策）

```mermaid
flowchart TB
  subgraph T4Detail["T4 覆冰类型与密度策略 (ADR-0003 / ADR-0004 三态隔离)"]
    ModeSw{"控制流: severity.ice_type.mode?"}
    RuleFallback["Component: resolve_ice_type(grade) - G0->none(none_rule), 其余->unknown(unavailable)"]
    G0Skip{"控制流: mode==model 且 grade==G0 且有seg权重?"}
    OnnxSvc["Component: OnnxIceTypeService.predict_bgr - 查 monitor_roi_v1.csv"]
    ITQual["Component: evaluate_ice_type_quality - 若 !usable 则短路 unknown + low_image_quality"]
    ITPre["Component: roi.py + letterbox(224) - 可选 mask_outside_roi(roi_zero) / 双视角裁剪"]
    ITInfer["Component: ORT InferenceSession -> MultiClassTemperatureScaler -> apply_rejection_gate(tau_q/tau_p/tau_m) + detect_view_drift"]
    RhoPol["Component: RhoPolicy.resolve(ice_type, requires_review)"]
    RhoCheck{"控制流: shadow 或 requires_review 或 unknown/none?"}
    RhoStd["数据: rho = 900.0 kg/m^3 (standard)"]
    RhoModel["数据: rho = by_type[ice_type] (ice_type_model: glaze 900 / mixed 600 / rime 350 / wet_snow 350)"]
  end

  subgraph BaselineUpstream["同终端无冰基准 (application/baseline_matcher.py, 离线索引+调用方注入)"]
    BaseIdx["Component: load_index (scripts/build_baseline_index.py 产物)"]
    BaseMatch["Component: match_baseline (bbox_iou >= 0.60 -> register_ecc findTransformECC corr >= 0.60)"]
  end

  subgraph T5Severity["T5 物理量算内核 (features/severity/* - 严禁 import torch/模型)"]
    TrackACheck{"控制流: primary.cls == insulator_string?"}
    InsPa["Component: insulator_pa.compute_insulator_pa - Pa=(A_ice-A_nor)/A_nor + bridge_ratio + vertical_spread + horizontal_skew + reliable(>=200px)"]
    CalibRes["Component: calibration.resolve_calibration - L1 rigid_fitting / L2 ptz_external / L3 baseline_archive"]
    CalibCons{"控制流: fuse_scale_references 多源极差 > 1.20?"}
    CalibAvail{"控制流: alpha is None 或 d0_mm is None?"}
    SevEarly["降级输出: SeverityResult (visual_only / not_calibrated, d_eq=null, alarm=null, 保留Track A)"]

    Geom["Component: geometry.measure_widths - skeletonize -> 双BFS直径(<=20000px) -> 法向spline_filter采样 -> 抛物线亚像素峰 -> IQR截尾均值"]
    GeomOk{"控制流: measure_widths 抛 ValueError (碎片/过细/有效截面<0.3)?"}
    AreaChk["Component: area_ratio_width_px + width_area_consistency (diff > 50% 置 requires_review=True)"]
    EllipChk{"控制流: calib.a_mm 或 calib.b_mm 存在?"}
    ThickEllip["Component: thickness.estimate_elliptical_thickness (质量守恒椭圆公式)"]
    ThickCirc["Component: thickness.estimate_thickness (d_radial -> equivalent_thickness_mm -> load_ratio gamma -> uncertainty_mm)"]
  end

  subgraph T5TemporalDecision["时序滤波、状态机与契约强门禁"]
    EKF["Component: application/temporal.ThicknessEKF - replay(history, history_timestamps) + _step_dt_minutes"]
    EKFGate{"控制流: 新息门控 |y| > 3*sqrt(S)?"}
    EKFReject["控制流: 丢弃离群跳变(飞掠雪花), 仅预测不更新; 增长率钳制 |d_dot| <= 3.0 mm/h"]
    EKFUpdate["数据: 更新状态 [d_eq_mm, d_dot]"]
    Decide["Component: decision.classify_level + AlarmStateMachine.update (仅 MEASURED 定级; 升3帧/降5帧去抖)"]
    SchemaGate["Component: common/schemas.SeverityResult._enforce_measured_gate (not_calibrated禁出厚度/预警; alarm仅限measured)"]
  end

  ModeSw -.->|"none_rule (默认)"| RuleFallback
  ModeSw -.->|"heuristic (抛ValueError禁用)"| ModeSw
  ModeSw -.->|"shadow / model"| G0Skip
  G0Skip -.->|"是: 确认无冰"| RuleFallback
  G0Skip -.->|"否"| OnnxSvc
  OnnxSvc --> ITQual
  ITQual -.->|"usable=True"| ITPre --> ITInfer -->|"IceTypePrediction"| RhoPol
  ITQual -.->|"usable=False"| RhoPol
  RuleFallback -->|"IceType"| RhoPol
  RhoPol -.-> RhoCheck
  RhoCheck -.->|"是"| RhoStd
  RhoCheck -.->|"否 (仅 model 且通过拒识)"| RhoModel

  BaseIdx -->|"BaselineEntry列表"| BaseMatch
  BaseMatch -->|"baseline_mask + iou + corr"| InsPa
  BaseMatch -->|"baseline_mask"| AreaChk

  TrackACheck -.->|"是"| InsPa
  TrackACheck -.->|"否"| CalibRes
  InsPa -->|"InsulatorPaResult"| CalibRes

  CalibRes -.-> CalibCons
  CalibCons -.->|"是 (>20%): 置 VISUAL_ONLY + requires_review"| CalibAvail
  CalibCons -.->|"否"| CalibAvail
  CalibAvail -.->|"是"| SevEarly --> SchemaGate
  CalibAvail -.->|"否 (有 alpha 与 d0_mm)"| Geom

  Geom -.-> GeomOk
  GeomOk -.->|"是: 降级 VISUAL_ONLY + requires_review"| SevEarly
  GeomOk -.->|"否: WidthMeasurement(width_px)"| AreaChk
  AreaChk -->|"width_px"| EllipChk
  RhoStd -->|"rho=900"| EllipChk
  RhoModel -->|"rho_by_type"| EllipChk

  EllipChk -.->|"是"| ThickEllip
  EllipChk -.->|"否"| ThickCirc
  ThickEllip -->|"ThicknessEstimate(d_eq_mm, gamma)"| EKF
  ThickCirc -->|"ThicknessEstimate(d_eq_mm, gamma)"| EKF

  EKF -.-> EKFGate
  EKFGate -.->|"超门限"| EKFReject --> Decide
  EKFGate -.->|"正常"| EKFUpdate --> Decide
  Decide -->|"alarm_level"| SchemaGate
```

### 2.4 C4 Component 视图 C：离线数据治理、双轨训练、评估回归与 ONNX 导出部署流

```mermaid
flowchart LR
  subgraph DataLayer["data/* 数据治理与数据集"]
    RawData[("NW_data/ (SCUT) + data/raw/ (WEAPD/TTPLA)")]
    BuildMan["scripts/build_*_manifest.py + splits.group_split"]
    LeakGuard{"控制流: manifest.assert_no_leakage (group=site_id+camera_id+weather_event_id 不跨split; test禁合成; sha256一致)"}
    Datasets["data/datasets/* (weather / detection / segmentation / ice_type + SceneStratifiedSampler)"]
  end

  subgraph TrainTracks["training/* 两条离线训练管线"]
    P04Engine["training/engine.py + steps.py + losses.py - fit(EarlyStopper, resolve_amp, GradScaler, n_pos>0校验)"]
    YoloExp["scripts/train_yolo.py + run_ablation_v21.py + prelabel_scut.py (ADR-0005 6模块白名单)"]
    subgraph IceTypeTrack["training/ice_type/* 纯 CPU 三阶段流水线"]
      ITCache["feature_extractor.py: 抽取并缓存 X_full/X_roi/X_classical (.npz + manifest_sha256)"]
      ITNoise["scripts/audit_label_noise.py -> keep_rows_excluding_lowest (剔除低自置信度训练行)"]
      ITClf["train_svm.py: Linear/RBF SVM, LR, MLP + MultiClassTemperatureScaler + search_rejection_thresholds"]
      ITFine["finetune.py: 解冻末stage分层微调 (实测跨期退化, ADR-0004已回退)"]
    end
  end

  subgraph ExportAndEval["deployment/export.py 与 evaluation/* 验证门"]
    ExportPack["trainer.build_exportable_torch_model (把 StandardScaler+RBF SVM 转为 PyTorch 张量头)"]
    OnnxExp["deployment/export.export_and_verify (opset=17 legacy导出 + onnx.checker + ORT数值一致性 atol<=1e-4)"]
    EvalMods["evaluation/* (classification/detection/segmentation/thickness/ice_type.aggregate)"]
    RegGate["evaluation/regression.find_regressions (对照 configs/regression/ice_type_baseline_v1.json 容差0.02)"]
    Artifacts[("artifacts/: best.pt / *.onnx + .meta.json / features/*.npz / reports/*.json")]
  end

  RawData -->|"原始图像与标注"| BuildMan
  BuildMan -->|"JSONL manifest"| LeakGuard
  LeakGuard -.->|"通过"| Datasets
  LeakGuard -.->|"违反则 AssertionError 阻断"| BuildMan

  Datasets -->|"DataLoader"| P04Engine
  Datasets -->|"train/val/test 记录"| ITCache
  Datasets -->|"COCO/YOLO 格式"| YoloExp

  ITCache -->|"NPZ 特征矩阵"| ITClf
  ITNoise -.->|"控制: 噪声过滤掩码"| ITClf
  Datasets -.->|"P3 微调分支 (未采纳)"| ITFine

  P04Engine -->|"best.pt (precip/detector/seg)"| OnnxExp
  P04Engine -->|"checkpoint"| Artifacts
  YoloExp -->|"YOLO权重 (仅寻优)"| Artifacts
  ITClf -->|"joblib + temperature + reject"| ExportPack
  ExportPack -->|"IceTypeTorchModel"| OnnxExp
  OnnxExp -->|".onnx + .meta.json"| Artifacts

  Artifacts -->|"预测与缓存"| EvalMods
  EvalMods -->|"指标JSON"| RegGate
  RegGate -.->|"退化或manifest_sha256漂移则阻断"| Artifacts
```

## 3. 降级矩阵（实现见 `pipeline.run`）

| 失败点 | 实际行为 | 输出标记 |
|---|---|---|
| 图像不可用（夜间/严重模糊/过曝） | 终止推理 | `quality.status=unusable`，其余 null |
| 无检测到资产 | 只跑 T1 | `icing.present=null` |
| 分割掩码过细/被 ROI 截断 | 保留覆盖率 | `measurement_status=visual_only`，`requires_review=true` |
| 无尺度参考 | 只给覆盖率与等级 | `measurement_status=not_calibrated`，`d_eq_mm=null` |
| 多源尺度不一致（>20%） | 拒绝出厚度 | `visual_only` + `requires_review=true` |
| 气象输入缺失 | 关闭物理门控 | `meteorological_input_used=false` |
| 时序帧数不足 | 跳过 EKF（首帧直接初始化） | `alarm_level` 仍可给，但需 ≥3 帧升级确认 |

## 4. 契约的三态门禁

`SeverityResult` 在 Pydantic 层强制：

- `not_calibrated` → `d_eq_mm` / `d_radial_mm` / `alarm_level` 必须为 null，否则抛错；
- `alarm_level` 只在 `measurement_status == measured` 时允许有值。

这是「不给伪精确毫米数」这条边界声明的**代码级实现**，不是文档约定。

## 5. 关键实现选择

| 选择 | 理由 |
|---|---|
| 检测器自建 GFL 头 | 规避 Ultralytics AGPL-3.0 传染 |
| UNet-lite 而非 LR-ASPP | 覆冰边界即厚度精度上限，全局池化会糊边界 |
| 温度标定而非 MC-Dropout | 推理零开销，分类任务足够 |
| 骨架 + 法向亚像素 | 对悬链线弧垂与不对称冰形不敏感 |
| EKF 2 状态 | 冰厚是小时级慢变，增长率约束可剔除飞掠雪花 |
| 阈值全配置化 | 业务方按本地区规程校准，不重新发版 |
| 冻结 MobileNetV3-Small + RBF SVM（ONNX opset 17） | SCUT 纯 CPU 验证微调跨期退化（Temporal F1 0.644->0.480），回退冻结特征线 + 温度缩放 + 三重拒识，单图 ORT 3.1 ms |
| 覆冰类型 `none_rule / shadow / model` 三态隔离 | 未过 G2 门限（`Macro-F1>=0.70`）禁止 `model` 折减密度；`shadow` 仅写概率与复核字段，恒保标准密度 `900 kg/m³` |
