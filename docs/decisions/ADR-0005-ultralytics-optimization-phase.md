---
doc_type: adr
status: active
topic: decision-0005
canonical: true
scope: project
---
# ADR-0005：放开 Ultralytics 用于算法寻优（修订 ADR-0001 的适用范围）

- **状态**：Accepted（2026-11-27）
- **取代范围**：修订 [ADR-0001](ADR-0001-detector-license.md) 的「全链路禁止 Ultralytics」约束，
  ADR-0001 的**交付约束仍然有效**。
- **关联文档**：[`../../../plans/电网覆冰智能识别_v2.1-性能寻优与DTL-IceNet融合-实现计划.md`](../../../plans/电网覆冰智能识别_v2.1-性能寻优与DTL-IceNet融合-实现计划.md) §1.4、
  `tests/unit/test_license_guard.py`

## 1. 背景

ADR-0001（2026-10-19）决定检测器不用 Ultralytics，理由是其 AGPL-3.0 许可对私有化交付构成风险。
该决策在 P0–P4 阶段有效，生产链路至今仍是 `timm backbone + 自建 GFL 头`。

v2.1 阶段的目标改为**先探明算法精度上限**。v2.1 计划 §1.4 明确：「开源许可合规暂不作为本阶段阻塞项；
探索与调优阶段不限制 `ultralytics` 等强算法工具的引入位置与范围。」

实测依据（`docs/perf_ablation_v21_report.md`，2026-11-27）：

| 实验 | 原图 mAP@0.50 | 640×480 CPU P95 |
|---|---:|---:|
| `EXP-D1_GFLHead`（自建） | 0.3259 | 105.5 ms |
| `EXP-D2_YOLO11n_Detect`（Ultralytics） | **0.5270** | **68.8 ms** |

YOLO11n 在精度上高 0.20 mAP，速度快 35%。继续禁止 Ultralytics 会让寻优结论失真。

## 2. 决策

**分层治理，把「探索期」与「交付期」分开。**

| 阶段 | Ultralytics | 约束 |
|---|---|---|
| 算法寻优与消融 | **允许** | 仅限 `ALLOWED_ULTRALYTICS` 登记的 6 个模块 |
| 对外交付 | **禁止** | 交付物不得含 Ultralytics 权重或代码，须回退自建链路 |

登记的 6 个模块（`tests/unit/test_license_guard.py::ALLOWED_ULTRALYTICS`）：

1. `scripts/prelabel.py`
2. `scripts/prelabel_scut.py`
3. `scripts/train_yolo.py`
4. `scripts/run_ablation_v21.py`
5. `src/grid_ice_vision/features/detection/yolo_backend.py`
6. `src/grid_ice_vision/features/ice/yolo_seg_backend.py`

**必须同时满足的 3 条守卫**（由 `test_license_guard.py` 强制）：

1. 上述 6 个之外的任何模块 import `ultralytics` → 测试失败。
2. `pyproject.toml` 必须显式声明 `ultralytics` 依赖（当前 `ultralytics>=8.4.219`）。
3. 自建无 AGPL 备选链必须完整保留：`features/detection/model.py` 的 `GFLHead` + `build_backbone`，
   `features/ice/model.py` 的 `UNetLite` + `use_casp`。

## 3. 后果

**收益**

- 可同口径对比 YOLO11n 与自建 GFL 头，寻优结论有实测支撑；
- 预标注效率提升，SCUT 标注工时下降（v2.1 路径 A/C 依赖 SAM/YOLO 出初稿）；
- 依赖范围可审计，不是「随便用」。

**代价**

- 仓库依赖树含 AGPL 组件，交付前必须做剥离验证；
- 需要维护「自建链路可用」的回归测试，防止备选链被顺手删掉；
- 交付评审多一道许可检查。

## 4. 回退

若交付前无法剥离 Ultralytics：

1. 检出 `master` 分支（不含 Ultralytics 后端）；
2. 或删除上述 6 个模块 + `pyproject.toml` 的 `ultralytics` 依赖行，跑 `test_license_guard.py` 确认；
3. 自建链路的精度基线见 `docs/p2_smoke_report.md`（mAP@0.5 0.324）与
   `docs/perf_ablation_v21_report.md`（0.3259）。

## 5. 验证

```bash
cd grid-ice-vision
.venv/Scripts/python.exe -m pytest tests/unit/test_license_guard.py -q
```

三条守卫对应的测试：

| 测试 | 检查内容 |
|---|---|
| `test_ultralytics_only_in_audited_modules` | 6 个登记模块之外无 import |
| `test_ultralytics_declared_in_pyproject` | `pyproject.toml` 含 `ultralytics` |
| `test_self_built_agpl_free_alternatives_preserved` | `GFLHead` / `UNetLite` / `use_casp` 存在 |

2026-11-27 实测：3 项全部通过。

## 6. ADR-0001 的现状

ADR-0001 的**决策不撤销**，只是适用范围收窄：

- 「生产链路不用 Ultralytics」——**继续有效**。
- 「`src/` 出现 `import ultralytics` 直接 fail」——**已失效**，改为上面的 6 模块白名单。

ADR-0001 文件顶部已加注记指向本 ADR。