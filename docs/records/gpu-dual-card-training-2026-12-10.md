# 交接文档：grid-ice-vision GPU 双卡训练（2026-12-10）

> **本任务已由本地 DSH agent 安全终止。** 你将在远程 Ubuntu 的 dsh web 里继续。
>
> 终止时间：2026-12-10 16:51（Asia/Shanghai）。终止范围：仅本 agent 启动的 `screen xjb-sweep` 及其子进程。
> 你的 `xjb-dsh-web`、`xjb-dsh-delay` 会话与 GPU 0/1 他人任务**均未受影响**。

## 0. 交接执行记录（2026-12-10 16:57，Asia/Shanghai）

- 已重新核对：主机 `ubuntu-pro5000`，GPU 2/3 启动前均为 18 MiB；GPU 0/1 他人任务
  409733/409734 仍在运行，未触碰。
- `xjb-grid-ice` 环境 `scripts/preflight.py` 通过，8 个预训练权重齐全，sweep 脚本
  `bash -n` 通过。
- 已按 §5.3 重启 `screen xjb-sweep`（screen pid `562662`），从干净的
  `artifacts/yolo/yolo11s_det_gpu23/` 开始 8 组 300 epoch 串行 sweep。
- 启动核对：yolo11s 检测已完成 5 epoch，双卡 DDP 正常、日志无报错；约 13.5 s/epoch。
  早期指标尚低，**不得作为最终结果引用**。
- `artifacts/yolo/_INCOMPLETE_yolo11s_det_ep11/` 按红线保留，未删除。
- 最终汇总仍以 `artifacts/reports/sweep_summary.tsv` 为准；后台监测每 5 分钟更新
  `artifacts/reports/sweep_monitor_status.json`，全部完成或 screen 异常退出时停止。
- SAM 数据集尚未启动，按 §12 优先级待 sweep 完成后执行。
- 2026-12-10 17:04 复核：`ruff check`、`ruff format --check`、`mypy src` 均通过，
  `pytest tests -q` 退出码 0（仅有依赖/测试警告，无失败）；
  `scut_v2_monitor.jsonl` 与 `scut_v2_temporal.jsonl` **分别**校验均为
  `leakage=ok`、`sha_issues=0`（各 7,244 条，源图只读根为 `NW_data/华南理工 整理覆冰图像库-from梁苇和陈思睿`）。
  两个 manifest 是不同划分用途，不应合并后做跨 split 校验。
- 耗时估计（17:02）：yolo11s 检测近期 13.5 s/epoch，单组约 1.1 小时；全部 8 组
  粗估 12–18 小时，预计 2026-12-11 05:00–11:00（Asia/Shanghai）完成，实际受大模型
  吞吐与中断影响。
- **18:28 异常与纠正**：yolo11s 检测 300 epoch 已完成，test mAP@0.5 **0.6043**、
  mAP@0.5:0.95 **0.3821**（val 最佳轮 mAP50 0.63007，二者口径不同）。
  yolo11m/l/x 检测在 imgsz 2048、batch 32 下均 CUDA OOM（rc=1，无有效产物），
  原脚本未 `set -e` 而继续。yolo11s 分割仍在运行。后续只重跑缺失的 6 组，
  保持 imgsz/epoch 不变，检测 m/l/x 改用 batch 16/8/4，分割 m/l/x 拟用
  batch 32/16/8；不得把 OOM 轮次记作完成。
  6 个失败目录已改名 `_INCOMPLETE_..._oom` 保留（其中 m-seg 有 38 epoch 权重，
  绝不能按 `best.pt` 存在就 SKIP）；脚本跳过条件已改为必须有 `eval_metrics.json`。
  yolo11s 分割已完成：test **dice_fg 0.3718 / mIoU 0.6223**。
  18:49 已重启重试；yolo11m 检测 batch 16 首 epoch 通过，约 45 GB/卡，无 OOM。
- **2026-12-11 服务器故障恢复**：服务器已重启（15:03 实测 up 1:09），GPU 0/1 他人任务
  已恢复，GPU 2/3 为 20 MiB。原 sweep 中 6 组已完成；yolo11l 分割在 175 epoch 因
  CUDA unknown error 中断，yolo11x 分割未开始。两个目录已改名
  `_INCOMPLETE_yolo11l_seg_gpu23_crash` / `_INCOMPLETE_yolo11x_seg_gpu23_crash` 保留。
  15:04 重启后确认 6 组全部 SKIP，仅重跑 l/x 分割；l-seg batch 16 首 epoch 通过，
  约 26–29 GB/卡，双卡 DDP 正常。恢复日志为 `artifacts/logs/sweep-recovery.log`。
  l-seg 已完成：test **dice_fg 0.4004 / mIoU 0.6349**；x-seg 已启动，16:44 完成
  27 epoch、无 OOM，checkpoint 连续保留 18–27。

### 0.1 最终结果（2026-12-11 18:45，Asia/Shanghai）

**8/8 组已完成并验证**：sweep 于 18:43:32 正常输出 `SWEEP ALL DONE`；
8 个 `best.pt` 均可在 CPU 重新加载，8 个 `eval_metrics.json` 均存在。
GPU 2/3 已释放至 20 MiB，GPU 0/1 他人任务未触碰。

| 任务 | 模型 | imgsz | batch | 配置 epoch | 实际 epoch | val 指标峰值 epoch | test 指标 1 | test 指标 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 检测 | yolo11s | 2048 | 32 | 300 | 300 | 200 | mAP50 **0.6043** | mAP50-95 **0.3821** |
| 检测 | yolo11m | 2048 | 16 | 300 | 298 | 194 | mAP50 **0.6131** | mAP50-95 **0.3715** |
| 检测 | yolo11l | 2048 | 8 | 300 | 300 | 263 | mAP50 **0.5994** | mAP50-95 **0.3761** |
| 检测 | yolo11x | 2048 | 4 | 300 | 300 | 215 | mAP50 **0.5473** | mAP50-95 **0.3121** |
| 分割 | yolo11s-seg | 1280 | 64 | 300 | 300 | 251 | dice_fg **0.3718** | mIoU **0.6223** |
| 分割 | yolo11m-seg | 1280 | 32 | 300 | 243 | 239 | dice_fg **0.3875** | mIoU **0.6285** |
| 分割 | yolo11l-seg | 1280 | 16 | 300 | 297 | 197 | dice_fg **0.4004** | mIoU **0.6349** |
| 分割 | yolo11x-seg | 1280 | 8 | 300 | 244 | 228 | dice_fg **0.3988** | mIoU **0.6357** |

- test 指标来自各目录 `eval_metrics.json`；“val 指标峰值 epoch”由 `results.csv` 中
  `metrics/mAP50(B)` 或 `metrics/mAP50(M)` 取最大值，**不等于 Ultralytics fitness 的
  early-stopping best epoch**。
- m 检测、m/l/x 分割实际不足 300 epoch，是 `patience=100` 提前停止；不是中断或失败。
- 检测 batch 不一致，结论边界见 §4.4：当前只能做具体配置排序，不能做纯容量归因。
- 分割按 test dice_fg 排序为 **l > x > m > s**，按 test mIoU 排序为 **x > l > m > s**；
  没有单一指标在全部分割模型上绝对占优，且 batch 同样不同。
- 权威汇总：`artifacts/reports/sweep_summary.tsv`。该 TSV 沿用了历史列名
  `mAP50/mAP50-95`，分割行实际存放的是 **dice_fg/mIoU**，解读时以上表为准。

---

## 1. 一句话现状

conda 环境 `xjb-grid-ice` 已建好并通过全部检查；GPU 2,3 双卡已完成 `yolo11n` 检测与分割各 200 epoch，
**s/m/l/x 检测与分割共 8 组多尺寸 sweep 也已于 2026-12-11 18:43 全部完成**。
完整结果见 §0.1；GPU 2,3 已释放，SAM 数据集与同 batch 对照尚未启动。

| 阶段 | 状态 | 产物位置 |
|---|---|---|
| conda 环境 `xjb-grid-ice` | ✅ **已完成并验证** | `~/miniforge3/envs/xjb-grid-ice` |
| 代码检查 ruff/mypy/pytest | ✅ **通过**：ruff 0 问题、mypy 98 文件 0 错、pytest **766 passed / 0 failed** | `artifacts/logs/env-check.log` |
| 检测 yolo11n 200ep | ✅ **已完成**，mAP@0.5 **0.5847** | `artifacts/yolo/ttpla_yolo11n_det_gpu23/` |
| 分割 yolo11n-seg 200ep | ✅ **已完成**，dice_fg **0.3529** | `artifacts/yolo/ablation_yolo11n_seg_gpu23/` |
| 多尺寸 sweep 8 runs | ✅ **全部完成**（18:43 正常结束） | `artifacts/reports/sweep_summary.tsv`，详见 §0.1 |
| SAM 分割数据集 5000 张 | ⬜ **未开始**，脚本就绪 | 见 §6 |

---

## 2. 服务器与环境

| 项 | 值 |
|---|---|
| SSH | `ssh dshsrv`（Tailscale `100.112.156.77`，用户 `ubuntu`，密钥认证） |
| 主机名 | `ubuntu-pro5000` |
| 项目根 | `/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法` |
| 代码仓 | 项目根 + `/grid-ice-vision` ⚠️ **含中文与空格，命令必须加引号** |
| conda | `~/miniforge3/bin/conda`（26.9.4，**不在默认 PATH**） |
| uv | `~/.local/bin/uv`（0.13.13，**不在默认 PATH**） |
| 新环境 | `~/miniforge3/envs/xjb-grid-ice`，Python **3.12.16** |
| GPU | 4 × RTX PRO 5000 72GB |

⚠️ **GPU 0/1 是他人任务**（`miniforge3/envs/GPT/bin/python train_aerialmetric.py`，pid 409733/409734）。
**只用 GPU 2,3，不要碰 0/1，不要杀别人进程。**

你在 dsh web 里可用的一键前置（每个新 shell 都要）：

```bash
export PATH="$HOME/miniforge3/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_ENDPOINT=https://hf-mirror.com
P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
cd "$P"
```

---

## 3. 终止时的安全核对（已验证）

| 项 | 核对结果 |
|---|---|
| `screen xjb-sweep` | 已 quit ✅ |
| 本 agent 的 python 进程 | 已全部退出，`ps` 无残留 ✅ |
| GPU 2,3 显存 | 已释放：18 MiB / 18 MiB ✅ |
| GPU 0,1 他人任务 | 未受影响：70331 / 67253 MiB 仍在跑 ✅ |
| `xjb-dsh-web`（你的） | 保留，未触碰 ✅ |
| `xjb-dsh-delay` | 保留，未触碰 ✅ |
| 已完成训练产物 | 4 个 `best.pt` 全部完好 ✅ |
| 部分 sweep 目录 | 已改名为 `_INCOMPLETE_...`，**未删除** ✅ |
| 源码备份 `.bak` | 已删（改动已通过 ruff/mypy/pytest 验证） ✅ |

---

## 4. 已完成结果（2026-12-10 实测）

### 4.1 检测 yolo11n @ imgsz 2048, bs 64, 200 epoch

| 指标 | 本次 GPU 双卡 | 既有 CPU 基线 |
|---|---|---|
| mAP@0.5 | **0.5847** | 0.5270 |
| mAP@0.5:0.95 | **0.3529** | 0.3201 |
| AP@0.5 / conductor | 0.4566 | — |
| AP@0.5 / tower | 0.7127 | — |

⚠️ **口径不同不可直接比较**：CPU 基线是 512px/bs8，本次是 2048px/bs64/双卡。

### 4.2 分割 yolo11n-seg @ imgsz 1280, bs 128, 200 epoch

| 指标 | 值 |
|---|---|
| dice_fg_mean | **0.3529** |
| miou | 0.6148 |
| dice / background | 0.9907 |
| 峰值 mask mAP50(M) | 0.3576（ep111） |

### 4.3 当前观察与待验证假设：epoch 收益与模型容量

检测 mAP50 逐段：

| epoch | 20 | 40 | 60 | 80 | 100 | **120** | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| mAP50 | .372 | .491 | .516 | .536 | .574 | **.6215** | .595 | .601 | .598 | .586 |

第 120 轮达峰，后 80 轮无提升（末 30 轮在 .586–.609 波动）。
分割同步：ep111 达峰 .3576，ep135 回落 .2776。

→ 在 **yolo11n、该数据与该训练配置** 下，继续从 120 epoch 加到 200 epoch 没有带来
val mAP50 提升；这支持“该配置不值得继续加 epoch”，但不能外推为所有模型都无需更多
epoch。`yolo11n` 仅 **2.62M 参数**，单卡 72GB 显存当时只用 59GB，因此“容量可能是
瓶颈”只是一个待验证假设，**不是已经证明的结论**。

### 4.4 检测对比的 batch 混杂（汇报必须注明）

| 模型 | imgsz | batch | test mAP@0.5 | test mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| yolo11s | 2048 | 32 | 0.6043 | 0.3821 |
| yolo11m | 2048 | 16 | 0.6131 | 0.3715 |
| yolo11l | 2048 | 8 | 0.5994 | 0.3761 |
| yolo11x | 2048 | 4 | 0.5473 | 0.3121 |

四组均为 300 epoch，但 batch 为避开 OOM 而不同。batch 会影响梯度估计、BatchNorm 统计、
增强组合与优化动态；因此当前差异是**模型规模 + batch + 随机训练波动**的联合结果，
不能直接归因于模型容量，也不能据此断言“模型越大越差”。

**建议的同 batch 关键对照**（待主 sweep 完成后另行运行，不覆盖当前产物）：

1. s vs m 均用 batch 16：直接检验相邻模型在主选批次下的容量收益。
2. l vs x 均用 batch 8：x 在 batch 4 时约 24 GB/卡，batch 8 预计仍在 72GB 内，
   但须先做短程显存冒烟，OOM 则退回 batch 4。
3. 若资源允许，再补 m vs l 均用 batch 8，形成更完整的同批次曲线。

这些对照完成前，当前 sweep 只能作为**具体配置的实测排序**，不能作为纯粹的模型规模消融。

---

## 5. 待办 A：多尺寸对比 sweep（已就绪，可直接重启）

### 5.1 8 个权重已全部下载在本地

`artifacts/yolo/pretrained/`：

| 文件 | 大小 |
|---|---|
| `yolo11n.pt` / `yolo11n-seg.pt` | 5.6 MB / 6.2 MB |
| `yolo11s.pt` / `yolo11s-seg.pt` | 19.3 MB / 20.7 MB |
| `yolo11m.pt` / `yolo11m-seg.pt` | 40.7 MB / 45.4 MB |
| `yolo11l.pt` / `yolo11l-seg.pt` | 51.4 MB / 56.1 MB |
| `yolo11x.pt` / `yolo11x-seg.pt` | 114.6 MB / 125.1 MB |
| `sam2.1_t.pt` | 78.1 MB |

参数量实测：yolo11x **56.97M**、yolo11x-seg **62.14M**（比 yolo11n 大约 22 倍）。

### 5.2 脚本已就绪

`artifacts/logs/xjb-sweep.sh`（已 `bash -n` 语法检查通过）。

实际计划：检测 s/m/l/x @2048，batch 32/16/8/4；分割 s/m/l/x-seg @1280，
batch 64/32/16/8；各 300 epoch，串行。检测 batch 差异属于混杂变量，见 §4.4。

**断点安全**：已有 `eval_metrics.json` 的目录直接 SKIP；只有 `best.pt` 而无评估的
目录会拒绝运行并保留，避免把中断轮次误判为完成。

### 5.3 重启命令

```bash
P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
cd "$P"
screen -dmS xjb-sweep bash -lc "bash '$P/artifacts/logs/xjb-sweep.sh' > '$P/artifacts/logs/sweep-all.log' 2>&1"
```

可调：`EPOCHS=200 DBS=16 SBS=32`（加在 `bash` 前）。当前脚本按模型使用
检测 batch s/m/l/x = 32/16/8/4、分割 = 64/32/16/8，避免大模型 OOM；
`DBS`/`SBS` 会覆盖对应任务的全部尺寸，通常只应降低而非提高。

### 5.4 查进度

```bash
P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
cat "$P/artifacts/reports/sweep_summary.tsv"
tr '\r' '\n' < "$P/artifacts/logs/sweep-all.log" | grep -E "^=====|epochs completed" | tail -10
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
```

### 5.5 关于终止掉的那一轮

`artifacts/yolo/_INCOMPLETE_yolo11s_det_ep11/` 只跑了 11/300 epoch（best mAP50 0.280），
**不可用、不要当结果引用**。重启后脚本会新建干净的 `yolo11s_det_gpu23/`；
确认新目录跑通后可删掉这个 `_INCOMPLETE_` 目录。

### 5.6 每 epoch checkpoint 轮转（2026-12-11 新增）

- 守护脚本：`artifacts/logs/xjb-checkpoint-ring.py`，screen 会话 `xjb-checkpoint`。
  后续训练前可用以下命令重启（已有同名会话时不要重复启动）：

  ```bash
  P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
  screen -dmS xjb-checkpoint bash -lc \
    "'$HOME/miniforge3/envs/xjb-grid-ice/bin/python' '$P/artifacts/logs/xjb-checkpoint-ring.py' >> '$P/artifacts/logs/checkpoint-ring.log' 2>&1"
  ```
- 每完成 1 个 epoch，将该训练目录的 `weights/last.pt` 原子复制为
  `epoch_checkpoints/epoch_XXXX.pt`，**每个训练目录仅保留最近 10 个 epoch**。
- `best.pt`、`last.pt` 与 Ultralytics 原 `save_period` 文件不受影响；旧快照自动清理。
- 状态：`artifacts/reports/checkpoint_ring_status.json`；日志：
  `artifacts/logs/checkpoint-ring.log`。5 秒轮询；当前 yolo11l 分割已纳入，
  15:16 实测连续保留 epoch 27–36，共 10 个，无断号。
- 轮转逻辑已用 12 个模拟 epoch 测试：保留 epoch 3–12、重复保存幂等、内容正确。
- **不追溯旧进度**：守护启用前完成的 epoch 没有逐轮快照；当前轮转窗口会删除更早
  快照，因此只能从仍保留的 epoch 恢复。守护正常、5 秒轮询且单 epoch 约 20 秒以上时，
  异常最多回退约 1 个 epoch；若守护本身退出、磁盘写失败或 epoch 快于轮询，则不保证。
  每次查训练进度时同时核对 `screen -ls` 中的 `xjb-checkpoint` 与上述状态文件。
- 中断恢复时先停掉旧 sweep/守护，选定一个快照后用 Ultralytics 原恢复流程：

  ```bash
  P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
  cd "$P"
  export CUDA_VISIBLE_DEVICES=2,3
  "$HOME/miniforge3/envs/xjb-grid-ice/bin/python" - <<'PY'
  from ultralytics import YOLO
  YOLO("artifacts/yolo/yolo11l_seg_gpu23/epoch_checkpoints/epoch_0017.pt").train(resume=True)
  PY
  ```

  `resume=True` 会沿用快照中的优化器、调度器和 epoch；不要用普通新训练覆盖原目录。
  恢复后重启 `xjb-sweep` 时，已完成评估的组仍会 SKIP，未完成组需先移走不完整目录，
  由脚本重新训练，避免半成品被误判为完成。

---

## 6. 待办 B：SAM 分割数据集（脚本就绪，未执行）

**目的**：给后续覆冰分割训练造带掩码的 SCUT 监控图数据集。

```bash
P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
cd "$P"
screen -dmS xjb-sam bash -lc "bash '$P/artifacts/logs/xjb-sam-dataset.sh' > '$P/artifacts/logs/sam-dataset.log' 2>&1"
```

| 参数 | 值 |
|---|---|
| 规模 | `--n 5000` |
| 覆盖 split | `--split-scope test,val,train` |
| 输出目录 | `data/interim/sam_scut_v1/`（masks + annotations_prelabel.json） |
| 输出清单 | `data/manifests/detect_scut_sam_v1.jsonl`、`seg_scut_sam_v1.jsonl` |
| 用卡 | GPU 3 |

**已验证**：n=6 冒烟通过，6/6 走 SAM2（0 次 GrabCut 回退），8 秒完成。

⚠️ **诚实边界**：提示框来自 TTPLA **航拍域**检测器，用在**监控视角**上质量有限；四类分离是启发式。
这批掩码是**待人工复核的初稿**（`reviewed: false`），**不是训练真值**，不得据此宣称生产精度。

⚠️ 与 sweep 抢卡：建议先跑 sweep（用 GPU 2,3），或把 SAM 放 GPU 3 与 sweep 错开。

---

## 7. 我改过的代码（2 处修改 + 2 个新文件）

```bash
cd "$P" && git --no-optional-locks status --short
```

当前状态：

```
 M scripts/prelabel_scut.py
 M src/grid_ice_vision/data/sampling.py
?? configs/train/yolo_detect_gpu23.yaml
?? configs/train/yolo_seg_gpu23.yaml
?? docs/records/gpu-dual-card-training-2026-12-10.md
```

| 文件 | 改动 | 兼容性 |
|---|---|---|
| `src/grid_ice_vision/data/sampling.py` | `stratified_select_test(...)` 加可选参数 `splits=("test",)`；空池显式报错 | **默认行为不变**，4 个调用点 + 3 个测试不受影响 |
| `scripts/prelabel_scut.py` | 加 CLI `--split-scope`（默认 `test`）并透传 | 默认行为不变；**注意** `--splits` 原本已用于 manifest 路径，故新参数名 `--split-scope` |
| `configs/train/yolo_detect_gpu23.yaml` | **新增**，检测双卡超参 | 新文件 |
| `configs/train/yolo_seg_gpu23.yaml` | **新增**，分割双卡超参 | 新文件 |

**未改**：`.venv`、`pyproject.toml`、既有 configs、既有 CPU 基线 `artifacts/yolo/ttpla_yolo11n_det` 与 `ablation_yolo11n_seg`。

**提交前建议**：已通过 `ruff check` / `ruff format --check` / `mypy src` / `pytest 766 passed`，可直接 `make check` 复核。

---

## 8. 环境版本偏移（**必须知道**）

新环境**未按 `uv.lock` 装**（你已明确「不必同口径，目标是提升表现」）：

| 包 | `.venv`（锁定） | `xjb-grid-ice`（本次） |
|---|---|---|
| torch | 2.15.0+cu132 | 2.15.0+cu132（同） |
| timm | 1.0.31 | **1.0.32** |
| ultralytics | 8.4.219 | **8.4.231** |
| pandas | 3.1.1 | **3.1.2** |
| scikit-learn | 1.9.1 | **1.10.0** |
| Python | 3.12.3 | **3.12.16** |

完整快照：`artifacts/logs/env-xjb-grid-ice.txt`（130 包）。

→ 与 `.venv` 产出的数字**不属于同一口径**，报告中须并列标注。

---

## 9. 环境复现（若需重建）

```bash
export PATH="$HOME/miniforge3/bin:$HOME/.local/bin:$PATH"
conda create -n xjb-grid-ice python=3.12 -y
P="/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"
cd "$P"
uv pip install --python "$HOME/miniforge3/envs/xjb-grid-ice/bin/python" \
  -e ".[dev,serve,deploy]" --index-url https://mirrors.aliyun.com/pypi/simple
```

验收（全部须 rc=0）：

```bash
ENV="$HOME/miniforge3/envs/xjb-grid-ice"; PY="$ENV/bin/python"
"$PY" scripts/preflight.py
CUDA_VISIBLE_DEVICES=2,3 "$PY" -c "import torch;print(torch.cuda.device_count())"   # 必须 2
"$PY" -m ruff check src scripts tests
"$PY" -m mypy src
"$PY" -m pytest tests -q
```

装机耗时参考：conda create 约 34 秒；uv pip install 约 100 秒（uv 缓存命中时更快，首次约 47 分钟级别取决于链路）。

---

## 10. 显存实测参考（用于选 batch）

| 任务 | imgsz | batch | 单卡峰值 | epoch 耗时 |
|---|---|---|---|---|
| 检测 yolo11n | 1024 | 128 | 22.4 GB | 13.2 s |
| 检测 yolo11n | 1280 | 64 | 18.4 GB | 14.6 s |
| 检测 yolo11n | 1536 | 128 | 57.3 GB | 15.3 s |
| 检测 yolo11n | 2048 | 64 | **59 GB** | 22.5 s（训练 ~7.5 s/epoch，含缓存与验证更快） |
| 检测 yolo11n | 2048 | 256 | 44.3 GB | 但每卡仅 4 步/epoch（欠训练） |
| 分割 yolo11n-seg | 1280 | 128 | 44.8 GB | 13.5 s |
| 检测 yolo11s | 2048 | 32 | 57.0 GB | 运行中 |

**注意 DDP 会拆分 batch**：`batch=256` + 2 卡时每卡只有 4 步/epoch（905 张图），步数太少会欠训练。
2048/bs64 时每卡 15 步，是实测较均衡的点。

⚠️ `cache=ram` 会产生非确定性（Ultralytics 有 WARNING）。要求强复现时改 `cache: disk`。

---

## 11. 踩过的坑（避免重复）

| 坑 | 现象 | 处理 |
|---|---|---|
| **Ultralytics 会删目录** | 非 resume 训练执行 `rmtree(save_dir)` | **训练名必须换新**，否则删掉既有基线产物 |
| `--splits` 名称冲突 | `argparse.ArgumentError: conflicting option string` | 新参数用 `--split-scope` |
| heredoc 被 `bash -s` 抢占 | `cat > file` 收不到内容 | 传文件用 base64，不要和 `bash -s` 争 stdin |
| DDP 自动缩 batch | 每卡步数过少 | 按 §10 表选 batch |
| Tailscale 链路不稳 | SSH 20–40 s 超时 | 长任务一律 `screen`；查状态用短命令 + 重试 |
| 路径含中文空格 | 命令被拆开 | 全部加双引号 |
| `python3` 是系统解释器 | `ModuleNotFoundError` | 用 `$ENV/bin/python` 全路径 |
| conda/uv 不在 PATH | `command not found` | 先 `export PATH=...` |
| `screen -r` 里按 Ctrl-C | 杀掉任务 | 脱离用 `Ctrl-A` 然后 `D` |

---

## 12. 建议的后续优先级

1. **重启 sweep**（§5），拿到 s/m/l/x 检测与分割的对比表。
2. **跑 SAM 数据集**（§6），为 M2 标注做准备。
3. **覆冰类型分类（业务优先级最高）**：
   当前 `Monitor Macro-F1 0.5539`，门槛 0.70。需新增 `configs/train/ice_type_gpu.yaml`
   （`training.device: cuda:0`、`finetune.enabled: true`），然后：
   ```bash
   CUDA_VISIBLE_DEVICES=2 "$P/.venv/bin/python" -m grid_ice_vision.cli train ice_type \
     --config configs/train/ice_type_gpu.yaml --stage p3_finetune
   ```
   **这是唯一直接对应「覆冰预测表现」这条业务指标的路径**，比继续拉检测尺寸更有价值。
4. 用 SAM 初稿 + 人工复核产出真值，再训覆冰分割（当前 dice_fg 0.353 偏低）。

---

## 13. 红线（不要做）

- ❌ 不要用 GPU 0/1；不要杀 `train_aerialmetric.py`（pid 409733/409734）。
- ❌ 不要动 `screen` 里 `xjb-dsh-web`、`xjb-dsh-delay`（你在用的会话）。
- ❌ 不要用已有名字覆盖训练（`ttpla_yolo11n_det`、`ablation_yolo11n_seg` 是 CPU 基线）。
- ❌ 不要把 SAM 预标注当已复核真值，不要在材料写「可用于生产」。
- ❌ `git push` 前必须过敏感信息自检（`AGENTS.md` §6）。本仓库是**公开**仓库。
- ❌ 不要删 `data/splits/*.jsonl`（含客户台账，不入库但需保留）。
- ❌ 不要删 `_INCOMPLETE_yolo11s_det_ep11/`，直到新 sweep 确认跑通。
