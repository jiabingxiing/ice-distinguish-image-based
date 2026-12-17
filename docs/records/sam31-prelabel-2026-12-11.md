# SAM3.1 SCUT 全量预标注记录（2026-12-11）

> 状态：**全量预标注已完成并通过输出校验**。所有输出均为 `reviewed: false` 初稿；
> 52 张损坏源图无 Mask，4 张可读图片无 Mask。

## 1. 任务范围

- 源目录：`/home/ubuntu/workspace/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/NW_data/华南理工 整理覆冰图像库-from梁苇和陈思睿`
- 源目录解析到工作区 `NW_data`，只读。
- 图片共 **7,296** 张；现有 `scut_v2_monitor.jsonl` 覆盖 **7,244** 张，另 **52** 张不在 split manifest。
- 输出目录：`data/interim/sam_scut_sam31_20261211/`。
- 仅使用 GPU 2/3，两个独立单卡 worker；GPU 0/1 不触碰。

## 2. 模型与代码来源

- 官方代码：<https://github.com/facebookresearch/sam3>
- 代码 commit：`e5c4f025d249bee7882e25251e6c331f3830d101`
- 官方 SAM3.1 发布说明：<https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md>
- 权重来源：ModelScope `facebook/sam3.1`（Meta 官方完整 FP32 镜像）
- 权重文件：`sam3.1_multiplex.pt`
- 权重大小：**3,502,755,717 bytes**
- 预期 SHA256：`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`
- `config.json` SHA256：`4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f`（已核对）
- 许可：SAM License，文件保存在 `artifacts/models/sam3.1/LICENSE`。

Hugging Face 官方仓库需要门控授权；本机无 HF token，因此使用 ModelScope 的官方完整权重镜像。
Comfy 的 FP16 重打包仅作为用户提供的备选来源，未用于本次正式运行。

## 3. 实现

- 配置：`configs/data/sam31_prelabel_v1.yaml`
- 脚本：`scripts/prelabel_scut_sam3.py`
- screen 启动脚本：`artifacts/logs/xjb-sam31-dataset.sh`
- 单测：`tests/unit/test_prelabel_scut_sam3.py`
- 提示策略：已知终端使用 `monitor_roi_v1.csv` 的正框；无 ROI 或 ROI 无结果时使用 SAM3.1 文本提示。
- 输出：SAM 前景 Mask、四类语义初稿、COCO 预标注、全量清单、已知 split manifest、52 张未匹配清单与汇总。
- 断点：每张图片原子写 Mask，再追加 shard 清单；重启跳过同模型/配置的有效结果。

## 4. 当前进度

- [x] 官方代码克隆并固定 commit
- [x] 隔离环境 `xjb-sam31` 创建（从已验证环境克隆）；torch 2.15.0+cu132、
  numpy 1.26.4、scipy 1.14.1、setuptools 80.10.2，SAM3 导入与 GPU 2/3 可见性验证通过
- [x] 预标注脚本、screen 脚本与 9 个单元测试通过；全仓 ruff/format/mypy/pytest 退出码 0
- [x] 全量清单核对：7,296 张，双 shard 各 3,648 张
- [x] 20 张冒烟清单核对：双 shard 各 10 张
- [x] 官方权重下载并校验 SHA256（3,502,755,717 bytes，与 ModelScope 官方一致）
- [x] 20 张双卡冒烟与叠加图检查：20/20 成功，Mask 尺寸/取值/清单结构正确；
  其中 1 张仅 74 像素，作为低质量初稿保留供复核
- [x] 7,296 张全量预标注完成（22:01–22:15，screen `xjb-sam31`）
- [x] 最终清单、Mask、manifest、COCO 与汇总校验通过

### 4.3 全量结果（2026-12-11 22:15）

| 项目 | 结果 |
|---|---:|
| 清单记录 | 7,296 |
| 成功生成 Mask | 7,240 |
| 可读但无 Mask | 4 |
| 损坏/不可读 | 52 |
| `seg_manifest.jsonl` | 7,244 |
| `unmatched_inventory.jsonl` | 52 |
| COCO images / annotations | 7,244 / 7,240 |
| 总输出体积 | 约 336 MiB |

- 双 shard 各处理 3,648 张；全量约 14 分钟，GPU 2/3 各约 4.9–5.5 GB 显存。
- worker 与 finalize 返回码为 1 的原因是 52 张损坏图片被明确记录为 error，不是模型级中断。
- 4 张 `no_mask`：`2015/3dd2f3440a4c4d6abd948da48d83bd26.jpg`、
  `2015/6f899a00fd49472db13457df5fda5c9a.jpg`、
  `2015/a02dc219a1f44e618d1807ef039278b0.jpg`、
  `2016/07fc0bd8ca5a4aa4aada15abd494bf90.jpg`。
- 1 张使用文本 fallback：`2015/07674e2adad844f8a46513f587c69e28.jpg`。
- 校验确认：7,296 个路径唯一；7,244 个已知路径与 52 个未匹配路径无交集且并集完整；
  所有 Mask 与原图尺寸一致，前景只含 0/255，语义只含 0/1/2/3/255；全部 `reviewed=false`。
- 最终 ruff、format、mypy 通过，SAM3.1 单元测试 9/9 通过。
- 运行结束后 screen `xjb-sam31` 已退出，GPU 2/3 显存释放；未触碰 GPU 0/1。

最终文件 SHA256：

```text
prelabel_inventory.jsonl  1359d767db9aaeb93eb7344baaa3a5432a02286d866c29d5078aa5de42440473
seg_manifest.jsonl        d939ac3639d3400a93ed2a429bc5d3ecd064d7ea29bb07ff9423f0211c704e7e
unmatched_inventory.jsonl 3d71cab1357f7bc2c42920f520b4fcdbc811795205f0e9060efbc873c2d81cdf
annotations_prelabel.json ef40a98d8909535d000e99a3d5f68955906da74e0846ad5c2dd02f8e1bdf6dd7
summary.json              1c7da487741bfcee1583374c8864049a8608cf0e47e68d1e7c275cb494092644
```

### 4.1 已发现的源数据问题

52 张不在 `scut_v2_monitor.jsonl` 的图片经逐一读取测试，**全部不可读/损坏**。
它们会保留在清单中并标记 `status=error`，不会生成伪造 Mask，也不会注入训练集。

### 4.2 SAM3.1 官方代码兼容性处理

- 官方自定义 MLP 融合算子在 torch 2.15 下强制 BF16，与 FP32 权重混用报错；
  预标注脚本改为等价的 FP32 `Linear + activation`，不改变权重精度。
- 官方 4 层 neck 的第 4 层会被 `scalp=1` 丢弃，checkpoint 不含该层权重；
  保留官方 4 层结构，并仅允许这 4 个被丢弃层的缺失键，其他缺失键直接终止。
- 上述补丁只作用于本次推理包装器，未修改 Meta 官方仓库源码。

## 5. 诚实边界

- SAM 提供设备前景轮廓；`exposed_asset/ice_accretion/icicle_bridge` 的拆分仍沿用启发式，必须人工复核。
- 不把预标注当作训练真值，不宣称生产精度。
- 52 张未匹配图片只进入 `unmatched_inventory.jsonl`，不默认注入 train/val/test。
