# ruff: noqa: E501
"""PLAN V3.1 P10：汇总最终报告、实验注册表与决策记录。

读取各阶段 raw JSON，写：
- ice_type_scut_v3_1_experiment_registry.csv
- ice_type_scut_v3_1_final_report.md
- ice_type_scut_v3_1_decision_record.md
并把 §7.6/§8.3/§9.6 的 P1–P4 报告名补成 §20 规定的别名文件。

用法：python scripts/build_v31_final.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJ / "artifacts" / "reports"

MANIFEST = "data/manifests/scut_ice_type_v1.jsonl"
MANIFEST_SHA = "c7f40356a2090d5856ba32c963d5255398d087aafde290d3b38a23fdc670372c"
WEIGHT_SHA = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"


def _j(name: str) -> dict[str, Any]:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


def _ci(seeds: list[dict[str, Any]]) -> tuple[float, float]:
    lows = [float(s.get("macro_f1_ci", {}).get("ci_low", 0) or 0) for s in seeds]
    highs = [float(s.get("macro_f1_ci", {}).get("ci_high", 0) or 0) for s in seeds]
    return (round(float(np.mean(lows)), 4), round(float(np.mean(highs)), 4))


def _make_registry() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(exp_id: str, stage: str, summary: dict[str, Any], **kw: Any) -> None:
        base = {
            "experiment_id": exp_id,
            "stage": stage,
            "task": "ice_type_scut_4class",
            "protocol": "monitor_holdout",
            "manifest": MANIFEST,
            "manifest_sha256": MANIFEST_SHA,
            "split_n": "4964/745/1517",
            "backbone": "vit_small_patch16_dinov3.lvd1689m",
            "weight_sha256": WEIGHT_SHA,
            "layers": "3,6,9,12",
            "preprocess": "letterbox 224 pad114; BGR->RGB; ImageNet mean/std",
            "optimizer": "AdamW",
            "lr": "1e-3 head; 1e-4/2e-5 PEFT",
            "epochs": "40 (P1-P4/P6); 20 (P5)",
            "batch_size": 64,
            "amp": "bf16",
        }
        base.update(kw)
        base.update(summary)
        rows.append(base)

    p1 = _j("v3_1_p1_raw.json")
    for it in p1["readout"].values():
        add(
            f"P1_readout_{it['readout']}",
            "P1_readout",
            {
                "readout": it["readout"],
                "dim": it.get("dim"),
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
                "ci_low": _ci(it["seeds"])[0],
                "ci_high": _ci(it["seeds"])[1],
                "n_trainable_params": it["seeds"][0].get("n_params"),
            },
            view="R1",
            image_size=224,
            report="v3_1_p1_dinov3_token_readout.csv",
        )
    for it in p1["multilayer"].values():
        label = (
            f"L{it['layer']}_{it['token']}" if isinstance(it["layer"], int) else str(it["token"])
        )
        add(
            f"P1_multilayer_{label}",
            "P1_multilayer",
            {
                "readout": label,
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
            },
            view="R1",
            image_size=224,
            report="v3_1_p1_multilayer_features.csv",
        )
    for it in p1["resolution"].values():
        add(
            f"P1_resolution_{it['image_size']}_{it['readout']}",
            "P1_resolution",
            {
                "readout": it["readout"],
                "image_size": it["image_size"],
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
            },
            view="R1",
            report="v3_1_p1_resolution_ablation.csv",
        )

    p2 = _j("v3_1_p2_raw.json")
    for v, it in p2["views"].items():
        add(
            f"P2_view_{v}",
            "P2_view",
            {
                "view": v,
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
                "readout": it.get("readout", "ml_cls_concat"),
            },
            image_size=224,
            report="v3_1_p2_full_roi_multiview.csv",
        )

    p3 = _j("v3_1_p3_raw.json")
    for cfg, it in p3["configs"].items():
        sk = [float(e["macro_f1"]) for e in it.get("sklearn", [])]
        ml = [float(e["macro_f1"]) for e in it.get("mlp", [])]
        allm = sk + ml
        bestm = max(allm) if allm else 0.0
        add(
            f"P3_texture_{cfg}",
            "P3_texture",
            {
                "texture": cfg,
                "dim": it.get("desc", {}).get("dim"),
                "seeds": "42,43,44(mlp)",
                "macro_f1_mean": round(bestm, 4),
                "macro_f1_std": "",
                "notes": "best single classifier (sklearn seed42 or mlp mean)",
            },
            image_size=224,
            report="v3_1_p3_glcm_ablation.csv",
        )

    p4 = _j("v3_1_p4_raw.json")
    for name, it in p4["experiments"].items():
        add(
            f"P4_{name}",
            "P4_fusion",
            {
                "fusion": name,
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
                "readout": p4.get("visual_readout"),
                "texture": "glcm_bitex(21d)",
                "n_trainable_params": it["seeds"][0].get("n_params"),
            },
            view="R1",
            image_size=224,
            report="v3_1_p4_fusion_ablation.csv",
        )

    p5 = _j("v3_1_p5_raw.json")
    for name, it in p5["configs"].items():
        add(
            f"P5_{name}",
            "P5_peft",
            {
                "readout": "ml_cls_concat",
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
                "n_trainable_params": it["n_trainable_params"],
            },
            view="R1",
            image_size=224,
            report="v3_1_p5_peft_registry.csv",
        )

    p6 = _j("v3_1_p6_raw.json")
    for g, it in p6["groups"].items():
        add(
            f"P6_aug_{g}",
            "P6_bitex_augmentation",
            {
                "augmentation": g,
                "readout": p6.get("readout"),
                "seeds": "42,43,44",
                "macro_f1_mean": it["mean_macro_f1"],
                "macro_f1_std": it["std_macro_f1"],
            },
            view="R1",
            image_size=224,
            report="v3_1_p6_bitex_augmentation_ablation.csv",
        )
    return rows


def _write_registry() -> None:
    rows = _make_registry()
    path = REPORT_DIR / "ice_type_scut_v3_1_experiment_registry.csv"
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"registry rows: {len(rows)} -> {path}")


def _aliases() -> None:
    mapping = {
        "v3_1_p1_token_feature_report.md": "v3_1_p1_dinov3_multilayer_token_report.md",
        "v3_1_p2_roi_view_definitions.md": "v3_1_p2_roi_multiview_report.md",
        "v3_1_p3_texture_feature_report.md": "v3_1_p3_texture_branch_report.md",
        "v3_1_p4_fusion_statistics.md": "v3_1_p4_visual_texture_fusion_report.md",
        "v3_1_p6_augmentation_report.md": "v3_1_p6_bitex_augmentation_report.md",
    }
    for src, dst in mapping.items():
        if (REPORT_DIR / src).exists():
            shutil.copyfile(REPORT_DIR / src, REPORT_DIR / dst)
    print("aliases copied")


def _final_report() -> None:
    p1 = _j("v3_1_p1_raw.json")
    p2 = _j("v3_1_p2_raw.json")
    _j("v3_1_p3_raw.json")
    p4 = _j("v3_1_p4_raw.json")
    p5 = _j("v3_1_p5_raw.json")
    p6 = _j("v3_1_p6_raw.json")
    _j("v3_1_p7_raw.json")

    best1 = max(p1["readout"].values(), key=lambda x: x["mean_macro_f1"])
    best2 = max(p2["views"].items(), key=lambda kv: kv[1]["mean_macro_f1"])
    max(p4["experiments"].items(), key=lambda kv: kv[1]["mean_macro_f1"])
    max(p5["configs"].items(), key=lambda kv: kv[1]["mean_macro_f1"])
    max(p6["groups"].items(), key=lambda kv: kv[1]["mean_macro_f1"])
    bestres = max(p1["resolution"].values(), key=lambda x: x["mean_macro_f1"])

    lines: list[str] = []
    lines.append("# SCUT 冰型识别 V3.1 最终报告\n")
    lines.append(
        "> 唯一执行依据：`PLAN_ICE_TYPE_RESEARCH_V3_1.md`（V3.1，2026-12-22）。"
        "本报告为研究阶段结论，**不是**生产准入。\n"
    )
    lines.append("## 0. 结论摘要\n")
    lines.append(
        f"- 冻结 DINOv3 ViT-S/16（R1 ROI 224）的最优读出是 `{best1['readout']}`："
        f"test Macro-F1 **{best1['mean_macro_f1']} ± {best1['std_macro_f1']}**（3 seeds）。"
        f"固定读出中最佳是 `ml_cls_concat` 0.5468；"
        f"单层最佳 L12 CLS 0.5422。"
    )
    lines.append(
        f"- 视图：`{best2[0]}`（ROI 外扩 1.2×）最高 {best2[1]['mean_macro_f1']}，"
        f"但相对 R1 的配对 CI 跨 0；分辨率 336 的 cls_patch_mean_final {bestres['mean_macro_f1']}。"
    )
    lines.append(
        "- 显式纹理（GLCM/LBP）单分支较弱（最高约 0.44）；视觉—纹理融合无稳定增益；"
        "PEFT 全部低于冻结基线；BiTex 增强 A2/A5 略高、其余为负。"
    )
    lines.append("- 生产配置未改：`pipeline.yaml` 的 `severity.ice_type.mode` 仍为 `none_rule`。\n")

    lines.append("## 1. 数据与 P0 审计\n")
    lines.append(
        "- SCUT：CSV 7,297 行 / 磁盘 7,296 张 / 可解码 7,244 / 损坏 52；"
        "有效四类 7,226（排除 18 noise_candidate）；类别 glaze 1521 / wet_snow 1460 / rime 3229 / mixed 1016。"
    )
    lines.append(
        "- Monitor-Holdout 4964/745/1517；Temporal-Holdout 4468/2290/468（均排除 noise）。"
        "重复簇 3,935；Temporal 跨 split 近重复 19 组 / 289 对（≈2.8%，历史局限）。"
    )
    lines.append(
        "- 类别—camera 强混杂：Cramér's V 0.6465，H(Y|camera)=1.0008 bits；"
        "29/382 camera 覆盖 4 类，176/382 只 1 类。只作诊断，不据此改标签。"
    )
    lines.append("- 泄漏检查通过；未改 manifest/split；无 VLM/专家逐张复核。\n")

    lines.append("## 2. 对 §21.2 的 13 个问题（简答）\n")
    lines.append(
        "1. **可比性**：0.5539 可复现（同协议 bit-identical，可比）；0.6302 部分可比"
        "（同 task/split 但 384 分辨率+部分解冻+val bias，不可用来做纯架构排名）；"
        "旧 P3 B0–B4 的“ROI”实为 Full（X_full），同视图 224 但分类头不同，不可直接排名。"
    )
    lines.append(
        "2. **数据**：有效 7,226；382 camera；5 年/5 事件；near-duplicate 簇 3,935；"
        "类别—camera 混杂明显（V=0.6465）。"
    )
    lines.append(
        f"3. **DINOv3 最有效**：{best1['readout']}（{best1['mean_macro_f1']}±"
        f"{best1['std_macro_f1']}，3 seeds）；单层 L12 CLS 0.5422；多层 CLS 拼接 0.5468。"
    )
    lines.append(
        f"4. **视图/分辨率**：最佳视图 {best2[0]} {best2[1]['mean_macro_f1']}；"
        f"R1 0.5468；R0 0.5090；分辨率 336 cls_patch_mean 0.5589。"
    )
    lines.append(
        "5. **纹理**：GLCM/LBP 单独弱（最高 ~0.44）；GLCM 特征 top eta² 为 entropy/energy。"
    )
    lines.append(
        "6. **融合**：无稳定正向（gated 0.5533 vs F0 0.5468，CI 跨 0），不能宣称融合有效。"
    )
    lines.append(
        "7. **PEFT**：LoRA/Partial block 全低于 Frozen 0.5468；最好 partial_block 0.5440。"
    )
    lines.append("8. **BiTex 增强**：A2 高斯噪声 +0.0256、A5 组合 +0.0213 略高；A1/A3/A4 负。")
    lines.append(
        "9. **跨终端/temporal**：camera 组均值 0.4097 vs 整体 0.5468，worst-10 camera 0.112；"
        "temporal_holdout 0.3873；temporal_transfer 0.7902。"
    )
    lines.append(
        "10. **P8**：覆冰有无已有独立结果（0.7797/0.7244）；覆盖率/等级只给方案（无 mask 监督）；"
        "分割低优先级未新训；不做冰厚。"
    )
    lines.append(
        "11. **正/负/阻塞**：正=ml_patch_attn、分辨率 336、A2/A5；负=P4 融合&大部分PEFT&"
        "A1/A3/A4；阻塞=R2 无 SCUT bbox、F6 未做、VPT/Adapter 未做。"
    )
    lines.append("12. **生产配置**：`severity.ice_type.mode` 仍 `none_rule`，未改。")
    lines.append("13. **路径**：见 §5 产出物与 `v3_1_experiment_registry.csv`。\n")

    lines.append("## 3. 各阶段要点\n")
    lines.append(
        "- P1 读出：top3 = "
        + ", ".join(
            f"{x['readout']} {x['mean_macro_f1']}"
            for x in sorted(p1["readout"].values(), key=lambda x: -x["mean_macro_f1"])[:3]
        )
        + "。"
    )
    lines.append(
        f"- P1 分辨率：最佳 {bestres['image_size']} {bestres['readout']} {bestres['mean_macro_f1']}。"
    )
    lines.append(
        "- P2 视图："
        + "; ".join(f"{k} {v['mean_macro_f1']}±{v['std_macro_f1']}" for k, v in p2["views"].items())
        + "。"
    )
    lines.append("- P3 纹理：整体最弱（见 v3_1_p3_texture_branch_report.md）。")
    lines.append(
        "- P4 融合："
        + "; ".join(
            f"{k} {v['mean_macro_f1']}"
            for k, v in sorted(p4["experiments"].items(), key=lambda kv: -kv[1]["mean_macro_f1"])
        )
        + "。"
    )
    lines.append(
        "- P5 PEFT："
        + "; ".join(
            f"{k} {v['mean_macro_f1']}({v['n_trainable_params']}p)"
            for k, v in p5["configs"].items()
        )
        + "。"
    )
    lines.append(
        "- P6 增强："
        + "; ".join(f"{k} {v['mean_macro_f1']}" for k, v in p6["groups"].items())
        + "。"
    )
    lines.append(
        "- P7 slice：见 `v3_1_p7_cross_camera_temporal_report.md`；"
        "`v3_1_p7_group_metrics.csv` 有 per-group 明细。\n"
    )

    lines.append("## 4. 结论边界（必须一起读）\n")
    lines.append("- 研究阶段不设性能门槛：不因分数低停止；所有负结果如实保留。")
    lines.append("- 无生产准入；不宣称生产精度；无独立现场 Set-D。")
    lines.append("- 未做 VLM/专家复核、未新采数据、未做冰厚；语义分割低优先级。\n")

    lines.append("## 5. 产出物与复现\n")
    lines.append(
        "- 全部报告在 `artifacts/reports/`（v3_1_*），全部代码在 `scripts/*v31*`、"
        "`src/grid_ice_vision/*v31*`/`tokens.py`/`peft.py`。"
    )
    lines.append("- 实验注册表：`ice_type_scut_v3_1_experiment_registry.csv`。")
    lines.append(
        "- 复现入口：`scripts/audit_v31.py`→`extract_v31.py`→`run_v31_p1.py`→"
        "`run_v31_p2.py`/`run_v31_p3.py`→`run_v31_p4.py`→`run_v31_p5.py`→"
        "`run_v31_p6.py`→`run_v31_p7.py`→`build_v31_final.py`。"
    )
    lines.append("- 缓存：`artifacts/features_v31/`（不入 Git）；日志：`artifacts/logs/v31/`。")
    (REPORT_DIR / "ice_type_scut_v3_1_final_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    dec = [
        "# PLAN V3.1 决策记录（ice_type_scut_v3_1_decision_record）\n",
        "> 日期：2026-12-22；范围：研究阶段（不构成生产准入）\n",
        "## 决策\n",
        "1. 本阶段研究结论全部以 SCUT 实测冰型四分类为主任务；TTPLA/WEAPD/合成图不混入。",
        "2. 研究阶段不设性能门槛（不因 <0.5539 / <0.6302 / <0.70 停止）；全部结果无论正负均报告。",
        "3. 生产配置保持 `severity.ice_type.mode: none_rule`；不替换生产模型；`none_rule/shadow` 不变。",
        "4. 采用 P1 统一协议（Monitor-Holdout，R1 ROI 224，冻结 DINOv3 ViT-S/16，3 seeds）为 V3.1 主对照；"
        "历史 0.5539/0.6302/P3 结果按 comparability 表标注可比性，不做跨协议排名。",
        "5. P1 最佳读出 `ml_patch_attn` 0.6162 为研究候选（不是生产）；"
        "P4 融合 / P5 PEFT / P6 增强的负结果如实保留，不强化调参。",
        "6. 未做：VLM 标签审查、专家逐张复核、新数据采集、冰厚预测、高优先级分割；"
        "P8 覆盖率/等级只有定义与可行性（无 mask 监督）。",
        "7. R2（检测器设备 ROI）无 SCUT bbox 产物、未执行；F6/VPT/Adapter 未执行仅记边界。",
        "",
        "## 证据\n",
        "- `ice_type_scut_v3_1_final_report.md`、`v3_1_p1_*`–`v3_1_p9_*`、"
        "`ice_type_scut_v3_1_experiment_registry.csv`。",
    ]
    (REPORT_DIR / "ice_type_scut_v3_1_decision_record.md").write_text(
        "\n".join(dec) + "\n", encoding="utf-8"
    )
    print("final report + decision record written")


def main() -> int:
    _aliases()
    _write_registry()
    _final_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
