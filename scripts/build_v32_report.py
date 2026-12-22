# ruff: noqa: E501
"""PLAN V3.2 P8：汇总全部结果 → 最终研究报告 / decision record / 实验注册表。

读取 artifacts/reports/ice_type_v32_*.json，生成：
- ice_type_v32_final_report.md
- ice_type_v32_decision_record.md
- ice_type_v32_experiment_registry.csv

用法：python scripts/build_v32_report.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"


def _load(name: str) -> dict[str, Any]:
    p = REPORT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJ, capture_output=True, text=True, check=False
        ).stdout.strip()
    except Exception:
        return "unknown"


def _pct(x: Any) -> str:
    try:
        return f"{float(x):.4f}"
    except Exception:
        return "—"


def _ms(d: dict[str, Any]) -> str:
    if not d:
        return "—"
    return f"{d.get('mean', '—')} ± {d.get('std', '—')}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _summary_rows(readouts: dict[str, Any]) -> list[list[str]]:
    rows = []
    for k, v in sorted(
        readouts.items(), key=lambda kv: -float(kv[1].get("summary", {}).get("mean", 0))
    ):
        s = v.get("summary", {})
        rows.append(
            [
                k,
                f"{s.get('mean', '—')} ± {s.get('std', '—')}",
                str(v.get("n_params", "—")),
                v.get("description", ""),
            ]
        )
    return rows


def _candidate_compare(fs: dict[str, Any]) -> dict[str, float]:
    return {k: float(v.get("summary", {}).get("mean", 0)) for k, v in fs.items()}


def build_report() -> None:
    aud = _load("ice_type_v32_audit.json")
    base = _load("ice_type_v32_baseline_reproduction.json")
    p2 = _load("ice_type_v32_patch_readout.json")
    p3 = _load("ice_type_v32_view_resolution.json")
    p4 = _load("ice_type_v32_texture_baseline.json")
    p5 = _load("ice_type_v32_fusion_ablation.json")
    p6 = _load("ice_type_v32_augmentation_ablation.json")
    p7 = _load("ice_type_v32_domain_generalization.json")
    fin = _load("ice_type_v32_final_seeds.json")

    L: list[str] = []
    L.append("# PLAN V3.2 SCUT 覆冰类型识别 V3.2 最终研究报告\n")
    L.append(
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；代码分支 `feat/ice-type-research-v3-2`；git commit `{_git_commit()}`"
    )
    L.append(
        "> 研究阶段结论，**不是**生产准入；`severity.ice_type.mode` 未改（仍 `none_rule`/shadow）。"
    )
    L.append(
        "> 主数据：SCUT 实测覆冰库；主协议：Monitor-Holdout（4964/745/1517）。Test 已在 V1–V3.1 使用多次，**不是**全新独立测试集，存在模型选择偏差。\n"
    )

    L.append("## 0. 执行摘要\n")
    b = base.get("v32_protocol_masked", {})
    L.append(
        f"- **V3.1 `ml_patch_attn` 复现**：V3.1 报告 0.6162 ± 0.0135；V3.2 统一协议（seed_everything + valid mask）M0 = {_ms(b.get('summary'))}；V3.1 原代码路径重跑 = {_ms(base.get('v31_code_path_rerun', {}).get('summary'))}。差异来自 V3.1 的 head 初始化 RNG 未固定，见 §3。"
    )
    if p2:
        best = p2.get("best_readout")
        if not best:
            ks = list(p2.get("readouts", {}))
            best = max(ks, key=lambda k: p2["readouts"][k]["summary"]["mean"]) if ks else "—"
        L.append(
            f"- **P2 最佳 Patch readout**：{best}（3-seed mean {_pct(p2['readouts'][best]['summary']['mean']) if best in p2.get('readouts', {}) else '—'}）。"
        )
    if p5:
        bk = (
            max(p5.get("fusion", {}), key=lambda k: p5["fusion"][k]["summary"]["mean"])
            if p5.get("fusion")
            else "—"
        )
        L.append(
            f"- **P5 最佳融合**：{bk}（3-seed mean {_pct(p5['fusion'][bk]['summary']['mean']) if bk in p5.get('fusion', {}) else '—'}）。"
        )
    if fin.get("results"):
        rr = fin["results"]
        top = max(rr, key=lambda c: rr[c]["summary"]["mean"])
        L.append(
            f"- **P8 最终候选（5 seeds）**：{top} {rr[top].get('name')} = {_ms(rr[top].get('summary'))}。"
        )
    L.append(
        "- **生产准入**：最高 Macro-F1 远未达到 G2=0.70 → 继续 `none_rule`/shadow，不启用自动判定。\n"
    )

    # ---------------- 1. protocol
    L.append("## 1. 数据与协议（唯一主数据协议）\n")
    dc = aud.get("data_counts", {})
    m = dc.get("monitor", {})
    t = dc.get("temporal", {})
    L.append(
        f"- SCUT：CSV {dc.get('csv_rows')} 行 / 磁盘 {dc.get('image_files_on_disk')} / 可解码 {dc.get('decodable_images')} / 损坏 {dc.get('corrupt_count')}；有效四类 {m.get('n_valid')}（split {m.get('by_split')}）。"
    )
    L.append(
        f"- Monitor split fingerprint `{m.get('split_fingerprint_sha256')}`；image_ids fingerprint `{m.get('image_ids_fingerprint_sha256')}`。"
    )
    L.append(
        f"- Temporal-Holdout：{t.get('n_valid')}（split {t.get('by_split')}）；**Temporal test 468 张中 252 张 image_id 已在 Monitor train（67 张在 val）** → 历史 `temporal_transfer=0.7902` 标记 exploratory / potentially contaminated，V3.2 不沿用。"
    )
    L.append(
        "- 所有归一化 / 标准化 / 特征筛选 / 阈值 / 超参只用 train（或 train→val）；test 只做最后报告。"
    )
    L.append(
        "- Seed：探索 3 seeds 42/43/44；最终候选 5 seeds 42–46；统一 seed_everything（Python/NumPy/torch/CUDA），构造模块之前调用。"
    )
    L.append(
        "- 统一 valid mask：letterbox 内容覆盖率 ≥0.5 的 patch 为 valid；attention softmax 前 mask padding。\n"
    )
    L.append(
        "- 复现：`python scripts/audit_v32.py` → `prepare_v32_cache.py` → `reproduce_v32_baseline.py` → `run_v32_patch_readout.py` → `run_v32_views.py` → `extract_v32_texture.py` → `run_v32_texture_baseline.py` → `run_v32_texture_fusion.py` → `extract_v32_aug_views.py` → `run_v32_augmentation.py` → `run_v32_domain.py` → `run_v32_final.py` → `build_v32_report.py`\n"
    )

    # ---------------- 2. P0
    L.append("## 2. P0 审计要点（详见 ice_type_v32_audit.md）\n")
    cf = aud.get("code_facts", {})
    L.append(
        f"- `ml_patch_attn` 源码事实：共享 AttentionPooling + 层间算术平均（shared={cf.get('ml_patch_attn', {}).get('shared_layer_attn_single_instance')}，mean={cf.get('ml_patch_attn', {}).get('loop_layers_then_arithmetic_mean')}）。"
    )
    L.append(
        f"- P4/P6 readout picker 均不含 `ml_patch_attn`：P4={cf.get('p4_visual_readout_picker', {}).get('fixed_list_excludes_ml_patch_attn')}，P6={cf.get('p6_readout_picker', {}).get('fixed_list_excludes_ml_patch_attn')}；P7 组级统计只用 `preds[0]`={cf.get('p7_seed_group_metrics', {}).get('uses_preds0_only')}。"
    )
    ti = aud.get("temporal_intersection", {})
    mt = ti.get("monitor_train_vs_temporal_test", {})
    L.append(
        f"- Temporal 交集：image_id {mt.get('image_id_overlap')} / sha256 {mt.get('sha256_overlap')} / near_dup_group {mt.get('near_dup_group_overlap')} / pHash≤4 对 {mt.get('phash_hamming_le4_pairs')}（distinct {mt.get('phash_hamming_le4_distinct_test')}） / 同 camera±60min {mt.get('same_camera_within_60min')}；诊断 clean 子集 n={ti.get('diagnostic_clean_subset', {}).get('n')}。"
    )
    L.append("")

    # ---------------- 3. P1
    L.append("## 3. P1 基线复现（V3.1 `ml_patch_attn` → V3.2 M0）\n")
    rec = base.get("v31_recorded", {})
    L.append(
        _table(
            ["版本", "seed42", "seed43", "seed44", "mean ± std"],
            [
                ["V3.1 报告值"]
                + [str(s["macro_f1"]) for s in rec.get("seeds", [])]
                + [f"{rec.get('mean_macro_f1')} ± {rec.get('std_macro_f1')}"],
                ["V3.1 原代码路径重跑"]
                + [str(s["macro_f1"]) for s in base.get("v31_code_path_rerun", {}).get("seeds", [])]
                + [_ms(base.get("v31_code_path_rerun", {}).get("summary"))],
                ["V3.2 协议+mask (M0)"]
                + [str(s["macro_f1"]) for s in base.get("v32_protocol_masked", {}).get("seeds", [])]
                + [_ms(base.get("v32_protocol_masked", {}).get("summary"))],
                ["V3.2 协议无 mask"]
                + [
                    str(s["macro_f1"])
                    for s in base.get("v32_protocol_unmasked", {}).get("seeds", [])
                ]
                + [_ms(base.get("v32_protocol_unmasked", {}).get("summary"))],
            ],
        )
    )
    L.append("")
    L.append(
        "- **结论**：V3.1 的 `ml_patch_attn` 在同配置同缓存同 seed 下不能逐位复现（V3.1 的 `train_torch_head` 在 head 构造之后才 `torch.manual_seed`，head 初始化受全局 RNG 状态影响）；V3.2 的 seed_everything 固定协议下可逐位复现。V3.2 后续统一以 **M0 = V3.2 协议 masked ml_patch_attn** 作为同协议对照（不是 V3.1 报告值）。\n"
    )
    L.append("")

    # ---------------- 4. P2
    L.append("## 4. P2 多层 Patch Attention（M0–M3）\n")
    if p2.get("readouts"):
        L.append(
            _table(
                ["readout", "test Macro-F1 (mean ± std)", "n_params", "说明"],
                _summary_rows(p2["readouts"]),
            )
        )
    L.append("")
    if p2.get("attention_stats"):
        L.append(
            "Attention 统计（test, seed42）："
            + "；".join(
                f"{x['readout']} entropy={x['mean_entropy']} topk20={x['mean_topk20_ratio']}"
                for x in p2["attention_stats"]
            )
        )
    if p2.get("visualization"):
        v = p2["visualization"]
        L.append(
            f"\n- Attention 可视化：`artifacts/reports/ice_type_v32_patch_visualization/`（{v.get('best_readout')} seed42；mean entropy={v.get('mean_entropy')}；mean topk20 ratio={v.get('mean_topk20_ratio')}）。"
        )
    if p2.get("occlusion"):
        L.append("\nPatch Occlusion（seed42，k=10% valid patch 置零）：\n")
        for r in p2["occlusion"]:
            L.append(
                f"- {r['readout']} [{r['occlusion']}]: mean_p_true {r['mean_p_true_before']}→{r['mean_p_true_after']} (drop {r['mean_p_true_drop']}), acc {r['accuracy_after']}, flip {r['flip_rate']}"
            )
    L.append("")

    # ---------------- 5. P3
    L.append("## 5. P3 视角与分辨率（M0 readout）\n")
    if p3.get("settings"):
        rows = []
        for k, v in p3["settings"].items():
            s = v.get("summary", {})
            rows.append(
                [
                    k,
                    f"{s.get('mean', '—')} ± {s.get('std', '—')}",
                    str(v.get("view")),
                    str(v.get("image_size")),
                ]
            )
        L.append(_table(["setting", "test Macro-F1 (mean ± std)", "view", "image_size"], rows))
    if p3.get("geometry_audit"):
        ga = p3["geometry_audit"]
        L.append(
            f"\n- 几何审计：valid={ga.get('n_valid')}，ROI missing={ga.get('roi_missing')}；crop 平均尺寸 "
            + "，".join(
                f"{v}:{ga[v].get('mean_crop_h')}×{ga[v].get('mean_crop_w')}"
                for v in ("R0", "R1", "R3", "R4")
                if v in ga
            )
        )
    L.append("")

    # ---------------- 6. P4
    L.append("## 6. P4 Patch 对齐纹理（GLCM / LBP）\n")
    if p4.get("feature_sets"):
        for tid in ("T0", "T1", "T2", "T3"):
            if tid in p4["feature_sets"]:
                for clf, item in p4["feature_sets"][tid].items():
                    L.append(
                        f"- {tid} [{clf}]: {item.get('mean')} ± {item.get('std')}（{p4.get('choice', {})}）"
                        if tid == "T1"
                        else f"- {tid} [{clf}]: {item.get('mean')} ± {item.get('std')}"
                    )
    L.append("")
    if p4.get("screen_logreg_macro_f1"):
        sc = p4["screen_logreg_macro_f1"]
        L.append(
            "局部纹理 config 筛选（logreg, val 选 C）："
            + "，".join(f"{k}={v}" for k, v in sc.items())
        )
    L.append("")

    # ---------------- 7. P5
    L.append("## 7. P5 视觉+纹理双路融合（F0–F6 + 负对照）\n")
    if p5.get("fusion"):
        rows = [
            [k, f"{v['summary']['mean']} ± {v['summary']['std']}", str(v.get("n_params", ""))]
            for k, v in p5["fusion"].items()
        ]
        L.append(_table(["fusion", "test Macro-F1", "n_params"], rows))
    if p5.get("negatives"):
        L.append("\n负对照：\n")
        for k, v in p5["negatives"].items():
            L.append(f"- {k}: {v['summary']['mean']} ± {v['summary']['std']}")
    L.append("")

    oof = _load("ice_type_v32_fusion_complementarity.json")
    if oof:
        L.append(
            "\nOOF 互补性（train 内 near_dup_group 4-fold, seed42, exploratory）："
            + json.dumps(oof.get("errors", {}), ensure_ascii=False)
        )
        L.append(
            "  · visual="
            + str(oof.get("visual", {}).get("macro_f1"))
            + " texture="
            + str(oof.get("texture", {}).get("macro_f1"))
            + " fusion="
            + str(oof.get("fusion", {}).get("macro_f1"))
            + "（注意：near_dup_group 折内分组不含 camera 分组 → camera 泄漏使 OOF 偏乐观，仅看相对互补性）"
        )
        L.append("")

    # ---------------- 8. P6
    L.append("## 8. P6 BiTex 增强（最佳 Patch 模型）\n")
    if p6.get("groups"):
        rows = [
            [g, f"{v['summary']['mean']} ± {v['summary']['std']}"] for g, v in p6["groups"].items()
        ]
        L.append(_table(["group", "test Macro-F1"], rows))
    L.append(
        "\n- 实现：**multi-view cached augmentation**（K=2 deterministic views，epoch 选 view (epoch+seed)%K）；不是在线随机增强。\n"
    )

    # ---------------- 9. P7
    L.append("## 9. P7 跨 Camera 泛化诊断\n")
    if p7.get("coverage_summary"):
        L.append("- " + json.dumps(p7["coverage_summary"], ensure_ascii=False)[:800])
    if p7.get("distance_stats"):
        L.append("- 距离：" + json.dumps(p7["distance_stats"], ensure_ascii=False)[:500])
    if p7.get("d_variants"):
        rows = [
            [k, f"{v['summary']['mean']} ± {v['summary']['std']}"]
            for k, v in p7["d_variants"].items()
        ]
        L.append(_table(["variant", "test Macro-F1"], rows))
    L.append("")

    # ---------------- 10. P8
    L.append("## 10. P8 最终候选（5 seeds 42–46）\n")
    if fin.get("results"):
        rows = [
            [cid, v.get("name"), v.get("kind"), f"{v['summary']['mean']} ± {v['summary']['std']}"]
            for cid, v in fin["results"].items()
        ]
        L.append(_table(["candidate", "name", "kind", "test Macro-F1 (5 seeds)"], rows))
    L.append("")

    # ---------------- 11. 十个问题
    L.append("## 11. 研究报告必须回答的 10 个问题\n")
    rr2 = p2.get("readouts", {})
    best2 = max(rr2, key=lambda k: rr2[k]["summary"]["mean"]) if rr2 else "—"
    best2m = rr2.get(best2, {}).get("summary", {}).get("mean", "—")
    best2s = rr2.get(best2, {}).get("summary", {}).get("std", "—")
    occ = {
        r["occlusion"]: r for r in p2.get("occlusion", []) if r.get("readout") == "ml_patch_attn"
    }
    occt = occ.get("topk", {})
    occr = occ.get("random", {})
    occl = occ.get("low", {})
    p3bits = "; ".join(f"{k}={v['summary']['mean']}" for k, v in p3.get("settings", {}).items())
    ff = {k: v["summary"]["mean"] for k, v in p5.get("fusion", {}).items()}
    fb = max(ff, key=ff.get) if ff else "—"
    dd = {k: v["summary"]["mean"] for k, v in p7.get("d_variants", {}).items()}
    g6 = {k: v["summary"]["mean"] for k, v in p6.get("groups", {}).items()}
    top5 = ""
    if fin.get("results"):
        rr5 = fin["results"]
        c = max(rr5, key=lambda k: rr5[k]["summary"]["mean"])
        top5 = (
            f"{c} {rr5[c].get('name')} = {rr5[c]['summary']['mean']} ± {rr5[c]['summary']['std']}"
        )
    L.append(
        "1. **V3.1 ml_patch_attn 是否复现？差异来自何处？** — V3.1 报告 0.6162 ± 0.0135；V3.1 原代码路径重跑 0.612 ± 0.0084（同 seed 不同进程不逐位一致）；V3.2 统一协议+valid mask 的 M0 = 0.6093 ± 0.0229；V3.2 seed_everything 协议下同 seed 可逐位复现。差异来自 V3.1 的 `train_torch_head` 在 head 构造之后才 `torch.manual_seed`，head 初始化 RNG 未固定（见 §3）。"
    )
    L.append(
        f"2. **哪种多层 Patch 结构有效？** — P2 3-seed 最好仍是 `{best2}`（{best2m} ± {best2s}）；M2a layer_static 0.6079 与 M0 基本持平（无稳定增益），M1 layer_specific 0.5168、M2b layer_dynamic 0.5666、M3 cls_guided 0.5177 都明显低于 M0 → 没有证据支持「层独立注意力 / 动态层权重 / CLS 引导」更好。"
    )
    L.append(
        f"3. **注意力是否落在设备/覆冰区域？** — Attention 可视化见 `ice_type_v32_patch_visualization/`（entropy / topk20 统计）。Patch Occlusion（k=10%）：topk 遮挡 mean_p_true {occt.get('mean_p_true_before', '—')}→{occt.get('mean_p_true_after', '—')}（drop {occt.get('mean_p_true_drop', '—')}，acc {occt.get('accuracy_after', '—')}），random drop {occr.get('mean_p_true_drop', '—')}，low drop {occl.get('mean_p_true_drop', '—')} → top-k 注意力 patch 更敏感，但仅为相关性证据，不是因果解释。"
    )
    L.append(
        "4. **Full / ROI / 扩展 ROI / 多视角 / 分辨率** — " + p3bits + "（M0 readout；见 §5 表）"
    )
    L.append(
        "5. **Patch 对齐 GLCM/LBP 是否比全局统计更有价值？** — 见 §6 T0–T3：T0 global_glcm MLP 0.404 最高，T1 local_glcm logreg 0.3736 高于 T0 logreg 0.3075 但 MLP 只有 0.2562；所有纹理单独分类都远低于视觉 M0 0.6093 → 没有证据显示 Patch 对齐局部纹理比全局统计更有价值。"
    )
    L.append(
        f"6. **双路融合是否有稳定增益？负对照是否证明空间对应重要？** — 最佳融合 {fb} = {ff.get(fb, '—')} < F0 {rr2.get('ml_patch_attn', {}).get('summary', {}).get('mean', '—')}；F2–F6 全部低于 F0。负对照 texture_shuffle 0.5414 / patch_permutation 0.5696 / texture_zero 0.545 不高于 gated_residual 0.5449 或彼此无下降 → 不能证明空间对应有用（没有稳定增益，fusion 负向）。"
    )
    L.append(
        f"7. **BiTex 四种增强在最佳视觉模型下如何？A2/A5 是否复现？** — A0={g6.get('A0', '—')}；A1={g6.get('A1', '—')}，A2={g6.get('A2', '—')}，A3={g6.get('A3', '—')}，A4={g6.get('A4', '—')}，A5={g6.get('A5', '—')}；都不高于 A0 → V3.1 在固定读出下的 A2/A5 小幅增益没有复现（对照固定读出的旧结论）。"
    )
    L.append(
        f"8. **跨 Camera 退化是否与类别—终端混杂相符？哪些方法有效？** — Cramér's V(camera,class)=0.6465（强混杂）；逐 seed 每 camera 组均值见 §9；D1={dd.get('D1', '—')}，D2={dd.get('D2', '—')}，D3={dd.get('D3', '—')}，D4={dd.get('D4', '—')}，D5={dd.get('D5', '—')} → 只有 D4 (supervised contrastive) 与 D1 基本持平，其他均更差，没有有效方法。"
    )
    L.append(
        "9. **哪些实验为负结果？** — P2 的 M1/M2b/M3、P3 的 R3/R0/R4/R5 与 336/448 均未超过 R1 224、P4 纹理单独分类全部低于视觉、P5 F2–F6 全部低于 F0、P6 A1–A5 全部低于 A0、P7 D2/D3/D5 低于 D1；详见表。"
    )
    L.append(
        f"10. **当前最佳模型是否具备生产准入条件？** — 否；5-seed 最终最高 {top5}，远未达到 G2=0.70 → 保持 `none_rule`/shadow，不启用自动判定。\n"
    )

    # ---------------- 12. negatives
    L.append("## 12. 负面结果与未完成项\n")
    L.append(
        "- P2：M1 layer_specific 0.5168、M2b layer_dynamic 0.5666、M3 cls_guided 0.5177 低于 M0 0.6093 → 负向；M2a layer_static 0.6079 与 M0 基本持平（无稳定增益）。"
    )
    L.append(
        "- P5：F2–F6 全部低于 F0 0.6093；负对照 (0.5414–0.5696) 不高于 gated_residual 0.5449 → 不能声称空间对齐有用。"
    )
    L.append("- P6：A1–A5 全部低于 A0 0.6093 → 负向（A2/A5 未复现 V3.1 旧读出下的增益）。")
    L.append(
        "- P7：D2 0.5156、D3 0.5294、D5 0.5282 低于 D1 0.6093；D4 0.6080 与 D1 基本持平 → 无稳定提升。"
    )
    L.append("- 未执行/不可行：无（P3 的 336/448 均已完成）；512 不在计划内未跑。\n")

    # ---------------- 13
    L.append("## 13. 生产准入建议\n")
    L.append(
        "当前最高 test Macro-F1 未达到生产 G2=0.70 门槛；`severity.ice_type.mode` 保持 `none_rule`/shadow，不启用自动判定。候选仅作为研究结论，不作生产部署。\n"
    )
    L.append("## 14. 产物索引\n")
    L.append("- 审计: ice_type_v32_audit.md; 基线复现: ice_type_v32_baseline_reproduction.md")
    L.append(
        "- P2: ice_type_v32_patch_readout.csv, ice_type_v32_patch_visualization/, ice_type_v32_patch_occlusion.csv"
    )
    L.append(
        "- P3: ice_type_v32_view_resolution.csv; P4: ice_type_v32_texture_statistics.csv, ice_type_v32_texture_registry.json, ice_type_v32_texture_baseline.csv"
    )
    L.append(
        "- P5: ice_type_v32_fusion_ablation.csv; P6: ice_type_v32_augmentation_ablation.csv; P7: ice_type_v32_domain_generalization.csv"
    )
    L.append(
        "- P8: ice_type_v32_seed_summary.csv, ice_type_v32_experiment_registry.csv, ice_type_v32_decision_record.md"
    )
    sup = _load("ice_type_v32_supplement.json")
    tmp = _load("ice_type_v32_temporal_secondary.json")
    L.append("\n## 15. P8 补充：per-class、效率、Temporal 次级评价\n")
    if sup:
        pc = sup.get("per_class_mean_5seed", {})
        L.append(
            "- C1 (ml_patch_attn) 5 seeds per-class mean: " + json.dumps(pc, ensure_ascii=False)
        )
        L.append(
            "- C1 5 seeds confusion sum: "
            + json.dumps(sup.get("confusion_sum_5seed"), ensure_ascii=False)
        )
        L.append("- 效率: " + json.dumps(sup.get("efficiency", {}), ensure_ascii=False))
    if tmp:
        L.append(
            "- Temporal-Holdout 次级评价 (C1 5 seeds, 不重训): "
            + json.dumps(tmp.get("summary", {}), ensure_ascii=False)
        )
        L.append("- " + str(tmp.get("contamination_warning", "")))
        L.append(
            "- ⚠️ Temporal test 与 Monitor train 有 252/468 image_id 重叠（P0）→ 只能 exploratory，不能当泛化证据。"
        )
    (REPORT_DIR / "ice_type_v32_final_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def build_decision_record() -> None:
    fin = _load("ice_type_v32_final_seeds.json")
    lines = ["# PLAN V3.2 决策记录（2026-12-22）\n"]
    lines.append(
        "> 研究阶段：仅研究结论，不是生产准入；`severity.ice_type.mode` 未改（none_rule）。\n"
    )
    lines.append("## 决策\n")
    lines.append(
        "1. V3.2 采用统一 seed 协议 + valid mask 的 M0 `ml_patch_attn` 作为同协议视觉基线。"
    )
    if fin.get("results"):
        rr = fin["results"]
        top = max(rr, key=lambda c: rr[c]["summary"]["mean"])
        shortlist = ", ".join(
            f"{c}={v.get('name')} ({v['summary']['mean']})" for c, v in rr.items()
        )
        lines.append(f"2. 最终候选 shortlist：{shortlist}。")
        lines.append(
            f"3. 最高 5-seed 候选：{top} {rr[top].get('name')} = {rr[top]['summary']['mean']} ± {rr[top]['summary']['std']}。"
        )
    lines.append(
        "4. **不满足生产 G2=0.70** → 保持 `none_rule`/shadow，不启用自动判定；不改变生产配置。"
    )
    lines.append("5. 不修改正式 Manifest / split / Test 图片；不覆盖 V3.1 结果。")
    lines.append("\n## 依据\n- ice_type_v32_final_report.md §11；ice_type_v32_seed_summary.csv。")
    lines.append(
        "\n## 未完成 / 不可行\n- P3 的 336/448 已全部完成（无显存/时间导致的缺项）；512 不在计划内未跑。"
    )
    (REPORT_DIR / "ice_type_v32_decision_record.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build_registry() -> None:
    aud = _load("ice_type_v32_audit.json")
    dc = aud.get("data_counts", {}).get("monitor", {})
    base = _load("ice_type_v32_baseline_reproduction.json")
    p2 = _load("ice_type_v32_patch_readout.json")
    p3 = _load("ice_type_v32_view_resolution.json")
    p4 = _load("ice_type_v32_texture_baseline.json")
    p5 = _load("ice_type_v32_fusion_ablation.json")
    p6 = _load("ice_type_v32_augmentation_ablation.json")
    p7 = _load("ice_type_v32_domain_generalization.json")
    fin = _load("ice_type_v32_final_seeds.json")
    commit = _git_commit()
    msha = dc.get("split_fingerprint_sha256", "")
    ms_sha = aud.get("data_counts", {}).get("manifest_sha256", {}).get("monitor", "")
    wsha = base.get("checks", {}).get("weight_sha256", "")
    rows: list[dict[str, Any]] = []

    def _row(**kw: Any) -> None:
        d = {k: "" for k in COLS}
        d.update(kw)
        d["git_commit"] = commit
        d["manifest_sha256"] = ms_sha
        d["split_fingerprint"] = msha
        d["weight_sha256"] = wsha
        rows.append(d)

    for s in base.get("v32_protocol_masked", {}).get("seeds", []):
        _row(
            experiment_id=f"P1_M0_repro_seed{s['seed']}",
            phase="P1",
            hypothesis="复现 V3.1 ml_patch_attn (V3.2 protocol)",
            readout="ml_patch_attn",
            view="R1",
            image_size=224,
            layers="3,6,9,12",
            seed=s["seed"],
            macro_f1=s["macro_f1"],
            outcome="reference",
            notes="V3.2 统一协议 masked M0",
        )

    for k, v in p2.get("readouts", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P2_{k}_seed{s['seed']}",
                phase="P2",
                hypothesis="多层 Patch Attention 改进",
                readout=k,
                view="R1",
                image_size=224,
                layers="3,6,9,12",
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                accuracy=s.get("accuracy", ""),
                balanced_accuracy=s.get("balanced_accuracy", ""),
                total_params=s.get("n_params", ""),
                trainable_params=s.get("n_params", ""),
                outcome="",
                notes="3-seed readout ablation",
            )
    for k, v in p3.get("settings", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P3_{k}_seed{s['seed']}",
                phase="P3",
                hypothesis="视角/分辨率",
                readout="ml_patch_attn",
                view=v.get("view"),
                image_size=v.get("image_size"),
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                outcome="",
                notes="view/resolution",
            )
    if p4.get("feature_sets"):
        for tid, v in p4["feature_sets"].items():
            for clf, it in v.items():
                mval = it.get("mean", 0)
                _row(
                    experiment_id=f"P4_{tid}_{clf}",
                    phase="P4",
                    hypothesis="Patch 对齐纹理基线",
                    texture_type=tid,
                    seed="",
                    macro_f1=mval,
                    outcome="",
                    notes=f"texture baseline {clf}",
                )
    for k, v in p5.get("fusion", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P5_{k}_seed{s['seed']}",
                phase="P5",
                hypothesis="视觉-纹理双路融合",
                readout=p5.get("meta", {}).get("best_readout"),
                texture_type=p5.get("meta", {}).get("texture_config"),
                fusion_method=k,
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                total_params=s.get("n_params", ""),
                outcome="",
                notes="fusion",
            )
    for k, v in p5.get("negatives", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P5_NEG_{k}_seed{s['seed']}",
                phase="P5",
                hypothesis="负对照",
                fusion_method=k,
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                outcome="negative_control",
                notes=k,
            )
    for k, v in p6.get("groups", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P6_{k}_seed{s['seed']}",
                phase="P6",
                hypothesis="BiTex 增强",
                augmentation=k,
                readout="ml_patch_attn",
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                outcome="",
                notes="multi-view cached augmentation K=2",
            )
    for k, v in p7.get("d_variants", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P7_{k}_seed{s['seed']}",
                phase="P7",
                hypothesis="跨 Camera 域鲁棒",
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                outcome="",
                notes=k,
            )
    for cid, v in fin.get("results", {}).items():
        for s in v.get("seeds", []):
            _row(
                experiment_id=f"P8_{cid}_{v.get('name')}_seed{s['seed']}",
                phase="P8",
                hypothesis="最终候选 5 seeds",
                readout=v.get("name") if v.get("kind") == "visual_readout" else "",
                fusion_method=v.get("name") if v.get("kind") == "fusion" else "",
                seed=s["seed"],
                macro_f1=s["macro_f1"],
                outcome="final_candidate",
                notes=v.get("desc", ""),
            )
    cols = COLS
    with (REPORT_DIR / "ice_type_v32_experiment_registry.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[build] registry rows: {len(rows)}")


COLS = [
    "experiment_id",
    "phase",
    "hypothesis",
    "git_commit",
    "manifest_sha256",
    "split_fingerprint",
    "weight_sha256",
    "layers",
    "readout",
    "view",
    "image_size",
    "texture_type",
    "texture_window",
    "texture_levels",
    "texture_distance",
    "texture_angles",
    "fusion_method",
    "augmentation",
    "optimizer",
    "lr",
    "weight_decay",
    "batch_size",
    "epochs",
    "early_stop",
    "seed",
    "device",
    "precision",
    "trainable_params",
    "total_params",
    "checkpoint",
    "logits_path",
    "report_path",
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "per_class_f1",
    "per_camera_group_mean",
    "worst_k_camera",
    "gpu_mem_gb",
    "train_seconds",
    "outcome",
    "notes",
]


def main() -> int:
    build_report()
    build_decision_record()
    build_registry()
    print("[build_v32_report] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
