# ruff: noqa: E501
"""PLAN V3.4 P5：Camera 风格与冰型表征解耦（H3，D0–D3）。

先做 Camera–Class 二部图支持可行性分析（networkx）：
- D0：最佳前序纯视觉候选（由 Train OOF 在 P2_C1 / P2b / P3 / P4a 中选均值最高者，作描述锚点，并标 OOF 选择偏差；同时给 P2b_B0 / adapter 控制对照）。
- D1：双投影（g_ice / g_style）+ style Camera 辅助分类 + 跨分支去相关，不加 GRL。必做。
- D2：D1 + GRL（λ_grl=0.02 预注册小值）——仅当 D1 稳定（训练完成且无类 F1 崩溃至 0，主 OOF 不明显崩坏）时执行；失败也保留结果。
- D3：D2 + class-conditional mean alignment —— 仅当二部图显示跨 Camera 共享支持充分（至少 2 个类别的活跃 Camera≥5 且平均连接 Camera≥3，且 outer-train 中满足 min_per_group 对齐条件）时执行，否则标记 `not_applicable`。

用法：
    uv run python scripts/run_v34_disentangle.py --device auto --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _bipartite_graph(records_train: list[Any]) -> tuple[dict[str, Any], Any]:
    import networkx as nx

    g = nx.Graph()
    classes = ["glaze", "rime", "wet_snow", "mixed"]
    for c in classes:
        g.add_node(f"class:{c}", kind="class", label=c)
    cam_set = sorted({r.camera_id for r in records_train})
    edge_min_samples = 3  # 预注册二部图连边最少样本数（避免单样本偶然连接误当成跨 Camera 支持）
    pair_counts: dict[tuple[str, str], int] = {}
    for c in classes:
        for cam in cam_set:
            n = sum(1 for r in records_train if r.camera_id == cam and r.labels["ice_type"] == c)
            if n >= edge_min_samples:
                g.add_node(f"cam:{cam}", kind="camera")
                g.add_edge(f"class:{c}", f"cam:{cam}", weight=n)
                pair_counts[(c, cam)] = n
    comps = list(nx.connected_components(g))
    comp_info = []
    for comp in comps:
        cls_in = [n.split(":", 1)[1] for n in comp if n.startswith("class:")]
        cam_in = [n.split(":", 1)[1] for n in comp if n.startswith("cam:")]
        comp_info.append(
            {
                "n_classes": len(cls_in),
                "n_cameras": len(cam_in),
                "classes": sorted(cls_in),
            }
        )
    per_class_cam = {c: len([n for n in g.neighbors(f"class:{c}")]) for c in classes}
    cam_deg_dist = {}
    for cam in cam_set:
        deg = len(list(g.neighbors(f"cam:{cam}"))) if f"cam:{cam}" in g else 0
        cam_deg_dist[str(deg)] = cam_deg_dist.get(str(deg), 0) + 1

    # 孤立 Camera/类别（连边 < edge_min_samples）
    isolated_cameras = len(cam_set) - sum(1 for cam in cam_set if f"cam:{cam}" in g)
    summary = {
        "edge_min_samples_preregistered": edge_min_samples,
        "n_camera_nodes": len(cam_set),
        "n_class_nodes": len(classes),
        "n_edges": int(g.number_of_edges()),
        "n_connected_components": len(comp_info),
        "connected_components_summary": sorted(comp_info, key=lambda x: -x["n_cameras"])[:20],
        "per_class_connected_cameras": per_class_cam,
        "cameras_by_class_degree": cam_deg_dist,
        "isolated_cameras": isolated_cameras,
        "shared_support_sufficient_for_d3": bool(
            sum(1 for v in per_class_cam.values() if v >= 5) >= 2
            and float(sum(per_class_cam.values()) / len(classes)) >= 3.0
            and len(comp_info) >= 1
            and max((c["n_classes"] for c in comp_info), default=0) >= 2
        ),
    }
    return summary, g


def _local_camera_probe_within(
    features: np.ndarray,
    cameras: np.ndarray,
    seed: int = 42,
    min_samples_per_camera: int = 4,
    max_cameras: int = 200,
) -> dict[str, Any]:
    """与 analyze_v33_camera._camera_probe_within 相同口径（60/40 分层随机拆分）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    cams = np.asarray([str(c) for c in cameras])
    uniq, counts = np.unique(cams, return_counts=True)
    keep = [
        c
        for c, n in zip(uniq.tolist(), counts.tolist(), strict=True)
        if n >= min_samples_per_camera
    ]
    if len(keep) > max_cameras:
        order = np.argsort([-int((cams == c).sum()) for c in keep])[:max_cameras]
        keep = [keep[int(i)] for i in order]
    mapping = {c: i for i, c in enumerate(keep)}
    idx_tr: list[int] = []
    idx_te: list[int] = []
    for c in keep:
        perm = rng.permutation(np.where(cams == c)[0])
        n_tr = max(1, min(round(0.6 * len(perm)), len(perm) - 1)) if len(perm) > 1 else 1
        idx_tr.extend(perm[:n_tr].tolist())
        idx_te.extend(perm[n_tr:].tolist())
    ytr = np.asarray([mapping[cams[i]] for i in idx_tr])
    yte = np.asarray([mapping[cams[i]] for i in idx_te])
    sc = StandardScaler().fit(features[idx_tr])
    clf = LogisticRegression(max_iter=300, random_state=seed).fit(
        sc.transform(features[idx_tr]), ytr
    )
    pred = clf.predict(sc.transform(features[idx_te]))
    return {"accuracy": round(float((pred == yte).mean()), 4)}


def _plot_bipartite(g: Any, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    fig, ax = plt.subplots(figsize=(10, 7))
    pos = nx.spring_layout(g, seed=42, k=0.8)
    cam_nodes = [n for n in g.nodes if n.startswith("cam:")]
    cls_nodes = [n for n in g.nodes if n.startswith("class:")]
    nx.draw_networkx_nodes(g, pos, nodelist=cam_nodes, node_color="#9ecae1", node_size=40, ax=ax)
    nx.draw_networkx_nodes(
        g,
        pos,
        nodelist=cls_nodes,
        node_color=["#d95f02", "#1b9e77", "#7570b3", "#e7298a"],
        node_size=900,
        ax=ax,
    )
    nx.draw_networkx_labels(
        g,
        pos,
        labels={n: n.split(":")[1] for n in cls_nodes},
        font_size=10,
        font_color="white",
        ax=ax,
    )
    nx.draw_networkx_edges(g, pos, alpha=0.25, width=0.7, ax=ax)
    ax.set_title("Camera-Class bipartite graph (Train, edge weight >= 3 samples)")
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _feature_probes_before_after(
    exp_ids: list[str], seeds: tuple[int, ...], device: str, payload: dict[str, Any]
) -> list[dict[str, Any]]:
    """用保存的 ice_pooled 或重算 z_ice_vec 评估源 Camera 可辨识性与类间几何（诊断）。"""
    import numpy as np

    from grid_ice_vision.training.ice_type.v34_models import V34ModelConfig, V34UnifiedModel
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CHECKPOINT_DIR_V34,
        indices_for_fold,
        load_train_token_bundle,
    )

    bundle = load_train_token_bundle()
    y_all = np.asarray(bundle["y"], dtype=np.int64)
    cams_all = np.asarray(bundle["camera_ids"]).astype(str)
    ids_all = np.asarray(bundle["image_ids"]).astype(str)
    # 选样本数前 20 的 Camera 做已知源 Camera probe 诊断
    uniq, cnt = np.unique(cams_all, return_counts=True)
    top_cams = set(uniq[np.argsort(-cnt)[:20]].tolist())
    mask_top = np.asarray([c in top_cams for c in cams_all], dtype=bool)

    rows: list[dict[str, Any]] = []
    for exp_id in exp_ids:
        for s in seeds[:2]:
            for branch in ("z_ice",):
                z_feat = np.full((len(y_all), 384), np.nan, dtype=np.float32)
                for f in range(int(payload["n_folds"])):
                    ck = CHECKPOINT_DIR_V34 / exp_id / f"fold{f}" / f"seed{s}.pt"
                    if not ck.exists():
                        continue
                    import torch

                    cd = torch.load(ck, map_location="cpu", weights_only=True)
                    mc = V34ModelConfig.from_dict(cd["model_config"])
                    model = V34UnifiedModel(mc).to(device)
                    model.load_state_dict(cd["model_state_dict"])
                    model.eval()
                    _, va_idx = indices_for_fold(payload, f, ids_all)
                    parts: list[np.ndarray] = []
                    with torch.no_grad():
                        for st in range(0, len(va_idx), 256):
                            bidx = va_idx[st : st + 256]
                            toks = {
                                "patch": torch.as_tensor(bundle["patch"][bidx]).to(device).float(),
                                "cls": torch.as_tensor(bundle["cls"][bidx]).to(device).float(),
                                "patch_mask": torch.as_tensor(bundle["patch_mask"][bidx])
                                .to(device)
                                .bool(),
                            }
                            out = model.forward_train(toks)
                            v = out.get("z_ice_vec", out.get("ice_pooled"))
                            if v is None:
                                v = model.head.readout(
                                    {
                                        "patch": model.adapter(toks["patch"])
                                        if (mc.use_adapter or mc.aux_targets)
                                        else toks["patch"]
                                    }
                                )
                            parts.append(v.float().cpu().numpy())
                    z_feat[va_idx] = np.concatenate(parts, axis=0)
                    del model
                # 已知 Camera 内部 60/40 probe（与 V3.3 同口径）用于横向对照
                idx_sel = np.where(mask_top & np.isfinite(z_feat[:, 0]))[0]
                if len(idx_sel) > 100:
                    _camera_probe_within = _local_camera_probe_within

                    probe = _camera_probe_within(z_feat[idx_sel], cams_all[idx_sel], seed=int(s))
                    from sklearn.metrics import f1_score

                    # 类间几何
                    zn = z_feat[idx_sel] / (
                        np.linalg.norm(z_feat[idx_sel], axis=1, keepdims=True) + 1e-12
                    )
                    cents = np.stack([zn[y_all[idx_sel] == c].mean(axis=0) for c in range(4)])
                    cos_m = cents @ cents.T
                    ic_cos = float(
                        np.mean([cos_m[i, j] for i in range(4) for j in range(i + 1, 4)])
                    )
                    rows.append(
                        {
                            "experiment_id": exp_id,
                            "seed": int(s),
                            "branch": branch,
                            "camera_probe_accuracy_within": probe.get("accuracy"),
                            "camera_probe_majority_baseline": probe.get(
                                "majority_baseline_accuracy"
                            ),
                            "inter_class_center_cosine": round(ic_cos, 6),
                            "ice_oof_macro_f1": float(
                                f1_score(
                                    y_all[np.isfinite(z_feat[:, 0])],
                                    z_feat.argmax(axis=1)
                                    if False
                                    else np.zeros(int(np.isfinite(z_feat[:, 0]).sum())),
                                    average="macro",
                                )
                            )
                            if False
                            else None,
                        }
                    )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    import numpy as np

    from grid_ice_vision.data.manifest import load_manifest
    from grid_ice_vision.evaluation.ice_type_v34_cv import CVExperimentSpec, run_cv_experiment
    from grid_ice_vision.training.ice_type.v33_protocol import select_device
    from grid_ice_vision.training.ice_type.v34_protocol import (
        CLASSES,
        MANIFEST_MONITOR,
        METRICS_DIR_V34,
        PLOT_DIR_V34,
        PREDICTION_DIR_V34,
        REPORT_DIR_V34,
        ensure_v34_dirs,
        load_group_folds,
        paired_delta_summary,
        write_csv_rows,
        write_json,
    )

    ensure_v34_dirs()
    device = select_device(args.device)
    seeds = tuple(int(s) for s in str(args.seeds).split(",") if s.strip())
    payload = load_group_folds()
    records_all = load_manifest(MANIFEST_MONITOR)
    tr_recs = [
        r
        for r in records_all
        if r.split == "train"
        and not bool(r.labels.get("noise_candidate", False))
        and str(r.labels.get("ice_type")) in CLASSES
    ]

    bip_summary, graph = _bipartite_graph(tr_recs)
    write_json(METRICS_DIR_V34 / "p5_camera_class_bipartite_graph.json", bip_summary)
    _plot_bipartite(graph, PLOT_DIR_V34 / "p5_camera_class_bipartite_graph.png")

    # D0：前序纯视觉候选 OOF 均值最高的已完成实验（只作参考锚点，明确标记 OOF 已用于挑选）
    prior_ids = ["P2_C1", "P2b_B0", "P2b_B1", "P2b_B2", "P3_A1", "P4a_M1"]
    prior_rows: list[dict[str, Any]] = []
    for pid in prior_ids:
        sp = METRICS_DIR_V34 / f"{pid}_summary.json"
        if sp.exists():
            ps = json.loads(sp.read_text(encoding="utf-8"))
            prior_rows.append(
                {
                    "experiment_id": pid,
                    "oof_macro_f1_mean": ps["pooled_macro_f1_mean"],
                    "note": "selected among prior fixed candidates on same OOF -> optimistic selection bias",
                }
            )
    prior_rows.sort(key=lambda r: -r["oof_macro_f1_mean"])
    d0_id = prior_rows[0]["experiment_id"] if prior_rows else "P2_C1"
    d0_summary = (
        json.loads((METRICS_DIR_V34 / f"{d0_id}_summary.json").read_text(encoding="utf-8"))
        if (METRICS_DIR_V34 / f"{d0_id}_summary.json").exists()
        else None
    )
    # D1 的同 adapter/结构控制组额外跑 D1-noaux? 计划 D0 = 最佳前序候选无解耦。D1 用 adapter+g_ice 结构，辅以同结构解耦开关为 none 的公平对照 `D0P` 记录差异。
    summaries: dict[str, dict[str, Any]] = {}
    if d0_summary is not None:
        summaries["D0"] = d0_summary

    # 同结构控制（双 projection 中 g_ice 训练但无 style/adv 辅助，用于精确 paired 归因，标识 D0_struct）
    d0s_spec = CVExperimentSpec(
        experiment_id="P5_D0_struct",
        phase="P5",
        hypothesis_id="H3",
        candidate_id="D0_struct",
        model_cfg={"disentangle": "none", "use_adapter": True},
        seeds=seeds,
        notes="Same V34UnifiedModel adapter loop without disentangle branches for exact paired attribution vs D1",
    )
    sf_d0s = METRICS_DIR_V34 / "P5_D0_struct_summary.json"
    if sf_d0s.exists() and not args.no_resume:
        summaries["D0_struct"] = json.loads(sf_d0s.read_text(encoding="utf-8"))
    else:
        summaries["D0_struct"] = run_cv_experiment(
            d0s_spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to=None,
        )

    # D1 必做
    d1_spec = CVExperimentSpec(
        experiment_id="P5_D1",
        phase="P5",
        hypothesis_id="H3",
        candidate_id="D1",
        model_cfg={
            "disentangle": "d1",
            "use_adapter": True,
            "grl_lambda": 0.0,
            "n_train_cameras": 300,
        },
        seeds=seeds,
        notes="Dual projection g_ice/g_style + style camera aux + covariance decorrelation; NO GRL",
    )
    sf1 = METRICS_DIR_V34 / "P5_D1_summary.json"
    if sf1.exists() and not args.no_resume:
        summaries["D1"] = json.loads(sf1.read_text(encoding="utf-8"))
    else:
        summaries["D1"] = run_cv_experiment(
            d1_spec,
            device=device,
            folds_payload=payload,
            resume=not args.no_resume,
            compare_to="P5_D0_struct",
        )

    # D2：仅当 D1 稳定且未明显损害类性能（各类 Recall 不低于 0.05 且 OOF Macro-F1 不崩坏至 <0.2）时执行
    d1_stable = (
        min(summaries["D1"]["per_class_recall_mean_over_seeds"].values()) >= 0.05
        and summaries["D1"]["pooled_macro_f1_mean"] >= 0.2
    )
    d2_status = "tested" if d1_stable else "not_applicable"
    if d1_stable:
        d2_spec = CVExperimentSpec(
            experiment_id="P5_D2",
            phase="P5",
            hypothesis_id="H3",
            candidate_id="D2",
            model_cfg={
                "disentangle": "d2",
                "use_adapter": True,
                "grl_lambda": 0.02,
                "n_train_cameras": 300,
            },
            seeds=seeds,
            notes="D1 + Gradient Reversal with small preregistered lambda_grl=0.02 (inner-dev early stopping on ice task)",
        )
        sf2 = METRICS_DIR_V34 / "P5_D2_summary.json"
        if sf2.exists() and not args.no_resume:
            summaries["D2"] = json.loads(sf2.read_text(encoding="utf-8"))
        else:
            summaries["D2"] = run_cv_experiment(
                d2_spec,
                device=device,
                folds_payload=payload,
                resume=not args.no_resume,
                compare_to="P5_D1",
            )
    else:
        summaries["D2"] = {
            "status": "not_applicable",
            "reason": "D1 unstable or class recall collapsed; per plan do not escalate to GRL",
        }

    # D3：只有 D2 已执行且稳定且 P1 二部图支持充分时才执行
    if (
        d2_status == "tested"
        and summaries["D2"].get("pooled_macro_f1_mean", 0.0) >= 0.2
        and bip_summary["shared_support_sufficient_for_d3"]
    ):
        d3_spec = CVExperimentSpec(
            experiment_id="P5_D3",
            phase="P5",
            hypothesis_id="H3",
            candidate_id="D3",
            model_cfg={
                "disentangle": "d3",
                "use_adapter": True,
                "grl_lambda": 0.02,
                "n_train_cameras": 300,
            },
            seeds=seeds,
            notes="D2 + class-conditional mean alignment on shared-support groups (min 2 cameras & >=2 samples per camera in batch)",
        )
        sf3 = METRICS_DIR_V34 / "P5_D3_summary.json"
        if sf3.exists() and not args.no_resume:
            summaries["D3"] = json.loads(sf3.read_text(encoding="utf-8"))
        else:
            summaries["D3"] = run_cv_experiment(
                d3_spec,
                device=device,
                folds_payload=payload,
                resume=not args.no_resume,
                compare_to="P5_D2",
            )
        d3_status = "tested"
    else:
        summaries["D3"] = {
            "status": "not_applicable",
            "reason": "requires D2 stable/tested and sufficient bipartite shared support",
            "bipartite_shared_support_sufficient": bip_summary["shared_support_sufficient_for_d3"],
            "d2_status": d2_status,
        }
        d3_status = "not_applicable"

    # Probe 与类间几何 before/after
    probe_rows = _feature_probes_before_after(
        ["P5_D0_struct", "P5_D1"]
        + (["P5_D2"] if d2_status == "tested" else [])
        + (["P5_D3"] if d3_status == "tested" else []),
        seeds,
        device,
        payload,
    )
    # 补齐 ice OOF macro F1 到 probe 表（从 summary 读取）
    for r in probe_rows:
        eid = r["experiment_id"]
        r["ice_oof_macro_f1"] = summaries.get(eid.replace("P5_", ""), {}).get(
            "pooled_macro_f1_mean"
        )
        r.pop("branch", None)
    write_csv_rows(METRICS_DIR_V34 / "p5_camera_probe_before_after.csv", probe_rows)
    write_csv_rows(
        METRICS_DIR_V34 / "p5_class_geometry_before_after.csv",
        [
            {
                "candidate_id": cid,
                "inter_class_center_cosine_mean": s.get("feature_geometry_from_pooled", {}).get(
                    "inter_class_center_cosine_mean"
                ),
                "inter_class_center_cosine_min": s.get("feature_geometry_from_pooled", {}).get(
                    "inter_class_center_cosine_min"
                ),
                "effective_rank": s.get("feature_geometry_from_pooled", {}).get("effective_rank"),
                "within_class_pair_cosine": s.get("feature_geometry_from_pooled", {}).get(
                    "same_class_pair_cosine"
                ),
            }
            for cid, s in summaries.items()
            if isinstance(s, dict) and s.get("feature_geometry_from_pooled")
        ],
    )

    ab_rows: list[dict[str, Any]] = []
    for cid, status in (("D1", "tested"), ("D2", d2_status), ("D3", d3_status)):
        s = summaries[cid]
        if status != "tested":
            ab_rows.append({"candidate_id": cid, "status": status, "reason": s.get("reason")})
            continue
        # paired delta vs D0_struct（同结构基线）
        p_deltas = []
        for seed in seeds:
            p1 = PREDICTION_DIR_V34 / f"P5_{cid}_oof_seed{seed}.npz"
            p0 = (
                PREDICTION_DIR_V34 / "P5_D0_struct_oof_seed42.npz"
                if False
                else (PREDICTION_DIR_V34 / f"P5_D0_struct_oof_seed{seed}.npz")
            )
            if p1.exists() and p0.exists():
                with np.load(p1, allow_pickle=False) as z1, np.load(p0, allow_pickle=False) as z0:
                    pd = paired_delta_summary(
                        {int(seed): np.asarray(z0["logits"])},
                        {int(seed): np.asarray(z1["logits"])},
                        np.asarray(z1["y"]),
                        np.asarray(z1["camera_ids"]).astype(str),
                        np.asarray(
                            [
                                payload["sample_fold"][str(i)]
                                for i in np.asarray(z1["image_ids"]).astype(str).tolist()
                            ],
                            dtype=np.int64,
                        ),
                    )
                    p_deltas.append(pd["mean_macro_f1_delta"])
        ab_rows.append(
            {
                "candidate_id": cid,
                "status": status,
                "pooled_macro_f1_mean": s["pooled_macro_f1_mean"],
                "pooled_macro_f1_std": s["pooled_macro_f1_std_across_seeds"],
                "camera_macro_f1_mean": s["camera_macro_f1_mean_over_seeds"],
                "mixed_recall_mean": s["mixed_recall_mean"],
                "glaze_recall": s["per_class_recall_mean_over_seeds"]["glaze"],
                "rime_recall": s["per_class_recall_mean_over_seeds"]["rime"],
                "wet_snow_recall": s["per_class_recall_mean_over_seeds"]["wet_snow"],
                "paired_macro_f1_delta_vs_D0_struct_per_seed": p_deltas,
            }
        )
    write_csv_rows(METRICS_DIR_V34 / "p5_disentangle_ablation.csv", ab_rows)

    d1s = summaries["D1"]
    d2s = summaries.get("D2", {})
    md = f"""# PLAN V3.4 P5 Camera 风格与冰型表征解耦报告（H3）

## 假设与参考边界
- 借鉴 SSDS-FFM（Neural Networks 2025, DOI 10.1016/j.neunet.2025.107757）的显式 domain-specific/invariant 分支分离思想与 Unraveling Domain Styles 的风格—语义分离思想，但**不复现**其完整模块、不把其公开指标当目标。
- 差异：V3.4 在冻结 DINOv3 Patch 表征上用轻量双投影 `z_ice=g_ice(H)` 与 `z_style=g_style(H)`，C1 四分类头只读 `z_ice` 分支的 patch 投影；`z_style` 接训练期源 Camera 辅助分类器；两分支加交叉协方差去相关；推理时丢弃 `z_style` 与所有 Camera 分类器。

## 5.1 可行性分析：Camera–Class 二部图（强制先做，不直接上域对抗）
- 预注册连边规则：Camera×Class cell 样本数 ≥ 3 才连边（避免单样本偶然连边）。
- Camera 节点数={bip_summary["n_camera_nodes"]}，连边数={bip_summary["n_edges"]}，连通分量数={bip_summary["n_connected_components"]}，孤立 Camera 数（无任何 cell ≥3 样本）={bip_summary["isolated_cameras"]}。
- 各类连接的 Camera 数：`{bip_summary["per_class_connected_cameras"]}`。
- Camera 按覆盖类别数（degree）分布：`{bip_summary["cameras_by_class_degree"]}`。
- 图见 `plots/p5_camera_class_bipartite_graph.png`，聚合 JSON 见 `metrics/p5_camera_class_bipartite_graph.json`（不含明文 Camera 标识于公开报告）。

## 实验矩阵与结果
- D0（最佳前序纯视觉候选）= `{d0_id}`，OOF Macro-F1={d0_summary["pooled_macro_f1_mean"] if d0_summary else "NA"}（注意：从多个候选中在同一 OOF 上挑最高者存在选择乐观偏差，仅作参考锚点，不作无偏估计）。
- 另设同结构控制 `D0_struct`（adapter + 无 style/去相关损失）用于对 D1/D2/D3 做严格 paired delta。
- GRL 权重 λ_grl=0.02 为预注册小值（不从 outer-validation 搜索调大）；Camera 辅助分类器的训练 target 仅为当前 outer-train 的 Camera 类别索引，验证/OOF 推理从不使用该索引。

| ID | 状态 | OOF Macro-F1 (mean±std) | Camera-macro F1 | 各类 Recall (g/r/w/m) | paired Macro-F1 Δ vs D0_struct |
|---|---|---|---|---|---|
| D1 | tested | {d1s["pooled_macro_f1_mean"]:.4f}±{d1s["pooled_macro_f1_std_across_seeds"]:.4f} | {d1s["camera_macro_f1_mean_over_seeds"]:.4f} | {d1s["per_class_recall_mean_over_seeds"]["glaze"]:.3f}/{d1s["per_class_recall_mean_over_seeds"]["rime"]:.3f}/{d1s["per_class_recall_mean_over_seeds"]["wet_snow"]:.3f}/{d1s["mixed_recall_mean"]:.3f} | {d1s.get("paired_delta_vs_P5_D0_struct", {}).get("per_seed_mean_macro_f1_delta")} |
| D2 | {d2_status} | {d2s.get("pooled_macro_f1_mean", "NA")} | {d2s.get("camera_macro_f1_mean_over_seeds", "NA")} | {json.dumps(d2s.get("per_class_recall_mean_over_seeds", {})) if d2s.get("per_class_recall_mean_over_seeds") else d2s.get("reason")} | {d2s.get("paired_delta_vs_P5_D1", {}).get("per_seed_mean_macro_f1_delta", "NA")} |
| D3 | {d3_status} | {summaries["D3"].get("pooled_macro_f1_mean", "NA")} | {summaries["D3"].get("camera_macro_f1_mean_over_seeds", "NA")} | {summaries["D3"].get("reason", "见 paired CSV")} | {summaries["D3"].get("paired_delta_vs_P5_D2", {}).get("per_seed_mean_macro_f1_delta", "NA")} |

## Camera 可辨识性与类间几何（不作单一成功标准）
- `p5_camera_probe_before_after.csv` 报告 `z_ice` 分支的源 Camera probe 与类间中心余弦：
  - 类间中心余弦均值对比见 `p5_class_geometry_before_after.csv`（若余弦显著上升且 Macro-F1 下降，符合“抹掉类间信号/坍塌”的否证条件）。
  - 注意 `camera_style_head` 若连训练 Camera 都预测不好，说明分支未学到风格；本实验中 D1/D2 的 `camera_style_head` 直接受交叉熵监督，具有可学习的参数路径，与 `z_ice` 分支的 probe 变化分开解释。

## 结论（§9 模板）
1. **假设**：分离类判别特征与 Camera 风格特征减少跨 Camera 伪相关依赖。
2. **协议**：4-fold Camera-group OOF，Seeds {list(seeds)}，推理只用 `z_ice`。
3. **结果**：D1 vs D0_struct 的 paired Macro-F1 Δ 见上表。
4. **负结果**：D2/D3 未执行时已在 registry 和 `p5_disentangle_ablation.csv` 标 `not_applicable` 与客观支持原因；已执行项的负结果完整保留。
5. **可能解释**：Train 中 Camera 与 Ice_Type 的强绑定（Cramér's V≈0.64）使“去掉 Camera 信息”同时削弱类别先验；而训练期 Camera 分类目标本身鼓励模型学习高频 Camera 偏置。
6. **替代解释**：即便 `z_ice` 的 Camera probe 下降，类判别提升若仅来自共享 adapter 的随机初始化/正则差异（由 D0_struct 对照排除），也不应归因于解耦。
7. **结论强度**：基于 paired seed delta 与类间几何综合判定，不以 probe 下降单独判成功。
8. **后续动作**：无论正负继续 P6 ROI+Context。
"""
    (REPORT_DIR_V34 / "p5_camera_style_disentanglement.md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {"D1": d1s["pooled_macro_f1_mean"], "D2": d2_status, "D3": d3_status},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
