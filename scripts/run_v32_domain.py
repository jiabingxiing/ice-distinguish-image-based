"""PLAN V3.2 P7：跨 Camera 泛化诊断 + 可执行的域鲁棒方法 D1–D5。

诊断：Camera×class 交叉频数、类别覆盖、熵、Cramér's V、逐 seed 每 Camera 指标、
group bootstrap CI、同类跨 Camera / 同 Camera 跨类特征距离。
方法：D1 标准随机训练；D2 camera-aware class-balanced sampler；D3 camera 组均衡采样；
D4 supervised contrastive（正样本=同类不同 Camera）；D5 GroupDRO（group=Camera）。

用法：
    python scripts/run_v32_domain.py --device cuda:2 --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from grid_ice_vision.common import paths
from grid_ice_vision.evaluation.classification import macro_f1
from grid_ice_vision.evaluation.group_bootstrap import macro_f1_group_ci, per_group_macro_f1
from grid_ice_vision.training.ice_type.v31_eval import load_view
from grid_ice_vision.training.ice_type.v32_eval import evaluate_v32, load_masks, seed_everything
from grid_ice_vision.training.ice_type.v32_protocol import seed_summary
from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32, make_token_inputs

PROJ = paths.PROJ
REPORT_DIR = PROJ / "artifacts" / "reports"
OUT_CSV = REPORT_DIR / "ice_type_v32_domain_generalization.csv"
OUT_JSON = REPORT_DIR / "ice_type_v32_domain_generalization.json"
PRED_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "predictions"
CKPT_DIR = PROJ / "artifacts" / "ice_type" / "v32" / "checkpoints"

CLASSES = ("glaze", "rime", "wet_snow", "mixed")


def _entropy(counts: list[int]) -> float:
    n = sum(counts)
    if n <= 0:
        return 0.0
    return float(-sum((c / n) * math.log2(c / n) for c in counts if c > 0))


def _cramers_v(x: list[str], y: list[str]) -> float:
    ax = Counter(x)
    ay = Counter(y)
    n = len(x)
    if n == 0:
        return 0.0
    total = 0.0
    for a in ax:
        for b in ay:
            e = ax[a] * ay[b] / n
            o = sum(1 for i in range(n) if x[i] == a and y[i] == b)
            total += (o - e) ** 2 / e if e > 0 else 0.0
    k = min(len(ax), len(ay))
    if k <= 1:
        return 0.0
    return float(math.sqrt(total / (n * (k - 1))))


def _coverage(recs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cc = Counter((r["camera_id"], str(r["labels"]["ice_type"])) for r in recs)
    cams = sorted({r["camera_id"] for r in recs})
    rows: list[dict[str, Any]] = []
    for cam in cams:
        ccam = [cc.get((cam, c), 0) for c in CLASSES]
        rows.append(
            {
                "camera": cam,
                "n": sum(ccam),
                (CLASSES[0]): ccam[0],
                (CLASSES[1]): ccam[1],
                (CLASSES[2]): ccam[2],
                (CLASSES[3]): ccam[3],
                "n_classes": sum(1 for v in ccam if v > 0),
                "entropy": round(_entropy(ccam), 3),
            }
        )
    n_cam = len(cams)
    per_class_cams = {
        c: len({r["camera_id"] for r in recs if str(r["labels"]["ice_type"]) == c}) for c in CLASSES
    }
    cats = Counter()
    for r in rows:
        if r["n"] >= 20 and r["n_classes"] >= 3:
            cats["enough_samples_and_diverse"] += 1
        elif r["n"] >= 20 and r["n_classes"] <= 2:
            cats["enough_samples_single_class"] += 1
        else:
            cats["insufficient_samples"] += 1
    # 测试组包含训练中未出现的摄像头
    train_cams = {r["camera_id"] for r in recs if r["split"] == "train"}
    test_cams = {r["camera_id"] for r in recs if r["split"] == "test"}
    unseen = sorted(test_cams - train_cams)
    summ = {
        "n_cameras": n_cam,
        "n_classes": 4,
        "cramers_v_camera_class": round(
            _cramers_v(
                [r["camera_id"] for r in recs], [str(r["labels"]["ice_type"]) for r in recs]
            ),
            4,
        ),
        "per_class_camera_coverage": per_class_cams,
        "camera_categories": dict(cats),
        "test_cameras_unseen_in_train": len(unseen),
        "top_cameras_by_n": [r["camera"] for r in sorted(rows, key=lambda x: -x["n"])[:5]],
    }
    return rows, summ


def _per_seed_camera_metrics() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """逐 seed（不是 preds[0]）的每 Camera 指标 + group bootstrap CI。"""
    caches = load_view("monitor_holdout", "R1", 224)
    y = np.asarray(caches["test"]["y"], dtype=np.int64)
    cams = [str(v) for v in np.asarray(caches["test"]["monitor_ids"]).tolist()]
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for seed in (42, 43, 44):
        p = PRED_DIR / f"patch_readout_ml_patch_attn_seed{seed}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        pred = z["logits"].argmax(1)
        per = per_group_macro_f1(pred, y, cams, n_classes=4, min_samples=5)
        for cam, v in per.items():
            rows.append(
                {
                    "study": "per_camera_seed",
                    "seed": seed,
                    "camera": cam,
                    "macro_f1": v,
                    "n": int(sum(1 for c in cams if c == cam)),
                }
            )
        vals = np.asarray(list(per.values()))
        ci = macro_f1_group_ci(pred, y, cams, n_classes=4, n_resamples=1000, seed=seed)
        summary[str(seed)] = {
            "group_mean": round(float(vals.mean()), 4) if vals.size else None,
            "group_std": round(float(vals.std(ddof=1)), 4) if vals.size > 1 else None,
            "n_groups": int(vals.size),
            "worst10": round(float(np.sort(vals)[:10].mean()), 4) if vals.size >= 10 else None,
            "ci": ci,
        }
    return rows, summary


def _distance_stats() -> dict[str, Any]:
    """用 M0 的 readout feature 在 train 内算同类跨 Camera / 同 Cam 跨类距离（余弦）。"""
    from grid_ice_vision.training.ice_type.v32_train import TokenHeadV32

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)
    meta = caches["train"]["meta"]
    head = TokenHeadV32(
        "ml_patch_attn",
        embed_dim=int(meta["embed_dim"]),
        num_layers=len(meta["layers_1based"]),
        hidden=512,
        dropout=0.2,
    )
    sd = torch.load(
        CKPT_DIR / "patch_readout_ml_patch_attn_seed42.pt", map_location="cpu", weights_only=True
    )
    head.load_state_dict(sd)
    head.eval()
    toks = make_token_inputs(caches["train"], masks["train"])
    feats = []
    with torch.no_grad():
        for s in range(0, len(caches["train"]["y"]), 128):
            tt = {k: v[s : s + 128].float() for k, v in toks.items()}
            f, _ = head.readout.forward_with_attention(tt, tt["patch_mask"].bool())
            feats.append(f.float().numpy())
    X = np.concatenate(feats)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    y = np.asarray(caches["train"]["y"])
    cams = np.asarray(caches["train"]["monitor_ids"]).astype(str)
    rng = np.random.default_rng(42)

    def _sample(mask_fn: Any, k: int = 3000) -> np.ndarray:
        vals = []
        for _ in range(k):
            i = int(rng.integers(0, len(y)))
            j = int(rng.integers(0, len(y)))
            if i == j or not mask_fn(i, j):
                continue
            vals.append(float(1.0 - X[i] @ X[j]))
        return np.asarray(vals) if vals else np.asarray([0.0])

    out = {
        "same_class_cross_camera_cosine": round(
            float(_sample(lambda i, j: y[i] == y[j] and cams[i] != cams[j]).mean()), 4
        ),
        "same_camera_cross_class_cosine": round(
            float(_sample(lambda i, j: y[i] != y[j] and cams[i] == cams[j]).mean()), 4
        ),
        "same_camera_same_class_cosine": round(
            float(_sample(lambda i, j: y[i] == y[j] and cams[i] == cams[j]).mean()), 4
        ),
        "cross_camera_cross_class_cosine": round(
            float(_sample(lambda i, j: y[i] != y[j] and cams[i] != cams[j]).mean()), 4
        ),
        "per_class_feature_variance_mean": {
            c: round(float(X[y == k].var(axis=0).mean()), 5) for k, c in enumerate(CLASSES)
        },
    }
    return out


# --------------------------------------------------------------------- D variants


def _weights_d2(y: np.ndarray, cams: np.ndarray) -> np.ndarray:
    cc = Counter(zip(cams.tolist(), y.tolist(), strict=False))
    w = np.asarray([1.0 / cc[(cams[i], int(y[i]))] for i in range(len(y))], dtype=np.float64)
    return w / w.mean()


def _weights_d3(cams: np.ndarray) -> np.ndarray:
    cc = Counter(cams.tolist())
    w = np.asarray([1.0 / cc[str(c)] for c in cams], dtype=np.float64)
    return w / w.mean()


def _supcon_loss(
    z: torch.Tensor, y: torch.Tensor, cam: torch.Tensor, temp: float = 0.1
) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & (cam[:, None] != cam[None, :]) & (~eye)
    valid = pos.any(dim=1)
    if not bool(valid.any()):
        return torch.zeros((), dtype=z.dtype)
    sim_den = sim.masked_fill(eye, -1.0e9).logsumexp(dim=1)
    sim_pos = sim.masked_fill(~pos, -1.0e9).logsumexp(dim=1)
    return -(sim_pos[valid] - sim_den[valid]).mean()


def _train_d(
    variant: str,
    caches: dict[str, Any],
    masks: dict[str, np.ndarray],
    *,
    seed: int,
    device: str,
    epochs: int = 40,
) -> dict[str, Any]:
    meta = caches["train"]["meta"]
    seed_everything(seed)
    embed_dim = int(meta["embed_dim"])
    head = TokenHeadV32(
        "ml_patch_attn",
        embed_dim=embed_dim,
        num_layers=len(meta["layers_1based"]),
        hidden=512,
        dropout=0.2,
    ).to(device)
    proj = torch.nn.Linear(embed_dim, 128).to(device) if variant == "D4" else None
    params: list[torch.nn.Parameter] = list(head.parameters()) + (
        list(proj.parameters()) if proj is not None else []
    )
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = make_token_inputs(caches["train"], masks["train"])
    va = make_token_inputs(caches["val"], masks["val"])
    te = make_token_inputs(caches["test"], masks["test"])
    ytr = np.asarray(caches["train"]["y"], dtype=np.int64)
    yva = np.asarray(caches["val"]["y"], dtype=np.int64)
    cams_tr = [str(c) for c in np.asarray(caches["train"]["monitor_ids"]).tolist()]
    cam2id = {c: i for i, c in enumerate(sorted(set(cams_tr)))}
    cam_int = torch.tensor([cam2id[c] for c in cams_tr], dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)

    w_np: np.ndarray | None = None
    q_group: dict[str, float] = {}
    if variant == "D2":
        w_np = _weights_d2(ytr, np.asarray(cams_tr))
    elif variant == "D3":
        w_np = _weights_d3(np.asarray(cams_tr))
    elif variant == "D5":
        cnt = Counter(cams_tr)
        keep = {c for c, v in cnt.items() if v >= 5}
        q_group = {c: (1.0 / len(keep) if c in keep else 0.0) for c in cnt}
    best = (-1.0, -1, None)
    bad = 0
    for epoch in range(epochs):
        head.train()
        if variant in ("D2", "D3") and w_np is not None:
            idx = torch.multinomial(
                torch.from_numpy(w_np).double(),
                num_samples=len(ytr),
                replacement=True,
                generator=gen,
            )
        else:
            idx = torch.randperm(len(ytr), generator=gen)
        if variant == "D5":
            per_sample_w = np.asarray(
                [
                    q_group.get(cams_tr[i], 0.0) / max(Counter(cams_tr)[cams_tr[i]], 1)
                    for i in range(len(ytr))
                ],
                dtype=np.float32,
            )
            sw = torch.from_numpy(per_sample_w).to(device)
        for s in range(0, len(idx), 64):
            b = idx[s : s + 64]
            bi = b.numpy()
            tt = {k: v[b].to(device).float() for k, v in tr.items()}
            feat, _ = head.readout.forward_with_attention(tt, tt["patch_mask"].bool())
            logits = head.head(feat)
            yb = torch.from_numpy(ytr[bi]).to(device)
            ce = F.cross_entropy(logits, yb, reduction="none")
            loss_t = (ce * sw[b]).mean() if variant == "D5" else ce.mean()
            if variant == "D4" and proj is not None:
                loss_t = loss_t + 0.1 * _supcon_loss(proj(feat), yb, cam_int[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss_t.backward()
            opt.step()
        sched.step()
        if variant == "D5":
            # GroupDRO: 用本 epoch 每组的平均 CE 更新 group 权重 q_g
            with torch.no_grad():
                head.eval()
                gsum: dict[str, float] = defaultdict(float)
                gcnt: dict[str, int] = defaultdict(int)
                for s in range(0, len(ytr), 256):
                    bb = torch.arange(s, min(s + 256, len(ytr)))
                    tt = {k: v[bb].to(device).float() for k, v in tr.items()}
                    lg = head(tt).float()
                    lss = (
                        F.cross_entropy(
                            lg, torch.from_numpy(ytr[bb.numpy()]).to(device), reduction="none"
                        )
                        .cpu()
                        .numpy()
                    )
                    for k, i in enumerate(bb.numpy()):
                        c = cams_tr[i]
                        gsum[c] += float(lss[k])
                        gcnt[c] += 1
                for c in q_group:
                    if gcnt.get(c, 0) > 0 and c in {
                        cc for cc, vv in Counter(cams_tr).items() if vv >= 5
                    }:
                        q_group[c] = q_group[c] * float(np.exp(0.2 * gsum[c] / gcnt[c]))
                z = sum(q_group.values()) or 1.0
                q_group = {c: v / z for c, v in q_group.items()}
        # validation
        head.eval()
        lgv = []
        with torch.no_grad():
            for s in range(0, len(yva), 256):
                bb = torch.arange(s, min(s + 256, len(yva)))
                tt = {k: v[bb].to(device).float() for k, v in va.items()}
                lgv.append(head(tt).float().cpu().numpy())
        lgv = np.concatenate(lgv)
        f1 = macro_f1(lgv.argmax(1), yva, 4)
        if f1 > best[0] + 1e-6:
            best = (f1, epoch, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
            bad = 0
        else:
            bad += 1
        if bad >= 8:
            break
    if best[2] is not None:
        head.load_state_dict(best[2])
    head.eval()
    lg = []
    with torch.no_grad():
        for s in range(0, len(caches["test"]["y"]), 256):
            bb = torch.arange(s, min(s + 256, len(caches["test"]["y"])))
            tt = {k: v[bb].to(device).float() for k, v in te.items()}
            lg.append(head(tt).float().cpu().numpy())
    lg = np.concatenate(lg)
    ev = evaluate_v32(lg, caches["test"], boot=1000, seed=seed)
    ev.update(
        {
            "seed": seed,
            "variant": variant,
            "best_epoch": best[1],
            "best_val_macro_f1": round(float(best[0]), 4),
        }
    )
    return {"ev": ev, "logits": lg}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--skip-d", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(v) for v in args.seeds.split(",")]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    from grid_ice_vision.data.manifest import load_manifest

    recs = [
        r.model_dump()
        for r in load_manifest(PROJ / "data" / "manifests" / "scut_ice_type_v1.jsonl")
    ]
    recs = [
        r
        for r in recs
        if not bool(r["labels"].get("noise_candidate", False))
        and str(r["labels"].get("ice_type")) in CLASSES
    ]
    cov_rows, cov_sum = _coverage(recs)
    with (REPORT_DIR / "ice_type_v32_domain_camera_class_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0]))
        w.writeheader()
        w.writerows(cov_rows)

    pcs_rows, pcs_sum = _per_seed_camera_metrics()
    dist = _distance_stats()
    print("[P7] coverage:", json.dumps(cov_sum, ensure_ascii=False)[:400])
    print("[P7] per-seed camera:", json.dumps(pcs_sum, ensure_ascii=False)[:300])

    out: dict[str, Any] = {
        "coverage_summary": cov_sum,
        "per_seed_camera_summary": pcs_sum,
        "distance_stats": dist,
        "d_variants": {},
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    caches = load_view("monitor_holdout", "R1", 224)
    masks = load_masks("monitor_holdout", "R1", 224)

    if not args.skip_d:
        for variant in ("D2", "D3", "D4", "D5"):
            if variant in out["d_variants"] and len(
                out["d_variants"][variant].get("seeds", [])
            ) == len(seeds):
                continue
            per = []
            for seed in seeds:
                r = _train_d(variant, caches, masks, seed=seed, device=args.device)
                ev = r["ev"]
                per.append(
                    {
                        "seed": seed,
                        "macro_f1": ev["macro_f1"],
                        "accuracy": ev["accuracy"],
                        "balanced_accuracy": ev["balanced_accuracy"],
                    }
                )
                np.savez(
                    PRED_DIR / f"domain_{variant}_seed{seed}.npz",
                    logits=r["logits"].astype(np.float32),
                    y=np.asarray(caches["test"]["y"]),
                    image_ids=np.asarray(caches["test"]["image_ids"]).astype(str),
                )
                print(f"[P7] {variant} seed={seed} macro_f1={ev['macro_f1']}", flush=True)
            out["d_variants"][variant] = {
                "seeds": per,
                "summary": seed_summary([s["macro_f1"] for s in per]),
            }
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # D1 baseline from P2 M0
    p2 = json.loads((REPORT_DIR / "ice_type_v32_patch_readout.json").read_text(encoding="utf-8"))
    m0 = p2["readouts"]["ml_patch_attn"]
    out["d_variants"]["D1"] = {
        "seeds": [
            {
                "seed": s["seed"],
                "macro_f1": s["macro_f1"],
                "accuracy": s.get("accuracy"),
                "balanced_accuracy": s.get("balanced_accuracy"),
            }
            for s in m0["seeds"]
        ],
        "summary": seed_summary([s["macro_f1"] for s in m0["seeds"]]),
        "note": "D1 = 标准随机训练（P2 M0）",
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 长表 CSV
    rows: list[dict[str, Any]] = []
    for r in cov_rows:
        rows.append(
            {
                "study": "camera_class_matrix",
                "seed": "",
                "camera": r["camera"],
                "metric": "n",
                "value": r["n"],
            }
        )
    for k, v in cov_sum.items():
        if isinstance(v, (int, float)):
            rows.append(
                {"study": "coverage_summary", "seed": "", "camera": "", "metric": k, "value": v}
            )
    for r in pcs_rows:
        rows.append(
            {
                "study": "per_camera_seed",
                "seed": r["seed"],
                "camera": r["camera"],
                "metric": "macro_f1",
                "value": r["macro_f1"],
            }
        )
    for k, v in dist.items():
        if isinstance(v, (int, float)):
            rows.append({"study": "distance", "seed": "", "camera": "", "metric": k, "value": v})
    for vid, item in out["d_variants"].items():
        for s in item["seeds"]:
            rows.append(
                {
                    "study": "d_variant",
                    "seed": s["seed"],
                    "camera": "",
                    "metric": f"{vid}_macro_f1",
                    "value": s["macro_f1"],
                }
            )
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["study", "seed", "camera", "metric", "value"])
        w.writeheader()
        w.writerows(rows)
    print("[P7] wrote", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
