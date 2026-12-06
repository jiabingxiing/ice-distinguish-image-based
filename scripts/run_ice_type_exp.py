"""跑一个覆冰类型实验（v2.2 M2 的统一入口）。

流程固定为五步，保证每个实验同口径：
  1. 在 Monitor 协议上训练；
  2. 评估 Monitor test；
  3. 用同一个模型评估 Temporal test（迁移口径）；
  4. 在 Temporal 协议上重新训练；
  5. 评估 Temporal test（时序训练口径）。

    uv run python scripts/run_ice_type_exp.py --id E1_cls \\
        --backbone vit_small_patch14_dinov2.lvd142m --pool cls --feature-tag vits14_cls

报告写到 `artifacts/reports/ice_type_exp_<ID>_<协议>.json`，协议后缀取
`monitor_holdout`、`temporal_transfer`、`temporal_holdout` 三种；另有一个只含汇总数字的
`ice_type_exp_<ID>_summary.json`。实验模型不改写 `artifacts/current_metrics.json`，
那个文件只跟踪当前产品模型。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJ = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJ / "configs/train/ice_type_cpu.yaml"
LOG_DIR = PROJ / "artifacts" / "logs"
REPORT_DIR = PROJ / "artifacts" / "reports"
MODEL_DIR = PROJ / "artifacts" / "ice_type" / "exp"
# (报告后缀, 训练用的协议, 模型目录后缀)
STEPS: tuple[tuple[str, str, str], ...] = (
    ("monitor_holdout", "monitor_holdout", ""),
    ("temporal_transfer", "temporal_holdout", ""),
    ("temporal_holdout", "temporal_holdout", "_temporal"),
)
METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "pr_auc_macro", "ece")


def _run(cmd: list[str], log_path: Path, *, threads: int = 8) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    with log_path.open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=PROJ, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        raise SystemExit(f"[exp] 步骤失败（退出码 {rc}），日志：{log_path}")


def _overrides(args: argparse.Namespace, protocol: str) -> list[str]:
    cmd: list[str] = []
    if args.backbone:
        cmd += ["--backbone", args.backbone]
    if args.pool:
        cmd += ["--pool", args.pool]
    if args.feature_tag:
        cmd += ["--feature-tag", args.feature_tag]
    if args.mask_mode:
        cmd += ["--mask-mode", args.mask_mode]
    if args.image_size:
        cmd += ["--image-size", str(args.image_size)]
    if args.classifier:
        cmd += ["--classifier", args.classifier]
    if args.drop_lowest:
        cmd += [
            "--drop-lowest",
            args.drop_lowest.format(protocol=protocol),
            "--drop-ratio",
            str(args.drop_ratio),
        ]
    return cmd


def _training_metrics(log_path: Path) -> dict[str, Any]:
    """从训练日志读顶层指标；旧日志没有该字段时返回空 dict。"""
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    start = text.find("\n{")
    if start < 0:
        return {}
    try:
        data = json.JSONDecoder().raw_decode(text[start + 1 :])[0]
    except (json.JSONDecodeError, IndexError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in ("val_macro_f1", "best_C", "dropped_train_rows") if k in data}


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    """只取汇总数字。切片里有客户单位名，不进汇总文件，也不打印。"""
    out = {key: report[key] for key in METRICS}
    out["n"] = report["n_samples"]
    agg = report["aggregation"]
    out["recall_per_class"] = agg["image"]["recall_per_class"]
    out["macro_f1_by_group"] = {
        k: agg[k]["macro_f1"] for k in ("terminal_day", "terminal_season", "cluster")
    }
    if "rejection" in report:
        rj = report["rejection"]
        out["reject_rate"] = rj["reject_rate"]
        out["accepted_macro_f1"] = rj["accepted_macro_f1"]
    return out


def _validate_id(exp_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", exp_id):
        raise ValueError("实验 ID 只能含字母、数字、下划线与连字符")


def _model_ready(path: Path) -> bool:
    return all(
        (path / name).exists()
        for name in ("model_config.yaml", "temperature.json", "reject_thresholds.json")
    ) and ((path / "classifier.joblib").exists() or (path / "best.pt").exists())


def _audit_train_count(csv_path: Path) -> int:
    """读取审计表的 train 行数；不读取真实数据之外的来源。"""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return sum(1 for row in csv.DictReader(f) if row["split"] == "train")


def _validate_reuse(
    model_dir: Path,
    args: argparse.Namespace,
    model_protocol: str,
    cfg: dict[str, Any] | None = None,
) -> None:
    base = cfg or {}
    data_cfg = base.get("data", {}) or {}
    model_defaults = base.get("model", {}) or {}
    classifier_cfg = base.get("classifier", {}) or {}
    mcfg = yaml.safe_load((model_dir / "model_config.yaml").read_text(encoding="utf-8")) or {}
    expected = {
        "backbone": args.backbone or str(model_defaults.get("backbone", "mobilenetv3_small_100")),
        "pool": args.pool or str(model_defaults.get("pool", "gap")),
        "feature_tag": args.feature_tag or str(data_cfg.get("feature_tag", "") or ""),
        "mask_mode": args.mask_mode or str(data_cfg.get("mask_mode", "none")),
        "image_size": int(args.image_size or data_cfg.get("image_size", 224)),
        "protocol": model_protocol,
        "classifier_type": args.classifier or str(classifier_cfg.get("type", "svm_rbf")),
    }
    for key, value in expected.items():
        if str(mcfg.get(key, "")) != str(value):
            raise ValueError(f"待复用模型的 {key} 与本次实验配置不一致")
    requested_drop = args.drop_lowest is not None
    stored_drop = bool(mcfg.get("drop_lowest", False))
    if requested_drop != stored_drop:
        raise ValueError("待复用模型的 drop_lowest 开关与本次实验配置不一致")
    if not requested_drop:
        return
    stored_ratio = float(mcfg.get("drop_ratio", -1.0))
    if stored_ratio != stored_ratio or stored_ratio in (float("inf"), float("-inf")):
        raise ValueError("待复用模型的 drop_ratio 不是有限数值")
    if stored_ratio != float(args.drop_ratio):
        raise ValueError("待复用模型的 drop_ratio 与本次实验配置不一致")
    stored_protocol = str(mcfg.get("drop_lowest_protocol", ""))
    if stored_protocol != model_protocol:
        raise ValueError("待复用模型的 drop_lowest 协议与本次实验配置不一致")
    stored_hash = str(mcfg.get("drop_lowest_csv_sha256", ""))
    if not stored_hash:
        raise ValueError("待复用模型缺少 drop_lowest_csv_sha256，不能验证噪声剔除配置")
    audit = Path(args.drop_lowest.format(protocol=model_protocol))
    if not audit.is_absolute():
        audit = PROJ / audit
    actual_hash = hashlib.sha256(audit.read_bytes()).hexdigest()
    if actual_hash != stored_hash:
        raise ValueError("待复用模型的 drop_lowest CSV 哈希与本次实验配置不一致")
    n_train = int(mcfg.get("n_train_rows_before_drop", -1))
    if n_train < 0 or _audit_train_count(audit) != n_train:
        raise ValueError("待复用模型的 drop_lowest 审计表行数与训练行数不一致")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按固定流程跑一个覆冰类型实验（两个协议、三种口径）")
    ap.add_argument("--id", required=True, help="实验 ID，如 E1_cls；用于模型目录与报告文件名")
    ap.add_argument("--backbone", default=None, help="覆盖 model.backbone")
    ap.add_argument("--pool", default=None, choices=["gap", "cls", "token_mean"])
    ap.add_argument("--feature-tag", default=None, help="特征缓存标签；换骨干时必填")
    ap.add_argument("--mask-mode", default=None, choices=["none", "roi_zero"])
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument(
        "--classifier", default=None, choices=["svm_linear", "svm_rbf", "logistic", "mlp"]
    )
    ap.add_argument(
        "--drop-lowest",
        default=None,
        metavar="CSV",
        help="标签噪声审计表，可含 {protocol} 占位符，如 label_noise_candidates_{protocol}.csv",
    )
    ap.add_argument("--drop-ratio", type=float, default=0.05)
    ap.add_argument("--skip-train", action="store_true", help="模型目录已存在时只做评估")
    args = ap.parse_args(argv)
    _validate_id(args.id)
    cfg = yaml.safe_load((CONFIG_PATH).read_text(encoding="utf-8"))
    threads = int((cfg.get("training", {}) or {}).get("cpu_threads", 8))
    if threads < 1:
        raise ValueError("training.cpu_threads 必须大于 0")

    results: dict[str, Any] = {
        "id": args.id,
        "config": {
            "backbone": args.backbone,
            "pool": args.pool,
            "feature_tag": args.feature_tag,
            "mask_mode": args.mask_mode,
            "image_size": args.image_size,
            "classifier": args.classifier,
            "drop_lowest": args.drop_lowest,
            "drop_ratio": args.drop_ratio if args.drop_lowest else None,
        },
        "protocols": {},
    }
    trained: set[Path] = set()
    for suffix, protocol, dir_suffix in STEPS:
        model_dir = MODEL_DIR / f"{args.id}{dir_suffix}"
        # 迁移口径与 Monitor 共用同一个模型目录，只训练一次
        if model_dir not in trained:
            if model_dir.exists():
                if not args.skip_train:
                    raise ValueError(
                        f"实验模型目录已存在：{model_dir}；复用请显式加 --skip-train"
                    )
                if not _model_ready(model_dir):
                    raise ValueError(f"待复用模型不完整：{model_dir}")
                model_protocol = "monitor_holdout" if suffix == "temporal_transfer" else protocol
                _validate_reuse(model_dir, args, model_protocol, cfg)
            else:
                cmd = [sys.executable, "scripts/train_ice_type.py", "--protocol", protocol]
                cmd += [*_overrides(args, protocol), "--out-dir", str(model_dir)]
                _run(cmd, LOG_DIR / f"exp_{args.id}_{suffix}_train.log", threads=threads)
                if not _model_ready(model_dir):
                    raise RuntimeError(f"训练未写出完整模型：{model_dir}")
            trained.add(model_dir)
        report_path = REPORT_DIR / f"ice_type_exp_{args.id}_{suffix}.json"
        cmd = [
            sys.executable,
            "scripts/evaluate_ice_type.py",
            "--protocol",
            protocol,
            "--split",
            "test",
            "--no-track",
            "--model-dir",
            str(model_dir),
            "--out",
            str(report_path),
        ]
        _run(
            cmd,
            LOG_DIR / f"exp_{args.id}_{suffix}_eval.log",
            threads=threads,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        entry = _summary(report)
        entry.update(_training_metrics(LOG_DIR / f"exp_{args.id}_{suffix}_train.log"))
        mcfg_path = model_dir / "model_config.yaml"
        if mcfg_path.exists():
            mcfg = yaml.safe_load(mcfg_path.read_text(encoding="utf-8")) or {}
            entry["val_macro_f1"] = mcfg.get("val_macro_f1")
            entry["best_C"] = mcfg.get("best_C")
            entry["dropped_train_rows"] = mcfg.get("dropped_train_rows", 0)
            entry["model_config"] = [
                line.strip() for line in mcfg_path.read_text(encoding="utf-8").splitlines()
            ]
        results["protocols"][suffix] = entry

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / f"ice_type_exp_{args.id}_summary.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[exp] {args.id}")
    for suffix in ("monitor_holdout", "temporal_transfer", "temporal_holdout"):
        e = results["protocols"][suffix]
        r = e["recall_per_class"]
        print(
            f"[exp] {suffix:<18} n={e['n']:>4} Macro-F1={e['macro_f1']:.4f} "
            f"BAcc={e['balanced_accuracy']:.4f} "
            f"Acc={e['accuracy']:.4f} 簇级={e['macro_f1_by_group']['cluster']:.4f} "
            f"召回 wet_snow={r[2]:.3f} mixed={r[3]:.3f}"
        )
    print(f"[exp] 汇总写出 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
