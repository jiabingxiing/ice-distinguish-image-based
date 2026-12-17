"""CPU 评估覆冰分类模型集成，只消费各成员已保存的 logits NPZ。

示例::

    python scripts/evaluate_ice_classifier_ensemble_gpu.py \
        --model-dirs artifacts/model_a artifacts/model_b --split val \
        --tune-class-biases
    python scripts/evaluate_ice_classifier_ensemble_gpu.py \
        --model-dirs artifacts/model_a artifacts/model_b --split test \
        --use-class-biases

val 会优化并写出报告同目录的 ``ensemble_class_biases.json``；test 必须显式
使用该文件。``--device`` 仅为兼容单模型评估命令保留，本脚本不加载模型或图像。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid_ice_vision.common import paths

BIAS_FILENAME = "ensemble_class_biases.json"
BIAS_CANDIDATES = np.linspace(-0.5, 0.5, 21)
BIAS_ROUNDS = 3


@dataclass(frozen=True)
class ModelMetadata:
    """成员之间必须完全一致的训练元数据。"""

    target: str
    classes: tuple[str, ...]
    protocol: str
    manifest_sha256: str


@dataclass(frozen=True)
class LogitsMember:
    """一个成员在某个 split 上的原始 logits。"""

    model_dir: Path
    image_ids: np.ndarray
    labels: np.ndarray
    logits: np.ndarray


def _atomic_json(path: Path, data: Any) -> None:
    """先写同目录临时文件再替换，避免读者看到半份 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (paths.PROJ / path).resolve()


def _display_path(path: Path) -> str:
    try:
        return paths.rel_posix(path)
    except ValueError:
        # 单测或外部模型目录可能位于项目外；报告仍应能明确记录其位置。
        return str(path)


def load_model_metadata(model_dir: Path) -> ModelMetadata:
    """读取并校验单个成员的 model_config.yaml。"""

    config_path = model_dir / "model_config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} 根节点必须是 mapping")
    required = ("target", "classes", "protocol", "manifest_sha256")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"{config_path} 缺少字段: {', '.join(missing)}")

    classes_raw = raw["classes"]
    if not isinstance(classes_raw, list) or len(classes_raw) < 2:
        raise ValueError(f"{config_path} 的 classes 必须是非空列表")
    if any(not isinstance(name, str) or not name for name in classes_raw):
        raise ValueError(f"{config_path} 的 classes 必须全部为非空字符串")
    classes = tuple(classes_raw)
    if len(set(classes)) != len(classes):
        raise ValueError(f"{config_path} 的 classes 包含重复类别")

    values: dict[str, str] = {}
    for key in ("target", "protocol", "manifest_sha256"):
        value = raw[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{config_path} 的 {key} 必须是非空字符串")
        values[key] = value
    return ModelMetadata(classes=classes, **values)


def validate_model_metadata(
    model_dirs: Sequence[Path], metadata: Sequence[ModelMetadata]
) -> ModelMetadata:
    """拒绝来自不同目标、词表、协议或 manifest 的成员。"""

    if len(model_dirs) != len(metadata) or not metadata:
        raise ValueError("模型目录与元数据数量不一致")
    reference = metadata[0]
    for model_dir, member in zip(model_dirs, metadata, strict=True):
        for field in ("target", "classes", "protocol", "manifest_sha256"):
            if getattr(member, field) != getattr(reference, field):
                raise ValueError(f"{model_dir}/model_config.yaml 的 {field} 与首个成员不一致")
    return reference


def _ensure_unique_ids(image_ids: np.ndarray, source: Path) -> None:
    if len(set(image_ids.tolist())) != len(image_ids):
        raise ValueError(f"{source} 的 image_id 存在重复")


def load_member_logits(
    model_dir: Path, *, protocol: str, split: str, n_classes: int
) -> LogitsMember:
    """读取一个成员的 logits NPZ，并检查字段、形状、类型和取值范围。"""

    logits_path = model_dir / f"logits_{protocol}_{split}.npz"
    with np.load(logits_path, allow_pickle=False) as data:
        required = {"image_ids", "labels", "logits"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"{logits_path} 缺少字段: {', '.join(missing)}")
        image_ids = np.asarray(data["image_ids"])
        labels = np.asarray(data["labels"])
        logits = np.asarray(data["logits"])

    if image_ids.ndim != 1:
        raise ValueError(f"{logits_path} 的 image_ids 必须是一维数组")
    if image_ids.dtype.kind == "S":
        image_ids = np.char.decode(image_ids, "utf-8")
    elif image_ids.dtype.kind != "U":
        raise ValueError(f"{logits_path} 的 image_ids 必须是字符串数组")
    image_ids = image_ids.astype(str, copy=False)
    if len(image_ids) == 0 or np.any(image_ids == ""):
        raise ValueError(f"{logits_path} 的 image_ids 不能为空")
    _ensure_unique_ids(image_ids, logits_path)

    if labels.ndim != 1 or len(labels) != len(image_ids):
        raise ValueError(f"{logits_path} 的 labels 必须与 image_ids 一一对应")
    if labels.dtype != np.dtype(np.int64):
        raise ValueError(f"{logits_path} 的 labels 必须是 int64")
    if logits.ndim != 2 or logits.shape != (len(image_ids), n_classes):
        raise ValueError(f"{logits_path} 的 logits 形状必须是 N×{n_classes}")
    if logits.dtype != np.dtype(np.float32):
        raise ValueError(f"{logits_path} 的 logits 必须是 float32")
    if not np.isfinite(logits).all():
        raise ValueError(f"{logits_path} 的 logits 包含 NaN 或无穷值")
    if np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError(f"{logits_path} 的 labels 超出类别范围")

    return LogitsMember(
        model_dir=model_dir,
        image_ids=image_ids,
        labels=labels,
        logits=logits,
    )


def load_ensemble_members(
    model_dirs: Sequence[Path], *, split: str
) -> tuple[ModelMetadata, list[LogitsMember]]:
    """读取所有成员，并在任何概率平均之前验证元数据一致性。"""

    if len(model_dirs) < 2:
        raise ValueError("至少需要两个模型目录")
    if split not in {"val", "test"}:
        raise ValueError("split 必须是 val 或 test")
    metadata = [load_model_metadata(model_dir) for model_dir in model_dirs]
    reference = validate_model_metadata(model_dirs, metadata)
    members = [
        load_member_logits(
            model_dir,
            protocol=reference.protocol,
            split=split,
            n_classes=len(reference.classes),
        )
        for model_dir in model_dirs
    ]
    return reference, members


def align_members(
    members: Sequence[LogitsMember],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """以首个成员为基准按 image_id 对齐，拒绝缺失、多余、重复和标签冲突。"""

    if not members:
        raise ValueError("成员列表不能为空")
    reference = members[0]
    expected_ids = set(reference.image_ids.tolist())
    aligned: list[np.ndarray] = [reference.logits]
    for member in members:
        _ensure_unique_ids(member.image_ids, member.model_dir)
        actual_ids = set(member.image_ids.tolist())
        missing = sorted(expected_ids.difference(actual_ids))
        extra = sorted(actual_ids.difference(expected_ids))
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"缺失={missing}")
            if extra:
                details.append(f"多余={extra}")
            raise ValueError(
                f"{member.model_dir} 的 image_id 与首个成员不一致（{'；'.join(details)}）"
            )
        if member is reference:
            continue
        index_by_id = {image_id: idx for idx, image_id in enumerate(member.image_ids.tolist())}
        order = np.asarray([index_by_id[image_id] for image_id in reference.image_ids.tolist()])
        if not np.array_equal(member.labels[order], reference.labels):
            raise ValueError(f"{member.model_dir} 的 labels 与首个成员标签不一致")
        aligned.append(member.logits[order])
    return reference.image_ids, reference.labels, aligned


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("logits 必须是非空的 N×C 矩阵")
    if not np.isfinite(values).all():
        raise ValueError("logits 包含 NaN 或无穷值")
    shifted = values - values.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def average_probabilities(member_logits: Sequence[np.ndarray]) -> np.ndarray:
    """逐成员 softmax 后，按样本返回等权平均概率。"""

    if not member_logits:
        raise ValueError("成员 logits 不能为空")
    log_probs = [_log_softmax(member) for member in member_logits]
    shape = log_probs[0].shape
    if any(member.shape != shape for member in log_probs[1:]):
        raise ValueError("所有成员的 logits 形状必须一致")
    return np.exp(np.stack(log_probs)).mean(axis=0)


def ensemble_logits(member_logits: Sequence[np.ndarray]) -> np.ndarray:
    """返回 ``log(mean(softmax(member_logits)))``。

    使用 log-space 的等价稳定实现，避免极大 logit 差值导致概率下溢后再取 log。
    """

    if not member_logits:
        raise ValueError("成员 logits 不能为空")
    log_probs = [_log_softmax(member) for member in member_logits]
    shape = log_probs[0].shape
    if any(member.shape != shape for member in log_probs[1:]):
        raise ValueError("所有成员的 logits 形状必须一致")
    return np.logaddexp.reduce(np.stack(log_probs), axis=0) - np.log(len(log_probs))


def tune_class_biases(logits: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """复用单模型评估的 3 轮逐类坐标下降，目标为 Macro-F1。"""

    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 2 or values.shape[1] != n_classes or len(targets) != len(values):
        raise ValueError("logits 与 labels 形状不一致")
    biases = np.zeros(n_classes, dtype=np.float64)
    for _ in range(BIAS_ROUNDS):
        for class_idx in range(n_classes):
            best_score = -1.0
            best_bias = float(biases[class_idx])
            for candidate in BIAS_CANDIDATES:
                trial = biases.copy()
                trial[class_idx] = float(candidate)
                score = float(
                    f1_score(
                        targets,
                        (values + trial).argmax(axis=1),
                        average="macro",
                        zero_division=0,
                    )
                )
                if score > best_score:
                    best_score = score
                    best_bias = float(candidate)
            biases[class_idx] = best_bias
    return biases


def load_class_biases(path: Path, metadata: ModelMetadata) -> np.ndarray:
    """读取 val 偏置，并确认其目标、词表、协议和 manifest 均匹配。"""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} 根节点必须是 JSON object")
    if raw.get("split") != "val":
        raise ValueError(f"{path} 不是 val 偏置文件")
    expected = {
        "target": metadata.target,
        "classes": list(metadata.classes),
        "protocol": metadata.protocol,
        "manifest_sha256": metadata.manifest_sha256,
    }
    for field, value in expected.items():
        if raw.get(field) != value:
            raise ValueError(f"{path} 的 {field} 与当前集成不一致")
    biases_raw = raw.get("biases")
    if not isinstance(biases_raw, list) or len(biases_raw) != len(metadata.classes):
        raise ValueError(f"{path} 的 biases 长度必须为 {len(metadata.classes)}")
    try:
        biases = np.asarray(biases_raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} 的 biases 必须是数值列表") from exc
    if biases.shape != (len(metadata.classes),) or not np.isfinite(biases).all():
        raise ValueError(f"{path} 的 biases 必须为有限数值列表")
    return biases


def _bias_payload(
    biases: np.ndarray, metadata: ModelMetadata, *, n_samples: int, val_macro_f1: float
) -> dict[str, Any]:
    return {
        "biases": biases.tolist(),
        "target": metadata.target,
        "classes": list(metadata.classes),
        "protocol": metadata.protocol,
        "manifest_sha256": metadata.manifest_sha256,
        "split": "val",
        "n_samples": n_samples,
        "val_macro_f1": val_macro_f1,
    }


def build_report(
    *,
    metadata: ModelMetadata,
    model_dirs: Sequence[Path],
    logits_paths: Sequence[Path],
    split: str,
    labels: np.ndarray,
    predictions: np.ndarray,
    biases: np.ndarray,
    bias_path: Path,
    bias_source: str,
) -> dict[str, Any]:
    """计算固定词表指标，保证即使某类缺席也保留完整混淆矩阵。"""

    classes = metadata.classes
    cm = confusion_matrix(labels, predictions, labels=list(range(len(classes))))
    return {
        "target": metadata.target,
        "classes": list(classes),
        "protocol": metadata.protocol,
        "manifest_sha256": metadata.manifest_sha256,
        "split": split,
        "n_samples": len(labels),
        "n_members": len(model_dirs),
        "model_dirs": [_display_path(model_dir) for model_dir in model_dirs],
        "logits_files": [_display_path(path) for path in logits_paths],
        "class_biases": biases.tolist(),
        "class_biases_path": _display_path(bias_path),
        "class_biases_source": bias_source,
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "per_class": {
            name: {
                "precision": float(cm[idx, idx] / max(cm[:, idx].sum(), 1)),
                "recall": float(cm[idx, idx] / max(cm[idx, :].sum(), 1)),
                "f1": float(2 * cm[idx, idx] / max(cm[idx, :].sum() + cm[:, idx].sum(), 1)),
                "support": int(cm[idx, :].sum()),
            }
            for idx, name in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPU 评估覆冰分类模型集成（仅消费 logits NPZ）")
    parser.add_argument(
        "--config",
        default="configs/train/ice_classifier_gpu.yaml",
        help="为与训练/单模型评估命令兼容保留；集成元数据以 model_config.yaml 为准",
    )
    parser.add_argument("--model-dirs", nargs="+", required=True, help="至少两个模型目录")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--device", default="cuda", help="兼容参数；本脚本始终在 CPU 上计算")
    parser.add_argument("--out", default=None, help="输出 JSON 路径")
    parser.add_argument(
        "--tune-class-biases",
        action="store_true",
        help="显式声明 val 偏置优化；val 默认执行并写出 ensemble_class_biases.json",
    )
    parser.add_argument(
        "--use-class-biases",
        action="store_true",
        help="test 必填：读取报告同目录的 ensemble_class_biases.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if len(args.model_dirs) < 2:
        parser.error("--model-dirs 至少需要两个模型目录")
    if args.split == "test" and args.tune_class_biases:
        raise ValueError("--tune-class-biases 只能在 val 上使用")
    if args.split == "val" and args.use_class_biases:
        raise ValueError("--use-class-biases 只能在 test 上使用")
    if args.split == "test" and not args.use_class_biases:
        raise ValueError("test 必须提供 --use-class-biases，禁止无偏置评估或隐式调参")

    model_dirs = [_resolve_path(model_dir) for model_dir in args.model_dirs]
    metadata, members = load_ensemble_members(model_dirs, split=args.split)
    _, labels, aligned_logits = align_members(members)
    logits = ensemble_logits(aligned_logits)

    out_path = (
        _resolve_path(args.out)
        if args.out
        else paths.PROJ
        / "artifacts"
        / "reports"
        / f"ice_type_ensemble_{metadata.protocol}_{args.split}.json"
    )
    bias_path = out_path.parent / BIAS_FILENAME
    biases = np.zeros(len(metadata.classes), dtype=np.float64)
    bias_source = "zero"
    if args.split == "val":
        biases = tune_class_biases(logits, labels, len(metadata.classes))
        predictions = (logits + biases).argmax(axis=1)
        val_macro_f1 = float(f1_score(labels, predictions, average="macro", zero_division=0))
        _atomic_json(
            bias_path,
            _bias_payload(biases, metadata, n_samples=len(labels), val_macro_f1=val_macro_f1),
        )
        bias_source = "val_tuned"
    else:
        biases = load_class_biases(bias_path, metadata)
        bias_source = "val_file"

    predictions = (logits + biases).argmax(axis=1)
    logits_paths = [
        model_dir / f"logits_{metadata.protocol}_{args.split}.npz" for model_dir in model_dirs
    ]
    report = build_report(
        metadata=metadata,
        model_dirs=model_dirs,
        logits_paths=logits_paths,
        split=args.split,
        labels=labels,
        predictions=predictions,
        biases=biases,
        bias_path=bias_path,
        bias_source=bias_source,
    )
    _atomic_json(out_path, report)
    print(
        f"[ensemble] {metadata.target} {metadata.protocol}/{args.split} "
        f"n={len(labels)} members={len(members)} Macro-F1={report['macro_f1']:.4f} "
        f"BAcc={report['balanced_accuracy']:.4f} Acc={report['accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
