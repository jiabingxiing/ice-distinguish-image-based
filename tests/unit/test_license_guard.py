"""寻优期依赖边界审计（v2.1 §1.4 / §4.2）。

v2.1 算法性能寻优阶段已放开 `ultralytics` 使用限制，但保留审计守卫：
1. 自建无 AGPL 备选链（`GFLHead` 与 `UNetLite`）必须持续完整存在，便于后期剥离交付；
2. 仅允许在已登记的后端与预标注/寻优脚本中导入 `ultralytics`，确保依赖范围可审计；
3. `pyproject.toml` 显式声明 `ultralytics` 依赖。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
ALLOWED_ULTRALYTICS = {
    (ROOT / "scripts" / "prelabel.py").resolve(),
    (ROOT / "scripts" / "prelabel_scut.py").resolve(),
    (ROOT / "scripts" / "train_yolo.py").resolve(),
    (ROOT / "scripts" / "run_ablation_v21.py").resolve(),
    (SRC / "grid_ice_vision" / "features" / "detection" / "yolo_backend.py").resolve(),
    (SRC / "grid_ice_vision" / "features" / "ice" / "yolo_seg_backend.py").resolve(),
}
PATTERN = re.compile(r"^\s*(?:import|from)\s+ultralytics", re.MULTILINE)


def test_ultralytics_only_in_audited_modules() -> None:
    offenders = []
    for p in ROOT.rglob("*.py"):
        # 迁移期的旧环境备份（.venv.windows-backup 等）同样是第三方站点包，必须跳过
        if any(part.startswith(".venv") or part == "build" for part in p.parts):
            continue
        if p.resolve() in ALLOWED_ULTRALYTICS:
            continue
        if PATTERN.search(p.read_text("utf-8", errors="ignore")):
            offenders.append(str(p.relative_to(ROOT)))
    assert not offenders, f"未登记模块导入了 ultralytics（需审计登记）: {offenders}"


def test_ultralytics_declared_in_pyproject() -> None:
    text = (ROOT / "pyproject.toml").read_text("utf-8").lower()
    assert "ultralytics" in text, "v2.1 寻优阶段 pyproject.toml 应声明 ultralytics"


def test_self_built_agpl_free_alternatives_preserved() -> None:
    """自建 GFLHead 与 UNetLite-CASP 备选链路必须完整保留。"""
    det_text = (SRC / "grid_ice_vision" / "features" / "detection" / "model.py").read_text("utf-8")
    assert "class GFLHead" in det_text
    assert "build_backbone" in det_text

    seg_text = (SRC / "grid_ice_vision" / "features" / "ice" / "model.py").read_text("utf-8")
    assert "class UNetLite" in seg_text
    assert "use_casp" in seg_text
