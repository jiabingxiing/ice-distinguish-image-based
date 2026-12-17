"""清单抽样（纯函数，无文件 I/O）。"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from grid_ice_vision.data.manifest import ManifestRecord


def stratified_select_test(
    records: list[ManifestRecord],
    n_target: int = 300,
    seed: int = 42,
    splits: tuple[str, ...] = ("test",),
) -> list[ManifestRecord]:
    """按 ice_type × camera_id 分层抽样（去重噪图后优先覆盖更多终端）。

    `splits` 默认只取 `test`，保持 v2.1 起的既有行为；SAM 预标注需要覆盖 train 时
    由调用方显式传入，避免为「扩到训练集」改动这篇纯函数之外的任何默认语义。
    """
    pool = [r for r in records if r.split in splits and not r.labels.get("noise_candidate")]
    if len({r.image_id for r in pool}) != len(pool):
        raise ValueError(f"{'/'.join(splits)} 抽样池存在重复 image_id，请先修正清单")
    if not pool:
        raise ValueError(f"{'/'.join(splits)} 抽样池为空：清单里没有该 split 的可用记录")
    if len(pool) <= n_target:
        return pool

    by_type: dict[str, list[ManifestRecord]] = defaultdict(list)
    for r in pool:
        by_type[str(r.labels.get("ice_type", "unknown"))].append(r)

    rng = np.random.default_rng(seed)
    counts = {itype: len(items) for itype, items in by_type.items()}
    quotas = {itype: n_target * count // len(pool) for itype, count in counts.items()}
    # 最大余数法补足配额，避免逐类取整后截断靠后类别
    remainder_order = sorted(
        by_type,
        key=lambda itype: (-(n_target * counts[itype] % len(pool)), itype),
    )
    for itype in remainder_order[: n_target - sum(quotas.values())]:
        quotas[itype] += 1

    selected: list[ManifestRecord] = []
    selected_ids: set[str] = set()

    def take(item: ManifestRecord) -> None:
        if item.image_id not in selected_ids:
            selected.append(item)
            selected_ids.add(item.image_id)

    # 按各冰种配额轮询不同 monitor_id，确保终端多样性
    for _itype, items in sorted(by_type.items()):
        quota = quotas[_itype]
        by_mon: dict[str, list[ManifestRecord]] = defaultdict(list)
        for item in items:
            by_mon[item.camera_id].append(item)
        mon_keys = list(by_mon.keys())
        rng.shuffle(mon_keys)
        for mk in mon_keys:
            rng.shuffle(by_mon[mk])
        picked = 0
        idx = 0
        while picked < quota and any(by_mon.values()):
            mk = mon_keys[idx % len(mon_keys)]
            idx += 1
            if by_mon[mk]:
                take(by_mon[mk].pop())
                picked += 1

    # 补足阶段仍受冰型配额约束；先按随机顺序轮询，再按类别顺序兜底
    remaining = n_target - len(selected)
    random_pool = pool.copy()
    rng.shuffle(random_pool)
    for item in random_pool:
        if remaining == 0:
            break
        if item.image_id in selected_ids:
            continue
        itype = str(item.labels.get("ice_type", "unknown"))
        used = sum(
            r.image_id in selected_ids and r.labels.get("ice_type") == itype for r in selected
        )
        if used >= quotas[itype]:
            continue
        take(item)
        remaining -= 1
    if remaining:
        counts = Counter(str(r.labels.get("ice_type", "unknown")) for r in selected)
        for itype in sorted(by_type, key=lambda name: quotas[name] - counts[name], reverse=True):
            if remaining == 0:
                break
            needed = min(quotas[itype] - counts[itype], remaining)
            for item in by_type[itype]:
                if needed == 0:
                    break
                if item.image_id in selected_ids:
                    continue
                take(item)
                needed -= 1
                remaining -= 1
    return sorted(selected, key=lambda r: (r.camera_id, r.image_id))
