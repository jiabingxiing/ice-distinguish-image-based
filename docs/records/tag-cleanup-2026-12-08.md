---
doc_type: record
status: active
topic: tag-cleanup
canonical: false
scope: project
---
# 敏感标签清理记录（2026-12-08）

本文件记录 2026-12-08 删除本地标签 `archive/tmp-merged-2026-12-07` 的证据、验证与恢复窗口。
记录里**不复述客户单位名与局名**，以免清理记录本身成为新的泄露点。

## 1. 问题

标签 `archive/tmp-merged-2026-12-07`（annotated tag 对象 `42837b2`，指向提交 `ee09b32`）
由 2026-12-07 的 `tmp/merged` 临时快照分支打出，标签注释已写明「local only, do not push」。

2026-12-08 审计发现两件事：

1. **历史可达敏感内容**。标签历史里的 3 个提交（`33e4578`、`cd6f408`、`ee09b32`）跟踪
   `data/splits/scut_monitor_v2.jsonl` 与 `scut_temporal_v2.jsonl`。两文件每行 `site_id` 字段含客户单位与供电局名。
   标签 tip 的 2 份文档还含未脱敏局名（`docs/cpu_ice_type_baseline.md`、`docs/decisions/ADR-0004-ice-type-cpu-unfreeze.md`）。
2. **存在误推风险**。`git push --dry-run --tags origin` 预演会推送该标签；本机未配置 `push.followTags`，
   普通 `git push` 不带标签，但显式 `--tags` / `--follow-tags` 会把它推到公开远程。

## 2. 为什么 2026-11-27 的记录没抓到

`sensitive-branch-cleanup-2026-11-27.md` §7 的验证命令只查 ref 的 **tip 树**：

```bash
git for-each-ref --format='%(refname:short)' | \
  ForEach-Object { git ls-tree -r --name-only $_ -- data/splits }
```

`git ls-tree` 不看历史，旧提交里的同一文件查不出来，所以该命令对标签返回「无输出」，
而 `git log --full-history --name-only -- data/splits` 会列出 3 个提交。该命令已于 2026-12-08 修正（见该文件 §7）。

## 3. 删除前的内容保全证明

删除标签只删引用，不删对象。删除前先确认标签独有内容在别处有副本。

| 检查 | 方法 | 结果 |
|---|---|---|
| 标签独有对象 | `git rev-list --objects <tag>` 与 `git rev-list --objects main` 求差集 | 55 个：20 提交 + 6 blob + 29 tree |
| 独有的 blob | `git cat-file -t` 逐个判定 | 6 个：4 个是 `data/splits/*.jsonl` 旧版，2 个是未脱敏文档旧版 |
| 非敏感内容是否缺失 | 4 个 tip 独有路径的 blob 是否在 `main` 可达 | 全部 `reachable_from_main=True`，0 缺失 |
| 标签独有提交 | `git log main..<tag>` | 20 个；18 个与 `main` 同主题提交除 splits 外完全一致 |
| 2 个待人工复核的提交 | `ee09b32`、`6b00563` 与 `main` 对应提交 `git diff --name-only` | 只差 2 份文档（`cpu_ice_type_baseline.md`、`ADR-0004`），`main` 版本已脱敏 |
| 旧 SHA 能否从远程取回 | 临时 clone 后 `git fetch origin 6b00563` | **不能**：`upload-pack: not our ref`。本机对象是唯一副本 |
| 磁盘工作文件 | `data/splits/*.jsonl` | 保留不动（本地训练需要），由 `.gitignore` 覆盖 |

结论：删除标签不丢任何非敏感内容。4 个敏感 blob 与 2 份未脱敏文档旧版是**要清除的目标**，不是要保全的内容。

## 4. 执行

```bash
cd grid-ice-vision
git tag -d archive/tmp-merged-2026-12-07
# Deleted tag 'archive/tmp-merged-2026-12-07' (was 42837b2)
```

## 5. 删除后验证（全部实测通过）

| 检查 | 命令 | 结果 |
|---|---|---|
| 标签已消失 | `git show-ref --tags` | 无输出，退出码 1 |
| 标签数为 0 | `git tag -l` | 空 |
| 误推风险解除 | `git push --dry-run --tags origin` | `Everything up-to-date` |
| 6 个 ref 历史干净 | `git rev-list --objects <ref>` 查 `data/splits` | 全部 `clean`：`main`、`feat/dtl-icenet-casp-ellipse`、`feat/v2.2-baseline-ice-type`、`refs/original/refs/heads/master`、`origin/HEAD`、`origin/main` |
| 主干未变 | `git rev-parse main` / `origin/main` | 均为 `62700b67`，0 ahead / 0 behind |
| 工作区干净 | `git status --short` | 空 |
| 当前树无单位名 | `git grep` 9 个单位名（`main` 与 `origin/main`） | 无输出，退出码 1 |
| 磁盘工作文件未动 | `Get-ChildItem data/splits` | 2 个文件仍在，7,664,179 与 7,662,134 字节 |

> ⚠️ `git rev-parse <标签名>` 在标签不存在时**仍返回 0**（它把名字当 revision 表达式解析）。
> 判断标签是否消失要用 `git show-ref --tags` 或 `git tag -l`。

## 6. 恢复窗口与恢复方式

删除只删引用，对象仍在 `.git` 里，直到 `gc` 回收。

- **恢复窗口**：本机 `gc.pruneExpire`、`gc.reflogExpire`、`gc.reflogExpireUnreachable` 均未设置（走 Git 默认）。
  20 个标签独有提交目前仍被 reflog 引用（`HEAD`、`refs/heads/main` 的 reflog 各有 `ee09b32` 记录）。
  执行 `git gc --prune=now` 或 reflog 过期后，这些对象会被回收。
- **敏感内容不可恢复是有意为之**：4 个敏感 blob 与 2 份未脱敏文档旧版不需要恢复。
  划分索引由 `scripts/build_scut_manifest.py --seed 42 --with-sha` 确定性重建；文档以 `main` 的脱敏版本为准。
- **若确需恢复标签本身**（例如要复核当时的分支状态），在 reflog 未过期前：

  ```bash
  cd grid-ice-vision
  git tag archive/tmp-merged-2026-12-07 ee09b322239173c311cbafbdf6df63eba1c3b32c
  ```

  ⚠️ 恢复后**不得**执行 `git push --tags` 或 `git push --follow-tags`；`push.followTags` 保持未配置。

## 7. 后续约束

1. 本仓库**不留任何标签**。推送前自检含 `git show-ref --tags`（必须为空）。
2. 查敏感内容的历史可达性，用 `git rev-list --objects <ref>` 或 `git log --full-history --name-only -- <路径>`，
   不要只用 `git ls-tree`。
3. 不要用 `git push --tags` / `git push --follow-tags` 推公开远程。
4. 打归档标签前先确认该快照的历史不含敏感内容；`tmp/*` 快照分支不要打标签。

## 8. 相关记录

- `sensitive-branch-cleanup-2026-11-27.md` — 4 个本地分支的同类清理（2026-11-27）。
- 工作区根 `../AGENTS.md` §6 — 推送前自检命令与本条记录的摘要。
- 工作区根 `../plans/电网覆冰智能识别_v2.2-真实基线与类型分类提升-实现计划.md` — 2026-12-08 整改段。
