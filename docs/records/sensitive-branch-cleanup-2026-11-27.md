---
doc_type: record
status: active
topic: sensitive-branch-cleanup
canonical: false
scope: project
---
# 敏感分支清理记录（2026-11-27）

## 1. 问题

`grid-ice-vision` 有 4 个本地分支的树里仍跟踪两个敏感文件：

- `data/splits/scut_monitor_v2.jsonl`（6,504,639 字节）
- `data/splits/scut_temporal_v2.jsonl`（6,502,594 字节）

两者每行的 `site_id` 字段含客户单位与供电局名称（具体名称不在本文件复述，
以免清理记录本身成为新的泄露点）。

已推送的 `origin/main` 与 `origin/feat/m3-severity-track-a` 历史**干净**，
敏感内容只在本地。

## 2. 涉及分支（删除前记录）

| 分支 | SHA | 说明 |
|---|---|---|
| `feat/ice-type-cpu-v1` | `6b005630684c3b0c69fc61f2fe484f772f24febb` | 纯本地，无远程对应 |
| `feat/m3-severity-track-a` | `55000829cf4eb2c5374691b4c43e7ca9727c6ac5` | 本地与 `origin` 已分叉 |
| `tmp/nosplit` | `6b005630684c3b0c69fc61f2fe484f772f24febb` | 临时分支 |
| `backup/before-remote-merge-20261126` | `6b005630684c3b0c69fc61f2fe484f772f24febb` | 临时备份分支 |

三个分支指向同一 SHA `6b00563`。

## 3. 删除前的内容保全证明

逐项验证：这 4 个分支没有任何**独有内容**会随删除丢失。

| 检查 | 方法 | 结果 |
|---|---|---|
| 分支补丁是否已在 `main` | `git cherry main <branch>` | 仅 3 个提交显示 `+`；其余全为 `-`（已上游） |
| `33e4578` 独有？ | `git show 33e4578 -- . ':(exclude)data/splits'` | 只加 `.gitignore` 规则 + 两个脚本；脚本在 `main` 中 blob 相同 |
| `cd6f408` 独有？ | `git diff cd6f408 a7023d9 -- . ':(exclude)data/splits'` | 空 → 除 splits 外与 `main` 的 `a7023d9` 完全一致 |
| `6b00563` 独有？ | `git diff 6b00563 1f25518` | 仅 2 行文档差异：`main` 已把真实局名脱敏为「局甲/局乙/…」，**`main` 版本更好** |
| `uv.lock`、`test_unicode_paths.py`、`justfile` 等 11 个文件 | `git cat-file -e main:<path>` | 全部在 `main` |
| `.gitignore` 的 `data/splits/*.jsonl` 规则 | `git show main:.gitignore` | 已存在，删除分支后仍生效 |

**结论**：删除不丢任何内容；`main` 是内容的超集且已脱敏。

## 4. 磁盘上的划分文件

`grid-ice-vision/data/splits/` 下两个文件**保留不动**（本地工作需要）：

| 文件 | 磁盘 blob | 分支内 blob | 一致 |
|---|---|---|---|
| `scut_monitor_v2.jsonl` | `2a3975bb` | `2a3975bb` | 是 |
| `scut_temporal_v2.jsonl` | `580c66c7` | `580c66c7` | 是 |

它们被 `.gitignore` 的 `data/splits/*.jsonl` 覆盖，不会被重新跟踪。
如需重建：`python scripts/build_scut_manifest.py`（固定 seed=42，可确定性再生）。

## 5. 恢复方式

删除仅删除引用，**对象仍在 `.git` 里**，直到 `gc` 回收。

```bash
# 删除后 30 天内（未执行 git gc --prune=now）
git branch feat/ice-type-cpu-v1 6b005630684c3b0c69fc61f2fe484f772f24febb
git branch feat/m3-severity-track-a 55000829cf4eb2c5374691b4c43e7ca9727c6ac5
git branch tmp/nosplit 6b005630684c3b0c69fc61f2fe484f772f24febb
git branch backup/before-remote-merge-20261126 6b005630684c3b0c69fc61f2fe484f772f24febb
```

⚠️ **不要**在这些 SHA 被 `gc` 前执行 `git gc --prune=now`。

## 6. 为什么整支删除，而不是 rewrite 历史

`git filter-repo` 未安装；`git 2.53` 自带的 `filter-branch` 已废弃且慢。
四个分支的全部内容都已在 `main`，重写历史没有收益，只增加风险。

## 7. 验证命令

```bash
cd grid-ice-vision
git for-each-ref --format='%(refname:short)' | \
  ForEach-Object { git ls-tree -r --name-only $_ -- data/splits }
# 期望：所有 ref 均无输出
```

> ⚠️ **这条命令只查 ref 的 tip 树，查不到历史**（2026-12-08 修正）。
> `git ls-tree` 不看旧提交，所以「所有 ref 均无输出」只证明当前树干净，
> 不能证明历史里没有 `data/splits/*.jsonl`。2026-12-08 就是靠下面的命令发现
> 标签 `archive/tmp-merged-2026-12-07` 的历史可达敏感内容，见 `tag-cleanup-2026-12-08.md`。
>
> 查历史可达性用这两条（任选其一）：
>
> ```bash
> # 每个 ref 的历史里是否有该路径的对象
> git for-each-ref --format='%(refname:short)' | \
>   ForEach-Object { git rev-list --objects $_ | Select-String ' data/splits/' }
> # 期望：所有 ref 均无输出
>
> # 列出触碰过该路径的提交（--full-history 会跨合并提交追踪）
> git log --all --full-history --oneline --name-only -- data/splits
> # 期望：无输出
> ```
>
> 另需检查标签与 reflog：`git show-ref --tags`（本仓库不留标签）与
> `git rev-list --reflog --objects | Select-String ' data/splits/'`（reflog 里的旧对象）。
