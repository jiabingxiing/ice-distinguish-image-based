# 推送流程：从服务器直推 GitHub（部署密钥）

**结论（2026-12-10 实测）**：代码只保存在服务器，服务器用**本仓库专属部署密钥**推送 GitHub。
Windows 不参与，不在本机保留代码副本。日常只需 `git push origin main`。

## 1. 为什么不需要中转

推送是一次网络操作，与代码放在哪里无关。实测本机：

| 事实 | 结果 |
|---|---|
| 代码位置 | 服务器 `grid-ice-vision`，49 个提交，完整历史 |
| 服务器 → GitHub HTTPS | `200`，连通 |
| 服务器 → GitHub SSH(22) | 握手达成 |
| 缺的东西 | 只有一个推送凭据 |

因此正确做法是**给服务器一把受限凭据**，不是把代码搬来搬去。
曾尝试「Windows 克隆后推送」与「git bundle 分块传输」，都是弯路：链路约 1.8 MB/s，
1 MB 的 bundle 也会因 SSH 抖动中断。已全部放弃，相关残留已清理。

## 2. 为什么用部署密钥而不是 token

| | OAuth token（已弃用） | 部署密钥（当前） |
|---|---|---|
| 可访问仓库 | **账号下全部仓库** | 仅 `ice-distinguish-image-based` |
| 可改 CI | 能（`workflow` scope） | 不能 |
| 泄露后果 | 所有仓库可被写入 | 仅这一个公开仓可写 |
| 存放 | 明文 `~/.git-credentials` | 私钥文件，`600` |

原 token 的 scope 实测为 `gist, repo, workflow`，且以明文存于共享服务器：
同账号下 110 个进程可读，`600` 权限只限制系统其他用户，**限制不了同账号进程**。
已用 `shred` 删除该文件，并 `git config --global --unset credential.helper`。

> 部署密钥的私钥同样在服务器上（同账号理论可读），但它只能写这一个公开仓库，
> 风险面比全仓 token 小几个数量级。

## 3. 当前配置

`~/.ssh/config` 末尾：

```
# BEGIN github-deploy-1019 (1019 项目专用部署密钥，仅本仓库可写)
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519_github_deploy
    IdentitiesOnly yes
# END github-deploy-1019
```

`IdentitiesOnly yes` 确保只使用这把部署密钥，不去试探其他密钥。

仓库 remote 使用 SSH：

```bash
git remote -v
# origin  git@github.com:jiabingxiing/ice-distinguish-image-based.git (fetch)
# origin  git@github.com:jiabingxiing/ice-distinguish-image-based.git (push)
```

GitHub 侧：仓库 → Settings → Deploy keys → 该公钥，**Allow write access 已勾选**。

## 4. 日常推送

```bash
cd "/data/xiongjiabing/Projects/1019 基于图像的电网覆冰、降水类型及程度识别算法/grid-ice-vision"

# 推送前自检（仓库公开，见 AGENTS.md §6）
git ls-files data/splits                                   # 必须为空
git grep -nE '(云南电网|昭通局|柳州局|梧州局|六盘水局|怒江局|曲靖局|桂林局|都匀局)'   # 无输出
git show-ref --tags                                        # 必须为空
git rev-list --objects main -- data/splits                 # 历史无 data/splits
git grep -nE '/data/xiongjiabing|100\.112\.156|C:\\Users' HEAD -- . || echo CLEAN

git add -A && git commit -m "..." && git push origin main
```

不需要密码、不需要 token、不需要中转。

## 5. 验证记录（2026-12-10）

| 验证项 | 结果 |
|---|---|
| `ssh -T git@github.com` | `Hi jiabingxiing/ice-distinguish-image-based! You've successfully authenticated` |
| `git fetch origin` | 通过，退出码 0 |
| 真实推送（临时空提交 `b9e7c6b`） | `d124230..b9e7c6b  main -> main`，写权限确认 |
| 回滚（`reset --hard` + `--force-with-lease`） | 两端恢复 `d124230`，`ls-remote` 确认远程临时提交已消失 |

> `ssh -T` 返回**仓库名**而非用户名，是部署密钥的正常表现（用户密钥才返回 `Hi <username>!`）。
> 看到仓库名即说明密钥登记正确。

## 6. 注意事项

- ⛔ 不要在服务器写 `~/.git-credentials`，不要设 `credential.helper store`。
- ⛔ 不要把 token 放进命令行参数（会进 `bash_history` 与 `ps`）。
- ⛔ 不要用 `git push --tags` / `--follow-tags`：会把本地标签推到公开远程。
- ⛔ 不要在 Windows 建常驻克隆：代码只留服务器。
- ⛔ `--force` 仅用于回滚自己的临时提交，且必须带 `--force-with-lease`。

## 7. 待办

- 旧 OAuth token 仍在 Windows 凭据管理器中且仍有全仓写权限，建议吊销：
  <https://github.com/settings/tokens>。吊销后 Windows 克隆公开仓仍可直接 HTTPS 只读。

## 8. 变更记录

- 2026-12-10：改用部署密钥直推。
  - 生成 `~/.ssh/id_ed25519_github_deploy`
    （指纹 `SHA256:xJ4sNP9UEv1VKV8s5LlwdozQAmc4ZZx4H52djag2iXQ`）
  - GitHub 登记为 Deploy key，勾选 Allow write access
  - remote 由 HTTPS 改为 `git@github.com:...`
  - 实测 fetch / push / 回滚全部通过
