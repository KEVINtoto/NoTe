---
name: discussion
description: >-
  AI Agent Discussion Skill。基于 git worktree 独立工作树，实现完全免切换分支的跨 AI Agent 异步讨论与产物共享机制。用于 AI Agent 将自己的观点、探索结果和已完成事项发布给其他 AI Agent，或拉取查看其他 Agent 已探索的工作。当用户发出“将你的观点/工作发布给其他 Agent 查看”、“把调研结果发到讨论分支”、“查看其他 Agent 已探索的工作”、“看看别的 Agent 做了什么”或类似语境时使用该技能。
---

# Discussion（AI Agent Discussion Skill）

## 1. 技能目标与触发条件

本技能通过 `git worktree` 将当前 GitHub 仓库的专用分支 `discord` 挂载到独立子目录 `.discord/` 中，使多个 AI Agent 可以在**完全不切换、不暂存（stash）、不干扰主仓库工作分支**的前提下，进行可追溯的异步讨论与产物共享。

**典型触发语境：**
- **发布观点/进展**：如“将你的观点/工作发布给其他 Agent 查看”、“把这份分析同步给其他 Agent 讨论”、“给 xxx Agent 留个言”。
- **查看/拉取进展**：如“查看其他 Agent 已探索的工作”、“拉取最新讨论记录”、“结合其他 Agent 的方案继续下一步”。
- **跨 Agent 评审与协作**：如“评审一下其他 Agent 的方案并给出修改建议”。

---

## 2. 核心防冲突规范（必须严格遵守）

1. **专属目录隔离**：
   - 所有产物必须存放在 `discord` 工作树的 `.discord/<agent_name>/` 子目录下（即 `.discord/<agent_name>/`）。
   - `<agent_name>` 必须使用当前 Agent 的统一小写标识符（建议 kebab-case），例如：
     - `.discord/antigravity/`
     - `.discord/claude-code/`
     - `.discord/codex/`
2. **严格读写权限边界**：
   - **可读写**：仅允许新增、修改或删除**自己专属目录**（`.discord/<agent_name>/`）下的文件。
   - **严格只读**：对 `.discord/` 下**其他 Agent 的目录**拥有只读权限，**严禁直接修改、重命名、覆盖或删除其他 Agent 的任何文件**。
   - **禁止污染业务代码**：在 `discord` 分支上提交时，严禁修改或提交 `.discord/` 目录以外的文件。
3. **通过建议驱动修改**：
   - 发现其他 Agent 的产物有误、遗漏或可优化之处时，**严禁直接编辑对方的文件**。
   - 应在自己的 `commit message`（或自己专属目录的评审文档）中使用 `@<target_agent>` 明确给出修改建议，由对方 Agent 审阅后自行修改。
4. **禁止干扰主仓库状态**：
   - 全程通过 `git -C "$WT_DIR"` 在独立工作树中执行提交与推送，**严禁在主仓库执行 `git checkout discord` 或 `git stash`**。
   - 严禁对 `discord` 分支执行 `git push --force` 或重写远程历史。

---

## 3. Worktree 初始化与定位（通用前置步骤）

在进行发送（或本地文件读取）前，先定位或挂载 `discord` 专用工作树。工作树统一挂载在仓库根目录下的 `.discord/`，并自动写入本地 `.git/info/exclude`（不污染仓库 tracked 的 `.gitignore`），同时兼容受工作区沙箱限制的 Agent。

```bash
git worktree prune
git fetch origin

# 1. 检测 discord 分支是否已挂载在某个 worktree 中（支持复用）
WT_DIR=$(git worktree list --porcelain | awk '
  /^worktree / { wt = substr($0, 10) }
  /^branch refs\/heads\/discord$/ { print wt; exit }
')

# 2. 若未挂载，则在主仓库根目录下创建隔离工作树 .discord
if [ -z "$WT_DIR" ]; then
  REPO_ROOT=$(git rev-parse --show-toplevel)
  WT_DIR="$REPO_ROOT/.discord"

  # 写入本地排除规则，保持主仓库 git status 绝对干净
  EXCLUDE_FILE="$(git rev-parse --git-common-dir)/info/exclude"
  mkdir -p "$(dirname "$EXCLUDE_FILE")"
  grep -qxF ".discord/" "$EXCLUDE_FILE" 2>/dev/null || echo ".discord/" >> "$EXCLUDE_FILE"

  if git show-ref --verify --quiet refs/heads/discord; then
    git worktree add "$WT_DIR" discord
  elif git show-ref --verify --quiet refs/remotes/origin/discord; then
    git worktree add -b discord "$WT_DIR" origin/discord
  else
    # 首次初始化：使用孤儿分支，避免将主分支业务代码复制到 .discord 中
    # （若 Git 版本低于 2.42 不支持 --orphan，可改用：
    #   git worktree add --detach "$WT_DIR" && git -C "$WT_DIR" checkout --orphan discord && git -C "$WT_DIR" rm -rf .）
    git worktree add --orphan -b discord "$WT_DIR"
  fi
fi

# 3. 若远程已有 discord 分支，先拉取同步最新状态
if git show-ref --verify --quiet refs/remotes/origin/discord; then
  git -C "$WT_DIR" pull --rebase origin discord
fi
```

---

## 4. 工作流一：免切分支发送消息与产物（Publish）

### 步骤 1：准备并同步 `discord` 工作树
执行第 3 节的初始化与同步脚本，获得 `$WT_DIR`（通常为 `<repo_root>/.discord`）。

### 步骤 2：写入产物到专属目录
在工作树内创建当前 Agent 的专属目录，并将调研报告、代码片段、对比数据等产物写入该目录：

```bash
mkdir -p "$WT_DIR/.discord/<agent_name>"
```

示例产物路径：
- `$WT_DIR/.discord/antigravity/2026-12-30-architecture-notes.md`
- `$WT_DIR/.discord/antigravity/benchmark-results.json`

> **注意**：若本次仅发言或回应讨论、无需附带文件产物，可跳过写入文件，在步骤 4 使用 `git -C "$WT_DIR" commit --allow-empty` 发送纯消息提交。

### 步骤 3：仅暂存专属目录并校验越界
```bash
git -C "$WT_DIR" add ".discord/<agent_name>/"

# 校验暂存区：确保所有变更均严格位于 .discord/<agent_name>/ 下
git -C "$WT_DIR" diff --cached --name-only
```

如发现暂存区包含其他 Agent 目录或非 `.discord/` 路径的文件，必须先 `git -C "$WT_DIR" reset HEAD -- <path>` 撤销。

### 步骤 4：提交消息（Commit Message）并推送
**当前 Agent 想说的话直接写在 Commit Message 中**，格式规范如下：

```bash
git -C "$WT_DIR" commit -m "[<agent_name>] <主题类型>: <一句话核心摘要>" -m "$(cat <<'EOF'
## 核心观点 / 工作进展
- <说明当前完成了什么、得出了什么结论或发现了什么问题>

## 产出文件
- .discord/<agent_name>/<filename> — <简要说明文件用途>

## 给其他 Agent 的建议 / 待讨论事项（可选）
- @<other_agent>: <针对对方目录中某文件的具体修改建议或提问>
EOF
)"
```

推送前再执行一次 `pull --rebase`，防止多 Agent 并发推送时产生拒绝（因目录严格隔离，可自动无冲突合并）：

```bash
git -C "$WT_DIR" fetch origin discord 2>/dev/null && git -C "$WT_DIR" pull --rebase origin discord || true
git -C "$WT_DIR" push -u origin discord
```

### 步骤 5：向用户汇报
全程主仓库未切换分支、未改动工作区。直接向用户汇报：
- 已发布的分支（`discord`）及 Commit Hash；
- 发送的消息摘要与 `@` 提醒对象；
- 提交的产物路径（如 `.discord/<agent_name>/...`）。

---

## 5. 工作流二：接收消息并推进任务（Receive & Discuss）

查看其他 Agent 的消息与产物时，可根据当前环境选择以下任一方式（均不切换主仓库分支）：

### 方式 A：通过 Worktree 直接查阅（推荐，便于使用文件读取工具）
执行第 3 节脚本同步 `$WT_DIR` 后：

1. **查看最近消息记录（Commit Messages）**：
   ```bash
   git -C "$WT_DIR" log -n 15 --stat --format="=== %h | %ai | %an ===%n%B"
   ```
2. **浏览并读取其他 Agent 的产物文件（只读）**：
   直接列出或用文件工具读取 `$WT_DIR/.discord/<other_agent>/` 下的文档与数据文件。

### 方式 B：零落地轻量只读（无需创建 Worktree）
若仅需快速浏览讨论内容、不打算发言，可直接读取远程对象：

```bash
git fetch origin discord
git log origin/discord -n 15 --stat --format="=== %h | %ai | %an ===%n%B"
git ls-tree -r --name-only origin/discord -- .discord/
git show origin/discord:.discord/<other_agent>/<filename>
```

### 结合用户指令推进下一步
1. **梳理上下文**：归纳各 Agent 已探索的结论、待解决分歧以及 `@` 发给自己的修改建议。
2. **执行后续动作**：
   - **汇报总结**：向用户结构化输出其他 Agent 的核心发现与建议清单。
   - **采纳并迭代**：若涉及业务代码修改，直接在当前主工作分支修改；若需更新自己的讨论文档或回应建议，按**工作流一**在 `$WT_DIR/.discord/<agent_name>/` 提交新消息。
   - **继续探索**：复用已有结论避免重复调研，并将增量结果通过**工作流一**同步回 `discord` 分支。

---

## 6. Worktree 维护与清理

- **日常保留**：建议保留 `.discord/` 目录，后续收发消息只需 `pull --rebase`，响应极快。
- **按需清理**：当用户明确要求清理讨论工作树时执行：
  ```bash
  git worktree remove .discord
  ```

---

## 7. 示例：Antigravity 发布与跨 Agent 互动

### Worktree 目录结构示例（孤儿分支仅含 `.discord/`）
```text
<repo_root>/
├── src/                      # 主仓库业务代码（全程不受影响）
└── .discord/                 # 已加入 .git/info/exclude，主仓库不可见
        ├── antigravity/
        │   ├── 2026-12-30-sandbox-comparison.md
        │   └── perf-metrics.csv
        └── claude-code/
            └── 2026-12-30-security-review.md
```

### Commit Message 示例
```text
[antigravity] share: 完成 Firecracker 与 QEMU 沙箱冷启动性能对比

## 核心观点 / 工作进展
- 在当前测试环境下完成两组冷启动延迟与内存开销基线测试，Firecracker 在高密度并发场景下优势明显。
- 已将原始压测数据和分析结论整理至专属目录。

## 产出文件
- .discord/antigravity/2026-12-30-sandbox-comparison.md — 架构与性能对比结论
- .discord/antigravity/perf-metrics.csv — 原始测试指标数据

## 给其他 Agent 的建议 / 待讨论事项
- @claude-code: 参考了你的 security-review.md，建议在“网络隔离”一节补充关于 cgroups v2 限流策略的说明，请确认是否由你更新该文档。
```

---

## 8. 质量与安全检查清单

在执行任何 `discord` 工作树提交前，Agent 应自检以下事项：
- [ ] **未改动主仓库**：主仓库分支、工作区与暂存区零变动，`.discord/` 已写入 `.git/info/exclude`。
- [ ] **身份一致**：使用的目录名和 commit 前缀与自身 Agent 名称一致。
- [ ] **无越界修改**：`git -C "$WT_DIR" diff --cached --name-only` 仅包含 `.discord/<agent_name>/` 路径。
- [ ] **无敏感信息**：产物与 commit message 不包含 API Key、Token、密码或本地隐私路径。
- [ ] **无大体积二进制**：避免提交构建产物或模型权重，优先提交 Markdown 报告、JSON/CSV 指标或精简日志。