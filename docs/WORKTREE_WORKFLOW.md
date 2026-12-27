# Git Worktree 隔离开发与合并验收工作流

本项目采用 **私有仓库先验收 → 公开仓库正式发布** 的路线，后续所有新功能、Bug 修复与性能优化均通过 **`git worktree`** 在彼此隔离的工作目录与分支中开发，验证通过后再合并回 `main`。你只需要负责 **最终结果把控与实机验收测试**。

---

## 1. 目录布局（推荐外置同级目录）

不要在主目录里频繁 `git checkout` 切换分支，改用同级 `.worktrees` 目录（避免与正在运行的主分支 `start_monitor.bat` 或本地 `data/` 互踩）：

```text
d:\project\
├── major\                        # 主线工作区 (main 分支，稳定可随时实机运行)
└── major-worktrees\              # 隔离开发工作区（彼此互不干扰）
    ├── feat-kan-templates\       # 分支: feat/kan-templates
    ├── fix-river-glare\          # 分支: fix/river-glare
    └── perf-scanner-cache\       # 分支: perf/scanner-cache
```

> 如选择建在仓库内 `.worktrees/` 目录下，`.gitignore` 也已默认忽略 `.worktrees/`。

---

## 2. 分支命名与隔离规则

| 前缀 | 用途 | 示例 |
| --- | --- | --- |
| `feat/<slug>` | 新功能 | `feat/kan-templates`、`feat/mortal-adapter` |
| `fix/<slug>` | 缺陷修复 | `fix/river-glare`、`fix/self-meld-edge` |
| `perf/<slug>` | 效率与内存优化 | `perf/overlay-redraw` |
| `docs/<slug>` | 文档与流程更新 | `docs/public-release` |
| `chore/<slug>` | 依赖/CI/打包维护 | `chore/bump-pyinstaller` |

**隔离红线**：
1. **一个功能一个 worktree、一个分支**，禁止在主线 `main` 上直接堆未验证的大改动。
2. 每个 worktree 的测试数据只写临时目录（`tempfile`），不要共享/覆盖主目录的 `data/` 或污染仓库。
3. 合并前必须经过 **两道闸门**：**自动化闸门（CI/单测/内存性能）** + **人工实机验收闸门（由你把控）**。

---

## 3. 一键管理脚本：`tools/worktree.ps1`

项目内置了兼容 Windows PowerShell 5.1 的辅助脚本 [tools/worktree.ps1](../tools/worktree.ps1)：

```powershell
# 1. 创建隔离开发 worktree（自动从最新 main 切出分支）
.\tools\worktree.ps1 new -Branch feat/kan-templates

# 2. 查看当前所有 worktree 与分支
.\tools\worktree.ps1 list

# 3. 在指定 worktree 中运行自动化闸门（编译 + 全量单测 + 内存性能基线）
.\tools\worktree.ps1 verify -Branch feat/kan-templates

# 4. 验收通过后，安全合并回 main（要求工作区干净、自动先跑 verify，并使用 --no-ff 保留清晰合并记录）
.\tools\worktree.ps1 merge -Branch feat/kan-templates

# 5. 清理已合并的 worktree 与本地分支
.\tools\worktree.ps1 remove -Branch feat/kan-templates
```

---

## 4. 标准开发 → 验证 → 人工验收 → 合并流程

```text
main (稳定基线)
  │
  ├── worktree: feat/xxx  ──► 开发 + 新增单测 ──► verify (编译+单测+内存/耗时) ──► 推送分支跑 GitHub CI
  │                                                                                     │
  │                                                                         你实机验收通过 ✅
  │                                                                                     ▼
  └── merge (--no-ff) ◄──────────────────────────────────────────────────────── 合并回 main ──► remove worktree
```

### 各阶段职责分工

1. **开发阶段（在隔离 worktree 内）**：
   - 实现改动，同步补充单元测试（涉及识别、缓存、长循环或解析路径时必须覆盖有界缓存/内存测试）。
   - 更新 `CHANGELOG.md` 对应条目（`[Unreleased]`）。
2. **自动化验证闸门（合并前必过）**：
   - `python -m compileall -q main.py web_monitor.py src tests tools`
   - `python -m unittest discover -s tests -v`（含 `test_stability_perf.py` 内存净增长与耗时基线检查）
   - `git status` 干净，无 `data/`、`__pycache__/` 或临时文件
   - 推送分支后 GitHub Actions CI 全绿
3. **人工实机验收闸门（由你最终把控）**：
   - 按 [ACCEPTANCE_CHECKLIST.md](ACCEPTANCE_CHECKLIST.md) 执行个人对局测试并记录实测结果（含长时间运行后的任务管理器内存/CPU 曲线）。
   - **只有你确认实测结果达标**，才执行合并或将仓库由 Private 转为 Public。
4. **收尾清理**：
   - `.\tools\worktree.ps1 merge -Branch feat/xxx` 合并至 `main`
   - `git push origin main`
   - `.\tools\worktree.ps1 remove -Branch feat/xxx`（并可按需删除远程功能分支）

---

## 5. 多功能并行与冲突处理

- 多个 worktree 可同时存在并各自独立运行测试（**同一时间建议只运行一个占 `127.0.0.1:8765` 的监控进程**；若需同时开两个预览，可分别在各自测试完成后关闭）。
- 当先合并的分支 `A` 更新了 `main`，待合并的分支 `B` 存在冲突时：
  ```powershell
  cd d:\project\major-worktrees\feat-b
  git merge main
  # 解决冲突后重新运行 verify
  python -m unittest discover -s tests -v
  ```
- 合并完成后回到主目录运行一次 `.\tools\worktree.ps1 verify` 确认主线稳定。
