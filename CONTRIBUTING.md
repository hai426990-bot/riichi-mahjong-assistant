# Contributing Guide

感谢你为本项目贡献代码、文档或测试！

## 基本原则（红线）
本项目定位为**纯只读屏幕截图学习与分析工具**，不接受以下类型的 PR：
- 读取、扫描或修改游戏进程内存的代码；
- 拦截、解密、伪造网络封包的代码；
- 自动模拟鼠标点击、按键或代打的自动化脚本。

## 开发环境设置

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

## 分支与 Worktree 隔离规范

- 默认主分支：`main`（私有验收阶段，详见 [docs/ACCEPTANCE_CHECKLIST.md](docs/ACCEPTANCE_CHECKLIST.md)）
- 推荐为每个功能/修复使用独立的 **`git worktree`** 隔离开发，完整流程与脚本用法见 [docs/WORKTREE_WORKFLOW.md](docs/WORKTREE_WORKFLOW.md)（`.\tools\worktree.ps1`）
- 分支命名：`feat/<name>`、`fix/<name>`、`perf/<name>`、`docs/<name>`、`test/<name>`、`chore/<name>`
- 提交信息建议遵循 [Conventional Commits](https://www.conventionalcommits.org/)：
  - `feat: ...` 新功能
  - `fix: ...` 问题修复
  - `docs: ...` 文档变更
  - `test: ...` 测试增改
  - `refactor: ...` 重构（不改外部行为）
  - `chore: ...` 构建、配置、依赖或版本控制整理

## 提交 PR 前检查清单

1. **禁止提交个人运行数据**：确认 `git status` 中不含 `data/` 截图、日志、错题笔记或任何本地密钥。
2. **语法与编译检查**：
   ```powershell
   python -m compileall -q main.py web_monitor.py src tests tools
   ```
3. **运行单元测试**：
   ```powershell
   python -m unittest discover -s tests -v
   ```
4. **代码风格**（可选，已安装 `ruff` 时）：
   ```powershell
   ruff check main.py web_monitor.py src tests tools
   ```
5. 涉及算法、识别或 UI 的改动，请补充对应单元测试或在 PR 描述中附脱敏验证结果。

## 开源许可说明
提交原创代码或文档即表示你同意将其置于项目根目录 [LICENSE](LICENSE)（MIT License）下；请勿提交未获授权的第三方商业素材。
