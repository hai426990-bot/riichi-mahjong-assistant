# 编译、测试、打包与发布指南

本文档记录本项目的完整本地验证、Windows 可执行文件打包（PyInstaller）以及 GitHub Release 发布步骤。

---

## 1. 环境准备

- Windows 10 / 11（64 位）
- Python 3.10+（推荐 3.11）
- Git 2.x

```powershell
# 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 仅运行
python -m pip install -r requirements.txt

# 开发 + 打包
python -m pip install -r requirements-dev.txt
```

---

## 2. 编译检查与单元测试

Python 为解释型语言，“编译验证”主要指字节码编译与语法检查（无需 C/C++ 编译器）：

```powershell
# 1. 编译检查全部源码（零语法错误）
python -m compileall -q main.py web_monitor.py src tests tools

# 2. 检查指定文件语法
python -m py_compile main.py web_monitor.py src\capture.py src\table_scanner.py src\engine\yaku_analyzer.py

# 3. 检查前端内嵌脚本语法（需本机安装 Node.js）
# 如改动了 src\dashboard.html，可提取 <script> 内容运行 node --check 验证

# 4. 运行全部单元测试（目前 54 项，含长期运行内存与性能基线）
python -m unittest discover -s tests -v

# 5. 可选：静态代码检查
ruff check main.py web_monitor.py src tests tools
```

---

## 3. 使用 PyInstaller 打包为 Windows 可执行文件

项目已提供现成的配置文件：[packaging/riichi_assistant.spec](../packaging/riichi_assistant.spec)。

### 推荐：目录模式（`--onedir`，启动快、杀软误报低）

```powershell
python -m pip install -r requirements-dev.txt
pyinstaller --clean packaging\riichi_assistant.spec
```

输出位置：`dist\RiichiMahjongAssistant\`。

> **说明**：`assets/` 与 `config/` 会作为外部目录复制到 `dist\RiichiMahjongAssistant\` 同级位置，方便用户自行更新模板或修改 `regions.json` 而无需重新打包；`data/` 会在首次运行时自动创建。

### 可选：直接命令行单文件模式（`--onefile`）

```powershell
pyinstaller --clean --noconfirm --onefile ^
  --name RiichiMahjongAssistant ^
  --icon assets\app_icon.ico ^
  --add-data "src\dashboard.html;src" ^
  --exclude-module cv2 ^
  --exclude-module PySide6 ^
  --exclude-module matplotlib ^
  --exclude-module pandas ^
  --exclude-module scipy ^
  web_monitor.py
```

（PowerShell 中请将行尾 `^` 换为反引号 `` ` ``，或直接写在一行。）

单文件模式运行前，请确保把 `config\regions.json` 与 `assets\` 放在 `.exe` 同级目录。

---

## 4. 打包后冒烟检查

1. 在一个全新的测试目录中解压 `dist\RiichiMahjongAssistant\`；
2. 确认存在 `RiichiMahjongAssistant.exe`、`config\regions.json`、`assets\templates\`、`assets\buttons\`；
3. 打开 Edge 雀魂窗口，双击 `RiichiMahjongAssistant.exe`；
4. 访问 `http://127.0.0.1:8765`，验证手牌识别、副露栏、做牌方向与算番模拟正常工作；
5. 检查是否自动生成本地 `data/` 目录（打包发布包时**不要**把测试产生的 `data/` 一起打进压缩包）。

---

## 5. Git 初始化、推送与 GitHub Release 发布

### 首次上传到 GitHub

1. 在 GitHub 上新建一个**空仓库**（不要勾选 Initialize with README / .gitignore / License，以免与本地历史冲突）。
2. 在本地项目根目录配置你的 Git 身份并提交（若尚未提交）：
   ```powershell
   git config --global user.name "你的名字或GitHub用户名"
   git config --global user.email "你的邮箱或 noreply 邮箱"
   git commit -m "chore: initial open-source release v1.0.0"
   ```
3. 关联远程仓库并推送：
   ```powershell
   git remote add origin https://github.com/<你的用户名>/<仓库名>.git
   git push -u origin main
   ```

### 发布版本 Tag 与 Release

遵循语义化版本（`vMAJOR.MINOR.PATCH`）：

```powershell
# 1. 更新 src/__init__.py、pyproject.toml、CHANGELOG.md 中的版本号
# 2. 提交变更并打注释标签
git add src/__init__.py pyproject.toml CHANGELOG.md
git commit -m "chore(release): v1.0.1"
git tag -a v1.0.1 -m "Release v1.0.1"
git push origin main --tags
```

然后在 GitHub 仓库的 **Releases -> Draft a new release** 中选择对应 tag，附上编译后的 `RiichiMahjongAssistant-vX.Y.Z-win64.zip`（确保不含 `data/`）。

---

## 6. 打包常见问题

- **缺少 `src/dashboard.html`**：`spec` 文件已通过 `datas=[('src/dashboard.html', 'src')]` 打包；若改了目录结构请同步更新 `packaging/riichi_assistant.spec`。
- **误打入 OpenCV / Matplotlib 导致体积巨大**：`spec` 的 `excludes` 已排除重型无关库；建议始终在干净 `.venv` 中执行 PyInstaller。
- **杀毒软件误报**：PyInstaller 单文件模式常见误报，优先分发 `--onedir` 目录压缩包，或在 Release 页面附上 `Get-FileHash -Algorithm SHA256` 校验值。
- **DPI 缩放偏移**：`src/capture.py` 已启用 Per-Monitor DPI Aware v2，打包后不要额外禁用高 DPI 感知 manifest。
