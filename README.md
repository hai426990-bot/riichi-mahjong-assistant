# 日本立直麻将实时截屏辅助与学习工作台

> Read-only Riichi Mahjong (Mahjong Soul / Edge) screen-capture assistant, click-through overlay, and single-page learning workbench.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?logo=windows&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Zero%20Dependency-10B981)
![License](https://img.shields.io/badge/License-MIT-green.svg)

基于**纯屏幕截图**的只读局势分析、透明叠加提示与交互式学习工具——**不读取内存、不劫持封包、不自动点击出牌**，适用于本地练习、牌谱复盘与何切/算番学习。

> **当前阶段**：已正式开源发布（`v1.0.0`），核心无役鸣牌与副露假自摸问题已修复并附回归测试。验收记录见 [验收与公开检查清单](docs/ACCEPTANCE_CHECKLIST.md)。
> **合规与版权声明**：源码与文档采用 [MIT License](LICENSE)；第三方游戏界面截图模板（如 `assets/templates/*.png`、`assets/buttons/*.png`）归原版权方所有，详见 [NOTICE](NOTICE)。

---

## 核心功能

- **零 OpenCV 核心识别管线**（纯 Python + NumPy + Pillow + `mss`）
  - 手牌区自适应切分、全局节距滤波 + 动态规划微调、多通道抗偏移特征匹配与宝牌闪光抗眩光掩码。
  - 全局 `<= 4` 张一致性约束与赤五（`0m/0p/0s`）独立识别。
  - 自动定位手牌 ROI 与宝牌托盘（含 `×0 ×0` 计数条过滤）。
- **四家牌河与副露扫描（含 3D 透视自动校正）**
  - 橙黄 3D 厚边分隔多排河牌，避免短排/长排粘连漏检。
  - 自家右下角副露（`m:self`）支持 **单点透视自动反剪切校正**、92 分位亮度去灰白厚边（避免误切 `6p/7p` 红筒与 `发` 高光）、底部边距保护（不切半 `东/中/2s/4s/5s`）与左右顺序保持。
  - 吃/碰/杠/跳过按钮实时检测与动作建议（`⚡ 鸣牌动作决策横幅`），未锁定高亮来牌时自动多候选枚举评估。
  - 自动接入自家河振听判定与四家副露残牌扣减。
- **浏览器内透明鼠标穿透叠加层**（`src/browser_overlay.py`）
  - 基于 Win32 `WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE` 与 `WDA_EXCLUDEFROMCAPTURE`，既不拦截出牌点击也不污染自身截图。
  - 排除控制台与 IDE 窗口，优先锁定 Edge / Chrome / Firefox 雀魂窗口；切出标签页自动隐藏。
- **单页学习工作台看板**（`http://127.0.0.1:8765`，`src/dashboard.html`）
  - **准确听牌与残牌统计**：含 `0` 枚枯张展示、来源分解（手牌 / 自河 / 他河 / 副露 / 宝牌指示）、复合多面听识别与 **片和无役警告**。
  - **做牌方向推荐**：按当前手牌与**已副露锁定牌**实时评估可行牌型进度；若副露已含 1/9/字牌自动屏蔽「断幺九」，吃顺子后屏蔽「对对和」；副露尚未扫齐时自动降级为「待核对」。
  - **交互式纠错对比 & 错题笔记**：任意点击手牌对比“我的切牌 vs AI 推荐”，解析退向听/少进张/拆好形原因并持久化至 `data/study_notes.json`。
  - **实时算番算符模拟器 & 图鉴**：支持立直/一发/自摸/场风/自风/宝牌模拟与常见失误速查。
  - **34 种牌残牌矩阵 & 复盘练牌 & 模板采集管理**。

---

## 目录结构

```text
.
├── assets/
│   ├── app_icon.ico                 # 应用图标
│   ├── buttons/                     # 动作按钮模板 (chi.png, pon.png, skip.png)
│   └── templates/                   # 牌面 PNG 模板 (1m~9m, 1p~9p, 1s~9s, 1z~7z, 赤五 0m/0p/0s)
├── config/
│   ├── regions.json                 # 默认运行配置（窗口关键字、归一化 ROI、阈值）
│   └── regions.example.json         # 配置模板副本
├── docs/
│   ├── ACCEPTANCE_CHECKLIST.md      # 人工实机验收、长跑内存检查与私有转公开清单
│   ├── BUILDING.md                  # 编译、测试、PyInstaller 打包与 GitHub Release 指南
│   └── WORKTREE_WORKFLOW.md         # Git worktree 隔离并行开发与合并流程
├── packaging/
│   └── riichi_assistant.spec        # PyInstaller 打包配置文件
├── src/
│   ├── __init__.py                  # 包版本号 (__version__ = "1.0.0")
│   ├── engine/
│   │   ├── base.py                  # 决策引擎抽象接口（便于接入 Mortal/Akochan）
│   │   ├── riichi_shanten.py        # 向听数、听牌/进张、两步好形前瞻、鸣牌与切牌对比
│   │   └── yaku_analyzer.py         # 和牌拆解、片和检测、算番算符、做牌方向与学习参考数据
│   ├── browser_overlay.py           # 默认：贴合浏览器的透明鼠标穿透叠加层
│   ├── call_detector.py             # 吃/碰/杠/立直/荣和/跳过按钮与高亮来牌检测
│   ├── capture.py                   # DPI 感知、窗口锁定与排除规则、遮挡检测、防抖稳定器
│   ├── dashboard.html               # 单页学习工作台前端界面
│   ├── overlay.py                   # 可选：PySide6 轻量悬浮窗
│   ├── recognizer.py                # 多通道模板匹配器
│   ├── recorder.py                  # 未识别切片去重、JSONL 日志与错题笔记持久化
│   ├── state.py                     # GameState 与副露/可见牌建模
│   ├── table_scanner.py             # 四家牌河与副露扫描器（含 3D 透视自动校正）
│   ├── tile_segmenter.py            # 手牌切分、自动 ROI 定位与宝牌指示牌检测
│   └── tiles.py                     # 34 种牌 + 赤五 MPSZ 编解码与宝牌换算
├── tests/
│   ├── test_calls.py                # 鸣牌检测、按钮区分与候选枚举测试
│   ├── test_recognition.py          # 切分、识别、稳定器与运行时管线测试
│   ├── test_shanten.py              # 向听数、进张、振听、赤宝牌测试
│   ├── test_stability_perf.py       # 长期运行内存净增长、有界缓存、大日志尾读与延迟基线测试
│   ├── test_table_scanner.py        # 多排河牌、透视副露校正、顺序保持与窗口过滤测试
│   └── test_yaku_learning.py        # 算番算符、片和、做牌约束与学习 API 测试
├── tools/
│   ├── roi_picker.py                # 可选：OpenCV 离线 ROI / 模板裁剪工具
│   └── worktree.ps1                 # Git worktree 隔离开发管理脚本 (new/list/verify/merge/remove)
├── .github/
│   ├── ISSUE_TEMPLATE/              # Bug 与功能建议模板
│   ├── PULL_REQUEST_TEMPLATE.md     # PR 检查清单
│   └── workflows/ci.yml             # GitHub Actions 自动化编译与测试
├── main.py                          # CLI 何切测试 / 离线单图调试 / PySide6 悬浮窗入口
├── web_monitor.py                   # 推荐入口：实时局部截屏 + 透明叠加层 + 网页工作台
├── start_monitor.bat                # Windows 一键启动脚本（纯 ASCII）
├── pyproject.toml                   # 项目元数据与可选依赖
├── requirements.txt                 # 核心运行依赖
├── requirements-dev.txt             # 开发与打包依赖
├── LICENSE                          # MIT 协议
├── NOTICE                           # 第三方素材与合规声明
├── CHANGELOG.md                     # 版本变更记录
├── CONTRIBUTING.md                  # 贡献与提交规范
└── SECURITY.md                      # 安全与隐私说明
```

---

## 环境要求与安装

- **操作系统**：Windows 10 / 11（64 位）
- **Python**：3.10 或更高版本（已在 Python 3.11.9 验证）
- **浏览器/客户端**：Microsoft Edge / Chrome / Firefox 雀魂网页版，或桌面客户端

```powershell
# 1. 创建并激活虚拟环境（推荐）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装核心运行依赖（仅 mss, Pillow, numpy）
python -m pip install -r requirements.txt
```

---

## 快速启动

### 方式 1：一键启动（推荐）
双击项目根目录下的 `start_monitor.bat`，或在终端执行：

```powershell
.\start_monitor.bat
```

- 保持雀魂浏览器窗口打开（不要最小化）。
- 透明提示层会自动贴合游戏窗口；同时可通过浏览器访问 **`http://127.0.0.1:8765`** 打开单页学习工作台（支持模板采集、ROI 标定、残牌矩阵、算番模拟、纠错对比与复盘）。
- 自动存档均保存在本地 `data/` 目录（已被 `.gitignore` 忽略，不会被提交至 GitHub）：
  - `data/unlabeled_tiles/`：去重保存未识别切片
  - `data/logs/session_YYYYMMDD.jsonl`：对局状态与推荐日志
  - `data/snapshots/`：原始手牌快照
  - `data/study_notes.json`：纠错笔记

### 方式 2：命令行何切与离线单图调试
```powershell
python main.py --hand "234m4567p23678s11z" --dora "6p" --visible "11s"
python main.py --image path\to\screenshot.png --auto-roi
```

### 方式 3：额外弹出管理窗口或 PySide6 悬浮窗
```powershell
python web_monitor.py --popup
# 需先安装 PySide6：python -m pip install ".[overlay]"
python main.py --live
```

---

## 编译、测试与打包

完整说明（含 PyInstaller 打包成独立 `.exe` 与发布 GitHub Release 流程）见 [docs/BUILDING.md](docs/BUILDING.md)。

```powershell
# 字节码编译检查
python -m compileall -q main.py web_monitor.py src tests tools

# 运行全部单元测试（54 项，含长期运行内存与性能基线）
python -m unittest discover -s tests -v

# 打包为 Windows 可执行目录（需先安装 requirements-dev.txt）
python -m pip install -r requirements-dev.txt
pyinstaller --clean packaging\riichi_assistant.spec
```

---

## 配置说明 (`config/regions.json`)

首次自定义前可参考 [config/regions.example.json](config/regions.example.json)：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `window_title_keyword` | `"雀魂,Mahjong Soul,Majsoul"` | 逗号分隔的窗口标题关键字，按顺序匹配（自动排除终端/IDE/辅助窗口，优先匹配浏览器） |
| `fps` | `6` | 监控刷新频率上限（无画面变化时自动跳过重算） |
| `debounce_frames` | `2` | 状态防抖帧数 |
| `match_threshold` | `0.85` | 牌面模板匹配阈值（过高漏认，过低易混淆万子） |
| `rois.hand` | `[0.1604, 0.8315, 0.6308, 0.1685]` | 归一化手牌区 `[x, y, w, h]` |
| `rois.dora` | `[0.08, 0.095, 0.145, 0.115]` | 归一化宝牌指示牌托盘区 |
| `rois.river_self` | `[0.405, 0.505, 0.175, 0.21]` | 保留的兼容配置字段（当前四家牌河由 `TableScanner` 默认非重叠 ROI 驱动） |

---

## 常见问题排查

- **提示连接拒绝 `ERR_CONNECTION_REFUSED`**：确认 `start_monitor.bat` 控制台仍在运行，再刷新 `http://127.0.0.1:8765`。
- **识别不到游戏窗口**：确认雀魂窗口未最小化，且标题包含 `config/regions.json` 中的关键字；工具已默认排除控制台与 IDE 窗口。
- **副露识别不全**：确认 `http://127.0.0.1:8765` 中“区域标定”画面的绿色 `m:self` 框覆盖完整副露区域，且右侧未被其他窗口遮挡。
- **无 OpenCV 报错**：主流程完全不依赖 OpenCV；仅 `tools/roi_picker.py` 需要可选安装的 `opencv-python`。

---

## 后续路线图

- [ ] 接入外部强 AI 引擎（如 Mortal / Akochan）的标准化适配器实现（基于 `src/engine/base.py`）
- [ ] 更丰富的四家暗杠/加杠识别与高分辨率（2K/4K）自动回归样本集
- [ ] 完善自定义按钮模板（`kan.png` / `ron.png` / `tsumo.png` / `riichi.png`）与局数自动识别
- [ ] GitHub Release 自动构建打包工作流

---

## 隔离开发（Git Worktree）与验收流程

后续所有新功能与修复按“一个功能一个 worktree”隔离开发，自动化验证通过并由你完成实机验收后合并回 `main`：

- 完整流程：[docs/WORKTREE_WORKFLOW.md](docs/WORKTREE_WORKFLOW.md)
- 实机验收与私有转公开清单：[docs/ACCEPTANCE_CHECKLIST.md](docs/ACCEPTANCE_CHECKLIST.md)
- 快捷脚本：`.\tools\worktree.ps1 new|list|verify|merge|remove`

## 参与贡献与协议

欢迎提交 Issue 或 Pull Request，详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)。

本项目原创源码与文档基于 [MIT License](LICENSE) 开源；详见 [NOTICE](NOTICE) 了解第三方游戏素材范围。
