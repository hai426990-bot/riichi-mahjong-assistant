# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for Riichi Mahjong Assistant (Windows).

Usage:
    pyinstaller --clean packaging/riichi_assistant.spec
"""

from pathlib import Path
import shutil

ROOT = Path(SPECPATH).resolve().parent

block_cipher = None

a = Analysis(
    [str(ROOT / "web_monitor.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "src" / "dashboard.html"), "src"),
    ],
    hiddenimports=[
        "PIL._tkinter_finder",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "cv2",
        "PySide6",
        "PyQt5",
        "PyQt6",
        "matplotlib",
        "pandas",
        "scipy",
        "sklearn",
        "IPython",
        "jupyter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RiichiMahjongAssistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=str(ROOT / "assets" / "app_icon.ico") if (ROOT / "assets" / "app_icon.ico").exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="RiichiMahjongAssistant",
)

# Copy external editable folders next to the built exe (never copy local data/)
dist_dir = Path(DISTPATH) / "RiichiMahjongAssistant"
for rel in ("config", "assets"):
    src_dir = ROOT / rel
    dst_dir = dist_dir / rel
    if src_dir.exists():
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
