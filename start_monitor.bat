@echo off
cd /d "%~dp0"
echo [1/2] Checking Python packages (mss, Pillow)...
python -c "import mss, PIL" >nul 2>&1
if errorlevel 1 (
    echo Installing mss and Pillow...
    python -m pip install mss Pillow
    if errorlevel 1 (
        echo [ERROR] pip install failed.
        pause
        exit /b 1
    )
)
echo [2/2] Starting Riichi Mahjong In-Browser Overlay Monitor ...
echo Tips appear directly over Edge Mahjong Soul (click-through, no popup window).
echo Web template manager (optional): http://127.0.0.1:8765
echo Auto-saved data: data\unlabeled_tiles\ , data\logs\ , data\snapshots\
echo Keep this console open while playing (Ctrl+C to stop).
python -u web_monitor.py
pause
