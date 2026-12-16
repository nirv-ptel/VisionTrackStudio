@echo off
REM Checks this PC: graphics card, the PyTorch build that fits it, and a full self-test of the app
REM (AI models, GPU, tracking, training, screens). Report: logs\selftest_report.txt
cd /d "%~dp0"
title VisionTrack Studio - check this PC
if not exist ".venv\Scripts\python.exe" (
    echo  Run setup.bat first.
    pause
    exit /b 1
)
if not exist "logs" mkdir "logs"
echo.
echo  Graphics card:
".venv\Scripts\python.exe" "tools\detect_gpu.py"
echo.
echo  Self-test, about 2 minutes...
".venv\Scripts\python.exe" main.py --selftest "logs\selftest_report.txt"
echo.
echo  Report saved in logs\selftest_report.txt
pause
