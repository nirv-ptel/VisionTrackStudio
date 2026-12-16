@echo off
title VisionTrack - LALSOT route runner (keep this window open)
cd /d "%~dp0..\.."
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo VisionTrack Studio - route runner
echo Claude sends the steps (images, auto-labels, training, tracking, comparison) to this window.
echo Keep it open. Progress is also written to tools\route\route_log.txt
echo.
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: .venv not found - run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "tools\route\route_runner.py"
echo.
echo Runner finished.
pause
