@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title VisionTrack Studio - get the latest code from GitHub
REM Downloads the newest code from GitHub into this folder (git pull).
REM Your projects, weights, logs and settings are not touched - they are not in git.

where git >nul 2>nul
if errorlevel 1 (
    echo  Git is not installed. Install it from https://git-scm.com/download/win
    start "" "https://git-scm.com/download/win"
    pause
    exit /b 1
)
if not exist ".git" (
    echo  This folder is not a git copy. On a new PC first run:
    echo     git clone https://github.com/yourname/VisionTrackStudio.git
    pause
    exit /b 1
)
git pull
if errorlevel 1 (
    echo.
    echo  Pull failed - read the message above.
    pause
    exit /b 1
)
echo.
echo  Up to date. If requirements.txt changed, run setup.bat once.
if not exist ".venv\Scripts\python.exe" echo  This PC has no .venv yet - run setup.bat now.
pause
