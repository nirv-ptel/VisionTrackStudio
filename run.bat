@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo VisionTrack Studio is not installed yet. Running setup first...
    call "%~dp0setup.bat"
    exit /b
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py" %*
