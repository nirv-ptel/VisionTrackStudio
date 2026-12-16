@echo off
REM Starts the app with a console window so error messages are visible.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %*
pause
