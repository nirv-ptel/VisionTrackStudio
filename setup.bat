@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title VisionTrack Studio - Setup
color 0B
REM ===========================================================================
REM  One-time installer / updater for running VisionTrack Studio from source.
REM    setup.bat          keep the existing .venv, or create it with the newest
REM                       Python 3.10 - 3.14 that is installed
REM    setup.bat 3.14     (re)create .venv with exactly that Python version
REM  PyTorch is chosen for the graphics card of this PC:
REM    NVIDIA -> CUDA build, Intel Arc -> XPU build, AMD Radeon RX 7000/9000 and
REM    Ryzen AI graphics -> ROCm build (Python 3.10 - 3.13), otherwise CPU build.
REM ===========================================================================
set "WANTPY=%~1"
if not exist "logs" mkdir "logs"
set "LOG=%~dp0logs\setup_log.txt"
set "REPORT=%~dp0logs\setup_report.txt"
echo.>> "%LOG%"
echo ===== setup %DATE% %TIME% %*>> "%LOG%"
echo RUNNING> "%REPORT%"

echo.
echo  ==============================================================
echo     VisionTrack Studio  -  setup
echo  ==============================================================
echo.

REM ---------- which Python versions are installed (3.10 - 3.14) ----------
for %%V in (3.14 3.13 3.12 3.11 3.10) do call :probe %%V
set "FOUND="
for %%K in (314 313 312 311 310) do if defined PY_%%K set "FOUND=!FOUND! %%K"
echo installed pythons:!FOUND!>> "%LOG%"

set "VENVPY=%~dp0.venv\Scripts\python.exe"
set "VENVVER="
if exist "%VENVPY%" (
    "%VENVPY%" -c "import sys; print(*sys.version_info[:2], sep='.')" > "logs\venv_version.txt" 2>nul
    set /p VENVVER=<"logs\venv_version.txt"
)
REM A .venv copied from another PC points to a Python that is not on this PC and
REM cannot run at all ("No Python at ..."). Put it aside and make a new one.
if exist "%VENVPY%" if not defined VENVVER (
    echo  NOTE: The existing .venv was made on another PC and does not work here.
    echo        A new environment will be created.
    echo existing .venv cannot run - made on another PC - recreating it>> "%LOG%"
    if exist ".venv_broken" rmdir /s /q ".venv_broken"
    move ".venv" ".venv_broken" >nul 2>&1
    if exist ".venv" (
        echo  ERROR: Could not replace .venv - close VisionTrack Studio and run setup again.
        echo FAILED - .venv in use> "%REPORT%"
        pause
        exit /b 1
    )
    echo        The old environment was moved to .venv_broken - you can delete that folder.
)

set "DETPY="
for %%K in (314 313 312 311 310) do if not defined DETPY if defined PY_%%K set "DETPY=!PY_%%K!"
if not defined DETPY if defined VENVVER set DETPY="%VENVPY%"
if not defined DETPY goto :nopython

REM ---------- graphics card -> PyTorch build ----------
echo  [1/6] Checking the graphics card...
set "FLAVOR=cpu"
set "TURL=https://download.pytorch.org/whl/cpu"
set "PYMAX=3.14"
set "GDESC=unknown"
set "GWARN="
%DETPY% "%~dp0tools\detect_gpu.py" --batch > "logs\gpu_detect.txt" 2>> "%LOG%"
for /f "usebackq tokens=1-5 delims=|" %%a in ("logs\gpu_detect.txt") do (
    set "FLAVOR=%%a"
    set "TURL=%%b"
    set "PYMAX=%%c"
    set "GDESC=%%d"
    set "GWARN=%%e"
)
echo        !GDESC!
if defined GWARN echo        NOTE: !GWARN!
echo gpu: !FLAVOR! / !GDESC! / !GWARN!>> "%LOG%"

REM ---------- choose the Python for .venv ----------
set "PYCMD="
if defined WANTPY (
    set "K=!WANTPY:.=!"
    for %%K in (!K!) do if defined PY_%%K set "PYCMD=!PY_%%K!"
    if not defined PYCMD (
        echo.
        echo  ERROR: Python !WANTPY! was not found on this PC.
        echo         Installed versions:!FOUND!
        echo         Install it from https://www.python.org/downloads/ and run setup again.
        echo FAILED - python !WANTPY! not found> "%REPORT%"
        pause
        exit /b 1
    )
    if defined VENVVER if not "!VENVVER!"=="!WANTPY!" (
        set "OLD=.venv_old_py!VENVVER:.=!"
        if exist "!OLD!" rmdir /s /q "!OLD!"
        move ".venv" "!OLD!" >nul 2>&1
        if exist ".venv" (
            echo  ERROR: Could not replace .venv - close VisionTrack Studio and run setup again.
            echo FAILED - .venv in use> "%REPORT%"
            pause
            exit /b 1
        )
        echo        The old Python !VENVVER! environment was kept as !OLD!
        set "VENVVER="
    )
    set "FINALVER=!WANTPY!"
) else if defined VENVVER (
    set "FINALVER=!VENVVER!"
) else (
    set "ORDER=314 313 312 311 310"
    if "!PYMAX!"=="3.13" set "ORDER=313 312 311 310 314"
    for %%K in (!ORDER!) do if not defined PYCMD if defined PY_%%K (
        set "PYCMD=!PY_%%K!"
        set "FINALVER=%%K"
    )
    set "FINALVER=!FINALVER:~0,1!.!FINALVER:~1!"
)
echo python for .venv: !FINALVER! (!PYCMD!)>> "%LOG%"

if "!FLAVOR:~0,4!"=="rocm" if "!FINALVER!"=="3.14" (
    echo        NOTE: AMD GPU support needs Python 3.10 - 3.13. This .venv uses Python 3.14,
    echo              so the CPU build is installed. For the GPU run:  setup.bat 3.13
    set "FLAVOR=cpu"
    set "TURL=https://download.pytorch.org/whl/cpu"
)

REM ---------- virtual environment ----------
if not exist "%VENVPY%" (
    echo  [2/6] Creating the Python !FINALVER! environment...
    !PYCMD! -m venv .venv >> "%LOG%" 2>&1
    if errorlevel 1 (
        echo  ERROR: Could not create the virtual environment.
        echo FAILED - venv> "%REPORT%"
        pause
        exit /b 1
    )
) else (
    echo  [2/6] Using the existing Python !FINALVER! environment.
)
set "VPY=%VENVPY%"
"%VPY%" -m pip install --upgrade pip wheel >> "%LOG%" 2>&1

REM ---------- PyTorch for this graphics card ----------
"%VPY%" "%~dp0tools\setup_helper.py" torch-ok !FLAVOR! >nul 2>&1
if errorlevel 1 (
    echo  [3/6] Installing PyTorch - !FLAVOR! build. This is a big download, please wait...
    "%VPY%" -m pip uninstall -y torch torchvision >> "%LOG%" 2>&1
    if "!FLAVOR:~0,4!"=="rocm" "%VPY%" -m pip install numpy pillow filelock typing-extensions sympy networkx jinja2 fsspec setuptools >> "%LOG%" 2>&1
    "%VPY%" -m pip install torch torchvision --index-url !TURL! >> "%LOG%" 2>&1
    if errorlevel 1 (
        echo        The !FLAVOR! build could not be installed - installing the CPU build instead.
        echo torch !FLAVOR! install failed, falling back to cpu>> "%LOG%"
        set "FLAVOR=cpu"
        "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu >> "%LOG%" 2>&1
        if errorlevel 1 "%VPY%" -m pip install torch torchvision >> "%LOG%" 2>&1
    )
) else (
    echo  [3/6] PyTorch for this graphics card is already installed.
)

REM ---------- app requirements ----------
echo  [4/6] Installing application packages...
"%VPY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo  ERROR: Package installation failed. Check the internet connection and run setup.bat again.
    echo         Details: logs\setup_log.txt
    echo FAILED - requirements> "%REPORT%"
    pause
    exit /b 1
)
REM CLIP text encoder used by AI auto-labelling (installed from a zip, git is not needed)
"%VPY%" -c "import clip" >nul 2>&1
if errorlevel 1 (
    "%VPY%" -m pip install "https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip" >> "%LOG%" 2>&1
    if errorlevel 1 "%VPY%" -m pip install "git+https://github.com/ultralytics/CLIP.git" >> "%LOG%" 2>&1
)

REM ---------- verify + shortcut ----------
echo  [5/6] Checking installation...
"%VPY%" "%~dp0tools\setup_helper.py" verify "%REPORT%"
if errorlevel 1 (
    echo  ERROR: Something is missing. Details: logs\setup_log.txt
    pause
    exit /b 1
)
echo  [6/6] Creating the desktop shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\VisionTrack Studio.lnk'); $s.TargetPath='%~dp0.venv\Scripts\pythonw.exe'; $s.Arguments='\"%~dp0main.py\"'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0app\assets\icon.ico'; $s.Description='VisionTrack Studio'; $s.Save()" >nul 2>nul

echo.
echo  ==============================================================
echo     Setup complete.
echo     Start the app with run.bat or the "VisionTrack Studio"
echo     shortcut on your Desktop.
echo  ==============================================================
if defined GWARN echo     NOTE: !GWARN!
echo.
choice /c YN /m "  Start VisionTrack Studio now"
if errorlevel 2 exit /b 0
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py"
exit /b 0

:nopython
echo  ERROR: Python 3.10 - 3.14 was not found.
echo.
echo      1. Download Python 3.13 or 3.14 from https://www.python.org/downloads/
echo      2. During install TICK "Add python.exe to PATH"
echo      3. Run this setup.bat again
echo.
echo FAILED - no python> "%REPORT%"
start "" "https://www.python.org/downloads/"
pause
exit /b 1

REM ---------- helper: is Python X.Y installed? sets PY_XY to the command ----------
:probe
set "V=%~1"
set "KEY=%V:.=%"
set "PY_%KEY%="
py -%V% -c "import sys" >nul 2>nul && (set "PY_%KEY%=py -%V%" & goto :eof)
for /f "tokens=1,2 delims=." %%a in ("%V%") do python -c "import sys; sys.exit(0 if sys.version_info[:2] == (%%a, %%b) else 1)" >nul 2>nul && set "PY_%KEY%=python"
goto :eof
