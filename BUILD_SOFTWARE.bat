@echo off
setlocal EnableExtensions EnableDelayedExpansion
REM ===========================================================================
REM  Builds the standalone VisionTrack Studio software for other PCs.
REM  The other PC needs NO Python - any Python version (or none) is fine.
REM  Each edition carries the PyTorch build for one kind of graphics card and
REM  falls back to the CPU when that card is missing.
REM
REM    BUILD_SOFTWARE.bat           NVIDIA GTX 900 ... RTX 40, driver 528+   (zip ~3 GB)
REM    BUILD_SOFTWARE.bat rtx50     NVIDIA GTX 16xx ... RTX 50, driver 580+  (zip ~2.4 GB)
REM    BUILD_SOFTWARE.bat intel     Intel Arc A/B series, Core Ultra (Arc graphics)
REM    BUILD_SOFTWARE.bat amd7000   AMD Radeon RX 7000 / PRO W7000, Radeon 780M  (Python 3.10-3.13)
REM    BUILD_SOFTWARE.bat amd9000   AMD Radeon RX 9000 / AI PRO R9700           (Python 3.10-3.13)
REM    BUILD_SOFTWARE.bat cpu       CPU only, smallest                        (zip ~0.7 GB)
REM                                 (BUILD_SOFTWARE_CPU.bat does the same)
REM ===========================================================================
cd /d "%~dp0"
set "EDITION=GPU"
set "FLAVOR=cu126"
set "TPIN=torch==2.14.0 torchvision==0.29.0"
set "TURL=https://download.pytorch.org/whl/cu126"
if /i "%~1"=="cpu" set "EDITION=CPU"
if /i "%~1"=="rtx50" (
    set "EDITION=GPU_RTX50"
    set "FLAVOR=cu130"
    set "TURL=https://download.pytorch.org/whl/cu130"
)
if /i "%~1"=="intel" (
    set "EDITION=GPU_INTEL"
    set "FLAVOR=xpu"
    set "TPIN=torch torchvision"
    set "TURL=https://download.pytorch.org/whl/xpu"
)
if /i "%~1"=="amd7000" (
    set "EDITION=GPU_AMD_RX7000"
    set "FLAVOR=rocm-gfx110X-all"
    set "TPIN=torch torchvision"
    set "TURL=https://repo.amd.com/rocm/whl/gfx110X-all/"
)
if /i "%~1"=="amd9000" (
    set "EDITION=GPU_AMD_RX9000"
    set "FLAVOR=rocm-gfx120X-all"
    set "TPIN=torch torchvision"
    set "TURL=https://repo.amd.com/rocm/whl/gfx120X-all/"
)
set "VER=1.3"

title VisionTrack Studio - build %EDITION% edition
for %%I in ("%~dp0..") do set "PARENT=%%~fI"
set "REPORT=%PARENT%\VisionTrackStudio_Software"
if not exist "%REPORT%" mkdir "%REPORT%"
set "LOG=%REPORT%\build_log_%EDITION%.txt"
set "STATUS=%REPORT%\build_status_%EDITION%.txt"
set "TESTREPORT=%REPORT%\selftest_report_%EDITION%.txt"
echo RUNNING> "%STATUS%"
echo VisionTrack Studio %EDITION% build %DATE% %TIME%> "%LOG%"

echo.
echo  ==============================================================
echo     VisionTrack Studio  -  build standalone software
echo     Edition: %EDITION%
echo     This takes 15-40 minutes. Keep this window open.
echo  ==============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo  ERROR: .venv not found - run setup.bat once on this PC first.
    echo no .venv>> "%LOG%"
    goto :fail
)

if /i "%EDITION%"=="CPU" goto :env_cpu

REM ------------------------------------------------------------------ GPU environment
REM the GPU build needs ~20 GB: use the drive with the most free space
set "BIG="
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "$d = Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Free -gt 20GB -and $_.Root.Length -eq 3 } | Sort-Object Free -Descending | Select-Object -First 1; if ($d) { $d.Root }"`) do set "BIG=%%D"
if not defined BIG (
    echo  ERROR: The GPU build needs about 20 GB free space on one drive.
    echo no drive with 20 GB free>> "%LOG%"
    goto :fail
)
set "WORKROOT=%BIG%VisionTrack_Build"
set "OUTROOT=%BIG%VisionTrackStudio_Software_%EDITION%"
set "ZIPNAME=VisionTrack_Studio_v%VER%_Windows_%EDITION%"
set "GVENV=%WORKROOT%\venv_%FLAVOR%"
set "BPY=%GVENV%\Scripts\python.exe"
if not exist "%WORKROOT%\tmp" mkdir "%WORKROOT%\tmp"
REM older builds kept a single venv_gpu (CUDA 13.0): keep it as venv_cu130
if exist "%WORKROOT%\venv_gpu\Scripts\python.exe" if not exist "%WORKROOT%\venv_cu130" move "%WORKROOT%\venv_gpu" "%WORKROOT%\venv_cu130" >> "%LOG%" 2>&1
REM an older CUDA 13.0 build in the plain GPU folder becomes the RTX 50 edition instead of being overwritten
set "OLDTV=%OUTROOT%\VisionTrack Studio\_internal\torch\version.py"
if /i "%EDITION%"=="GPU" if exist "%OLDTV%" findstr /c:"+cu130" "%OLDTV%" >nul 2>&1 && if not exist "%BIG%VisionTrackStudio_Software_GPU_RTX50" (
    move "%OUTROOT%" "%BIG%VisionTrackStudio_Software_GPU_RTX50" >> "%LOG%" 2>&1
    if exist "%BIG%VisionTrackStudio_Software_GPU_RTX50\VisionTrack_Studio_v%VER%_Windows_GPU.zip" ren "%BIG%VisionTrackStudio_Software_GPU_RTX50\VisionTrack_Studio_v%VER%_Windows_GPU.zip" "VisionTrack_Studio_v%VER%_Windows_GPU_RTX50.zip"
    echo kept the earlier CUDA 13.0 build as %BIG%VisionTrackStudio_Software_GPU_RTX50>> "%LOG%"
)
REM keep big downloads and temp files off the C: drive
set "TEMP=%WORKROOT%\tmp"
set "TMP=%WORKROOT%\tmp"
set "PIP_CACHE_DIR=%WORKROOT%\pip-cache"
echo work folder: %WORKROOT%>> "%LOG%"

REM same Python as the main .venv (from .venv\pyvenv.cfg)
set "BASEPY="
for /f "usebackq tokens=1,* delims==" %%a in (".venv\pyvenv.cfg") do (
    set "K=%%a"
    if /i "!K: =!"=="home" for /f "tokens=* delims= " %%h in ("%%b") do set "BASEPY=%%h\python.exe"
)
if not exist "!BASEPY!" (
    echo  ERROR: Could not find the Python used by .venv: !BASEPY!
    echo base python not found: !BASEPY!>> "%LOG%"
    goto :fail
)
REM AMD (ROCm) PyTorch for Windows exists for Python 3.10 - 3.13 only
if /i "!FLAVOR:~0,4!"=="rocm" (
    "!BASEPY!" -c "import sys; sys.exit(0 if sys.version_info[:2] <= (3, 13) else 1)" >nul 2>&1
    if errorlevel 1 (
        set "BASEPY="
        for %%V in (3.13 3.12 3.11 3.10) do if not defined BASEPY (
            py -%%V -c "import sys; print(sys.executable)" > "%WORKROOT%\tmp\py.txt" 2>nul && set /p BASEPY=<"%WORKROOT%\tmp\py.txt"
        )
        if not defined BASEPY (
            echo  ERROR: AMD editions need Python 3.10 - 3.13 installed - install Python 3.13 from python.org.
            echo no python 3.10-3.13 for rocm>> "%LOG%"
            goto :fail
        )
    )
)

echo  [1/6] Preparing the build environment for !FLAVOR! (first time: a few GB download)...
echo [1/6] environment !FLAVOR!, base python !BASEPY!>> "%LOG%"
if not exist "%BPY%" (
    "!BASEPY!" -m venv "%GVENV%" >> "%LOG%" 2>&1
    if errorlevel 1 goto :fail
)
"%BPY%" -m pip install --upgrade pip wheel >> "%LOG%" 2>&1
"%BPY%" "%~dp0tools\setup_helper.py" torch-ok !FLAVOR! >nul 2>&1
if errorlevel 1 (
    echo         downloading PyTorch for !FLAVOR!...
    "%BPY%" -m pip uninstall -y torch torchvision >> "%LOG%" 2>&1
    if /i "!FLAVOR:~0,4!"=="rocm" "%BPY%" -m pip install numpy pillow filelock typing-extensions sympy networkx jinja2 fsspec setuptools >> "%LOG%" 2>&1
    "%BPY%" -m pip install !TPIN! --index-url !TURL! >> "%LOG%" 2>&1
    if errorlevel 1 goto :fail
)
REM all other packages: exactly the versions of the main .venv (tested together)
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\setup_helper.py" freeze "%WORKROOT%\requirements-build.txt" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
"%BPY%" -m pip install -r "%WORKROOT%\requirements-build.txt" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
"%BPY%" -m pip install "pyinstaller>=6.10" pyinstaller-hooks-contrib >> "%LOG%" 2>&1
REM CLIP text encoder: copy the tested package from the main .venv (no git / GitHub needed)
xcopy /e /i /y /q ".venv\Lib\site-packages\clip" "%GVENV%\Lib\site-packages\clip" >> "%LOG%" 2>&1
for /d %%C in (".venv\Lib\site-packages\clip-*.dist-info") do xcopy /e /i /y /q "%%~fC" "%GVENV%\Lib\site-packages\%%~nxC" >> "%LOG%" 2>&1
"%BPY%" -c "import torch, torchvision, ultralytics, clip, PySide6, lap; print('env ok: torch', torch.__version__)" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
goto :build

REM ------------------------------------------------------------------ CPU environment
:env_cpu
set "BPY=%~dp0.venv\Scripts\python.exe"
set "WORKROOT=%~dp0_build"
set "OUTROOT=%REPORT%"
set "ZIPNAME=VisionTrack_Studio_v%VER%_Windows_CPU"
echo  [1/6] Installing the packaging tool (PyInstaller)...
echo [1/6] pip install pyinstaller>> "%LOG%"
"%BPY%" -m pip install "pyinstaller>=6.10" pyinstaller-hooks-contrib >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

REM ------------------------------------------------------------------ build (both editions)
:build
set "DEST=%OUTROOT%\VisionTrack Studio"
if not exist "%OUTROOT%" mkdir "%OUTROOT%"
echo output: %DEST%>> "%LOG%"

echo  [2/6] Building the program files (slowest step)...
echo [2/6] pyinstaller>> "%LOG%"
if exist "%WORKROOT%\dist" rmdir /s /q "%WORKROOT%\dist"
if exist "%WORKROOT%\work" rmdir /s /q "%WORKROOT%\work"
"%BPY%" -m PyInstaller --noconfirm --clean --log-level WARN --distpath "%WORKROOT%\dist" --workpath "%WORKROOT%\work" "%~dp0packaging\VisionTrackStudio.spec" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail
if not exist "%WORKROOT%\dist\VisionTrack Studio\VisionTrack Studio.exe" goto :fail

echo  [3/6] Adding AI models and samples...
echo [3/6] copy weights + samples>> "%LOG%"
if exist "%DEST%" rmdir /s /q "%DEST%"
if exist "%DEST%" goto :fail
move "%WORKROOT%\dist\VisionTrack Studio" "%DEST%" >> "%LOG%" 2>&1
if not exist "%DEST%\VisionTrack Studio.exe" goto :fail
mkdir "%DEST%\weights" "%DEST%\projects" "%DEST%\samples" 2>nul
for %%F in (yolo26n.pt yoloe-26s-seg.pt mobileclip2_b.ts mobile_sam.pt) do (
    if exist "weights\%%F" copy /y "weights\%%F" "%DEST%\weights\" >> "%LOG%" 2>&1
)
for %%F in (demo_video.mp4 railview_starter_model.pt) do (
    if exist "samples\%%F" copy /y "samples\%%F" "%DEST%\samples\" >> "%LOG%" 2>&1
)
if exist "packaging\README.txt" copy /y "packaging\README.txt" "%DEST%\README.txt" >> "%LOG%" 2>&1

echo  [4/6] Testing the finished software (about 2 minutes)...
echo [4/6] selftest>> "%LOG%"
"%DEST%\VisionTrack Worker.exe" --selftest "%TESTREPORT%" >> "%LOG%" 2>&1
set "TESTRC=%errorlevel%"
REM keep the shipped folder clean (the test may create these)
if exist "%DEST%\settings.json" del /q "%DEST%\settings.json"
if exist "%DEST%\logs" rmdir /s /q "%DEST%\logs"
if not "%TESTRC%"=="0" (
    echo  ERROR: Self-test reported a problem - see %TESTREPORT%
    echo SELFTEST_FAILED> "%STATUS%"
    goto :end
)

echo  [5/6] Making the zip for copying to other PCs...
echo [5/6] zip>> "%LOG%"
if exist "%OUTROOT%\%ZIPNAME%.zip" del /q "%OUTROOT%\%ZIPNAME%.zip"
"%BPY%" -c "import shutil, sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2], sys.argv[3])" "%OUTROOT%\%ZIPNAME%" "%OUTROOT%" "VisionTrack Studio" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo  [6/6] Cleaning up temporary build files...
echo [6/6] cleanup>> "%LOG%"
if exist "%WORKROOT%\dist" rmdir /s /q "%WORKROOT%\dist"
if exist "%WORKROOT%\work" rmdir /s /q "%WORKROOT%\work"
if exist "%WORKROOT%\tmp" rmdir /s /q "%WORKROOT%\tmp"
if exist "%WORKROOT%\pip-cache" rmdir /s /q "%WORKROOT%\pip-cache"
if /i "%EDITION%"=="CPU" if exist "%WORKROOT%" rmdir /s /q "%WORKROOT%"
echo zip: %OUTROOT%\%ZIPNAME%.zip>> "%LOG%"
echo OK> "%STATUS%"
echo.
echo  ==============================================================
echo     Done.  %EDITION% edition:
echo       %DEST%
echo     Zip for other PCs:
echo       %OUTROOT%\%ZIPNAME%.zip
echo     On the other PC: unzip, then double-click "VisionTrack Studio.exe"
echo  ==============================================================
echo.
start "" explorer "%OUTROOT%"
goto :end

:fail
echo FAILED> "%STATUS%"
echo.
echo  ERROR: Build failed. Details: %LOG%
echo.

:end
pause
exit /b 0
