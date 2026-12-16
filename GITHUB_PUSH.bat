@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title VisionTrack Studio - upload code to GitHub
REM ===========================================================================
REM  Uploads the code of this folder to GitHub: git add + commit + push.
REM  First time: makes the git repository and asks for the GitHub address.
REM  Later: double-click it again after you change something.
REM  Only the code is uploaded - see .gitignore. This script never deletes files.
REM ===========================================================================

where git >nul 2>nul
if errorlevel 1 goto :nogit

if exist ".git" goto :haverepo
echo.
echo  First time: making the git repository in this folder...
git init >nul
if errorlevel 1 goto :fail
git symbolic-ref HEAD refs/heads/main
:haverepo

REM ---- name and e-mail are written into every commit ----
git config user.name >nul 2>nul
if not errorlevel 1 goto :havename
set "GN="
set /p "GN=  Your name for the commits: "
if not defined GN goto :fail
git config --global user.name "!GN!"
:havename
git config user.email >nul 2>nul
if not errorlevel 1 goto :havemail
set "GE="
set /p "GE=  Your GitHub e-mail: "
if not defined GE goto :fail
git config --global user.email "!GE!"
:havemail

REM ---- GitHub repository address - asked once ----
git remote get-url origin >nul 2>nul
if not errorlevel 1 goto :haveremote
echo.
echo  On github.com make a NEW, EMPTY repository - do not tick README, .gitignore or license.
echo  Then copy its address, for example:  https://github.com/yourname/VisionTrackStudio.git
set "URL="
set /p "URL=  Paste the GitHub repository address: "
if not defined URL goto :fail
git remote add origin "!URL!"
if errorlevel 1 goto :fail
:haveremote
set "ORIGIN="
for /f "delims=" %%U in ('git remote get-url origin') do set "ORIGIN=%%U"
echo.
echo  GitHub repository: !ORIGIN!

REM ---- add + commit the changed code files ----
git -c core.safecrlf=false add -A
if errorlevel 1 goto :fail
git diff --cached --quiet
if not errorlevel 1 goto :nochange
echo.
echo  Changed code files:
git status --short
echo.
set "DEFMSG=update"
git rev-parse --verify --quiet HEAD >nul 2>nul
if errorlevel 1 set "DEFMSG=first upload of the VisionTrack Studio code"
set "MSG=%~1"
if not defined MSG set /p "MSG=  Short note about this change, or just press Enter: "
if not defined MSG set "MSG=!DEFMSG!"
git commit -q -m "!MSG!"
if errorlevel 1 goto :fail
goto :push

:nochange
git rev-parse --verify --quiet HEAD >nul 2>nul
if errorlevel 1 goto :empty
echo  No changed code files since the last upload - checking that GitHub is up to date.

REM ---- upload ----
:push
echo.
echo  Uploading to GitHub - the first time a browser window asks you to sign in...
git push -u origin HEAD
if errorlevel 1 goto :pushfail
echo.
echo  Done - the code is on GitHub:  !ORIGIN!
pause
exit /b 0

:pushfail
echo.
echo  Upload failed - see the message above. Usual reasons:
echo    1. The GitHub repository is not empty - it was made with a README.
echo       Make a new EMPTY repository and give its address below.
echo    2. The address is wrong - give the right address below.
echo    3. Sign-in was cancelled or there is no internet - just run this again later.
echo  Your commit is saved on this PC - nothing is lost.
echo.
choice /c YN /m "  Give a new GitHub address and try again"
if errorlevel 2 goto :stop
set "URL="
set /p "URL=  Paste the GitHub repository address: "
if not defined URL goto :stop
git remote set-url origin "!URL!"
if errorlevel 1 goto :fail
set "ORIGIN=!URL!"
goto :push

:empty
echo.
echo  There are no code files to upload in this folder.
goto :stop

:nogit
echo.
echo  Git is not installed on this PC.
echo  Install "Git for Windows" from https://git-scm.com/download/win - keep the default options -
echo  then double-click GITHUB_PUSH.bat again.
start "" "https://git-scm.com/download/win"
pause
exit /b 1

:fail
echo.
echo  Stopped - read the message above.
:stop
pause
exit /b 1
