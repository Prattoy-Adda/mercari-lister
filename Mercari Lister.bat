@echo off
rem Mercari Lister: prepares new photos, then opens the review page in Chrome.
rem Close this window (or press Ctrl+C) to stop it.
chcp 65001 >nul
set "PATH=C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe;%PATH%"
cd /d "C:\Users\User\mercari-lister" || goto :fail
uv run lister start
if errorlevel 1 goto :fail
exit /b 0
:fail
echo Mercari Lister stopped with an error (see above).
pause
