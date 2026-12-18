@echo off
rem Double-click to install Noah: checks for the programs he needs, offers to install
rem any that are missing, downloads his code and runs setup. install-noah.ps1 has to
rem sit in the same folder as this file. Nothing is installed without asking first.

if not exist "%~dp0install-noah.ps1" (
  echo install-noah.ps1 is not next to this file. Download both into the same folder.
  echo.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-noah.ps1" %*
echo.
pause
