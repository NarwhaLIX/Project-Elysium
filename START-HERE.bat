@echo off
setlocal
set "PYTHONUTF8=1"
set "UV_PROJECT_ENVIRONMENT="
set "VIRTUAL_ENV="
title Project Elysium
cd /d "%~dp0"

if not exist "%~dp0bin\basalt.exe" goto :missing_bin
if exist "%~dp0.venv\Scripts\python.exe" goto :launch

set "UV="
if exist "%~dp0tools\uv\uv.exe" set "UV=%~dp0tools\uv\uv.exe"
if defined UV goto :sync_env

for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV set "UV=%%I"
if not defined UV goto :missing_uv

:sync_env
echo [Project Elysium] First launch: setting up Python server environment (.venv)...
call "%UV%" sync --locked --inexact --no-dev
if errorlevel 1 goto :sync_failed

:launch
"%~dp0bin\basalt.exe" serve --open %*
set "RC=%errorlevel%"
if not "%RC%"=="0" goto :run_failed
exit /b 0

:missing_bin
echo [Project Elysium] Error: bin\basalt.exe was not found in "%~dp0".
echo Download a prebuilt release archive or build from source before running START-HERE.bat.
pause
exit /b 1

:missing_uv
echo [Project Elysium] Error: uv was not found on PATH and tools\uv\uv.exe is absent.
echo Install Project Elysium (with pinned uv 0.12.19) using PowerShell:
echo   Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 -OutFile "$env:TEMP\elysium-install.ps1"; powershell -NoProfile -ExecutionPolicy Bypass -File "$env:TEMP\elysium-install.ps1"
echo Or install uv from https://docs.astral.sh/uv/getting-started/installation/ and re-run START-HERE.bat.
pause
exit /b 1

:sync_failed
echo [Project Elysium] Error: failed to set up the Python environment via uv sync.
pause
exit /b 1

:run_failed
echo.
echo [Project Elysium] basalt exited with code %RC%.
pause
exit /b %RC%
