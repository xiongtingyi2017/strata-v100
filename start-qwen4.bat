@echo off
setlocal
cd /d "%~dp0"
title Strata Qwen4-35B-A3B IQ4_XS (2x V100, port 8083)

set "PY=%~dp0runtime\python\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   Starting Qwen4-35B-A3B UD-IQ4_XS on 2x V100 (Engine 0.1.96)
echo   API / Web UI: http://127.0.0.1:8083  (opens browser when ready)
echo   To stop: close this window or run stop-services.bat
echo ============================================================

"%PY%" "%~dp0launch.py" qwen4 --port 8083 --open
echo.
echo Server exited (code %ERRORLEVEL%). Press any key to close...
pause >nul
