@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Codex Desktop (Glimmer 8083)

set "CURL=%SystemRoot%\System32\curl.exe"
set "FINDSTR=%SystemRoot%\System32\findstr.exe"
set "PING=%SystemRoot%\System32\PING.EXE"
set "PY=%~dp0runtime\python\python.exe"
if not exist "%PY%" set "PY=python"

REM ---- 1. Ensure Glimmer on port 8083 is healthy ----
"%CURL%" -s -m 3 http://127.0.0.1:8083/health | "%FINDSTR%" /C:"\"status\": \"ok\"" >nul
if %errorlevel%==0 goto glimmer_ok

echo [Info] Glimmer on 8083 is not running. Starting it now (30-40s)...
start "Glimmer 8083 (Strata)" cmd /c "%~dp0start-glimmer.bat"
set "WAIT_N=0"
:wait_loop
"%CURL%" -s -m 3 http://127.0.0.1:8083/health | "%FINDSTR%" /C:"\"status\": \"ok\"" >nul
if %errorlevel%==0 goto glimmer_ok
"%PING%" -n 4 127.0.0.1 >nul
set /a WAIT_N+=1
if %WAIT_N% LSS 40 goto wait_loop
echo [Error] Timed out waiting for Glimmer on 8083. Check the Glimmer console window.
pause
exit /b 1

:glimmer_ok
REM ---- 2. Idempotent deploy of Codex provider + models.json ----
"%PY%" "%~dp0agent-configs\deploy_codex_glimmer.py" --keep-effort
if errorlevel 1 (
  echo [Error] Codex config deployment failed.
  pause
  exit /b 1
)

REM ---- 3. Open Codex Desktop ----
start "" explorer.exe shell:AppsFolder\OpenAI.Codex_2p2nqsd0c76g0!App
echo.
echo [OK] Codex Desktop launched. Default model: Muse-Glimmer 1.5 30B (127.0.0.1:8083).
"%PING%" -n 6 127.0.0.1 >nul
