@echo off
chcp 65001 >nul
title Hot-fix / Force-bind NVIDIA Tesla V100 Driver

net session >nul 2>&1
if errorlevel 1 (
    echo Requesting administrator privileges...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b 0
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fix_v100_driver.ps1"
echo.
pause
