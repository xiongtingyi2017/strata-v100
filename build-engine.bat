@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul

REM ============================================================
REM  Strata local engine build for Tesla V100 (sm_70), CUDA 12.x
REM    build-engine.bat                   -> bin\strata-glimmer.exe (v6.3; GLIMMER_PREFILL_VLOAD=1 enables kVLoad)
REM    build-engine.bat glimmer           -> bin\strata-glimmer.exe
REM    build-engine.bat qwen4-portable    -> bin\strata.exe (engine 0.1.96, q4_lite, AVX2 baseline, static MSVC)
REM  Toolchain discovery: VCVARS env -> active cl -> vswhere -> drive-root scan.
REM  Custom installs: set VCVARS=C:\path\to\vcvars64.bat and CUDA=C:\path\to\cuda before running.
REM ============================================================

set "ROOT=%~dp0"
set "SRC=%ROOT%src\Strata-main"
set "PROJ=%SRC%\engine"
set "BUILD=%SRC%\build-glimmer70"
set "TARGET=strata-glimmer"
set "OUT=strata-glimmer.exe"
set "BIN_OUT=strata-glimmer.exe"
set "GEOM="
set "EXTRA=-DSTRATA_BUILD_GLIMMER=ON"

if /i "%~1"=="qwen4-portable" (
  set "BUILD=%ROOT%build-qwen4-portable"
  set "TARGET=strata"
  set "OUT=strata.exe"
  set "BIN_OUT=strata.exe"
  set "GEOM=-DSTRATA_GEOMETRY=q4_lite"
  set "EXTRA=-DSTRATA_PORTABLE=ON -DSTRATA_Q4S=ON"
)

REM ---- Locate CMake (prefer bundled portable cmake, fallback to PATH) ----
set "CMAKE=%ROOT%tools\cmake-3.31.6-windows-x86_64\bin\cmake.exe"
if not exist "%CMAKE%" set "CMAKE=cmake"

REM ---- Locate CUDA (prefer v12.8 default path, fallback to CUDA env or CUDA_PATH) ----
set "CUDA_DIR=%CUDA%"
if not defined CUDA_DIR set "CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
if not exist "%CUDA_DIR%\bin\nvcc.exe" if defined CUDA_PATH set "CUDA_DIR=%CUDA_PATH%"

REM ---- Locate MSVC environment (1: user VCVARS, 2: active cl, 3: vswhere, 4: root scan) ----
set "VS_ROOT="
if defined VCVARS if exist "%VCVARS%" goto vcvars_ready

where cl >nul 2>&1
if %errorlevel%==0 (
  set "MSVC_ALREADY_ACTIVE=1"
  goto msvc_ready
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VS_ROOT=%%i"

if not defined VS_ROOT for /d %%D in (C:\* D:\*) do call :try_vs_root "%%D"
if not defined VS_ROOT for /d %%P in ("%ProgramFiles%\Microsoft Visual Studio\2022\*" "%ProgramFiles%\Microsoft Visual Studio\2019\*") do call :try_vs_root "%%P"

if defined VS_ROOT if exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"

:vcvars_ready
if not exist "%VCVARS%" (
  echo [ERR] Visual Studio C++ toolchain vcvars64.bat not found.
  echo       Install VS 2022 with the Desktop C++ workload, or run from an "x64 Native Tools Command Prompt",
  echo       or set VCVARS=C:\path\to\vcvars64.bat before calling this script.
  pause & exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 ( echo [ERR] vcvars64 failed: %VCVARS% & pause & exit /b 1 )

:msvc_ready
if not exist "%CUDA_DIR%\bin\nvcc.exe" (
  echo [ERR] nvcc not found in %CUDA_DIR%\bin. Install CUDA Toolkit 12.x or set CUDA / CUDA_PATH to its root folder.
  pause & exit /b 1
)

REM ---- Put Ninja on PATH if found next to VS ----
if not defined VS_ROOT for %%i in ("%VCVARS%\..\..\..\..") do set "VS_ROOT=%%~fi"
set "NINJA_DIR=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
if exist "%NINJA_DIR%\ninja.exe" (
  set "PATH=%NINJA_DIR%;%CUDA_DIR%\bin;%ROOT%tools\cmake-3.31.6-windows-x86_64\bin;%PATH%"
) else (
  set "PATH=%CUDA_DIR%\bin;%ROOT%tools\cmake-3.31.6-windows-x86_64\bin;%PATH%"
)

set "CUDA_PATH=%CUDA_DIR%"
set "CUDAToolkit_ROOT=%CUDA_DIR%"

echo [Info] Using vcvars64: %VCVARS%
echo [Info] Using CUDA:     %CUDA_DIR%
echo [Info] Using CMake:    %CMAKE%

"%CMAKE%" -S "%PROJ%" -B "%BUILD%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_Q6K_EXPERTS=ON ^
  -DSTRATA_Q4S=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=70 ^
  -DSTRATA_OWN_CPU_QUANT=OFF ^
  -DSTRATA_EXPERIMENTAL_SM60=ON ^
  %GEOM% %EXTRA%
if errorlevel 1 ( echo [ERR] cmake configure failed & pause & exit /b 1 )

"%CMAKE%" --build "%BUILD%" --target %TARGET% -j 12
if errorlevel 1 ( echo [ERR] build failed & pause & exit /b 1 )

if not exist "%ROOT%bin" mkdir "%ROOT%bin"
copy /Y "%BUILD%\%OUT%" "%ROOT%bin\%BIN_OUT%" >nul
echo [OK] Updated %ROOT%bin\%BIN_OUT%
pause
exit /b 0

:try_vs_root
if defined VS_ROOT exit /b 0
if exist "%~1\VC\Auxiliary\Build\vcvars64.bat" set "VS_ROOT=%~1"
exit /b 0
