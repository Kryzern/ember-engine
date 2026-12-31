@echo off
setlocal
rem Ember-Glimmer worker for AMD RDNA4 GPUs (RX 9070 / 9060 series). Needs the AMD HIP SDK and the MSVC 14.4x toolset.
rem Usage: src\glimmer\build_glimmer_hip.cmd   (set EMBER_HIP_ARCH to override gfx1201)
set "HERE=%~dp0"
if not defined EMBER_HIP_ARCH set "EMBER_HIP_ARCH=gfx1201"

if not defined HIP_PATH (
    echo HIP_PATH is not set. Install the AMD HIP SDK for Windows, then open a new terminal.
    exit /b 1
)
set "HIPCC=%HIP_PATH%\bin\hipcc.exe"
if not exist "%HIPCC%" set "HIPCC=%HIP_PATH%\bin\hipcc.bat"
if not exist "%HIPCC%" (
    echo hipcc not found under %HIP_PATH%\bin
    exit /b 1
)

rem HIP's Clang cannot compile against the MSVC 14.5x C++ library (Visual Studio 2026), so pick a 14.4x toolset.
set "VCVARS="
set "VCVER="
for %%R in ("%ProgramFiles%\Microsoft Visual Studio" "%ProgramFiles(x86)%\Microsoft Visual Studio") do (
    for /d %%Y in ("%%~R\*") do for /d %%E in ("%%~Y\*") do (
        for /d %%T in ("%%~E\VC\Tools\MSVC\14.4*") do (
            set "VCVARS=%%~E\VC\Auxiliary\Build\vcvarsall.bat"
            set "VCVER=%%~nxT"
        )
    )
)
if not defined VCVARS (
    echo No MSVC 14.4x toolset found. In Visual Studio Installer, choose Modify, then Individual components, and add
    echo "MSVC v143 - VS 2022 C++ x64/x86 build tools (v14.44)".
    exit /b 1
)
rem A developer prompt already set up for another toolset would otherwise leak its headers into this build.
set "INCLUDE="
set "LIB="
set "VSCMD_VER="
call "%VCVARS%" x64 -vcvars_ver=%VCVER% >nul
if errorlevel 1 exit /b 1
echo Using MSVC %VCVER%

if not exist "%HERE%build" mkdir "%HERE%build"

rem src\rocm\include comes first so the sources' CUDA includes resolve to the HIP stand-ins.
call "%HIPCC%" -x hip -std=c++20 -O3 -Xarch_device -ffast-math --offload-arch=%EMBER_HIP_ARCH% ^
  -DHIP_DISABLE_WARP_SYNC_BUILTINS -DNOMINMAX -D_USE_MATH_DEFINES ^
  -I "%HERE%..\rocm\include" ^
  "%HERE%glimmer_worker.cu" ^
  -o "%HERE%build\glimmer_worker.exe"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo BUILD OK: %HERE%build\glimmer_worker.exe (%EMBER_HIP_ARCH%)
