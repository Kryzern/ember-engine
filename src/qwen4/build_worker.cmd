@echo off
setlocal
set "HERE=%~dp0"
if not exist "%HERE%build" mkdir "%HERE%build"
where nvcc >nul 2>&1 || (
    if exist "C:\cuda-root\bin\nvcc.exe" set "PATH=C:\cuda-root\bin;%PATH%"
)
where cl >nul 2>&1 || (
    if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
    ) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
)
where nvcc >nul 2>&1 || (
    echo nvcc not found in PATH. Open a Developer Command Prompt with CUDA 13 installed.
    exit /b 1
)
nvcc -std=c++20 -O3 --use_fast_math --threads 4 -Xcompiler /EHsc,/Zc:preprocessor ^
  -gencode arch=compute_80,code=sm_80 ^
  -gencode arch=compute_86,code=sm_86 ^
  -gencode arch=compute_89,code=sm_89 ^
  -gencode arch=compute_120a,code=sm_120a ^
  -gencode arch=compute_120,code=compute_120 ^
  "%HERE%qwen4_worker.cu" ^
  -o "%HERE%build\qwen4_worker.exe"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo BUILD OK: %HERE%build\qwen4_worker.exe
