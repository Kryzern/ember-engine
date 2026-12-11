@echo off
setlocal
set "HERE=%~dp0"
if not exist "%HERE%build" mkdir "%HERE%build"
where nvcc >nul 2>&1 || (
    echo nvcc not found in PATH. Open a Developer Command Prompt with CUDA 13 installed.
    exit /b 1
)
nvcc -std=c++20 -O3 --use_fast_math -Xcompiler /EHsc,/Zc:preprocessor ^
  -gencode arch=compute_120a,code=sm_120a ^
  "%HERE%qwen4_worker.cu" ^
  -o "%HERE%build\qwen4_worker.exe"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo BUILD OK: %HERE%build\qwen4_worker.exe
