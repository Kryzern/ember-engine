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
    )
)
nvcc -std=c++20 -O3 --use_fast_math -Xcompiler /EHsc,/Zc:preprocessor ^
  -gencode arch=compute_120a,code=sm_120a ^
  "%HERE%glimmer_worker.cu" ^
  -o "%HERE%build\glimmer_worker.exe"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo DEV BUILD OK: %HERE%build\glimmer_worker.exe
