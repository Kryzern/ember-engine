@echo off
rem ember-serve build: cached-object nvcc build for Ember-2-Mini (GGUF + DFlash2 server).
rem Usage: apps\ember-serve\build_serve.cmd [clean]
setlocal
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
set "SNAP=%ROOT%\src\serving\exec_snapshot"
if "%EMBER_SERVE_BUILD_OUT%"=="" (set "OUT=%ROOT%\apps\ember-serve\build") else (set "OUT=%EMBER_SERVE_BUILD_OUT%")
if not exist "%OUT%" mkdir "%OUT%"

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

set FLAGS=-std=c++20 -O2 -lineinfo --expt-relaxed-constexpr -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120,code=compute_120 -Xcompiler "/EHsc /W3 /Zc:preprocessor" -I"%ROOT%\src" -I"%ROOT%\src\serving" -I"%SNAP%" -I"%SNAP%\kernels\glue" -I"%SNAP%\kernels\gguf"

if "%1"=="clean" del /q "%OUT%\*.obj" "%OUT%\ember-serve.exe" 2>nul
if exist "%OUT%\build.log" del /q "%OUT%\build.log" 2>nul

rem ---- device objects: leaf kernels compile when missing ----
for %%F in (
  "%SNAP%\kernels\glue\glue_norm_activation.cu"
  "%SNAP%\kernels\glue\glue_mix_control.cu"
  "%SNAP%\kernels\glue\glue_conv.cu"
  "%SNAP%\kernels\glue\glue_router.cu"
  "%SNAP%\kernels\glue\glue_attention_bias.cu"
  "%SNAP%\kernels\glue\glue_primitives.cu"
  "%SNAP%\kernels\gemv2\cuda\gemv2_moe32.cu"
  "%SNAP%\src\deviceexec\gguf_gemv_launch.cu"
) do (
  if not exist "%OUT%\%%~nF.obj" (
    echo [nvcc] %%~nxF
    nvcc %FLAGS% -c "%%F" -o "%OUT%\%%~nF.obj" >> "%OUT%\build.log" 2>&1
    if errorlevel 1 (echo FAILED %%F & type "%OUT%\build.log" & exit /b 1)
  )
)
for %%F in (
  "%SNAP%\src\deviceexec\device_kernels.cu"
  "%SNAP%\src\deviceexec\device_exec.cu"
  "%ROOT%\src\prefill\batched_kernels_basic.cu"
  "%ROOT%\src\prefill\batched_kernels_gemv.cu"
  "%ROOT%\src\prefill\batched_prefill.cu"
  "%ROOT%\src\spec\dspark.cu"
) do (
  echo [nvcc] %%~nxF
  nvcc %FLAGS% -c "%%F" -o "%OUT%\%%~nF.obj" >> "%OUT%\build.log" 2>&1
  if errorlevel 1 (echo FAILED %%F & type "%OUT%\build.log" & exit /b 1)
)

rem ---- host objects ----
for %%F in (
  "%SNAP%\src\model\gguf.cpp"
  "%SNAP%\src\model\inkling2.cpp"
  "%ROOT%\src\text\unicode.cpp"
  "%ROOT%\src\text\value.cpp"
  "%ROOT%\src\text\pretokenize.cpp"
  "%ROOT%\src\text\tokenizer.cpp"
  "%ROOT%\src\text\jinja.cpp"
  "%ROOT%\src\text\chat.cpp"
  "%ROOT%\src\serve\openai_chat.cpp"
  "%ROOT%\src\serve\chat_session.cpp"
  "%ROOT%\src\serving\gguf_tokenizer.cpp"
  "%ROOT%\src\serving\serve_engine.cpp"
  "%ROOT%\src\serving\conversation.cpp"
  "%ROOT%\src\serving\detokenize.cpp"
  "%ROOT%\src\serving\completion_service.cpp"
  "%ROOT%\src\serving\http_server.cpp"
) do (
  echo [nvcc-host] %%~nxF
  nvcc %FLAGS% -c "%%F" -o "%OUT%\%%~nF.obj" >> "%OUT%\build.log" 2>&1
  if errorlevel 1 (echo FAILED %%F & type "%OUT%\build.log" & exit /b 1)
)

rem ---- app + link ----
echo [nvcc-host] main.cpp
nvcc %FLAGS% -c "%ROOT%\apps\ember-serve\main.cpp" -o "%OUT%\main.obj" >> "%OUT%\build.log" 2>&1
if errorlevel 1 (echo FAILED main.cpp & type "%OUT%\build.log" & exit /b 1)

echo [link] ember-serve.exe
nvcc -o "%OUT%\ember-serve.exe" "%OUT%\main.obj" "%OUT%\gguf.obj" "%OUT%\inkling2.obj" "%OUT%\unicode.obj" "%OUT%\value.obj" "%OUT%\pretokenize.obj" "%OUT%\tokenizer.obj" "%OUT%\jinja.obj" "%OUT%\chat.obj" "%OUT%\openai_chat.obj" "%OUT%\chat_session.obj" "%OUT%\gguf_tokenizer.obj" "%OUT%\serve_engine.obj" "%OUT%\conversation.obj" "%OUT%\detokenize.obj" "%OUT%\completion_service.obj" "%OUT%\http_server.obj" "%OUT%\glue_norm_activation.obj" "%OUT%\glue_mix_control.obj" "%OUT%\glue_conv.obj" "%OUT%\glue_router.obj" "%OUT%\glue_attention_bias.obj" "%OUT%\glue_primitives.obj" "%OUT%\gemv2_moe32.obj" "%OUT%\device_kernels.obj" "%OUT%\gguf_gemv_launch.obj" "%OUT%\device_exec.obj" "%OUT%\batched_kernels_basic.obj" "%OUT%\batched_kernels_gemv.obj" "%OUT%\batched_prefill.obj" "%OUT%\dspark.obj" ws2_32.lib >> "%OUT%\build.log" 2>&1
if errorlevel 1 (echo LINK FAILED & type "%OUT%\build.log" & exit /b 1)
echo BUILD OK: %OUT%\ember-serve.exe
exit /b 0
