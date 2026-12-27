@echo off
setlocal
rem Ember v2.2 quick launcher for Ember-Glimmer-1.5-30B (Muse-Glimmer-1.5-30B EXL3 + DFlash-2 + zero-VRAM vision).
rem Usage: ember_glimmer.bat [model_dir] [context]
cd /d "%~dp0"

set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" if defined EMBER_GLIMMER_MODEL set "MODEL_DIR=%EMBER_GLIMMER_MODEL%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0Ember-Glimmer-1.5-30B"

set "CTX=%~2"
if "%CTX%"=="" if defined EMBER_GLIMMER_CTX set "CTX=%EMBER_GLIMMER_CTX%"
if "%CTX%"=="" set "CTX=131072"

if not defined EMBER_GLIMMER_PORT set "EMBER_GLIMMER_PORT=19125"

if not defined EMBER_DFLASH2 (
    if exist "%~dp0Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw\model.safetensors" (
        set "EMBER_DFLASH2=%~dp0Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw\model.safetensors"
    )
)

set "WORKER=%~dp0glimmer_worker.exe"
if not exist "%WORKER%" set "WORKER=%~dp0src\glimmer\build\glimmer_worker.exe"
if not exist "%WORKER%" (
    echo glimmer_worker.exe not found. Download it from https://huggingface.co/Kryzern/ember-engine
    pause & exit /b 1
)

set "SERVE=%~dp0ember_glimmer_serve.py"
if not exist "%SERVE%" set "SERVE=%~dp0src\glimmer\ember_glimmer_serve.py"
if not exist "%SERVE%" (
    echo ember_glimmer_serve.py not found next to this script.
    pause & exit /b 1
)

if not exist "%MODEL_DIR%\config.json" (
    echo Model directory not found: %MODEL_DIR%
    echo Download it first: hf download Kryzern/Ember-Glimmer-1.5-30B --local-dir Ember-Glimmer-1.5-30B
    pause & exit /b 1
)

echo Starting Ember Engine v2.2.0 (Ember-Glimmer-1.5-30B, ctx=%CTX%) on http://127.0.0.1:%EMBER_GLIMMER_PORT%/v1 ...
python "%SERVE%" --model "%MODEL_DIR%" --worker "%WORKER%" --max-context %CTX% --port %EMBER_GLIMMER_PORT% --bind 127.0.0.1
