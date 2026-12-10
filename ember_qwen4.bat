@echo off
setlocal
rem Ember v2 quick launcher for Ember-4-35B-A3B (Qwen4-35B-A3B EXL3 + 128K QSA + MTP).
rem Usage: ember_qwen4.bat [model_dir] [context]
cd /d "%~dp0"
set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0Ember-4-35B-A3B"
set "CTX=%~2"
if "%CTX%"=="" set "CTX=131072"
if not exist "%MODEL_DIR%\tokenizer.json" (
    echo Model directory not found: %MODEL_DIR%
    echo Download it first: hf download Kryzern/Ember-4-35B-A3B --local-dir Ember-4-35B-A3B
    pause & exit /b 1
)
if not exist "%~dp0qwen4_worker.exe" (
    echo qwen4_worker.exe not found next to this script. Download it from GitHub Releases.
    pause & exit /b 1
)
echo Starting Ember Engine v2 (Ember-4-35B-A3B, ctx=%CTX%) on http://127.0.0.1:19124/v1 ...
python "%~dp0ember_qwen4_serve.py" --model "%MODEL_DIR%" --worker "%~dp0qwen4_worker.exe" --max-context %CTX% --port 19124 --bind 127.0.0.1
