@echo off
setlocal
set "HERE=%~dp0"
if not defined EMBER_GLIMMER_MODEL (
    if exist "F:\ember\models\Ember-Glimmer-1.5-30B-King\config.json" (
        set "EMBER_GLIMMER_MODEL=F:\ember\models\Ember-Glimmer-1.5-30B-King"
    ) else if exist "E:\ember-models\glimmer_rungs\honk-hq-4.0\config.json" (
        set "EMBER_GLIMMER_MODEL=E:\ember-models\glimmer_rungs\honk-hq-4.0"
    )
)
if not defined EMBER_DFLASH2 (
    if exist "F:\ember\models\asst-honk-2.8\model.safetensors" (
        set "EMBER_DFLASH2=F:\ember\models\asst-honk-2.8\model.safetensors"
    ) else if exist "F:\ember\models\asst-honk-3.0\model.safetensors" (
        set "EMBER_DFLASH2=F:\ember\models\asst-honk-3.0\model.safetensors"
    ) else if exist "E:\ember-models\glimmer_rungs\asst-honk-3.0\model.safetensors" (
        set "EMBER_DFLASH2=E:\ember-models\glimmer_rungs\asst-honk-3.0\model.safetensors"
    ) else if exist "F:\ember\models\asst-aktor-4.0\model.safetensors" (
        set "EMBER_DFLASH2=F:\ember\models\asst-aktor-4.0\model.safetensors"
    )
)
if not defined EMBER_GLIMMER_PORT set "EMBER_GLIMMER_PORT=19125"
if not defined EMBER_GLIMMER_CTX  set "EMBER_GLIMMER_CTX=131072"

python "%HERE%src\glimmer\ember_glimmer_serve.py" ^
  --model "%EMBER_GLIMMER_MODEL%" ^
  --worker "%HERE%src\glimmer\build\glimmer_worker.exe" ^
  --max-context "%EMBER_GLIMMER_CTX%" ^
  --port "%EMBER_GLIMMER_PORT%" ^
  %*
