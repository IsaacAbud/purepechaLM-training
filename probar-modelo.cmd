@echo off
setlocal
set "PYTHON_EXE=%~dp0.local\inference-cuda-venv\Scripts\python.exe"
set "ADAPTER=%~dp0.local\runs\translategemma4b_qlora_holdout90_10_v1\run\adapter"
if not exist "%PYTHON_EXE%" (
  echo Falta el entorno local. Consulta la seccion Probar el modelo en Windows de README.md.
  exit /b 1
)
if not exist "%ADAPTER%\adapter_model.safetensors" (
  echo Falta el adaptador extraido en "%ADAPTER%".
  exit /b 1
)
"%PYTHON_EXE%" -X utf8 "%~dp0scripts\translate_local.py" "%ADAPTER%" %* --interactive --output "%~dp0.local\analysis\holdout90_10_v1\manual_tests.jsonl"
exit /b %errorlevel%
