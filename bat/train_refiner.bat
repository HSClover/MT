@echo off
cd /d "%~dp0.."
if not exist "data\processed\refiner_train.jsonl" (
    echo [*] Building KoBART refiner dataset...
    ".\venv\Scripts\python.exe" src\modules\build_refiner_dataset.py
    if errorlevel 1 goto :error
)
echo [*] Starting KoBART sentence refiner fine-tuning...
".\venv\Scripts\python.exe" src\modules\train_refiner.py %*
if errorlevel 1 goto :error
echo [v] KoBART refiner training completed.
pause
exit /b 0

:error
echo [!] An error occurred. Please check the output above.
pause
exit /b 1
