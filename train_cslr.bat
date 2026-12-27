@echo off
cd /d "%~dp0"
set MT_RTMPOSE=1
echo === CSLR (BiGRU + CTC) Build / Train / Eval ===
"M:\MT\venv\Scripts\python.exe" "src\modules\cslr.py" build --classes 200 --min-glosses 2
if errorlevel 1 goto :end
"M:\MT\venv\Scripts\python.exe" "src\modules\cslr.py" train --epochs 30 --batch-size 16
if errorlevel 1 goto :end
"M:\MT\venv\Scripts\python.exe" "src\modules\cslr.py" eval
:end
pause
