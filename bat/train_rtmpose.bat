@echo off
cd /d "%~dp0.."
echo [*] Starting RTMPose 133pt training and evaluation...
".\venv\Scripts\python.exe" src\modules\word_extractor.py train --rtmpose
if errorlevel 1 goto :error
".\venv\Scripts\python.exe" src\modules\word_extractor.py eval --rtmpose
if errorlevel 1 goto :error
".\venv\Scripts\python.exe" src\modules\word_extractor.py sweep --rtmpose
if errorlevel 1 goto :error
echo [v] Training and evaluation completed.
pause
exit /b 0

:error
echo [!] An error occurred. Please check the output above.
pause
exit /b 1
