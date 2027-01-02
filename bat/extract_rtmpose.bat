@echo off
cd /d "%~dp0.."
echo [*] Starting RTMPose 133pt raw video extraction (incremental / resume mode)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\run_rtmpose_batch.ps1"
if errorlevel 1 goto :error
echo [v] Extraction and cache build completed.
pause
exit /b 0

:error
echo [!] An error occurred. Please check the output above.
pause
exit /b 1
