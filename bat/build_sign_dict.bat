@echo off
cd /d "%~dp0.."
echo [*] Building text-to-sign skeleton dictionary index...
".\venv\Scripts\python.exe" src\modules\sign_player.py build %*
if errorlevel 1 goto :error
echo [v] Sign dictionary index build completed.
pause
exit /b 0

:error
echo [!] An error occurred. Please check the output above.
pause
exit /b 1
