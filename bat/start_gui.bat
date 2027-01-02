@echo off
cd /d "%~dp0.."
set MT_RTMPOSE=1
echo [*] Starting MT Sign Language Translator GUI...
".\venv\Scripts\python.exe" main_gui.py
pause
