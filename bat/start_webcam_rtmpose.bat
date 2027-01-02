@echo off
cd /d "%~dp0.."
set MT_RTMPOSE=1
echo [*] Starting RTMPose 133pt webcam sign language recognition...
".\venv\Scripts\python.exe" main.py
pause
