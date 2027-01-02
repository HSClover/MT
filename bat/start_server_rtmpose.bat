@echo off
cd /d "%~dp0.."
set MT_RTMPOSE=1
echo [*] Starting RTMPose 133pt Android inference server (0.0.0.0:8000)...
".\venv\Scripts\python.exe" main.py --server --host 0.0.0.0 --port 8000
pause
