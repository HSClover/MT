@echo off
chcp 65001 > nul
cd /d "%~dp0"
set MT_RTMPOSE=1
echo [*] RTMPose 133점 웹캠 실시간 수어 인식을 시작합니다...
".\venv\Scripts\python.exe" main.py
pause
