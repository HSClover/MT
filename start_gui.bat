@echo off
chcp 65001 > nul
cd /d "%~dp0"
set MT_RTMPOSE=1
echo [*] MT 수어 번역기 통합 GUI를 시작합니다...
".\venv\Scripts\python.exe" main_gui.py
pause
