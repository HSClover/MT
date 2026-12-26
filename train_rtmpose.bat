@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo [*] RTMPose 133점 모델 학습 및 평가를 시작합니다...
".\venv\Scripts\python.exe" src\modules\word_extractor.py train --rtmpose
if errorlevel 1 goto :error
".\venv\Scripts\python.exe" src\modules\word_extractor.py eval --rtmpose
if errorlevel 1 goto :error
".\venv\Scripts\python.exe" src\modules\word_extractor.py sweep --rtmpose
if errorlevel 1 goto :error
echo [v] 학습 및 평가가 모두 완료되었습니다.
pause
exit /b 0

:error
echo [!] 실행 중 오류가 발생했습니다. 위 로그를 확인해 주세요.
pause
exit /b 1
