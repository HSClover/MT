# MT - Android 수어 번역기

Fold8을 포함한 Android 기기에서 전면 카메라 영상을 PC 추론 서버로 보내 실시간 수어 인식과 문장 번역을 표시합니다.

## Android 앱 빌드

`android_app` 폴더를 Android Studio에서 열어 동기화한 뒤 실행하거나, Java 17과 Android SDK가 설치된 환경에서 다음 명령을 실행합니다. Gradle Wrapper가 Gradle 9.6을 자동으로 사용합니다.

```sh
cd android_app
./gradlew assembleDebug
```

APK는 `android_app/app/build/outputs/apk/debug/app-debug.apk`에 생성됩니다. GitHub Actions의 **Build Android APK** 워크플로에서도 디버그 APK를 받을 수 있습니다.

## PC 추론 서버

PC와 휴대폰을 같은 네트워크에 연결하고, PC에서 서버를 실행합니다.

```powershell
.\venv\Scripts\python.exe main.py --server --host 0.0.0.0 --port 8000
```

터미널에 서버 켜짐/꺼짐 상태와 Android 앱 연결/해제 로그가 표시됩니다. 같은 터미널에서 `q`를 누르면 서버를 종료하며, `Ctrl+C`도 사용할 수 있습니다. PC와 휴대폰을 같은 네트워크에 연결한 뒤 Android 앱 설정에 PC의 로컬 IP 주소와 포트 `8000`을 입력하세요. Windows 방화벽에서 TCP 8000 포트의 인바운드 연결을 허용해야 합니다. 학습된 모델과 라벨 파일이 준비되어 있어야 서버가 추론을 시작할 수 있습니다.

창으로 서버를 관리하려면 다음 명령을 실행합니다. GUI에서 서버 시작/중지, 연결 로그 확인, PC 로컬 IP 복사를 할 수 있습니다.

```powershell
.\venv\Scripts\python.exe main.py --gui
```

웹캠 인식과 Android 서버를 선택해 실행·중지하려면 통합 GUI 런처를 실행합니다.

```powershell
.\venv\Scripts\python.exe main_gui.py
```

앱 설정의 **관절 보기**를 켜면 카메라 화면에서 감지된 관절 오버레이를 실시간으로 확인할 수 있습니다. 이 옵션은 기기에 저장되며 기본값은 켜짐입니다.

## 손가락 랜드마크 모델 준비

손가락을 포함한 손 관절 분석에는 MediaPipe Hand Landmarker 모델 파일이 필요합니다. 저장소에는 모델 파일을 포함하지 않으므로 PC에서 한 번 다운로드합니다.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models\hand_landmarker.task"
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" `
  -OutFile "models\face_landmarker.task"
```

위 두 모델 파일이 있으면 PC 웹캠 실행 시 손가락 관절과 얼굴 랜드마크·표정 추적을 화면에 표시합니다. MediaPipe 의존성은 `requirements.txt`에 고정되어 있습니다. 손 관절을 수어 단어 분류에 사용하는 학습 모델은 아래 단계로 별도 생성해야 하며, 표정 점수는 현재 화면 표시용입니다.

## 손 인식 모델 생성 및 실행

기존 몸 관절 데이터와 `models\label_map.json`이 준비된 상태에서 다음 순서로 실행합니다. 손 랜드마크는 별도 sidecar와 캐시에 저장되므로 기존 몸 관절 데이터·캐시는 덮어쓰지 않습니다.

```powershell
.\venv\Scripts\python.exe src\modules\hand_tracker.py
.\venv\Scripts\python.exe src\modules\build_feature_cache.py --hand-aware
.\venv\Scripts\python.exe src\modules\word_extractor.py train --hand-aware
.\venv\Scripts\python.exe src\modules\word_extractor.py eval --hand-aware
```

손 캐시는 몸 전용 캐시의 전역 영상 인덱스를 유지해 같은 학습/검증 분할을 사용합니다. 원본 MP4가 없는 영상은 손 랜드마크를 추출할 수 없으므로 손 캐시에서 제외되고, 검증 표본 수도 그만큼 줄어듭니다.

학습이 끝나고 검증을 확인한 뒤 손 인식 서버를 실행합니다. 이 모드에서 손이 하나도 검출되지 않은 프레임은 단어 예측을 억제하며, 새 손 인식 체크포인트나 MediaPipe 모델 파일이 없으면 기존 몸 모델로 대체하지 않고 연결을 거부합니다.

```powershell
$env:MT_HAND_AWARE = "1"
.\venv\Scripts\python.exe main.py --server --host 0.0.0.0 --port 8000
```

GUI 서버도 동일한 환경 변수를 사용합니다. Android 앱의 **관절 보기**에는 몸 관절과 검출된 손가락 21점 뼈대가 표시됩니다.

## 빠른 실행 (.bat 런처)

Windows에서는 저장소 최상위 폴더의 `.bat` 파일을 더블클릭해 `venv` 환경과 `MT_RTMPOSE=1`(RTMPose 133점 모드)으로 바로 실행할 수 있습니다.

| 파일 | 설명 |
| :--- | :--- |
| `train_rtmpose.bat` | RTMPose 133점 모델 학습(`train`) → 검증(`eval`) → 신뢰도 임계값 스윕(`sweep`) 순차 실행 |
| `start_server_rtmpose.bat` | Android 앱 연결용 RTMPose 133점 추론 서버 시작 (`0.0.0.0:8000`) |
| `start_webcam_rtmpose.bat` | PC 웹캠 기반 RTMPose 133점 실시간 수어 인식 실행 |
| `start_gui.bat` | 웹캠·Android 서버 통합 GUI 런처(`main_gui.py`) 실행 |
