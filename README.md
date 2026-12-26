# MT - Android 수어 번역기

Fold8을 포함한 Android 기기(또는 PC 웹캠)에서 촬영한 카메라 영상을 PC 추론 서버로 보내 실시간 수어 단어 인식과 자연어 문장 번역을 표시합니다.

## 목차

- [1. 빠른 실행 (`.bat` 런처)](#1-빠른-실행-bat-런처)
- [2. 환경 설치](#2-환경-설치)
- [3. RTMPose 133점 학습 파이프라인 (권장)](#3-rtmpose-133점-학습-파이프라인-권장)
- [4. PC 추론 서버 및 웹캠 실행](#4-pc-추론-서버-및-웹캠-실행)
- [5. Android 앱 빌드 및 연결](#5-android-앱-빌드-및-연결)
- [6. MediaPipe 손·얼굴 모델 (레거시 / 보조 모드)](#6-mediapipe-손얼굴-모델-레거시--보조-모드)

---

## 1. 빠른 실행 (`.bat` 런처)

Windows에서는 최상위 폴더의 `.bat` 파일을 더블클릭해 `venv` 환경과 `MT_RTMPOSE=1` 모드로 바로 실행할 수 있습니다.

| 파일 | 설명 |
| :--- | :--- |
| `extract_rtmpose.bat` | **추가 학습용** 원천 MP4 `.zip` 순차 해제 → RTMPose 133점 `.npy` 추출 → 캐시 갱신 (`run_rtmpose_batch.ps1` 실행, 기존 `.npy` 자동 건너뜀) |
| `train_rtmpose.bat` | RTMPose 133점 모델 학습(`train`) → 검증(`eval`) → 신뢰도 스윕(`sweep`) 순차 실행 |
| `start_server_rtmpose.bat` | Android 앱 연결용 RTMPose 133점 추론 서버 시작 (`0.0.0.0:8000`) |
| `start_webcam_rtmpose.bat` | PC 웹캠 기반 RTMPose 133점 실시간 수어 인식 실행 |
| `start_gui.bat` | 웹캠·Android 서버 통합 GUI 런처(`main_gui.py`) 실행 |

---

## 2. 환경 설치

Python 3.12 가상환경(`venv`)에서 의존성을 설치합니다.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **참고:** `rtmlib` 설치 과정에서 CPU용 `onnxruntime`이 함께 설치되어 GPU 가속이 꺼진 경우 아래 명령으로 `onnxruntime-gpu`를 복구하세요.
> ```powershell
> .\venv\Scripts\python.exe -m pip uninstall -y onnxruntime
> .\venv\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-gpu
> ```

---

## 3. RTMPose 133점 학습 파이프라인 (권장)

COCO-WholeBody 133점(몸 17 + 발 6 + 얼굴 68 + 양손 42, 속도 포함 798차원)을 기준으로 추출·학습합니다.

```powershell
# 1. [추가 학습용] 새 원천 MP4 zip 순차 해제 -> 133점 .npy 추출 -> 캐시(feat_cache_rtmpose) 갱신
#    (extract_rtmpose.bat 더블클릭 또는 아래 명령 실행)
powershell -NoExit -ExecutionPolicy Bypass -File "M:\MT\run_rtmpose_batch.ps1"

# 2. 모델 학습 / 검증 / 신뢰도 게이트 스윕 (또는 train_rtmpose.bat 더블클릭)
.\venv\Scripts\python.exe src\modules\word_extractor.py train --rtmpose
.\venv\Scripts\python.exe src\modules\word_extractor.py eval --rtmpose
.\venv\Scripts\python.exe src\modules\word_extractor.py sweep --rtmpose
```

* 학습 결과는 `models\sign_word_model_rtmpose.pt`와 `models\label_map.json`에 저장됩니다.
* 이미 추출된 `.npy`는 자동으로 건너뛰며, 일부 손상 MP4가 포함된 zip은 기본 재실행 시 건너뜁니다(`--retry-failed`로 재시도 가능).

---

## 4. PC 추론 서버 및 웹캠 실행

학습된 모델과 `models\label_map.json`이 준비된 상태에서 실행합니다.

### Android 앱 연결용 터미널 서버
```powershell
$env:MT_RTMPOSE = "1"
.\venv\Scripts\python.exe main.py --server --host 0.0.0.0 --port 8000
```
* 터미널에 서버 켜짐/꺼짐 상태와 Android 앱 연결/해제 로그가 표시됩니다.
* 같은 터미널에서 `q` 또는 `Ctrl+C`로 서버를 종료할 수 있습니다.
* Windows 방화벽에서 **TCP 8000 포트 인바운드 연결**을 허용해야 합니다.

### GUI 서버 / 통합 런처 / PC 웹캠
```powershell
# 서버 전용 GUI (로컬 IP 복사 및 연결 로그 확인)
$env:MT_RTMPOSE = "1"
.\venv\Scripts\python.exe main.py --gui

# 웹캠 + Android 서버 통합 GUI 런처
$env:MT_RTMPOSE = "1"
.\venv\Scripts\python.exe main_gui.py

# PC 웹캠 단독 실행
$env:MT_RTMPOSE = "1"
.\venv\Scripts\python.exe main.py
```

---

## 5. Android 앱 빌드 및 연결

`android_app` 폴더를 Android Studio에서 열어 동기화한 뒤 실행하거나, Java 17 + Android SDK 환경에서 직접 빌드합니다. Gradle Wrapper가 Gradle 9.6을 자동으로 사용합니다.

```sh
cd android_app
./gradlew assembleDebug
```

* 생성된 APK: `android_app/app/build/outputs/apk/debug/app-debug.apk`
* GitHub Actions의 **Build Android APK** 워크플로에서도 디버그 APK를 받을 수 있습니다.
* PC와 휴대폰을 같은 Wi-Fi 네트워크에 연결한 뒤 앱 설정에 **PC 로컬 IP와 포트 `8000`**을 입력합니다.
* 앱 설정의 **관절 보기**(기본 켜짐)로 감지된 몸·손가락 관절 오버레이를 실시간으로 확인할 수 있습니다.

---

## 6. MediaPipe 손·얼굴 모델 (레거시 / 보조 모드)

기존 YOLOv8-pose + MediaPipe 기반 손 인식 모드(`MT_HAND_AWARE=1`) 또는 웹캠 얼굴 표정 표시를 사용하려면 아래 모델 파일을 한 번 다운로드합니다.

```powershell
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models\hand_landmarker.task"
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" `
  -OutFile "models\face_landmarker.task"
```

### 손 인식 모델(`--hand-aware`) 학습 및 실행
```powershell
.\venv\Scripts\python.exe src\modules\hand_tracker.py
.\venv\Scripts\python.exe src\modules\build_feature_cache.py --hand-aware
.\venv\Scripts\python.exe src\modules\word_extractor.py train --hand-aware
.\venv\Scripts\python.exe src\modules\word_extractor.py eval --hand-aware

$env:MT_HAND_AWARE = "1"
.\venv\Scripts\python.exe main.py --server --host 0.0.0.0 --port 8000
```
