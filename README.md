# MT - 수어 번역기

카메라로 촬영한 수어 동작을 실시간으로 인식해 수어 단어와 자연스러운 문장으로 번역해 주는 앱입니다.

## 목차

- [사용자 가이드](#사용자-가이드)
  - [시작하기 전에](#시작하기-전에)
  - [Android 앱 사용 방법](#android-앱-사용-방법)
  - [주요 기능](#주요-기능)
  - [연결이 안 될 때](#연결이-안-될-때)
- [개발자 가이드](#개발자-가이드)
  - [1. 빠른 실행 (`.bat` 런처)](#1-빠른-실행-bat-런처)
  - [2. 환경 설치](#2-환경-설치)
  - [3. RTMPose 133점 학습 파이프라인 (권장)](#3-rtmpose-133점-학습-파이프라인-권장)
  - [4. PC 추론 서버 및 웹캠 실행](#4-pc-추론-서버-및-웹캠-실행)
  - [5. Android 앱 빌드 및 연결](#5-android-앱-빌드-및-연결)

---

## 사용자 가이드

### 시작하기 전에

- **Android 휴대폰** (Fold8 포함)과 **PC 추론 서버**가 **같은 Wi-Fi 네트워크**에 연결되어 있어야 합니다.
- PC에서 수어 번역 서버가 먼저 실행 중이어야 합니다.
- 앱을 처음 실행할 때 **카메라 권한**을 허용해 주세요.

### Android 앱 사용 방법

1. 앱을 설치하고 실행한 뒤 **카메라 권한**을 허용합니다.
2. 화면 오른쪽 상단의 **설정** 아이콘을 누릅니다.
3. 안내받은 **서버 IP**와 **포트**(기본값 `8000`)를 입력한 뒤 **서버 연결**을 누릅니다.
4. 상단 상태 문구가 **`PC 서버 연결됨 (실시간 분석 중)`**으로 바뀌면 카메라에 상체와 양손이 잘 보이도록 수어 동작을 합니다.
5. 하단 영역에서 **인식된 수어 단어 (GLOSSES)**와 **번역된 문장 (REFINED SENTENCE)**을 확인합니다.

### 주요 기능

- **상황 프리셋**: 화면의 `전체` / `교통` / `긴급` / `병원` / `결제` 버튼으로 현재 상황에 맞는 모드를 선택할 수 있습니다.
- **관절 보기**: 설정에서 켜거나 끌 수 있으며(기본 켜짐), 카메라 미리보기 위에 감지된 몸·손가락 관절을 표시합니다.
- **읽기 / 문장 자동 음성 읽기 (TTS)**: 번역된 문장을 **읽기** 버튼으로 재생하거나, 설정의 **문장 자동 음성 읽기 (TTS)**를 켜서 자동으로 들을 수 있습니다.
- **음성·글→수어**: 상대방이 음성이나 글로 입력한 내용을 수어로 확인할 수 있습니다.
- **수정 제보**: 인식 결과가 어색하거나 틀렸을 때 **수정 제보** 버튼으로 올바른 문장을 제보할 수 있습니다.

### 연결이 안 될 때

- 휴대폰과 PC가 **같은 Wi-Fi**에 연결되어 있는지 확인하세요.
- PC에서 서버가 실행 중인지 확인하고, 설정에 입력한 **서버 IP**와 **포트(`8000`)**가 맞는지 다시 확인하세요.
- PC 방화벽에서 **TCP 8000 포트 인바운드 연결**이 차단되어 있으면 허용해 주세요.

---

## 개발자 가이드

### 1. 빠른 실행 (`.bat` 런처)

Windows에서는 `bat/` 폴더의 `.bat` 파일을 더블클릭해 `venv` 환경과 `MT_RTMPOSE=1` 모드로 바로 실행할 수 있습니다. 모든 스크립트는 프로젝트 루트 기준 상대 경로(`%~dp0..`)를 사용하므로 드라이브나 폴더 위치를 옮겨도 그대로 동작합니다.

| 순서 | 파일 | 설명 |
| :---: | :--- | :--- |
| **1** | `bat/extract_rtmpose.bat` | **전처리** — 원천 MP4 `.zip` 순차 해제 → RTMPose 133점 `.npy` 추출 → 캐시 갱신 *(이미 추출 완료 시 생략)* |
| **2** | `bat/train_rtmpose.bat` | **필수 학습** — RTMPose 133점 고립 단어 모델 학습(`train`) → 검증(`eval`) → 신뢰도 스윕(`sweep`) |
| **3** | `bat/train_cslr.bat` | **연속 수어 학습** — CSLR (BiGRU + CTC) 매니페스트 생성(`build`) → 학습(`train`) → 검증(`eval`) |
| **4** | `bat/build_sign_dict.bat` | **사전 빌드** — 텍스트·음성 → 수어 스켈레톤 재생용 사전 인덱스(`sign_dict_index.json`) 생성 |
| **5** | `bat/train_refiner.bat` | **선택 학습** — KoBART 문장 교정기 파인튜닝 *(미실행 시 규칙 기반 폴백으로 동작)* |
| **6** | `bat/start_server_rtmpose.bat` | **실행 (택 1)** — Android 앱 연결용 RTMPose 133점 추론 서버 시작 (`0.0.0.0:8000`) |
| **6** | `bat/start_webcam_rtmpose.bat` | **실행 (택 1)** — PC 웹캠 기반 RTMPose 133점 실시간 수어 인식 실행 |
| **6** | `bat/start_gui.bat` | **실행 (택 1)** — 웹캠·Android 서버 통합 GUI 런처(`main_gui.py`) 실행 |

### 2. 환경 설치

프로젝트 폴더를 새로 받았거나 다른 드라이브로 이동한 경우 Python 3.12 가상환경(`venv`)을 새로 만든 뒤 의존성을 설치합니다.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **참고:** `rtmlib` 설치 과정에서 CPU용 `onnxruntime`이 함께 설치되어 GPU 가속이 꺼진 경우 아래 명령으로 `onnxruntime-gpu`를 복구하세요.
> ```powershell
> .\venv\Scripts\python.exe -m pip uninstall -y onnxruntime
> .\venv\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-gpu
> ```

### 3. RTMPose 133점 학습 파이프라인 (권장)

COCO-WholeBody 133점(몸 17 + 발 6 + 얼굴 68 + 양손 42, 속도 포함 798차원)을 기준으로 추출·학습합니다.

```powershell
# 1. [전처리] 원천 MP4 zip 순차 해제 -> 133점 .npy 추출 -> 캐시(feat_cache_rtmpose) 갱신
#    (bat\extract_rtmpose.bat 더블클릭 또는 프로젝트 루트에서 아래 명령 실행)
powershell -NoExit -ExecutionPolicy Bypass -File ".\run_rtmpose_batch.ps1"

# 2. [필수 학습] 고립 단어 모델 학습 / 검증 / 신뢰도 게이트 스윕 (또는 bat\train_rtmpose.bat)
.\venv\Scripts\python.exe src\modules\word_extractor.py train --rtmpose
.\venv\Scripts\python.exe src\modules\word_extractor.py eval --rtmpose
.\venv\Scripts\python.exe src\modules\word_extractor.py sweep --rtmpose

# 3. [연속 수어 학습] CSLR 매니페스트 생성 / 학습 / WER 평가 (또는 bat\train_cslr.bat)
.\venv\Scripts\python.exe src\modules\cslr.py build --classes 200 --min-glosses 2
.\venv\Scripts\python.exe src\modules\cslr.py train --epochs 30 --batch-size 16
.\venv\Scripts\python.exe src\modules\cslr.py eval

# 4. [사전 빌드] 텍스트·음성 -> 수어 스켈레톤 사전 인덱스 생성 (또는 bat\build_sign_dict.bat)
.\venv\Scripts\python.exe src\modules\sign_player.py build

# 5. [선택 학습] KoBART 문장 교정기 파인튜닝 (또는 bat\train_refiner.bat)
.\venv\Scripts\python.exe src\modules\train_refiner.py
```

* 학습 결과는 `models\sign_word_model_rtmpose.pt`와 `models\label_map.json`에 저장됩니다.
* 이미 추출된 `.npy`는 자동으로 건너뛰며, 일부 손상 MP4가 포함된 zip은 기본 재실행 시 건너뜁니다(`--retry-failed`로 재시도 가능).

### 4. PC 추론 서버 및 웹캠 실행

학습된 모델과 `models\label_map.json`이 준비된 상태에서 실행합니다.

#### Android 앱 연결용 터미널 서버
```powershell
$env:MT_RTMPOSE = "1"
.\venv\Scripts\python.exe main.py --server --host 0.0.0.0 --port 8000
```
* 터미널에 서버 켜짐/꺼짐 상태와 Android 앱 연결/해제 로그가 표시됩니다.
* 같은 터미널에서 `q` 또는 `Ctrl+C`로 서버를 종료할 수 있습니다.
* Windows 방화벽에서 **TCP 8000 포트 인바운드 연결**을 허용해야 합니다.

#### GUI 서버 / 통합 런처 / PC 웹캠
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

### 5. Android 앱 빌드 및 연결

`android_app` 폴더를 Android Studio에서 열어 동기화한 뒤 실행하거나, Java 17 + Android SDK 환경에서 직접 빌드합니다. Gradle Wrapper가 Gradle 9.6을 자동으로 사용합니다.

```sh
cd android_app
./gradlew assembleDebug
```

* 생성된 APK: `android_app/app/build/outputs/apk/debug/app-debug.apk`
* GitHub Actions의 **Build Android APK** 워크플로에서도 디버그 APK를 받을 수 있습니다.
* 빌드된 APK를 설치한 뒤 상단 [사용자 가이드](#사용자-가이드) 절차에 따라 PC 로컬 IP와 포트 `8000`으로 연결합니다.
