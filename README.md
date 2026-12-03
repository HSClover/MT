# MT - Android 수어 번역기

Fold8을 포함한 Android 기기에서 전면 카메라 영상을 PC 추론 서버로 보내 실시간 수어 인식과 문장 번역을 표시합니다.

## Android 앱 빌드

`android_app` 폴더를 Android Studio에서 열어 동기화한 뒤 실행하거나, Java 17과 Android SDK가 설치된 환경에서 다음 명령을 실행합니다. Gradle Wrapper가 Gradle 8.9를 자동으로 사용합니다.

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

앱 설정의 **관절 보기**를 켜면 카메라 화면에서 감지된 관절 오버레이를 실시간으로 확인할 수 있습니다. 이 옵션은 기기에 저장되며 기본값은 켜짐입니다.
