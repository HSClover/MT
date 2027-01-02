# MT 프로젝트 진행 현황

> 세부 zip별 추출 성공/실패 기록은 로컬의 `data/processed/batch_rtmpose_progress.json` (git 제외)에 자동 저장됩니다.

## 1. AIHub 원천 데이터 다운로드 & 추출 현황

- **다음 다운로드 시작 번호: `33번`부터 (`[원천]33_*_video.zip`~)**
  - `*_keypoint.zip`은 OpenPose 좌표라 RTMPose 파이프라인에서 사용하지 않습니다.
  - 신규 `*_morpheme.zip`이 있는 경우에만 함께 다운로드해 `data/processed/morpheme/`에 해제합니다.

| 배치 번호 | 상태 | 비고 |
| :--- | :--- | :--- |
| `01` ~ `06` | 완료 (`crowd`, `real_sen`, `real_word`) | 손상 원본 MP4 8개 제외 |
| `07` ~ `17` | 완료 (`real_sen`, `real_word`) | 22개 zip 추출·삭제 완료 |
| `18` ~ `32` | **완료 (`real_sen`, `real_word`)** | 30개 zip 전부 추출·삭제 완료 (누적 70개 zip, 정상 `256,943`개 / 손상 `57`개, `feat_cache_rtmpose` **`298,546` 샘플 / `97,978` 영상 / 200 클래스**) |
| **`33` ~** | **다운로드 예정** | **다음번 다운로드 시 33번부터 받아 `data/raw/` 바로 아래에 배치 (`[원천]33_*_video.zip`~)** |

- `morpheme` 라벨 ZIP (`01_crowd`, `01_real_sen`, `01_real_word`): `data/processed/morpheme/`에 전체 해제 완료 (417,000 JSON)
- `[라벨]07~16_*_keypoint.zip` 20개(**215.75 GB**): 2026-12-29 삭제 완료 (`data/raw/`에는 `*_morpheme.zip` 3개만 유지)

## 2. 개발 로드맵 및 완료 현황

- [x] RTMPose-WholeBody 133점 단일 파이프라인 전환 및 레거시 학습 코드 정리
- [x] 원천 MP4 `.zip` 순차 해제·멀티 워커 배치 추출 파이프라인 (`bat/extract_rtmpose.bat`)
- [x] MVP 1: 양방향 통역 기반 (Android TTS + 텍스트/음성 → `.npy` 스켈레톤 재생 API/UI)
- [x] MVP 2: 비수지 신호(얼굴 68점·고개) 태그 추출 → 문장 교정기 뉘앙스 연동
- [x] MVP 3: 상황별 프리셋(`전체`/`교통`/`긴급`/`병원`/`결제`) + Top-3 후보 탭 + 오인식 피드백 수집
- [x] MVP 4: `real_sen` 기반 BiGRU+CTC 연속 수어 인식(CSLR) 모듈 (`src/modules/cslr.py`, `bat/train_cslr.bat`)
- [ ] 사전 인덱스(`bat/build_sign_dict.bat`), 단어 모델(`bat/train_rtmpose.bat`), CSLR(`bat/train_cslr.bat`) 학습 및 검증 (`298,546` 샘플 캐시 준비 완료)
- [ ] MVP 6: 온디바이스 경량화 (관절 수 축소별 정확도/속도 비교 실험)
- [ ] Figma 연동 앱 UI 디자인 개편
- [ ] MVP 5: 실시간 수어 학습·발음 교정 코치 모드 (DTW 정렬·점수·오류 부위 강조)

## 3. 코드 모듈별 진행 현황

| 영역 | 파일 | 상태 | 비고 |
| :--- | :--- | :--- | :--- |
| **실시간 추론 서버 / 웹 UI** | `src/app.py` | 구현·테스트 완료 | RTMPose 133점 공용 캐시, 비동기 스레드 추론, `/api/presets`, `/api/text-to-sign`, `/api/feedback`, WS Top-3 후보·프리셋·비수지 태그·TTS·수어 재생·피드백 |
| **Android 앱** | `android_app/.../MainActivity.kt` | 구현 완료 (빌드 검증 대기) | TTS(자동/수동), 프리셋 칩, 비수지 태그 배지, Top-3 후보 탭, 음성·글→수어 스켈레톤 재생, 수정 제보 다이얼로그 (Gradle 빌드·실기기 확인 필요) |
| **iOS 앱** | `ios_app/Sources/*.swift` | 기본 연결만 완료 | 카메라 WebSocket 연동만 구현됨 (MVP 1~3 UI/기능 미반영) |
| **PC 웹캠 / GUI** | `main.py`, `main_gui.py`, `src/server_gui.py` | 동작 완료 (MVP 일부 미연동) | RTMPose 133점 실시간 추론 + 얼굴 표정 오버레이 + GUI 로그 상한 적용 (`main.py`는 비수지 태그·Top-3·프리셋 미연동) |
| **키포인트 추출 / 배치** | `rtmpose_config.py`, `rtmpose_extractor.py`, `batch_rtmpose_pipeline.py`, `run_rtmpose_batch.ps1` | 운영 중 | `yolox` bbox 캐싱·멀티 워커(x3)·NanaZipC/7z 고속 해제·중단 재개 지원 (`data/raw/` 직하 `glob` 탐색만 지원) |
| **고립 단어 분류** | `model.py`, `features.py`, `word_extractor.py`, `gloss_text.py` | 구현 완료 (학습 준비 완료) | 133점(798차원) BiLSTM+Attention 학습·평가·신뢰도 스윕 (`298,546` 샘플 캐시 완료, `bat/train_rtmpose.bat` 실행 대기) |
| **연속 수어 인식 (CSLR)** | `src/modules/cslr.py`, `bat/train_cslr.bat` | 구현·단위 테스트 완료 (학습 대기) | `real_sen` 멀티 글로스 기반 `Conv1d(stride 2) + 2-layer BiGRU + CTC`, 카메라 각도 그룹 분할, WER 평가 |
| **비수지 신호 & 문장 교정** | `src/modules/non_manual.py`, `src/modules/refiner.py`, `face_tracker.py` | 구현·단위 테스트 완료 | 얼굴 68점·코·귀 기반 `[의문]`/`[부정]`/`[긍정]`/`[강조]` 태그 추출 → 규칙 폴백/KoBART 뉘앙스 반영 (`models/kobart_sign_refiner` 부재 시 규칙 폴백) |
| **KoBART 파인튜닝 스크립트** | `build_refiner_dataset.py`, `train_refiner.py`, `bat/train_refiner.bat` | 기존 스크립트 유지 (미실행) | 현재 `merged_nikl_data.json` 기준 작성됨; 파인튜닝 가중치 생성 대기 |
| **양방향 재생 / 프리셋 / 피드백** | `sign_player.py`, `presets.py`, `feedback.py`, `bat/build_sign_dict.bat` | 구현·단위 테스트 완료 | 대표 `.npy` 사전 인덱스(`sign_dict_index.json` 생성 대기), 5개 상황 프리셋 소프트 부스트, 수정 라벨+`.npy` 스냅샷 저장 |
| **실행 런처 (`bat/*.bat`)** | `bat/extract_rtmpose.bat`, `bat/build_sign_dict.bat`, `bat/train_rtmpose.bat`, `bat/train_cslr.bat`, `bat/train_refiner.bat`, `bat/start_server_rtmpose.bat`, `bat/start_webcam_rtmpose.bat`, `bat/start_gui.bat` | 준비 완료 | `bat/` 폴더로 통합 정리, ASCII/CRLF 인코딩 적용 |
| **테스트** | `tests/test_face_tracker.py`, `test_main_gui.py`, `test_rtmpose_pipeline.py`, `test_mvp_features.py` | **19/19 통과** | `py_compile` 및 `unittest discover -s tests -v` (0.123s) |
| **미구현 (예정)** | 경량화 벤치마크, Figma UI, DTW 코치 | 대기 | 6번 관절 축소/ONNX 비교 → Figma 디자인 → 5번 DTW 수어 학습 코치 |

## 4. 앞으로 해야 할 일 (To-Do)

### A. 데이터·학습 (추출 완료 후 외부 터미널에서 실행)
- [x] `07~17` 원천 영상 추출 완료 확인 (누적 40개 zip, 정상 `144,390`개 / 손상 `33`개)
- [x] 미사용 `[라벨]07~16_*_keypoint.zip` 20개(215.75 GB) 삭제 완료
- [x] `18~32` 원천 영상 30개 zip 추출 및 캐시 갱신 완료 (누적 70개 zip, 정상 `256,943`개 / 손상 `57`개, 캐시 `298,546` 샘플)
- [ ] 다음 다운로드 시 **AIHub `33번`부터** (`[원천]33_*_video.zip`~) 받아 추가 추출
- [ ] 텍스트→수어 스켈레톤 사전 인덱스 생성 (`bat/build_sign_dict.bat`)
- [ ] 고립 단어 기준선 모델 학습·검증·스윕 (`bat/train_rtmpose.bat`)
- [ ] 연속 수어 인식(CSLR) 매니페스트 빌드·학습·WER 평가 (`bat/train_cslr.bat`)
- [ ] KoBART 문장 교정기 파인튜닝 실행 여부 결정 (`bat/train_refiner.bat`, `models/kobart_sign_refiner` 생성 시 규칙 폴백 대체)

### B. 빌드·실사용 검증
- [ ] Android 앱 Gradle 빌드 및 실기기 테스트 (`MainActivity.kt` MVP 1~3 UI, TTS, 음성·글→수어 재생, Top-3 탭, 피드백)
- [ ] PC 서버(`bat/start_server_rtmpose.bat`) + Android/웹 연결 통합 E2E 확인
- [ ] `main` PR #4 검토 및 모든 검증 통과 후 병합 (직접 확인 후 요청 시에만 진행)

### C. 코드 보완 (추출 대기 중 병행 가능)
- [ ] 필요 시 `batch_rtmpose_pipeline.py` 하위 폴더 자동 탐색(`rglob`) 전환 (`_tmp_extract`, `_failed_videos` 제외)
- [ ] 필요 시 PC 웹캠(`main.py`) 및 iOS 앱(`ios_app`)에도 MVP 1~3 기능(비수지 태그·Top-3·프리셋·TTS) 연동

### D. 다음 단계 기능 로드맵
- [ ] **MVP 6 — 온디바이스 경량화**: 관절 수 축소(`133점` vs `상체+양손 59점` vs `상체+양손+핵심 얼굴`) 정확도·추론 속도 비교 및 ONNX 변환
- [ ] **Figma 연동 UI 디자인 개편**: 메인 번역, 프리셋/Top-3, 음성·글→수어 재생, 학습 코치 화면 설계 및 앱 반영
- [ ] **MVP 5 — 실시간 수어 학습·발음 교정 코치 모드**: 기준 `.npy` vs 사용자 동작 DTW 정렬·점수·오류 관절 강조

## 5. 최근 변경 로그

- `2027-01-02` — `18~32` 원천 30개 zip 추출 및 캐시 갱신 완료 반영 (누적 70개 zip, 정상 `256,943`개 / 손상 `57`개, 캐시 `298,546` 샘플, `label_map.json` 갱신)
- `2026-12-29` — 미사용 `[라벨]07~16_*_keypoint.zip` 20개(215.75 GB) 삭제, `18~32` 다운로드 중 / 다음 다운로드 시작 번호 `33번` 반영
- `2026-12-29` — `07~17` 원천 22개 zip 추출 완료 반영 (누적 40개 zip, 정상 `144,390`개 / 손상 `33`개)
- `2026-12-28` — `PROGRESS.md` 생성, 다음 AIHub 다운로드 시작 번호 `18번` 기록 (`07~17` 추출 진행 중)
- `2026-12-27` — MVP 1~4번 구현 및 단위 테스트 19/19 통과 (`antigravity` `5c55594`)
- `2026-12-27` — `antigravity` → `main` PR #4 생성 ([PR #4](https://github.com/HSClover/MT/pull/4))
