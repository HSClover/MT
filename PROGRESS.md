# MT 프로젝트 진행 현황

> 세부 zip별 추출 성공/실패 기록은 로컬의 `data/processed/batch_rtmpose_progress.json` (git 제외)에 자동 저장됩니다.

## 1. AIHub 원천 데이터 다운로드 & 추출 현황

- **다음 다운로드 시작 번호: `18번`부터 (`[원천]18_*_video.zip`~)**
  - `*_keypoint.zip`은 OpenPose 좌표라 RTMPose 파이프라인에서 사용하지 않습니다.
  - 신규 `*_morpheme.zip`이 있는 경우에만 함께 다운로드해 `data/processed/morpheme/`에 해제합니다.

| 배치 번호 | 상태 | 비고 |
| :--- | :--- | :--- |
| `01` ~ `06` | 완료 (`crowd`, `real_sen`, `real_word`) | 손상 원본 MP4 8개 제외, `feat_cache_rtmpose` 초기 생성 완료 (`56,193` 샘플 / `200` 클래스) |
| `07` ~ `17` | 추출 진행 중 (`real_sen`, `real_word`) | 2026-12-28 기준 `10`, `14`, `16` `real_sen` 추출 완료 |
| **`18` ~** | **다운로드 예정** | **다음번 다운로드 시 18번부터 받아 `data/raw/` 바로 아래에 배치** |

- `morpheme` 라벨 ZIP (`01_crowd`, `01_real_sen`, `01_real_word`): `data/processed/morpheme/`에 전체 해제 완료 (417,000 JSON)

## 2. 개발 로드맵 및 완료 현황

- [x] RTMPose-WholeBody 133점 단일 파이프라인 전환 및 레거시 학습 코드 정리
- [x] 원천 MP4 `.zip` 순차 해제·멀티 워커 배치 추출 파이프라인 (`extract_rtmpose.bat`)
- [x] MVP 1: 양방향 통역 기반 (Android TTS + 텍스트/음성 → `.npy` 스켈레톤 재생 API/UI)
- [x] MVP 2: 비수지 신호(얼굴 68점·고개) 태그 추출 → 문장 교정기 뉘앙스 연동
- [x] MVP 3: 상황별 프리셋(`전체`/`교통`/`긴급`/`병원`/`결제`) + Top-3 후보 탭 + 오인식 피드백 수집
- [x] MVP 4: `real_sen` 기반 BiGRU+CTC 연속 수어 인식(CSLR) 모듈 (`src/modules/cslr.py`, `train_cslr.bat`)
- [ ] `07~17` 추출 완료 후 사전 인덱스(`sign_player.py build`), 단어 모델(`train_rtmpose.bat`), CSLR(`train_cslr.bat`) 학습 및 검증
- [ ] MVP 6: 온디바이스 경량화 (관절 수 축소별 정확도/속도 비교 실험)
- [ ] Figma 연동 앱 UI 디자인 개편
- [ ] MVP 5: 실시간 수어 학습·발음 교정 코치 모드 (DTW 정렬·점수·오류 부위 강조)

## 3. 최근 변경 로그

- `2026-12-28` — `PROGRESS.md` 생성, 다음 AIHub 다운로드 시작 번호 `18번` 기록 (`07~17` 추출 진행 중)
- `2026-12-27` — MVP 1~4번 구현 및 단위 테스트 19/19 통과 (`antigravity` `5c55594`)
- `2026-12-27` — `antigravity` → `main` PR #4 생성 ([PR #4](https://github.com/HSClover/MT/pull/4))
