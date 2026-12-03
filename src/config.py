from pathlib import Path

# 1. 프로젝트 기본 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
WEIGHTS_DIR = MODELS_DIR  # 하위 호환용 별칭

# 2. 세부 모델 및 라벨 경로
YOLO_MODEL_PATH = MODELS_DIR / "yolov8x-pose.pt"
SIGN_MODEL_PATH = MODELS_DIR / "sign_word_model.pt"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
# 키포인트 추출은 Ultralytics 하나로 통일했다. MediaPipe landmarker 경로는 사용하는 코드가 없어 제거했다.
# (models/hand_landmarker.task, models/pose_landmarker_full.task 파일은 남은 데이터에만 쓰인다.)

# 3. 1단계 (Tracker) 옵션
MAX_SAMPLES = 100      # 무작위 추출 영상 개수 (전체 처리 시 None)
BATCH_SIZE = 32        # 배치당 영상 개수
RANDOM_SEED = 42

# 4. 모델 및 실시간 추론 공통 하이퍼파라미터
FIXED_SEQ_LEN = 30
INPUT_DIM = 102        # 17개 관절 x 3D(51) + 속도(51)
SLIDING_WINDOW_SIZE = 30
SLIDING_STEP = 5
# 실측으로 정한 값: word_extractor.py sweep 결과(검증 88,090개).
# 0.65 -> 통과율 78.2%에 통과 단어 정확도 91.2%, 0.75 -> 통과율 72.1%에 93.4%.
# 그 이상 올리면 사람1, 지시1#처럼 자주 쓰는 글로스가 25% 미만으로 잘려 통과 단어는 줄어도 문장이 비어 버린다.
CONFIDENCE_THRESHOLD = 0.75

WORD_CLASSIFIER_EPOCHS = 50
WORD_CLASSIFIER_BATCH_SIZE = 256
LEARNING_RATE = 1e-3

# 5. 3단계 자연어 교정 모델
LLM_MODEL_NAME = "gogamza/kobart-base-v2"