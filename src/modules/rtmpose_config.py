"""RTMPose-WholeBody (COCO-WholeBody 133점) 기준 공통 설정.

관절 구성 (COCO-WholeBody 133점):
  - Body:       17점 (인덱스   0..16, 왼어깨=5, 오른어깨=6)
  - Foot:        6점 (인덱스  17..22)
  - Face:       68점 (인덱스  23..90)
  - Left Hand:  21점 (인덱스  91..111)
  - Right Hand: 21점 (인덱스 112..132)
  - 위치+신뢰도 원본: 133 * 3 = 399차원
  - 위치 + 프레임 간 속도(velocity): 399 * 2 = 798차원
"""
from src.config import MODELS_DIR, PROCESSED_DATA_DIR

RTMPOSE_BODY_COUNT = 17
RTMPOSE_FOOT_COUNT = 6
RTMPOSE_FACE_COUNT = 68
RTMPOSE_HAND_COUNT = 2
RTMPOSE_HAND_LANDMARK_COUNT = 21
RTMPOSE_TOTAL_POINTS = (
    RTMPOSE_BODY_COUNT
    + RTMPOSE_FOOT_COUNT
    + RTMPOSE_FACE_COUNT
    + (RTMPOSE_HAND_COUNT * RTMPOSE_HAND_LANDMARK_COUNT)
)  # 133

RTMPOSE_RAW_DIM = RTMPOSE_TOTAL_POINTS * 3   # 399
RTMPOSE_INPUT_DIM = RTMPOSE_RAW_DIM * 2      # 798 (position + velocity)

# COCO-17 기준 어깨 인덱스
RTMPOSE_LEFT_SHOULDER_IDX = 5
RTMPOSE_RIGHT_SHOULDER_IDX = 6

RTMPOSE_KEYPOINTS_DIR = PROCESSED_DATA_DIR / "rtmpose_keypoints"
RTMPOSE_FEATURE_CACHE_DIR = PROCESSED_DATA_DIR / "feat_cache_rtmpose"
RTMPOSE_SIGN_MODEL_PATH = MODELS_DIR / "sign_word_model_rtmpose.pt"
