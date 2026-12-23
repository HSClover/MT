"""AIHub 수어 영상 OpenPose 137점 기준 공통 설정.

관절 구성 (OpenPose BODY_25 + Face 70 + Left Hand 21 + Right Hand 21 = 137점):
  - pose_keypoints_2d:       25 * 3 =  75  (인덱스 0..24, 왼어깨=5, 오른어깨=2)
  - face_keypoints_2d:       70 * 3 = 210  (인덱스 25..94)
  - hand_left_keypoints_2d:  21 * 3 =  63  (인덱스 95..115)
  - hand_right_keypoints_2d: 21 * 3 =  63  (인덱스 116..136)
  - 위치 원본: 137 * 3 = 411차원
  - 위치 + 프레임 간 속도(velocity): 411 * 2 = 822차원
"""
from src.config import MODELS_DIR, PROCESSED_DATA_DIR

AIHUB_POSE_COUNT = 25
AIHUB_FACE_COUNT = 70
AIHUB_HAND_COUNT = 2
AIHUB_HAND_LANDMARK_COUNT = 21
AIHUB_TOTAL_POINTS = AIHUB_POSE_COUNT + AIHUB_FACE_COUNT + (AIHUB_HAND_COUNT * AIHUB_HAND_LANDMARK_COUNT)  # 137

AIHUB_RAW_DIM = AIHUB_TOTAL_POINTS * 3  # 411
AIHUB_INPUT_DIM = AIHUB_RAW_DIM * 2     # 822 (position + velocity)

# OpenPose BODY_25 기준 어깨 인덱스
AIHUB_RIGHT_SHOULDER_IDX = 2
AIHUB_LEFT_SHOULDER_IDX = 5

AIHUB_KEYPOINTS_DIR = PROCESSED_DATA_DIR / "aihub_keypoints"
AIHUB_FEATURE_CACHE_DIR = PROCESSED_DATA_DIR / "feat_cache_aihub"
AIHUB_SIGN_MODEL_PATH = MODELS_DIR / "sign_word_model_aihub.pt"
