"""COCO-WholeBody 133점 기반 비수지 신호(얼굴 표정·고개 움직임) 추출 유틸리티.

별도 얼굴 모델 없이 이미 추출된 RTMPose 133점((T, 399) 정규화 배열)에서
눈썹 올림(의문), 입 열림(강조), 고개 좌우 젓기(부정), 고개 끄덕임(긍정)을 추정한다.
"""

from typing import List, Optional, Tuple

import numpy as np

from src.modules.rtmpose_config import RTMPOSE_RAW_DIM, RTMPOSE_TOTAL_POINTS

# COCO-WholeBody 133점 인덱스
_NOSE_IDX = 0
_LEFT_EYE_BODY_IDX = 1
_RIGHT_EYE_BODY_IDX = 2
_LEFT_EAR_IDX = 3
_RIGHT_EAR_IDX = 4

# Face 68점 (오프셋 23..90)
_FACE_OFFSET = 23
_LEFT_BROW = slice(_FACE_OFFSET + 17, _FACE_OFFSET + 22)
_RIGHT_BROW = slice(_FACE_OFFSET + 22, _FACE_OFFSET + 27)
_LEFT_EYE = slice(_FACE_OFFSET + 36, _FACE_OFFSET + 42)
_RIGHT_EYE = slice(_FACE_OFFSET + 42, _FACE_OFFSET + 48)
_MOUTH_LEFT = _FACE_OFFSET + 48
_MOUTH_RIGHT = _FACE_OFFSET + 54
_INNER_LIP_TOP = _FACE_OFFSET + 62
_INNER_LIP_BOTTOM = _FACE_OFFSET + 66

MIN_CONF = 0.25


def _valid_mean_y(pts: np.ndarray, scores: np.ndarray) -> Optional[float]:
    mask = scores >= MIN_CONF
    if not np.any(mask):
        return None
    return float(np.mean(pts[mask, 1]))


def _face_metrics(frame_133x3: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """단일 프레임에서 (눈썹 높이 비율, 입 열림 비율, 코 X 상대좌표, 코 Y 상대좌표)를 반환."""
    pts = frame_133x3[:, :2]
    sc = frame_133x3[:, 2]

    # 기준 스케일: 양쪽 눈 중심 거리 (없으면 양쪽 귀 거리)
    le_eye = pts[_LEFT_EYE]
    re_eye = pts[_RIGHT_EYE]
    le_sc = sc[_LEFT_EYE]
    re_sc = sc[_RIGHT_EYE]

    if np.any(le_sc >= MIN_CONF) and np.any(re_sc >= MIN_CONF):
        le_center = le_eye[le_sc >= MIN_CONF].mean(axis=0)
        re_center = re_eye[re_sc >= MIN_CONF].mean(axis=0)
        face_scale = float(np.linalg.norm(re_center - le_center))
        eye_y = float((le_center[1] + re_center[1]) / 2.0)
        head_cx = float((le_center[0] + re_center[0]) / 2.0)
    elif sc[_LEFT_EYE_BODY_IDX] >= MIN_CONF and sc[_RIGHT_EYE_BODY_IDX] >= MIN_CONF:
        face_scale = float(np.linalg.norm(pts[_RIGHT_EYE_BODY_IDX] - pts[_LEFT_EYE_BODY_IDX]))
        eye_y = float((pts[_LEFT_EYE_BODY_IDX, 1] + pts[_RIGHT_EYE_BODY_IDX, 1]) / 2.0)
        head_cx = float((pts[_LEFT_EYE_BODY_IDX, 0] + pts[_RIGHT_EYE_BODY_IDX, 0]) / 2.0)
    else:
        return None, None, None, None

    if face_scale < 1e-4:
        return None, None, None, None

    # 눈썹 올림 (이미지 Y는 아래가 +이므로 eye_y - brow_y 가 클수록 눈썹이 올라감)
    brow_ys = []
    lb_y = _valid_mean_y(pts[_LEFT_BROW], sc[_LEFT_BROW])
    rb_y = _valid_mean_y(pts[_RIGHT_BROW], sc[_RIGHT_BROW])
    if lb_y is not None:
        brow_ys.append(lb_y)
    if rb_y is not None:
        brow_ys.append(rb_y)
    brow_ratio = (eye_y - float(np.mean(brow_ys))) / face_scale if brow_ys else None

    # 입 열림 비율
    mouth_ratio: Optional[float] = None
    if (
        sc[_INNER_LIP_TOP] >= MIN_CONF
        and sc[_INNER_LIP_BOTTOM] >= MIN_CONF
        and sc[_MOUTH_LEFT] >= MIN_CONF
        and sc[_MOUTH_RIGHT] >= MIN_CONF
    ):
        mouth_w = float(np.linalg.norm(pts[_MOUTH_RIGHT] - pts[_MOUTH_LEFT]))
        if mouth_w > 1e-4:
            lip_gap = abs(float(pts[_INNER_LIP_BOTTOM, 1] - pts[_INNER_LIP_TOP, 1]))
            mouth_ratio = lip_gap / mouth_w

    # 고개 위치 (코 기준)
    nose_x: Optional[float] = None
    nose_y: Optional[float] = None
    if sc[_NOSE_IDX] >= MIN_CONF:
        if sc[_LEFT_EAR_IDX] >= MIN_CONF and sc[_RIGHT_EAR_IDX] >= MIN_CONF:
            ear_cx = float((pts[_LEFT_EAR_IDX, 0] + pts[_RIGHT_EAR_IDX, 0]) / 2.0)
            ear_cy = float((pts[_LEFT_EAR_IDX, 1] + pts[_RIGHT_EAR_IDX, 1]) / 2.0)
            nose_x = (float(pts[_NOSE_IDX, 0]) - ear_cx) / face_scale
            nose_y = (float(pts[_NOSE_IDX, 1]) - ear_cy) / face_scale
        else:
            nose_x = (float(pts[_NOSE_IDX, 0]) - head_cx) / face_scale
            nose_y = (float(pts[_NOSE_IDX, 1]) - eye_y) / face_scale

    return brow_ratio, mouth_ratio, nose_x, nose_y


def _count_sign_reversals(series: List[float], min_amp: float = 0.06) -> int:
    """중앙값을 기준으로 의미 있는 진폭(min_amp) 이상의 방향 전환 횟수를 센다."""
    if len(series) < 6:
        return 0
    arr = np.asarray(series, dtype=np.float32)
    centered = arr - float(np.median(arr))
    if float(np.max(np.abs(centered))) < min_amp:
        return 0

    states = []
    for val in centered:
        if val >= min_amp:
            states.append(1)
        elif val <= -min_amp:
            states.append(-1)
    if len(states) < 2:
        return 0

    reversals = 0
    prev = states[0]
    for cur in states[1:]:
        if cur != prev:
            reversals += 1
            prev = cur
    return reversals


def detect_non_manual_tags(
    seq_399: np.ndarray,
    baseline_brow: Optional[float] = None,
) -> List[str]:
    """정규화된 (T, 399) 시퀀스에서 비수지 태그(['의문', '부정', '긍정', '강조'])를 반환한다."""
    arr = np.asarray(seq_399, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] < RTMPOSE_RAW_DIM:
        return []

    brow_vals: List[float] = []
    mouth_vals: List[float] = []
    nose_xs: List[float] = []
    nose_ys: List[float] = []

    for frame in arr:
        reshaped = frame[:RTMPOSE_RAW_DIM].reshape(RTMPOSE_TOTAL_POINTS, 3)
        brow, mouth, nx, ny = _face_metrics(reshaped)
        if brow is not None:
            brow_vals.append(brow)
        if mouth is not None:
            mouth_vals.append(mouth)
        if nx is not None:
            nose_xs.append(nx)
        if ny is not None:
            nose_ys.append(ny)

    tags: List[str] = []

    # 눈썹 올림 -> 의문 (개인 기준선이 있으면 상승폭으로, 없으면 절대 비율로 판단)
    if len(brow_vals) >= 4:
        ref = baseline_brow if baseline_brow is not None else float(np.percentile(brow_vals, 25))
        high = float(np.percentile(brow_vals, 85))
        if (baseline_brow is not None and high - ref >= 0.08) or (high >= 0.56 and high - ref >= 0.06):
            tags.append("의문")

    # 고개 좌우 젓기 -> 부정
    if _count_sign_reversals(nose_xs, min_amp=0.10) >= 2:
        tags.append("부정")
    # 고개 끄덕임 -> 긍정 (부정과 동시 발화되지 않을 때)
    elif _count_sign_reversals(nose_ys, min_amp=0.09) >= 2:
        tags.append("긍정")

    # 입 크게 열림 -> 강조
    if len(mouth_vals) >= 4 and float(np.percentile(mouth_vals, 85)) >= 0.42:
        tags.append("강조")

    return tags


class NonManualTracker:
    """실시간 세션별 중립 눈썹 기준선을 서서히 갱신하며 비수지 태그를 검출한다."""

    def __init__(self) -> None:
        self._baseline_brow: Optional[float] = None
        self._samples = 0

    def analyze(self, seq_399: np.ndarray) -> List[str]:
        arr = np.asarray(seq_399, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 5 and arr.shape[1] >= RTMPOSE_RAW_DIM:
            brows = []
            for frame in arr:
                brow, _, _, _ = _face_metrics(frame[:RTMPOSE_RAW_DIM].reshape(RTMPOSE_TOTAL_POINTS, 3))
                if brow is not None:
                    brows.append(brow)
            if brows:
                med = float(np.median(brows))
                if self._baseline_brow is None:
                    self._baseline_brow = med
                else:
                    # 아주 느린 EMA로 중립 얼굴 비율 적응
                    alpha = 0.05 if self._samples >= 5 else 0.25
                    self._baseline_brow = (1.0 - alpha) * self._baseline_brow + alpha * med
                self._samples += 1
        return detect_non_manual_tags(arr, baseline_brow=self._baseline_brow)
