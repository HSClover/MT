from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker as MediaPipeFaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarksConnections,
    RunningMode,
)

from src.config import MODELS_DIR


FACE_LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
FACE_LANDMARK_EDGES = tuple(
    (connection.start, connection.end)
    for connection in FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
)

_EXPRESSION_LABELS = {
    "browDown": "눈썹 내림",
    "browInnerUp": "눈썹 올림",
    "cheekPuff": "볼 부풀림",
    "eyeBlink": "눈 깜빡임",
    "eyeWide": "눈 크게 뜸",
    "jawOpen": "입 열림",
    "mouthFrown": "입꼬리 내림",
    "mouthPucker": "입술 오므림",
    "mouthSmile": "미소",
}


@dataclass
class FaceLandmarkFrame:
    landmarks: np.ndarray
    expressions: list[tuple[str, float]]

    @property
    def detected(self) -> bool:
        return len(self.landmarks) > 0


def summarize_expressions(categories: Sequence[Any]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for category in categories:
        name = str(category.category_name)
        for side in ("Left", "Right"):
            if name.endswith(side):
                name = name[: -len(side)]
                break
        label = _EXPRESSION_LABELS.get(name)
        score = float(category.score)
        if label is not None and score >= 0.35:
            scores[label] = max(scores.get(label, 0.0), score)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:3]


class FaceLandmarkTracker:
    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_MODEL_PATH,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe face model not found: {model_path}. "
                "Download face_landmarker.task as documented in README.md."
            )
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
        self._landmarker = MediaPipeFaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceLandmarkFrame:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("Face landmark timestamps must increase monotonically")
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return FaceLandmarkFrame(np.empty((0, 2), dtype=np.float32), [])

        landmarks = np.asarray(
            [[point.x, point.y] for point in result.face_landmarks[0]],
            dtype=np.float32,
        )
        blendshapes = result.face_blendshapes[0] if result.face_blendshapes else []
        return FaceLandmarkFrame(landmarks, summarize_expressions(blendshapes))

    def close(self) -> None:
        self._landmarker.close()
