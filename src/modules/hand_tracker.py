import argparse
import glob
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker as MediaPipeHandLandmarker
from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR
from src.modules.hand_config import HAND_LANDMARKER_MODEL_PATH, HAND_LANDMARKS_DIR
from src.modules.hand_features import HAND_RAW_DIM, normalize_hand_landmarks, result_to_hand_slots


@dataclass
class HandFrame:
    landmarks: np.ndarray
    detected: np.ndarray

    @property
    def any_detected(self) -> bool:
        return bool(self.detected.any())

    def for_overlay(self) -> dict[str, list[list[float]]]:
        return {
            "left": self._overlay_points(0),
            "right": self._overlay_points(1),
        }

    def _overlay_points(self, hand_index: int) -> List[List[float]]:
        if not self.detected[hand_index]:
            return []
        return [
            [float(point[0]), float(point[1]), 1.0]
            for point in self.landmarks[hand_index]
        ]


class HandLandmarkTracker:
    def __init__(
        self,
        model_path: Path = HAND_LANDMARKER_MODEL_PATH,
        running_mode: RunningMode = RunningMode.VIDEO,
    ):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe hand model not found: {model_path}. "
                "Download hand_landmarker.task as documented in README.md."
            )
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = MediaPipeHandLandmarker.create_from_options(options)
        self._running_mode = running_mode
        self._last_timestamp_ms = -1

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
        mirrored_input: bool = True,
    ) -> HandFrame:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        if self._running_mode == RunningMode.IMAGE:
            result = self._landmarker.detect(mp_image)
        else:
            if timestamp_ms is None:
                timestamp_ms = self._last_timestamp_ms + 1
            if timestamp_ms <= self._last_timestamp_ms:
                raise ValueError("Hand landmark timestamps must increase monotonically")
            self._last_timestamp_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        slots, detected = result_to_hand_slots(result, mirrored_input=mirrored_input)
        return HandFrame(slots, detected)

    def close(self) -> None:
        self._landmarker.close()


def _dataset_pairs(raw_dir: Path) -> List[Tuple[Path, Path]]:
    videos = glob.glob(str(raw_dir / "**" / "*.mp4"), recursive=True)
    pairs = []
    for video in videos:
        if video.endswith(("_L.mp4", "_R.mp4")):
            continue
        json_path = Path(video).with_suffix(".json")
        if json_path.is_file():
            pairs.append((Path(video), json_path))
    return pairs


_WORKER_LOCAL = threading.local()
_WORKER_TRACKERS: List[HandLandmarkTracker] = []
_WORKER_TRACKERS_LOCK = threading.Lock()


def _initialize_hand_worker() -> None:
    tracker = HandLandmarkTracker(running_mode=RunningMode.IMAGE)
    _WORKER_LOCAL.tracker = tracker
    with _WORKER_TRACKERS_LOCK:
        _WORKER_TRACKERS.append(tracker)


def _process_hand_item(item: Tuple[Path, Path, Path]) -> None:
    video_path, body_path, output_path = item
    tracker = getattr(_WORKER_LOCAL, "tracker", None)
    if tracker is None:
        raise RuntimeError("Hand landmark worker was not initialized")
    hand_sequence = extract_hand_sequence(video_path, body_path, tracker)
    temporary_path = output_path.with_name(
        f"{output_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
    )
    np.save(temporary_path, hand_sequence, allow_pickle=False)
    temporary_path.replace(output_path)


def extract_hand_sequence(video_path: Path, body_path: Path, tracker: HandLandmarkTracker) -> np.ndarray:
    body = np.load(body_path, allow_pickle=False)
    if body.ndim != 2 or body.shape[1] != 51:
        raise ValueError(f"Expected body keypoints shaped (frames, 51): {body_path} has {body.shape}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")

    hand_frames = []
    frame_index = 0
    try:
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break
            if frame_index >= len(body):
                raise ValueError(f"Video has more frames than body keypoints: {video_path}")
            hand_result = tracker.detect(frame, frame_index * 40, mirrored_input=False)
            hand_frames.append(
                normalize_hand_landmarks(
                    hand_result.landmarks,
                    body[frame_index],
                    frame.shape[1],
                    frame.shape[0],
                )
            )
            frame_index += 1
    finally:
        capture.release()

    if frame_index != len(body):
        raise ValueError(
            f"Video/body frame count mismatch for {video_path}: {frame_index} != {len(body)}"
        )
    if not hand_frames:
        return np.empty((0, HAND_RAW_DIM), dtype=np.float32)
    return np.asarray(hand_frames, dtype=np.float32)


def process_hand_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    body_dir: Path = PROCESSED_DATA_DIR,
    save_dir: Path = HAND_LANDMARKS_DIR,
    max_samples: Optional[int] = None,
    seed: Optional[int] = RANDOM_SEED,
    workers: int = min(8, os.cpu_count() or 1),
) -> int:
    if not HAND_LANDMARKER_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"MediaPipe hand model not found: {HAND_LANDMARKER_MODEL_PATH}. "
            "Download hand_landmarker.task as documented in README.md."
        )

    save_dir.mkdir(parents=True, exist_ok=True)
    pairs = _dataset_pairs(Path(raw_dir))
    unprocessed = [
        (video, body_dir / f"{video.stem}.npy", save_dir / f"{video.stem}.npy")
        for video, _ in pairs
        if (body_dir / f"{video.stem}.npy").is_file()
        and not (save_dir / f"{video.stem}.npy").is_file()
    ]
    if seed is not None:
        random.Random(seed).shuffle(unprocessed)
    if max_samples is not None:
        unprocessed = unprocessed[:max_samples]
    if workers < 1:
        raise ValueError("workers must be at least one")

    print(f"[*] 전체 영상/라벨 쌍: {len(pairs)} | 손 추출 대기: {len(unprocessed)}")
    completed = 0
    _WORKER_TRACKERS.clear()
    try:
        with ThreadPoolExecutor(
            max_workers=workers,
            initializer=_initialize_hand_worker,
        ) as executor:
            for _ in tqdm(
                executor.map(_process_hand_item, unprocessed),
                total=len(unprocessed),
                desc="손 랜드마크 추출",
            ):
                completed += 1
    finally:
        for tracker in _WORKER_TRACKERS:
            tracker.close()
        _WORKER_TRACKERS.clear()
    print(f"[v] 손 랜드마크 추출 완료: {completed}개 영상")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="MediaPipe 양손 랜드마크 데이터 추출")
    parser.add_argument("--limit", type=int, default=0, help="최대 영상 수 (0=전체)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit은 0 이상이어야 합니다.")
    if args.seed < 0:
        parser.error("--seed는 0 이상이어야 합니다.")
    if args.workers < 1:
        parser.error("--workers는 1 이상이어야 합니다.")
    process_hand_dataset(
        max_samples=args.limit or None,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
