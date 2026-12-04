from typing import Any, Tuple

import numpy as np

from src.modules.features import normalize_keypoints

HAND_COUNT = 2
HAND_LANDMARK_COUNT = 21
HAND_COORD_DIM = 3
HAND_RAW_DIM = HAND_COUNT * HAND_LANDMARK_COUNT * HAND_COORD_DIM
BODY_RAW_DIM = 17 * 3
COMBINED_RAW_DIM = BODY_RAW_DIM + HAND_RAW_DIM
COMBINED_FEATURE_DIM = COMBINED_RAW_DIM * 2


def result_to_hand_slots(
    result: Any,
    mirrored_input: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return left/right normalized image landmarks and a per-hand detection mask."""
    slots = np.zeros((HAND_COUNT, HAND_LANDMARK_COUNT, HAND_COORD_DIM), dtype=np.float32)
    detected = np.zeros(HAND_COUNT, dtype=bool)

    landmarks = result.hand_landmarks
    handedness = result.handedness
    if len(landmarks) != len(handedness):
        raise ValueError("MediaPipe hand landmarks and handedness counts differ")

    slot_by_name = {"left": 0, "right": 1}
    detections = []
    for hand_index, hand in enumerate(landmarks):
        categories = handedness[hand_index]
        if len(hand) != HAND_LANDMARK_COUNT:
            raise ValueError(f"Expected {HAND_LANDMARK_COUNT} landmarks, got {len(hand)}")
        category = categories[0] if categories else None
        side = str(category.category_name).casefold() if category else ""
        if not mirrored_input:
            side = {"left": "right", "right": "left"}.get(side, side)
        detections.append(
            (
                np.asarray([[point.x, point.y, point.z] for point in hand], dtype=np.float32),
                slot_by_name.get(side),
                float(getattr(category, "score", 0.0)) if category else 0.0,
            )
        )

    for slot in range(HAND_COUNT):
        matching = [item for item in detections if item[1] == slot]
        if matching:
            selected = max(matching, key=lambda item: item[2])
            slots[slot] = selected[0]
            detected[slot] = True
            detections = [item for item in detections if item is not selected]

    available_slots = [slot for slot in range(HAND_COUNT) if not detected[slot]]
    if len(detections) == 2 and len(available_slots) == 2:
        detections.sort(key=lambda item: float(item[0][0, 0]))
        slot_order = [1, 0] if mirrored_input else [0, 1]
        available_slots = [slot for slot in slot_order if not detected[slot]]
    for item, slot in zip(detections, available_slots):
        slots[slot] = item[0]
        detected[slot] = True

    return slots, detected


def normalize_hand_landmarks(
    hand_landmarks: np.ndarray,
    body_keypoints: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Normalize image-space hands to the same shoulder-relative frame as body points."""
    hands = np.asarray(hand_landmarks, dtype=np.float32).reshape(HAND_COUNT, HAND_LANDMARK_COUNT, 3).copy()
    body = np.asarray(body_keypoints, dtype=np.float32).reshape(17, 3)
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    left_shoulder = body[5]
    right_shoulder = body[6]
    if left_shoulder[2] > 0.1 and right_shoulder[2] > 0.1:
        center = (left_shoulder[:2] + right_shoulder[:2]) / 2.0
        scale = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))
    else:
        center = np.array([image_width / 2.0, image_height / 2.0], dtype=np.float32)
        scale = min(image_width, image_height) * 0.25
    scale = max(scale, 1.0)

    for hand in hands:
        if not np.any(hand):
            continue
        hand[:, 0] = (hand[:, 0] * image_width - center[0]) / scale
        hand[:, 1] = (hand[:, 1] * image_height - center[1]) / scale
        hand[:, 2] = hand[:, 2] * image_width / scale

    return hands.reshape(HAND_RAW_DIM)


def normalize_combined_keypoints(
    body_keypoints: np.ndarray,
    hand_landmarks: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Normalize a sequence of body and hand points and concatenate them per frame."""
    body = np.asarray(body_keypoints, dtype=np.float32)
    hands = np.asarray(hand_landmarks, dtype=np.float32)
    if body.ndim != 2 or body.shape[1] != BODY_RAW_DIM:
        raise ValueError(f"Expected body keypoints shaped (frames, {BODY_RAW_DIM}), got {body.shape}")
    if hands.shape != (len(body), HAND_RAW_DIM):
        raise ValueError(f"Expected hand landmarks shaped ({len(body)}, {HAND_RAW_DIM}), got {hands.shape}")

    normalized_body = normalize_keypoints(body)
    normalized_hands = np.stack(
        [
            normalize_hand_landmarks(hands[index], body[index], image_width, image_height)
            for index in range(len(body))
        ],
        axis=0,
    ) if len(body) else np.empty((0, HAND_RAW_DIM), dtype=np.float32)
    return np.concatenate((normalized_body, normalized_hands), axis=1)
