import argparse
from functools import lru_cache
import json
import os
import sys
import time
from pathlib import Path
from collections import deque
from threading import Event, Thread
from typing import Any, Callable, Dict, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import ImageFont, ImageDraw, Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    YOLO_MODEL_PATH,
    SIGN_MODEL_PATH,
    LABEL_MAP_PATH,
    INPUT_DIM,
    SLIDING_WINDOW_SIZE,
    SLIDING_STEP,
    CONFIDENCE_THRESHOLD,
)
from src.modules.hand_config import HAND_LANDMARKER_MODEL_PATH
from src.modules.hand_tracker import HandLandmarkTracker
from src.modules.face_tracker import (
    FACE_LANDMARKER_MODEL_PATH,
    FACE_LANDMARK_EDGES,
    FaceLandmarkTracker,
)
from src.modules.rtmpose_config import RTMPOSE_INPUT_DIM, RTMPOSE_SIGN_MODEL_PATH
from src.modules.rtmpose_extractor import RTMPoseWholebodyTracker
from src.modules import (
    SignLanguageClassifier,
    normalize_keypoints,
    extract_features_with_velocity,
    AsyncSignRefiner,
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _listen_for_quit(on_quit: Callable[[], None]) -> None:
    def request_quit() -> None:
        print("[*] Quit requested.", flush=True)
        on_quit()

    if os.name == "nt" and sys.stdin.isatty():
        import msvcrt

        while True:
            if msvcrt.kbhit() and msvcrt.getwch().lower() == "q":
                request_quit()
                return
            time.sleep(0.05)

    for line in sys.stdin:
        if line.strip().lower() == "q":
            request_quit()
            return


@lru_cache(maxsize=8)
def _load_korean_font(font_size: int):
    try:
        return ImageFont.truetype("malgun.ttf", font_size)
    except IOError:
        return ImageFont.load_default()


def draw_korean_lines(
    img: np.ndarray,
    lines: Sequence[Tuple[str, tuple, int, tuple]],
) -> np.ndarray:
    """여러 줄의 한글 텍스트를 PIL 이미지 1회 변환으로 한꺼번에 그린다."""
    if not lines:
        return img
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    for text, position, font_size, color in lines:
        draw.text(position, text, font=_load_korean_font(font_size), fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def draw_korean_text(img: np.ndarray, text: str, position: tuple, font_size: int = 22, color=(255, 255, 255)) -> np.ndarray:
    return draw_korean_lines(img, [(text, position, font_size, color)])


def draw_hand_landmarks(frame: np.ndarray, hand_frame: Any) -> np.ndarray:
    height, width = frame.shape[:2]
    colors = ((0, 165, 255), (255, 100, 220))
    for hand_index, is_detected in enumerate(hand_frame.detected):
        if not is_detected:
            continue
        points = hand_frame.landmarks[hand_index]
        pixels = [(int(point[0] * width), int(point[1] * height)) for point in points]
        color = colors[hand_index]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, pixels[start], pixels[end], color, 2, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)
    return frame


def draw_face_landmarks(frame: np.ndarray, face_frame: Any) -> np.ndarray:
    if not face_frame.detected:
        return frame
    height, width = frame.shape[:2]
    pixels = [
        (int(point[0] * width), int(point[1] * height))
        for point in face_frame.landmarks
    ]
    for start, end in FACE_LANDMARK_EDGES:
        cv2.line(frame, pixels[start], pixels[end], (255, 210, 0), 1, cv2.LINE_AA)
    return frame


def run_realtime_system():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 추론 디바이스: {device}")

    use_rtmpose = os.environ.get("MT_RTMPOSE", "").strip() == "1"
    model_path = RTMPOSE_SIGN_MODEL_PATH if use_rtmpose else SIGN_MODEL_PATH
    input_dim = RTMPOSE_INPUT_DIM if use_rtmpose else INPUT_DIM

    if not LABEL_MAP_PATH.exists() or not model_path.exists():
        print(f"[!] 학습된 모델({model_path.name}) 또는 label_map.json이 없습니다. 먼저 모델을 학습하세요.")
        return

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        id2label: Dict[int, str] = {int(k): str(v) for k, v in json.load(f).items()}

    classifier = SignLanguageClassifier(input_dim=input_dim, num_classes=len(id2label)).to(device)
    classifier.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    classifier.eval()

    yolo_model = None if use_rtmpose else YOLO(str(YOLO_MODEL_PATH))
    rtmpose_tracker = RTMPoseWholebodyTracker(mode="balanced", device=device.type) if use_rtmpose else None
    refiner = AsyncSignRefiner(use_llm=True)

    hand_tracker = None
    face_tracker = None
    cap = None
    frame_buffer: deque = deque(maxlen=SLIDING_WINDOW_SIZE)
    detected_words_history: deque = deque(maxlen=5)
    frame_count = 0
    try:
        if not use_rtmpose:
            if HAND_LANDMARKER_MODEL_PATH.is_file():
                hand_tracker = HandLandmarkTracker()
                print("[*] 손가락 21개 관절 추적 활성화")
            else:
                print(f"[!] 손 관절 모델이 없어 손 추적을 건너뜁니다: {HAND_LANDMARKER_MODEL_PATH}")

            if FACE_LANDMARKER_MODEL_PATH.is_file():
                face_tracker = FaceLandmarkTracker()
                print("[*] 얼굴 랜드마크 및 표정 추적 활성화")
            else:
                print(f"[!] 얼굴 모델이 없어 표정 추적을 건너뜁니다: {FACE_LANDMARKER_MODEL_PATH}")
        else:
            print("[*] RTMPose-WholeBody 133점 모드 활성화")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[!] 웹캠을 열 수 없습니다.")
            return

        quit_requested = Event()
        Thread(target=_listen_for_quit, args=(quit_requested.set,), daemon=True).start()
        print("[*] 실시간 수어 인식 시작 (미리보기 창 또는 터미널에서 q로 종료)")

        while not quit_requested.is_set():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = frame_count * 40
            hand_frame = None
            face_frame = None

            if use_rtmpose and rtmpose_tracker is not None:
                norm_399, raw_133 = rtmpose_tracker.detect_frame(frame)
                for pt in raw_133[:17]:
                    if float(pt[2]) > 0.35:
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
                for pt in raw_133[91:133]:
                    if float(pt[2]) > 0.35:
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 165, 255), -1)
                frame_buffer.append(norm_399)
            else:
                results: Any = yolo_model(frame, verbose=False)
                kpt_vector = np.zeros((51,), dtype=np.float32)

                if results and len(results) > 0 and getattr(results[0], "keypoints", None) is not None:
                    kpts_obj = results[0].keypoints
                    if kpts_obj.data is not None and len(kpts_obj.data) > 0:
                        kpts_data = kpts_obj.data[0].cpu().numpy()
                        kpt_vector = kpts_data.flatten()
                        for pt in kpts_data:
                            if float(pt[2]) > 0.5:
                                cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)

                if hand_tracker is not None:
                    hand_frame = hand_tracker.detect(
                        frame,
                        timestamp_ms,
                        mirrored_input=True,
                    )
                    draw_hand_landmarks(frame, hand_frame)

                if face_tracker is not None:
                    face_frame = face_tracker.detect(frame, timestamp_ms)
                    draw_face_landmarks(frame, face_frame)

                frame_buffer.append(kpt_vector)

            frame_count += 1

            if len(frame_buffer) == SLIDING_WINDOW_SIZE and frame_count % SLIDING_STEP == 0:
                window = np.array(frame_buffer, dtype=np.float32)
                norm_kpts = window if use_rtmpose else normalize_keypoints(window)
                feat = extract_features_with_velocity(norm_kpts)
                input_tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    probs = torch.softmax(classifier(input_tensor), dim=1)
                    max_prob, pred_idx = torch.max(probs, 1)
                    if float(max_prob.item()) >= CONFIDENCE_THRESHOLD:
                        pred_word = id2label[int(pred_idx.item())]
                        if not detected_words_history or detected_words_history[-1] != pred_word:
                            detected_words_history.append(pred_word)
                            refiner.push_word(pred_word)

            h, w, _ = frame.shape
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h - 100), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            text_lines: list[Tuple[str, tuple, int, tuple]] = [
                (f"단어: {' '.join(detected_words_history)}", (20, h - 85), 20, (0, 255, 255)),
                (f"문장: {refiner.get_sentence()}", (20, h - 45), 24, (74, 222, 128)),
            ]
            if hand_frame is not None:
                sides = [
                    name
                    for name, detected in zip(("왼손", "오른손"), hand_frame.detected)
                    if detected
                ]
                hand_status = " ".join(sides) if sides else "손 감지 중"
                text_lines.append((f"손 관절: {hand_status}", (20, 30), 18, (255, 180, 80)))
            if face_frame is not None:
                expressions = " · ".join(
                    f"{label} {score:.0%}" for label, score in face_frame.expressions
                ) or ("중립/표정 감지 중" if face_frame.detected else "얼굴 감지 중")
                text_lines.append((f"표정: {expressions}", (20, 58), 18, (255, 210, 0)))

            frame = draw_korean_lines(frame, text_lines)
            cv2.imshow("Real-Time Sign Language Translator", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        refiner.stop()
        if face_tracker is not None:
            face_tracker.close()
        if hand_tracker is not None:
            hand_tracker.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def run_server(host: str, port: int) -> None:
    import uvicorn

    print(f"[*] Server startup requested: {host}:{port}", flush=True)
    server = uvicorn.Server(
        uvicorn.Config("src.app:app", host=host, port=port, log_level="info")
    )

    def request_server_shutdown() -> None:
        server.should_exit = True

    print("[*] Press q in this terminal to stop the server (Ctrl+C also works).", flush=True)
    Thread(
        target=_listen_for_quit,
        args=(request_server_shutdown,),
        daemon=True,
    ).start()
    server.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="수어 번역 PC 추론 서버 또는 로컬 웹캠 실행")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--server", action="store_true", help="Android 앱 연결용 터미널 서버 실행")
    mode.add_argument("--gui", action="store_true", help="Android 앱 연결용 GUI 서버 실행")
    parser.add_argument("--host", default="0.0.0.0", help="서버 바인딩 주소 (기본: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="서버 포트 (기본: 8000)")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port는 1~65535 사이여야 합니다.")

    if args.gui:
        from src.server_gui import run_server_gui

        run_server_gui(args.host, args.port)
    elif args.server:
        run_server(args.host, args.port)
    else:
        run_realtime_system()