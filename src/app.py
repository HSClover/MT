import asyncio
import os
import sys
import json
import logging
import threading
from contextlib import asynccontextmanager
from collections import deque
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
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
from src.modules.hand_config import HAND_INPUT_DIM, HAND_LANDMARKER_MODEL_PATH, HAND_SIGN_MODEL_PATH
from src.modules.hand_features import normalize_combined_keypoints
from src.modules.hand_tracker import HandLandmarkTracker
from src.modules.rtmpose_config import RTMPOSE_INPUT_DIM, RTMPOSE_SIGN_MODEL_PATH
from src.modules.rtmpose_extractor import RTMPoseWholebodyTracker
from src.modules import (
    SignLanguageClassifier,
    normalize_keypoints,
    extract_features_with_velocity,
    AsyncSignRefiner,
)

logger = logging.getLogger("uvicorn.error")
_MODEL_CACHE_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None, None]:
    fastapi_app.state.model_cache = {}
    logger.info("[SERVER] STATUS: ON")
    try:
        yield
    finally:
        fastapi_app.state.model_cache.clear()
        logger.info("[SERVER] STATUS: OFF")


app = FastAPI(lifespan=lifespan)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <meta name="mobile-web-app-capable" content="yes">
    <title>수어 번역기</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0; background-color: #0f172a; color: white;
            font-family: -apple-system, BlinkMacSystemFont, sans-serif;
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            height: 100vh; overflow: hidden;
        }
        .container {
            position: relative; width: 94vw; max-width: 960px;
            background: #1e293b; border-radius: 20px; overflow: hidden;
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.6);
        }
        .camera-wrapper {
            position: relative; width: 100%; padding-top: 65%; background: #000;
            /* 거울 모드: 비디오와 스켈레톤 캔버스를 함께 반전시켜 좌표 일치 */
            transform: scaleX(-1);
        }
        video, canvas#overlay-canvas {
            position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: cover;
        }
        .status-badge {
            position: absolute; top: 16px; left: 16px; z-index: 20;
            background: rgba(15, 23, 42, 0.75); backdrop-filter: blur(8px);
            padding: 8px 14px; border-radius: 20px; font-size: 13px; font-weight: 600;
            display: flex; align-items: center; gap: 8px;
        }
        .dot { width: 9px; height: 9px; border-radius: 50%; background: #ef4444; }
        .dot.online { background: #22c55e; }
        .overlay-panel {
            position: absolute; bottom: 0; left: 0; right: 0; z-index: 20;
            background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(12px);
            padding: 20px 24px; border-top: 1px solid rgba(255, 255, 255, 0.12);
        }
        .label-title { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
        .words { font-size: 20px; color: #38bdf8; margin-bottom: 12px; font-weight: 600; min-height: 26px; }
        .sentence { font-size: 26px; color: #4ade80; font-weight: 700; min-height: 34px; }
        #error-banner {
            display: none; position: absolute; top: 60px; left: 16px; right: 16px; z-index: 30;
            background: rgba(220, 38, 38, 0.92); color: white; padding: 14px 18px;
            border-radius: 12px; font-size: 14px; line-height: 1.5;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="status-badge">
            <div class="dot" id="dot"></div>
            <span id="status-text">카메라 및 서버 초기화 중...</span>
        </div>
        <div id="error-banner"></div>

        <div class="camera-wrapper">
            <video id="video" autoplay playsinline muted></video>
            <canvas id="overlay-canvas"></canvas>
        </div>

        <div class="overlay-panel">
            <div class="label-title">인식된 수어 단어 (Glosses)</div>
            <div class="words" id="words">대기 중...</div>
            <div class="label-title">번역된 문장 (Refined Sentence)</div>
            <div class="sentence" id="sentence">수어 동작을 시작하면 문장이 생성됩니다.</div>
        </div>
    </div>

    <script>
        const video = document.getElementById("video");
        const overlayCanvas = document.getElementById("overlay-canvas");
        const overlayCtx = overlayCanvas.getContext("2d");
        const wordsDiv = document.getElementById("words");
        const sentenceDiv = document.getElementById("sentence");
        const dot = document.getElementById("dot");
        const statusText = document.getElementById("status-text");
        const errorBanner = document.getElementById("error-banner");

        // 서버 전송용 오프스크린 캔버스 (속도 최적화를 위해 480x360 해상도로 축소 전송)
        const sendCanvas = document.createElement("canvas");
        sendCanvas.width = 480;
        sendCanvas.height = 360;
        const sendCtx = sendCanvas.getContext("2d");

        const SKELETON_EDGES = [
            [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12]
        ];
        const HAND_EDGES = [
            [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
            [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
            [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]
        ];

        let ws = null;
        let isWaitingResponse = false;

        function showError(msg) {
            errorBanner.style.display = "block";
            errorBanner.textContent = msg;
        }

        function drawSkeleton(keypoints, hands) {
            overlayCanvas.width = video.videoWidth || 640;
            overlayCanvas.height = video.videoHeight || 480;
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

            const w = overlayCanvas.width;
            const h = overlayCanvas.height;

            if (keypoints && keypoints.length >= 17) {
                overlayCtx.strokeStyle = "#38bdf8";
                overlayCtx.lineWidth = 3;
                for (const [i, j] of SKELETON_EDGES) {
                    const [x1, y1, c1] = keypoints[i];
                    const [x2, y2, c2] = keypoints[j];
                    if (c1 > 0.45 && c2 > 0.45) {
                        overlayCtx.beginPath();
                        overlayCtx.moveTo(x1 * w, y1 * h);
                        overlayCtx.lineTo(x2 * w, y2 * h);
                        overlayCtx.stroke();
                    }
                }

                keypoints.forEach(([x, y, conf], idx) => {
                    if (conf > 0.45) {
                        overlayCtx.fillStyle = (idx === 9 || idx === 10) ? "#f43f5e" : "#4ade80";
                        overlayCtx.beginPath();
                        overlayCtx.arc(x * w, y * h, (idx === 9 || idx === 10) ? 7 : 5, 0, Math.PI * 2);
                        overlayCtx.fill();
                    }
                });
            }

            for (const [side, points] of Object.entries(hands || {})) {
                if (!points || points.length !== 21) continue;
                const color = side === "left" ? "#fb923c" : "#c084fc";
                overlayCtx.strokeStyle = color;
                overlayCtx.fillStyle = color;
                overlayCtx.lineWidth = 2;
                for (const [i, j] of HAND_EDGES) {
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(points[i][0] * w, points[i][1] * h);
                    overlayCtx.lineTo(points[j][0] * w, points[j][1] * h);
                    overlayCtx.stroke();
                }
                for (const [x, y] of points) {
                    overlayCtx.beginPath();
                    overlayCtx.arc(x * w, y * h, 3, 0, Math.PI * 2);
                    overlayCtx.fill();
                }
            }
        }

        async function startCameraAndSocket() {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                showError("⚠️ 브라우저 보안 정책으로 카메라에 접근할 수 없습니다. HTTPS 주소로 접속해 주세요.");
                statusText.innerText = "HTTPS 연결 필요";
                return;
            }

            try {
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
                    audio: false
                });
                video.srcObject = stream;
                await video.play();
            } catch (err) {
                showError("⚠️ 카메라 권한이 거부되었거나 사용할 수 없습니다: " + err.message);
                statusText.innerText = "카메라 오류";
                return;
            }

            const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
            ws = new WebSocket(`${protocol}//${window.location.host}/ws?mirrored=false`);
            ws.binaryType = "arraybuffer";

            ws.onopen = () => {
                dot.classList.add("online");
                statusText.innerText = "PC 서버 연결됨 (실시간 분석 중)";
                requestAnimationFrame(sendFrameLoop);
            };

            ws.onmessage = (event) => {
                isWaitingResponse = false;
                try {
                    const data = JSON.parse(event.data);
                    drawSkeleton(data.keypoints, data.hands);
                    wordsDiv.innerText = data.words || "대기 중...";
                    sentenceDiv.innerText = data.sentence || "수어 동작을 시작하면 문장이 생성됩니다.";
                } catch (e) {
                    console.error("응답 파싱 오류:", e);
                }
            };

            ws.onclose = () => {
                dot.classList.remove("online");
                statusText.innerText = "서버 연결 끊김";
            };
        }

        function sendFrameLoop() {
            if (ws && ws.readyState === WebSocket.OPEN && !isWaitingResponse && video.readyState >= 2) {
                isWaitingResponse = true;
                sendCtx.drawImage(video, 0, 0, sendCanvas.width, sendCanvas.height);
                sendCanvas.toBlob((blob) => {
                    if (blob && ws.readyState === WebSocket.OPEN) {
                        ws.send(blob);
                    } else {
                        isWaitingResponse = false;
                    }
                }, "image/jpeg", 0.65);
            }
            setTimeout(() => requestAnimationFrame(sendFrameLoop), 40); // 최대 ~25 FPS 제한
        }

        startCameraAndSocket();
    </script>
</body>
</html>
"""


@app.get("/")
async def get():
    return HTMLResponse(HTML_TEMPLATE)


def _get_or_load_shared_models(
    cache: Dict[Tuple[str, str, str, str], Dict[str, Any]],
    mode: str,
    model_path: Path,
    label_map_path: Path,
    input_dim: int,
    device: torch.device,
) -> Dict[str, Any]:
    """공용 AI 모델(분류기, 포즈 추출기)을 최초 1회만 로드해 연결 간 공유한다."""
    cache_key = (mode, str(model_path), str(label_map_path), str(device))
    with _MODEL_CACHE_LOCK:
        bundle = cache.get(cache_key)
        if bundle is not None:
            return bundle

        with open(label_map_path, "r", encoding="utf-8") as f:
            id2label: Dict[int, str] = {int(k): str(v) for k, v in json.load(f).items()}

        classifier = SignLanguageClassifier(input_dim=input_dim, num_classes=len(id2label)).to(device)
        classifier.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        classifier.eval()

        bundle = {
            "id2label": id2label,
            "classifier": classifier,
            "yolo_model": None if mode == "rtmpose" else YOLO(str(YOLO_MODEL_PATH)),
            "rtmpose_tracker": (
                RTMPoseWholebodyTracker(mode="balanced", device=device.type)
                if mode == "rtmpose"
                else None
            ),
            "infer_lock": threading.Lock(),
        }
        cache[cache_key] = bundle
        return bundle


def _rtmpose_overlay(raw_133: np.ndarray, w: int, h: int) -> Tuple[List[List[float]], Dict[str, List[List[float]]]]:
    """COCO-WholeBody 133점 -> UI용 몸 17점 및 좌/우 손 21점 비율 좌표."""
    if raw_133.shape[0] < 133 or w <= 0 or h <= 0:
        return [], {"left": [], "right": []}
    ui_body = [
        [round(float(pt[0]) / w, 4), round(float(pt[1]) / h, 4), round(float(pt[2]), 3)]
        for pt in raw_133[:17]
    ]
    left_pts = raw_133[91:112]
    right_pts = raw_133[112:133]
    hands = {
        "left": (
            [[round(float(pt[0]) / w, 4), round(float(pt[1]) / h, 4), round(float(pt[2]), 3)] for pt in left_pts]
            if float(np.max(left_pts[:, 2])) > 0.2
            else []
        ),
        "right": (
            [[round(float(pt[0]) / w, 4), round(float(pt[1]) / h, 4), round(float(pt[2]), 3)] for pt in right_pts]
            if float(np.max(right_pts[:, 2])) > 0.2
            else []
        ),
    }
    return ui_body, hands


def _process_ws_frame(
    img_bytes: bytes,
    mode: str,
    mirrored_input: bool,
    device: torch.device,
    bundle: Dict[str, Any],
    hand_tracker: Optional[HandLandmarkTracker],
    refiner: AsyncSignRefiner,
    frame_buffer: deque,
    hand_buffer: deque,
    detected_words: deque,
    frame_index: int,
) -> Optional[Dict[str, Any]]:
    """동기 디코딩 + GPU/CPU 추론을 워커 스레드에서 실행한다."""
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    h, w = frame.shape[:2]
    id2label = bundle["id2label"]
    classifier = bundle["classifier"]
    infer_lock = bundle["infer_lock"]

    ui_keypoints: List[List[float]] = []
    hands_for_ui: Dict[str, List[List[float]]] = {"left": [], "right": []}
    has_hand = False

    if mode == "rtmpose":
        with infer_lock:
            norm_399, raw_133 = bundle["rtmpose_tracker"].detect_frame(frame)
        ui_keypoints, hands_for_ui = _rtmpose_overlay(raw_133, w, h)
        frame_buffer.append(norm_399)
    else:
        with infer_lock:
            results: Any = bundle["yolo_model"](frame, verbose=False)

        kpt_vector = np.zeros((51,), dtype=np.float32)
        hand_landmarks = np.zeros((126,), dtype=np.float32)

        if results and len(results) > 0 and getattr(results[0], "keypoints", None) is not None:
            kpts_obj = results[0].keypoints
            if kpts_obj.data is not None and len(kpts_obj.data) > 0:
                kpts_data = kpts_obj.data[0].cpu().numpy()  # (17, 3)
                kpt_vector = kpts_data.flatten()
                ui_keypoints = [
                    [round(float(pt[0]) / w, 4), round(float(pt[1]) / h, 4), round(float(pt[2]), 3)]
                    for pt in kpts_data
                ]

        if hand_tracker is not None:
            hand_result = hand_tracker.detect(
                frame,
                frame_index * 40,
                mirrored_input=mirrored_input,
            )
            hand_landmarks = hand_result.landmarks.reshape(-1)
            hands_for_ui = hand_result.for_overlay()
            has_hand = hand_result.any_detected

        frame_buffer.append(kpt_vector)
        hand_buffer.append(hand_landmarks)

    next_frame_count = frame_index + 1
    if len(frame_buffer) == SLIDING_WINDOW_SIZE and next_frame_count % SLIDING_STEP == 0:
        if mode != "hand" or has_hand:
            if mode == "rtmpose":
                norm_kpts = np.array(frame_buffer, dtype=np.float32)
            elif mode == "hand":
                norm_kpts = normalize_combined_keypoints(
                    np.array(frame_buffer, dtype=np.float32),
                    np.array(hand_buffer, dtype=np.float32),
                    w,
                    h,
                )
            else:
                norm_kpts = normalize_keypoints(np.array(frame_buffer, dtype=np.float32))

            features = extract_features_with_velocity(norm_kpts)
            input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

            with infer_lock, torch.no_grad():
                probs = torch.softmax(classifier(input_tensor), dim=1)
                max_prob, pred_idx = torch.max(probs, 1)
                if float(max_prob.item()) >= CONFIDENCE_THRESHOLD:
                    word = id2label[int(pred_idx.item())]
                    if not detected_words or detected_words[-1] != word:
                        detected_words.append(word)
                        refiner.push_word(word)

    return {
        "keypoints": ui_keypoints,
        "hands": hands_for_ui,
        "words": " ".join(detected_words),
        "sentence": refiner.get_sentence(),
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    logger.info("[APP] CONNECTED: %s", client_host)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror_setting = websocket.query_params.get("mirrored", "true").casefold()
    if mirror_setting not in ("true", "false"):
        await websocket.close(code=1008, reason="Invalid mirrored setting")
        logger.error("[APP] CONNECTION REJECTED: invalid mirrored setting (%s)", client_host)
        return
    mirrored_input = mirror_setting == "true"

    use_rtmpose = os.environ.get("MT_RTMPOSE", "").strip() == "1"
    hand_aware = (not use_rtmpose) and (os.environ.get("MT_HAND_AWARE", "").strip() == "1")
    if use_rtmpose:
        mode, model_path, input_dim = "rtmpose", RTMPOSE_SIGN_MODEL_PATH, RTMPOSE_INPUT_DIM
    elif hand_aware:
        mode, model_path, input_dim = "hand", HAND_SIGN_MODEL_PATH, HAND_INPUT_DIM
    else:
        mode, model_path, input_dim = "body", SIGN_MODEL_PATH, INPUT_DIM

    if not LABEL_MAP_PATH.exists() or not model_path.exists():
        logger.error("[APP] CONNECTION REJECTED: model files missing (%s, %s)", client_host, model_path)
        await websocket.close(code=1008, reason="Model file missing")
        logger.info("[APP] DISCONNECTED: %s", client_host)
        return
    if hand_aware and not HAND_LANDMARKER_MODEL_PATH.exists():
        logger.error("[APP] CONNECTION REJECTED: hand model file missing (%s)", client_host)
        await websocket.close(code=1008, reason="Hand landmark model missing")
        logger.info("[APP] DISCONNECTED: %s", client_host)
        return

    model_cache = getattr(app.state, "model_cache", None)
    if model_cache is None:
        app.state.model_cache = {}
        model_cache = app.state.model_cache

    bundle = await asyncio.to_thread(
        _get_or_load_shared_models,
        model_cache,
        mode,
        model_path,
        LABEL_MAP_PATH,
        input_dim,
        device,
    )
    refiner = AsyncSignRefiner(use_llm=True)
    hand_tracker = HandLandmarkTracker() if hand_aware else None

    frame_buffer: deque = deque(maxlen=SLIDING_WINDOW_SIZE)
    hand_buffer: deque = deque(maxlen=SLIDING_WINDOW_SIZE)
    detected_words: deque = deque(maxlen=5)
    frame_count = 0

    logger.info("[APP] VIDEO STREAM READY: %s (mode=%s)", client_host, mode)

    try:
        while True:
            img_bytes = await websocket.receive_bytes()
            payload = await asyncio.to_thread(
                _process_ws_frame,
                img_bytes,
                mode,
                mirrored_input,
                device,
                bundle,
                hand_tracker,
                refiner,
                frame_buffer,
                hand_buffer,
                detected_words,
                frame_count,
            )
            if payload is None:
                continue
            frame_count += 1
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        logger.info("[APP] DISCONNECTED: %s", client_host)
    except Exception:
        logger.exception("[APP] ERROR while processing connection: %s", client_host)
        raise
    finally:
        if hand_tracker is not None:
            hand_tracker.close()
        refiner.stop()