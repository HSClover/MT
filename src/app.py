import asyncio
import os
import sys
import json
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from collections import deque
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    LABEL_MAP_PATH,
    SLIDING_WINDOW_SIZE,
    SLIDING_STEP,
    CONFIDENCE_THRESHOLD,
)
from src.modules.feedback import save_feedback
from src.modules.non_manual import NonManualTracker
from src.modules.presets import get_presets, normalize_preset_id, rank_topk_candidates
from src.modules.rtmpose_config import RTMPOSE_INPUT_DIM, RTMPOSE_SIGN_MODEL_PATH
from src.modules.rtmpose_extractor import RTMPoseWholebodyTracker
from src.modules.sign_player import text_to_sign_sequence
from src.modules import (
    SignLanguageClassifier,
    extract_features_with_velocity,
    AsyncSignRefiner,
)

logger = logging.getLogger("uvicorn.error")
_MODEL_CACHE_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None, None]:
    fastapi_app.state.model_cache = {}
    fastapi_app.state.sessions = {}
    logger.info("[SERVER] STATUS: ON")
    try:
        yield
    finally:
        fastapi_app.state.model_cache.clear()
        fastapi_app.state.sessions.clear()
        logger.info("[SERVER] STATUS: OFF")


app = FastAPI(lifespan=lifespan)


class TextToSignRequest(BaseModel):
    text: str


class FeedbackRequest(BaseModel):
    session_id: Optional[str] = None
    predicted: str = ""
    corrected: str
    preset: str = "all"
    candidates: Optional[List[Dict[str, Any]]] = None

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
        .words { font-size: 20px; color: #38bdf8; margin-bottom: 8px; font-weight: 600; min-height: 26px; }
        .sentence { font-size: 24px; color: #4ade80; font-weight: 700; min-height: 32px; }
        .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 8px; }
        .chip {
            background: #334155; color: #e2e8f0; border: 1px solid #475569;
            border-radius: 999px; padding: 5px 11px; font-size: 12px; cursor: pointer;
        }
        .chip.active { background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 600; }
        .chip.candidate { background: #1e3a5f; border-color: #38bdf8; color: #bae6fd; }
        .chip.tag { background: #4c1d95; border-color: #a78bfa; color: #ede9fe; cursor: default; }
        .chip.btn-warn { background: #78350f; border-color: #f59e0b; color: #fef3c7; }
        .input-box {
            flex: 1; min-width: 140px; padding: 6px 10px; border-radius: 10px;
            border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 13px;
        }
        #sign-player-canvas {
            position: absolute; top: 16px; right: 16px; z-index: 25;
            width: 180px; height: 180px; border-radius: 12px;
            background: rgba(15, 23, 42, 0.92); border: 1px solid #38bdf8; display: none;
        }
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
        <canvas id="sign-player-canvas" width="220" height="220"></canvas>
        <div id="error-banner"></div>

        <div class="camera-wrapper">
            <video id="video" autoplay playsinline muted></video>
            <canvas id="overlay-canvas"></canvas>
        </div>

        <div class="overlay-panel">
            <div class="row" id="preset-row"></div>
            <div class="label-title" style="margin-top:8px;">인식된 수어 단어 (Glosses) <span id="nmm-tags"></span></div>
            <div class="words" id="words">대기 중...</div>
            <div class="row" id="candidates-row"></div>
            <div class="label-title" style="margin-top:8px;">번역된 문장 (Refined Sentence)</div>
            <div class="sentence" id="sentence">수어 동작을 시작하면 문장이 생성됩니다.</div>
            <div class="row">
                <button class="chip" id="btn-tts">읽기 (TTS)</button>
                <button class="chip btn-warn" id="btn-feedback">오인식 제보</button>
                <input class="input-box" id="t2s-input" placeholder="텍스트 입력 -> 수어 재생" />
                <button class="chip active" id="btn-t2s">수어 재생</button>
                <button class="chip" id="btn-stt">음성</button>
            </div>
        </div>
    </div>

    <script>
        const video = document.getElementById("video");
        const overlayCanvas = document.getElementById("overlay-canvas");
        const overlayCtx = overlayCanvas.getContext("2d");
        const playerCanvas = document.getElementById("sign-player-canvas");
        const playerCtx = playerCanvas.getContext("2d");
        const wordsDiv = document.getElementById("words");
        const sentenceDiv = document.getElementById("sentence");
        const presetRow = document.getElementById("preset-row");
        const candidatesRow = document.getElementById("candidates-row");
        const nmmTagsSpan = document.getElementById("nmm-tags");
        const dot = document.getElementById("dot");
        const statusText = document.getElementById("status-text");
        const errorBanner = document.getElementById("error-banner");
        const t2sInput = document.getElementById("t2s-input");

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
        let sessionId = null;
        let activePreset = "all";
        let lastCandidates = [];
        let playerTimer = null;

        function showError(msg) {
            errorBanner.style.display = "block";
            errorBanner.textContent = msg;
        }

        function renderPresets(presets) {
            presetRow.textContent = "";
            presets.forEach((p) => {
                const btn = document.createElement("button");
                btn.className = "chip" + (p.id === activePreset ? " active" : "");
                btn.textContent = p.label;
                btn.onclick = () => {
                    activePreset = p.id;
                    renderPresets(presets);
                    if (ws && ws.readyState === WebSocket.OPEN) {
                        ws.send(JSON.stringify({ type: "set_preset", preset: p.id }));
                    }
                };
                presetRow.appendChild(btn);
            });
        }

        function renderCandidates(cands) {
            candidatesRow.textContent = "";
            (cands || []).slice(0, 3).forEach((c) => {
                const btn = document.createElement("button");
                btn.className = "chip candidate";
                btn.textContent = `${c.word} ${Math.round((c.prob || 0) * 100)}%`;
                btn.onclick = () => {
                    if (ws && ws.readyState === WebSocket.OPEN) {
                        ws.send(JSON.stringify({ type: "select_word", word: c.word }));
                    }
                };
                candidatesRow.appendChild(btn);
            });
        }

        function renderNmmTags(tags) {
            nmmTagsSpan.textContent = "";
            (tags || []).forEach((t) => {
                const span = document.createElement("span");
                span.className = "chip tag";
                span.style.marginLeft = "4px";
                span.textContent = t;
                nmmTagsSpan.appendChild(span);
            });
        }

        function playSkeletonFrames(frames, fps) {
            if (playerTimer) clearInterval(playerTimer);
            if (!frames || !frames.length) {
                playerCanvas.style.display = "none";
                return;
            }
            playerCanvas.style.display = "block";
            let idx = 0;
            const interval = Math.max(30, Math.round(1000 / (fps || 15)));
            playerTimer = setInterval(() => {
                if (idx >= frames.length) {
                    clearInterval(playerTimer);
                    playerTimer = null;
                    return;
                }
                const f = frames[idx++];
                const w = playerCanvas.width, h = playerCanvas.height;
                const cx = w / 2, cy = h * 0.42, scale = w * 0.24;
                playerCtx.clearRect(0, 0, w, h);
                playerCtx.fillStyle = "#38bdf8";
                playerCtx.font = "bold 14px sans-serif";
                playerCtx.fillText(f.word || "", 10, 20);
                if (f.body && f.body.length >= 17) {
                    playerCtx.strokeStyle = "#38bdf8";
                    playerCtx.lineWidth = 2.5;
                    for (const [i, j] of SKELETON_EDGES) {
                        const a = f.body[i], b = f.body[j];
                        if (a[2] > 0.2 && b[2] > 0.2) {
                            playerCtx.beginPath();
                            playerCtx.moveTo(cx + a[0] * scale, cy + a[1] * scale);
                            playerCtx.lineTo(cx + b[0] * scale, cy + b[1] * scale);
                            playerCtx.stroke();
                        }
                    }
                }
                [["left", "#fb923c"], ["right", "#c084fc"]].forEach(([side, col]) => {
                    const pts = f[side];
                    if (!pts || pts.length !== 21) return;
                    playerCtx.strokeStyle = col;
                    playerCtx.lineWidth = 1.6;
                    for (const [i, j] of HAND_EDGES) {
                        if (pts[i][2] > 0.15 && pts[j][2] > 0.15) {
                            playerCtx.beginPath();
                            playerCtx.moveTo(cx + pts[i][0] * scale, cy + pts[i][1] * scale);
                            playerCtx.lineTo(cx + pts[j][0] * scale, cy + pts[j][1] * scale);
                            playerCtx.stroke();
                        }
                    }
                });
            }, interval);
        }

        async function runTextToSign() {
            const text = (t2sInput.value || "").trim();
            if (!text) return;
            const res = await fetch("/api/text-to-sign", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text })
            });
            const data = await res.json();
            if (data.error) {
                showError(data.error);
                return;
            }
            playSkeletonFrames(data.frames, data.fps);
        }

        document.getElementById("btn-tts").onclick = () => {
            const txt = sentenceDiv.textContent || "";
            if (txt && "speechSynthesis" in window) {
                const u = new SpeechSynthesisUtterance(txt);
                u.lang = "ko-KR";
                window.speechSynthesis.cancel();
                window.speechSynthesis.speak(u);
            }
        };
        document.getElementById("btn-t2s").onclick = runTextToSign;
        document.getElementById("btn-stt").onclick = () => {
            const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!Rec) { showError("이 브라우저는 음성 인식을 지원하지 않습니다."); return; }
            const rec = new Rec();
            rec.lang = "ko-KR";
            rec.onresult = (e) => {
                t2sInput.value = e.results[0][0].transcript;
                runTextToSign();
            };
            rec.start();
        };
        document.getElementById("btn-feedback").onclick = async () => {
            const predicted = lastCandidates.length ? lastCandidates[0].word : "";
            const corrected = window.prompt("올바른 수어 단어를 입력하세요:", predicted);
            if (!corrected) return;
            await fetch("/api/feedback", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    session_id: sessionId,
                    predicted,
                    corrected,
                    preset: activePreset,
                    candidates: lastCandidates
                })
            });
            statusText.textContent = "피드백 저장 완료!";
        };

        fetch("/api/presets").then((r) => r.json()).then((d) => renderPresets(d.presets || [])).catch(() => {});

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
                    if (data.session_id) sessionId = data.session_id;
                    if (data.preset) activePreset = data.preset;
                    drawSkeleton(data.keypoints, data.hands);
                    wordsDiv.textContent = data.words || "대기 중...";
                    sentenceDiv.textContent = data.sentence || "수어 동작을 시작하면 문장이 생성됩니다.";
                    if (Array.isArray(data.candidates)) {
                        lastCandidates = data.candidates;
                        renderCandidates(data.candidates);
                    }
                    if (Array.isArray(data.non_manual_tags)) {
                        renderNmmTags(data.non_manual_tags);
                    }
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


@app.get("/api/presets")
async def api_presets():
    return {"presets": get_presets()}


@app.post("/api/text-to-sign")
async def api_text_to_sign(req: TextToSignRequest):
    return await asyncio.to_thread(text_to_sign_sequence, req.text)


@app.post("/api/feedback")
async def api_feedback(req: FeedbackRequest):
    if not req.corrected.strip():
        raise HTTPException(status_code=400, detail="corrected 단어는 필수입니다.")
    window_seq = None
    sessions = getattr(app.state, "sessions", {})
    if req.session_id and req.session_id in sessions:
        buf = sessions[req.session_id].get("frame_buffer")
        if buf and len(buf) > 0:
            window_seq = np.array(buf, dtype=np.float32)
    record = await asyncio.to_thread(
        save_feedback,
        req.predicted,
        req.corrected,
        req.candidates,
        req.preset,
        window_seq,
    )
    return {"ok": True, "record": record}


def _get_or_load_shared_models(
    cache: Dict[Tuple[str, str, str], Dict[str, Any]],
    model_path: Path,
    label_map_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """공용 AI 모델(분류기, RTMPose 133점 추출기)을 최초 1회만 로드해 연결 간 공유한다."""
    cache_key = (str(model_path), str(label_map_path), str(device))
    with _MODEL_CACHE_LOCK:
        bundle = cache.get(cache_key)
        if bundle is not None:
            return bundle

        with open(label_map_path, "r", encoding="utf-8") as f:
            id2label: Dict[int, str] = {int(k): str(v) for k, v in json.load(f).items()}

        classifier = SignLanguageClassifier(
            input_dim=RTMPOSE_INPUT_DIM, num_classes=len(id2label)
        ).to(device)
        classifier.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        classifier.eval()

        bundle = {
            "id2label": id2label,
            "classifier": classifier,
            "rtmpose_tracker": RTMPoseWholebodyTracker(mode="balanced", device=device.type),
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


def _push_word_compat(refiner: Any, word: str, nmm_tags: List[str]) -> None:
    if nmm_tags and hasattr(refiner, "push_non_manual"):
        refiner.push_non_manual(nmm_tags)
    refiner.push_word(word)


def _process_ws_frame(
    img_bytes: bytes,
    device: torch.device,
    bundle: Dict[str, Any],
    refiner: Any,
    session_state: Dict[str, Any],
    frame_index: int,
) -> Optional[Dict[str, Any]]:
    """동기 디코딩 + RTMPose 133점 추론을 워커 스레드에서 실행한다."""
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    h, w = frame.shape[:2]
    id2label = bundle["id2label"]
    classifier = bundle["classifier"]
    infer_lock = bundle["infer_lock"]
    frame_buffer: deque = session_state["frame_buffer"]
    detected_words: deque = session_state["detected_words"]
    nmm_tracker: NonManualTracker = session_state["nmm_tracker"]
    preset_id: str = session_state["preset"]

    with infer_lock:
        norm_399, raw_133 = bundle["rtmpose_tracker"].detect_frame(frame)
    ui_keypoints, hands_for_ui = _rtmpose_overlay(raw_133, w, h)
    frame_buffer.append(norm_399)

    next_frame_count = frame_index + 1
    if len(frame_buffer) == SLIDING_WINDOW_SIZE and next_frame_count % SLIDING_STEP == 0:
        seq_arr = np.array(frame_buffer, dtype=np.float32)
        nmm_tags = nmm_tracker.analyze(seq_arr)
        session_state["non_manual_tags"] = nmm_tags

        features = extract_features_with_velocity(seq_arr)
        input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

        with infer_lock, torch.no_grad():
            probs = torch.softmax(classifier(input_tensor), dim=1)[0].detach().cpu().numpy()

        candidates, top_word, top_conf = rank_topk_candidates(
            probs, id2label, preset_id=preset_id, k=3
        )
        session_state["candidates"] = candidates
        session_state["confidence"] = round(top_conf, 4)
        session_state["low_confidence"] = top_conf < CONFIDENCE_THRESHOLD

        if top_conf >= CONFIDENCE_THRESHOLD and top_word:
            if not detected_words or detected_words[-1] != top_word:
                detected_words.append(top_word)
                _push_word_compat(refiner, top_word, nmm_tags)

    return {
        "session_id": session_state["session_id"],
        "preset": session_state["preset"],
        "keypoints": ui_keypoints,
        "hands": hands_for_ui,
        "words": " ".join(detected_words),
        "sentence": refiner.get_sentence(),
        "candidates": session_state["candidates"],
        "confidence": session_state["confidence"],
        "low_confidence": session_state["low_confidence"],
        "non_manual_tags": session_state["non_manual_tags"],
    }


def _handle_ws_control(
    text_data: str,
    refiner: Any,
    session_state: Dict[str, Any],
) -> Dict[str, Any]:
    """WebSocket JSON 제어 메시지(프리셋 전환, Top-3 후보 선택, 초기화)를 처리한다."""
    try:
        msg = json.loads(text_data)
    except json.JSONDecodeError:
        return {}

    msg_type = str(msg.get("type", "")).strip()
    if msg_type == "set_preset":
        session_state["preset"] = normalize_preset_id(msg.get("preset", "all"))
    elif msg_type == "select_word":
        word = str(msg.get("word", "")).strip()
        if word:
            detected_words: deque = session_state["detected_words"]
            if not detected_words or detected_words[-1] != word:
                detected_words.append(word)
                _push_word_compat(refiner, word, session_state["non_manual_tags"])
    elif msg_type == "clear":
        session_state["detected_words"].clear()

    return {
        "session_id": session_state["session_id"],
        "preset": session_state["preset"],
        "words": " ".join(session_state["detected_words"]),
        "sentence": refiner.get_sentence(),
        "candidates": session_state["candidates"],
        "confidence": session_state["confidence"],
        "low_confidence": session_state["low_confidence"],
        "non_manual_tags": session_state["non_manual_tags"],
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

    model_path = RTMPOSE_SIGN_MODEL_PATH
    if not LABEL_MAP_PATH.exists() or not model_path.exists():
        logger.error("[APP] CONNECTION REJECTED: model files missing (%s, %s)", client_host, model_path)
        await websocket.close(code=1008, reason="Model file missing")
        logger.info("[APP] DISCONNECTED: %s", client_host)
        return

    model_cache = getattr(app.state, "model_cache", None)
    if model_cache is None:
        app.state.model_cache = {}
        model_cache = app.state.model_cache
    sessions = getattr(app.state, "sessions", None)
    if sessions is None:
        app.state.sessions = {}
        sessions = app.state.sessions

    bundle = await asyncio.to_thread(
        _get_or_load_shared_models,
        model_cache,
        model_path,
        LABEL_MAP_PATH,
        device,
    )
    refiner = AsyncSignRefiner(use_llm=True)
    session_id = uuid.uuid4().hex[:12]
    session_state: Dict[str, Any] = {
        "session_id": session_id,
        "preset": normalize_preset_id(websocket.query_params.get("preset", "all")),
        "frame_buffer": deque(maxlen=SLIDING_WINDOW_SIZE),
        "detected_words": deque(maxlen=5),
        "nmm_tracker": NonManualTracker(),
        "candidates": [],
        "confidence": 0.0,
        "low_confidence": False,
        "non_manual_tags": [],
    }
    sessions[session_id] = session_state
    frame_count = 0

    logger.info("[APP] VIDEO STREAM READY: %s (mode=rtmpose, preset=%s)", client_host, session_state["preset"])

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
            if message.get("text") is not None:
                ctrl_payload = _handle_ws_control(message["text"], refiner, session_state)
                if ctrl_payload:
                    await websocket.send_json(ctrl_payload)
                continue
            img_bytes = message.get("bytes")
            if not img_bytes:
                continue
            payload = await asyncio.to_thread(
                _process_ws_frame,
                img_bytes,
                device,
                bundle,
                refiner,
                session_state,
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
        sessions.pop(session_id, None)
        refiner.stop()