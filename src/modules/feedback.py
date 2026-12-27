"""사용자 오인식 피드백 및 후보 선택 수정 데이터 저장소.

재학습 시 바로 활용할 수 있도록 수정 라벨 JSONL과 최근 슬라이딩 윈도우
키포인트 스냅샷((30, 399) float32 `.npy`)을 함께 보관한다.
"""

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.config import PROCESSED_DATA_DIR

FEEDBACK_DIR = PROCESSED_DATA_DIR / "feedback"
FEEDBACK_SAMPLES_DIR = FEEDBACK_DIR / "samples"
FEEDBACK_LOG_PATH = FEEDBACK_DIR / "reports.jsonl"

_WRITE_LOCK = threading.Lock()
_MAX_TEXT_LEN = 64


def _clean_text(value: object) -> str:
    return str(value or "").strip()[:_MAX_TEXT_LEN]


def save_feedback(
    predicted: str,
    corrected: str,
    candidates: Optional[List[dict]] = None,
    preset: str = "all",
    window_seq: Optional[np.ndarray] = None,
    feedback_dir: Path = FEEDBACK_DIR,
) -> Dict[str, object]:
    """피드백 1건을 JSONL에 기록하고, 시퀀스가 주어지면 `.npy` 스냅샷도 저장한다."""
    pred_clean = _clean_text(predicted)
    corr_clean = _clean_text(corrected)
    if not corr_clean:
        raise ValueError("corrected 단어는 비어 있을 수 없습니다.")

    samples_dir = feedback_dir / "samples"
    log_path = feedback_dir / "reports.jsonl"
    feedback_dir.mkdir(parents=True, exist_ok=True)

    npy_rel: Optional[str] = None
    if window_seq is not None:
        arr = np.asarray(window_seq, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 0:
            samples_dir.mkdir(parents=True, exist_ok=True)
            sample_name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}.npy"
            np.save(samples_dir / sample_name, arr, allow_pickle=False)
            npy_rel = f"samples/{sample_name}"

    record: Dict[str, object] = {
        "ts": round(time.time(), 3),
        "predicted": pred_clean,
        "corrected": corr_clean,
        "preset": _clean_text(preset) or "all",
        "candidates": [
            {"word": _clean_text(c.get("word")), "prob": float(c.get("prob", 0.0))}
            for c in (candidates or [])[:5]
            if isinstance(c, dict) and c.get("word")
        ],
        "npy_file": npy_rel,
    }

    with _WRITE_LOCK:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record
