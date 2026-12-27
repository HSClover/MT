"""텍스트 -> RTMPose 133점 스켈레톤 애니메이션 시퀀스 변환기.

추출된 RTMPose `.npy`와 `morpheme` 구간 라벨로 단어별 대표 클립 인덱스
(`data/processed/sign_dict_index.json`)를 만들고, 입력 문장을 단어 시퀀스로 매칭해
웹/Android 캔버스에서 바로 재생 가능한 프레임 JSON으로 반환한다.
"""

import argparse
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR
from src.modules.rtmpose_config import RTMPOSE_KEYPOINTS_DIR, RTMPOSE_RAW_DIM, RTMPOSE_TOTAL_POINTS
from src.modules.rtmpose_extractor import index_morpheme_files, parse_morpheme_labels

DEFAULT_MORPHEME_ROOT = PROCESSED_DATA_DIR / "morpheme"
SIGN_DICT_INDEX_PATH = PROCESSED_DATA_DIR / "sign_dict_index.json"
DEFAULT_FPS = 30.0
PLAYBACK_FPS = 15

# 한국어 조사를 간단히 제거해 사전 단어 매칭률을 높인다.
_PARTICLE_SUFFIXES = (
    "에서", "으로", "부터", "까지", "에게", "한테", "처럼", "보다",
    "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "와", "과", "만",
    "요", "네요", "세요", "주세요",
)
_PUNCT_RE = re.compile(r"[^\w가-힣\s]")

_INDEX_LOCK = threading.Lock()
_CACHED_INDEX: Optional[Dict[str, dict]] = None
_CACHED_INDEX_MTIME: float = -1.0


def build_sign_dict_index(
    npy_dir: Path = RTMPOSE_KEYPOINTS_DIR,
    morpheme_root: Path = DEFAULT_MORPHEME_ROOT,
    output_path: Path = SIGN_DICT_INDEX_PATH,
    max_videos_scan: int = 0,
    fps: float = DEFAULT_FPS,
) -> Dict[str, dict]:
    """각 수어 단어마다 신뢰도가 가장 높은 대표 RTMPose `.npy` 구간을 선택해 저장한다."""
    morpheme_index = index_morpheme_files(morpheme_root)
    npy_files = sorted(npy_dir.glob("*.npy"))
    # 정면(_F_) 영상을 우선 정렬해 대표 동작 가독성을 높인다.
    npy_files.sort(key=lambda p: (0 if p.stem.endswith("_F") else 1, p.name))
    if max_videos_scan > 0:
        npy_files = npy_files[:max_videos_scan]

    best_by_word: Dict[str, dict] = {}
    scanned = 0
    for npy_path in npy_files:
        morpheme_path = morpheme_index.get(npy_path.stem)
        if morpheme_path is None:
            continue
        try:
            _, segments = parse_morpheme_labels(morpheme_path)
            if not segments:
                continue
            seq = np.load(npy_path, mmap_mode="r", allow_pickle=False)
            total_frames = len(seq)
            if total_frames < 5 or seq.ndim != 2 or seq.shape[1] < RTMPOSE_RAW_DIM:
                continue
        except Exception:
            continue

        scanned += 1
        is_front = npy_path.stem.endswith("_F")
        for word, start_s, end_s in segments:
            start_f = max(0, int(round(start_s * fps)))
            end_f = min(total_frames, int(round(end_s * fps)))
            if end_f - start_f < 5:
                continue

            # 이미 정면 클립으로 충분히 좋은 품질을 찾았으면 측면/하단 영상으로 덮어쓰지 않는다.
            prev = best_by_word.get(word)
            if prev is not None and prev.get("is_front") and not is_front:
                continue

            clip = np.asarray(seq[start_f:end_f, :RTMPOSE_RAW_DIM], dtype=np.float32)
            pts_conf = clip.reshape(len(clip), RTMPOSE_TOTAL_POINTS, 3)[:, :, 2]
            # 몸 상체(0..12) + 양손(91..132) 평균 신뢰도를 품질 점수로 사용
            hand_conf = float(np.mean(pts_conf[:, 91:133]))
            body_conf = float(np.mean(pts_conf[:, :13]))
            score = round(0.65 * hand_conf + 0.35 * body_conf, 4)

            if prev is None or (is_front and not prev.get("is_front")) or score > float(prev.get("score", -1.0)):
                try:
                    rel_path = str(npy_path.relative_to(PROCESSED_DATA_DIR)).replace("\\", "/")
                except ValueError:
                    rel_path = str(npy_path)
                best_by_word[word] = {
                    "npy": rel_path,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "score": score,
                    "is_front": is_front,
                }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(best_by_word, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output_path)

    print(f"[v] 수어 스켈레톤 사전 인덱스 생성 완료: {len(best_by_word):,}개 단어 (스캔 {scanned:,}개 영상) -> {output_path}")
    return best_by_word


def load_sign_dict_index(index_path: Path = SIGN_DICT_INDEX_PATH) -> Dict[str, dict]:
    global _CACHED_INDEX, _CACHED_INDEX_MTIME
    if not index_path.exists():
        return {}
    mtime = index_path.stat().st_mtime
    with _INDEX_LOCK:
        if _CACHED_INDEX is not None and _CACHED_INDEX_MTIME == mtime:
            return _CACHED_INDEX
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _CACHED_INDEX = data
                _CACHED_INDEX_MTIME = mtime
                return data
        except Exception:
            pass
    return {}


def tokenize_text_to_glosses(text: str, vocab: Dict[str, dict]) -> Tuple[List[str], List[str]]:
    """입력 텍스트를 사전 단어 시퀀스(matched)와 미등록 단어(missing)로 분리한다."""
    cleaned = _PUNCT_RE.sub(" ", str(text or "")).strip()
    if not cleaned:
        return [], []

    matched: List[str] = []
    missing: List[str] = []
    for raw_tok in cleaned.split():
        if raw_tok in vocab:
            matched.append(raw_tok)
            continue
        found = None
        for suffix in _PARTICLE_SUFFIXES:
            if raw_tok.endswith(suffix) and len(raw_tok) > len(suffix):
                stem = raw_tok[: -len(suffix)]
                if stem in vocab:
                    found = stem
                    break
        if found:
            matched.append(found)
        else:
            missing.append(raw_tok)
    return matched, missing


def _frame_to_ui_payload(frame_399: np.ndarray, word: str) -> dict:
    pts = frame_399[:RTMPOSE_RAW_DIM].reshape(RTMPOSE_TOTAL_POINTS, 3)

    def _pack(indices: range) -> List[List[float]]:
        return [
            [round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3), round(float(pts[i, 2]), 2)]
            for i in indices
        ]

    return {
        "word": word,
        "body": _pack(range(0, 17)),
        "left": _pack(range(91, 112)),
        "right": _pack(range(112, 133)),
    }


def text_to_sign_sequence(
    text: str,
    index_path: Path = SIGN_DICT_INDEX_PATH,
    npy_base_dir: Path = PROCESSED_DATA_DIR,
    source_fps: float = DEFAULT_FPS,
    playback_fps: int = PLAYBACK_FPS,
    max_words: int = 12,
) -> Dict[str, object]:
    """입력 텍스트를 캔버스 재생용 RTMPose 스켈레톤 프레임 시퀀스로 변환한다."""
    vocab = load_sign_dict_index(index_path)
    if not vocab:
        return {
            "text": text,
            "matched_words": [],
            "missing_words": str(text or "").split(),
            "fps": playback_fps,
            "frames": [],
            "error": "수어 사전 인덱스(sign_dict_index.json)가 아직 생성되지 않았습니다.",
        }

    matched, missing = tokenize_text_to_glosses(text, vocab)
    matched = matched[:max_words]
    step = max(1, int(round(source_fps / max(1, playback_fps))))
    frames: List[dict] = []

    for word in matched:
        entry = vocab[word]
        rel = str(entry.get("npy", ""))
        npy_path = Path(rel) if Path(rel).is_absolute() else (npy_base_dir / rel)
        if not npy_path.is_file():
            missing.append(word)
            continue
        try:
            seq = np.load(npy_path, mmap_mode="r", allow_pickle=False)
            start_f = max(0, int(entry.get("start_frame", 0)))
            end_f = min(len(seq), int(entry.get("end_frame", len(seq))))
            clip = np.asarray(seq[start_f:end_f:step, :RTMPOSE_RAW_DIM], dtype=np.float32)
        except Exception:
            missing.append(word)
            continue

        for row in clip:
            frames.append(_frame_to_ui_payload(row, word))

    return {
        "text": text,
        "matched_words": matched,
        "missing_words": missing,
        "fps": playback_fps,
        "frames": frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMPose 텍스트->수어 스켈레톤 사전 인덱스 생성/조회")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="대표 클립 인덱스(sign_dict_index.json) 생성")
    p_build.add_argument("--npy-dir", type=Path, default=RTMPOSE_KEYPOINTS_DIR)
    p_build.add_argument("--morpheme-root", type=Path, default=DEFAULT_MORPHEME_ROOT)
    p_build.add_argument("--output", type=Path, default=SIGN_DICT_INDEX_PATH)
    p_build.add_argument("--max-videos", type=int, default=0, help="빠른 테스트용 최대 스캔 영상 수(0=전체)")

    p_query = sub.add_parser("query", help="텍스트 매칭 결과 테스트")
    p_query.add_argument("text")

    args = parser.parse_args()
    if args.cmd == "build":
        t0 = time.time()
        build_sign_dict_index(
            npy_dir=args.npy_dir,
            morpheme_root=args.morpheme_root,
            output_path=args.output,
            max_videos_scan=args.max_videos,
        )
        print(f"[*] 소요 시간: {time.time() - t0:.1f}s")
    elif args.cmd == "query":
        res = text_to_sign_sequence(args.text)
        print(
            f"matched={res['matched_words']} missing={res['missing_words']} "
            f"frames={len(res['frames'])}"
        )


if __name__ == "__main__":
    main()
