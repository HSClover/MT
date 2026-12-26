"""RTMPose-WholeBody (COCO-WholeBody 133점) 키포인트 추출기 및 AIHub 학습 캐시 빌더.

원천 MP4 영상에서 단일 사람(가장 큰 bbox)을 검출해 133점(몸17 + 발6 + 얼굴68 + 양손42)을
어깨 기준 정규화해 저장하고, AIHub `morpheme/*_morpheme.json` 라벨과 매칭해 학습 캐시를 만든다.

사용법:
  # 1) 원천 MP4 -> 133점 .npy 추출 (이미 있는 .npy는 자동 건너뜀, 중단 후 재개 가능)
  python src/modules/rtmpose_extractor.py extract --video-root "data/raw/수어 영상/1.Training/01_crowd_video"

  # 2) 추출된 .npy + morpheme 라벨 -> 학습 특징 캐시(feat_cache_rtmpose) + label_map.json
  python src/modules/rtmpose_extractor.py cache --classes 100 --min-samples 2

  # 3) 한 번에 둘 다 실행
  python src/modules/rtmpose_extractor.py all --limit 10
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIXED_SEQ_LEN, LABEL_MAP_PATH, MODELS_DIR, RAW_DATA_DIR
from src.modules.features import extract_features_with_velocity
from src.modules.rtmpose_config import (
    RTMPOSE_FEATURE_CACHE_DIR,
    RTMPOSE_INPUT_DIM,
    RTMPOSE_KEYPOINTS_DIR,
    RTMPOSE_LEFT_SHOULDER_IDX,
    RTMPOSE_RAW_DIM,
    RTMPOSE_RIGHT_SHOULDER_IDX,
    RTMPOSE_TOTAL_POINTS,
)

DEFAULT_VIDEO_ROOT = RAW_DATA_DIR / "수어 영상" / "1.Training" / "01_crowd_video"
DEFAULT_MORPHEME_ROOT = RAW_DATA_DIR / "수어 영상" / "1.Training" / "morpheme"
DEFAULT_FPS = 30.0
FLUSH_EVERY = 2048


def normalize_wholebody_133(keypoints: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """(133, 2), (133,) -> 양어깨(5=L, 6=R) 기준 정규화된 (399,) float32."""
    pts = np.asarray(keypoints, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if pts.shape[0] < RTMPOSE_TOTAL_POINTS or sc.shape[0] < RTMPOSE_TOTAL_POINTS:
        return np.zeros(RTMPOSE_RAW_DIM, dtype=np.float32)

    pts = pts[:RTMPOSE_TOTAL_POINTS, :2]
    sc = sc[:RTMPOSE_TOTAL_POINTS]

    ls_ok = sc[RTMPOSE_LEFT_SHOULDER_IDX] > 0.1
    rs_ok = sc[RTMPOSE_RIGHT_SHOULDER_IDX] > 0.1
    if ls_ok and rs_ok:
        center = (pts[RTMPOSE_LEFT_SHOULDER_IDX] + pts[RTMPOSE_RIGHT_SHOULDER_IDX]) / 2.0
        scale = float(np.linalg.norm(pts[RTMPOSE_LEFT_SHOULDER_IDX] - pts[RTMPOSE_RIGHT_SHOULDER_IDX]))
        if scale < 1e-5:
            scale = 1.0
    else:
        valid = pts[sc > 0.1]
        center = valid.mean(axis=0) if len(valid) else np.zeros(2, dtype=np.float32)
        scale = 1.0

    out = np.zeros((RTMPOSE_TOTAL_POINTS, 3), dtype=np.float32)
    mask = sc > 0.0
    if np.any(mask):
        out[mask, 0] = (pts[mask, 0] - center[0]) / scale
        out[mask, 1] = (pts[mask, 1] - center[1]) / scale
        out[mask, 2] = sc[mask]
    return out.reshape(RTMPOSE_RAW_DIM)


def _select_main_person(keypoints: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """검출된 사람 중 가장 유효 관절 점수 합이 큰 1명을 선택한다."""
    if keypoints.ndim == 2:
        return keypoints, scores
    if len(keypoints) == 0:
        return np.zeros((RTMPOSE_TOTAL_POINTS, 2), dtype=np.float32), np.zeros(RTMPOSE_TOTAL_POINTS, dtype=np.float32)
    if len(keypoints) == 1:
        return keypoints[0], scores[0]
    best_idx = int(np.argmax(np.sum(np.clip(scores, 0.0, 1.0), axis=1)))
    return keypoints[best_idx], scores[best_idx]


class RTMPoseWholebodyTracker:
    """rtmlib(ONNXRuntime) 기반 단일 인원 RTMPose-WholeBody 133점 추적기."""

    def __init__(self, mode: str = "balanced", backend: str = "onnxruntime", device: str = "cuda"):
        if device.startswith("cuda"):
            # PyTorch에 포함된 CUDA 13/cuDNN DLL을 먼저 로드해 onnxruntime-gpu가
            # CPUExecutionProvider로 폴백하지 않도록 한다.
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
        try:
            from rtmlib import Wholebody
        except ImportError as exc:
            raise ImportError(
                "rtmlib가 설치되어 있지 않습니다. "
                "`pip install rtmlib onnxruntime-gpu` 실행 후 다시 시도해 주세요."
            ) from exc

        self.mode = mode
        self.backend = backend
        self.device = device
        self.model = Wholebody(
            to_openpose=False,
            mode=mode,
            backend=backend,
            device=device,
        )

    def detect_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """BGR 프레임 -> (normalized_399, raw_133x3)."""
        keypoints, scores = self.model(frame_bgr)
        kp, sc = _select_main_person(np.asarray(keypoints), np.asarray(scores))
        raw = np.zeros((RTMPOSE_TOTAL_POINTS, 3), dtype=np.float32)
        if kp.shape[0] >= RTMPOSE_TOTAL_POINTS and sc.shape[0] >= RTMPOSE_TOTAL_POINTS:
            raw[:, :2] = kp[:RTMPOSE_TOTAL_POINTS, :2]
            raw[:, 2] = sc[:RTMPOSE_TOTAL_POINTS]
        norm = normalize_wholebody_133(kp, sc)
        return norm, raw

    def extract_video(self, video_path: Path, det_interval: int = 5) -> np.ndarray:
        """MP4 영상 -> 정규화된 (T, 399) float32 배열.

        det_interval > 1 이면 매 프레임 yolox 사람 검출을 돌리지 않고
        캐시된 bbox로 pose_model만 실행해 품질 손실 없이 추출 속도를 높인다.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise OSError(f"영상을 열 수 없습니다: {video_path}")

        interval = max(1, int(det_interval))
        cached_bboxes = None
        frames: List[np.ndarray] = []
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                need_det = (
                    interval == 1
                    or cached_bboxes is None
                    or len(cached_bboxes) == 0
                    or (frame_idx % interval == 0)
                )
                if need_det:
                    bboxes = self.model.det_model(frame)
                    cached_bboxes = (
                        bboxes.copy()
                        if hasattr(bboxes, "copy")
                        else [b.copy() if hasattr(b, "copy") else b for b in bboxes]
                    )
                else:
                    bboxes = (
                        cached_bboxes.copy()
                        if hasattr(cached_bboxes, "copy")
                        else [b.copy() if hasattr(b, "copy") else b for b in cached_bboxes]
                    )

                keypoints, scores = self.model.pose_model(frame, bboxes=bboxes)
                kp, sc = _select_main_person(np.asarray(keypoints), np.asarray(scores))

                # 캐시된 bbox로 추론했는데 신뢰도가 낮으면 즉시 재검출
                if not need_det and (len(sc) == 0 or float(np.mean(sc)) < 0.25):
                    bboxes = self.model.det_model(frame)
                    cached_bboxes = bboxes
                    keypoints, scores = self.model.pose_model(frame, bboxes=bboxes)
                    kp, sc = _select_main_person(np.asarray(keypoints), np.asarray(scores))

                frames.append(normalize_wholebody_133(kp, sc))
                frame_idx += 1
        finally:
            cap.release()

        if not frames:
            return np.empty((0, RTMPOSE_RAW_DIM), dtype=np.float32)
        return np.asarray(frames, dtype=np.float32)


def find_videos(video_root: Path, limit: int = 0) -> List[Path]:
    if not video_root.exists():
        raise FileNotFoundError(f"영상 경로가 없습니다: {video_root}")
    videos = sorted(
        p for p in video_root.rglob("*.mp4") if not p.name.endswith(("_L.mp4", "_R.mp4"))
    )
    if limit > 0:
        videos = videos[:limit]
    return videos


def extract_dataset(
    video_root: Path,
    save_dir: Path = RTMPOSE_KEYPOINTS_DIR,
    mode: str = "balanced",
    backend: str = "onnxruntime",
    device: str = "cuda",
    limit: int = 0,
    det_interval: int = 5,
) -> int:
    save_dir.mkdir(parents=True, exist_ok=True)
    videos = find_videos(video_root, limit=limit)
    if not videos:
        print(f"[!] MP4 영상을 찾지 못했습니다: {video_root}")
        return 0

    existing = {p.stem for p in save_dir.glob("*.npy")}
    pending = [v for v in videos if v.stem not in existing]
    print(f"[*] 전체 영상 {len(videos):,}개 | 완료 {len(videos) - len(pending):,}개 | 미처리 {len(pending):,}개")
    if not pending:
        return 0

    tracker = RTMPoseWholebodyTracker(mode=mode, backend=backend, device=device)
    done = 0
    failed = 0
    started = time.time()

    for video_path in tqdm(pending, desc="RTMPose 133점 추출"):
        out_path = save_dir / f"{video_path.stem}.npy"
        tmp_path = save_dir / f"{video_path.stem}.tmp.npy"
        try:
            seq = tracker.extract_video(video_path, det_interval=det_interval)
            if len(seq) == 0:
                failed += 1
                continue
            np.save(tmp_path, seq, allow_pickle=False)
            tmp_path.replace(out_path)
            done += 1
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            tqdm.write(f"[!] 건너뜀 ({video_path.name}): {exc}")
            failed += 1

    print(f"[v] 추출 완료 ({time.time() - started:.1f}s) | 성공 {done:,}개 | 실패 {failed:,}개 -> {save_dir}")
    return done


def index_morpheme_files(morpheme_root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    if not morpheme_root.exists():
        return index
    for fp in morpheme_root.rglob("*_morpheme.json"):
        index[fp.name[: -len("_morpheme.json")]] = fp
    return index


def parse_morpheme_labels(morpheme_path: Path) -> Tuple[float, List[Tuple[str, float, float]]]:
    with open(morpheme_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    duration = float((data.get("metaData") or {}).get("duration") or 0.0)
    segments: List[Tuple[str, float, float]] = []
    for entry in data.get("data") or []:
        start = float(entry.get("start") or 0.0)
        end = float(entry.get("end") or 0.0)
        if end <= start:
            continue
        attrs = entry.get("attributes") or []
        if not attrs:
            continue
        name = str(attrs[0].get("name") or "").strip()
        if not name:
            continue
        segments.append((name, start, end))
    return duration, segments


def pad_or_trim(seq: np.ndarray, target_len: int = FIXED_SEQ_LEN) -> np.ndarray:
    if len(seq) < target_len:
        pad_len = target_len - len(seq)
        return np.pad(seq, ((0, pad_len), (0, 0)), mode="constant")
    return seq[:target_len]


def build_cache(
    npy_dir: Path = RTMPOSE_KEYPOINTS_DIR,
    morpheme_root: Path = DEFAULT_MORPHEME_ROOT,
    num_classes: int = 100,
    min_samples_per_class: int = 2,
    no_label_map: bool = False,
) -> Dict[str, object]:
    started = time.time()
    morpheme_index = index_morpheme_files(morpheme_root)
    npy_files = sorted(npy_dir.glob("*.npy"))
    matched = [p for p in npy_files if p.stem in morpheme_index]
    print(f"[*] 추출된 .npy {len(npy_files):,}개 | morpheme 매칭 {len(matched):,}개")
    if not matched:
        raise RuntimeError("매칭된 (.npy, morpheme JSON) 쌍이 없습니다.")

    label_counter: Counter = Counter()
    parsed_meta: Dict[str, Tuple[float, List[Tuple[str, float, float]]]] = {}
    for p in tqdm(matched, desc="1단계 라벨 집계"):
        duration, segs = parse_morpheme_labels(morpheme_index[p.stem])
        parsed_meta[p.stem] = (duration, segs)
        for name, _s, _e in segs:
            label_counter[name] += 1

    eligible = [(w, c) for w, c in label_counter.most_common() if c >= min_samples_per_class]
    if num_classes > 0:
        eligible = eligible[:num_classes]
    if not eligible:
        raise RuntimeError("선별 가능한 클래스가 없습니다.")

    top_words = [w for w, _ in eligible]
    label2id = {w: i for i, w in enumerate(top_words)}
    print(
        f"[*] 전체 어휘 {len(label_counter):,}종 중 {len(top_words)}개 클래스 선별 "
        f"(최다 {eligible[0][1]}개 / 최소 {eligible[-1][1]}개)"
    )

    RTMPOSE_FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat_file = open(RTMPOSE_FEATURE_CACHE_DIR / "features.bin", "wb")
    label_file = open(RTMPOSE_FEATURE_CACHE_DIR / "labels.bin", "wb")
    vidx_file = open(RTMPOSE_FEATURE_CACHE_DIR / "video_idx.bin", "wb")

    feat_buf: List[np.ndarray] = []
    label_buf: List[int] = []
    vidx_buf: List[int] = []
    videos: List[str] = []
    written = 0

    def flush() -> None:
        nonlocal written, feat_buf, label_buf, vidx_buf
        if not feat_buf:
            return
        np.asarray(feat_buf, dtype=np.float32).tofile(feat_file)
        np.asarray(label_buf, dtype=np.int16).tofile(label_file)
        np.asarray(vidx_buf, dtype=np.int32).tofile(vidx_file)
        written += len(feat_buf)
        feat_buf, label_buf, vidx_buf = [], [], []

    try:
        for p in tqdm(matched, desc="2단계 RTMPose 캐시 빌드"):
            duration, segs = parsed_meta[p.stem]
            selected = [(n, s, e) for (n, s, e) in segs if n in label2id]
            if not selected:
                continue
            seq = np.load(p, allow_pickle=False)
            if seq.ndim != 2 or seq.shape[1] != RTMPOSE_RAW_DIM or len(seq) == 0:
                continue

            total_frames = len(seq)
            fps = (total_frames / duration) if duration > 0.1 else DEFAULT_FPS
            vidx = len(videos)
            count = 0
            for name, start_s, end_s in selected:
                sf = max(0, min(int(start_s * fps), total_frames - 1))
                ef = max(sf + 1, min(int(end_s * fps), total_frames))
                sub = seq[sf:ef]
                if len(sub) == 0:
                    continue
                feat = extract_features_with_velocity(sub)  # (len, 798)
                feat = pad_or_trim(feat, FIXED_SEQ_LEN)
                feat_buf.append(feat.astype(np.float32, copy=False))
                label_buf.append(label2id[name])
                vidx_buf.append(vidx)
                count += 1
            if count > 0:
                videos.append(p.stem)
            if len(feat_buf) >= FLUSH_EVERY:
                flush()
    finally:
        flush()
        feat_file.close()
        label_file.close()
        vidx_file.close()

    info: Dict[str, object] = {
        "source": "rtmpose_wholebody_133",
        "rtmpose": True,
        "aihub": False,
        "hand_aware": False,
        "npy_dir": str(npy_dir),
        "morpheme_root": str(morpheme_root),
        "n_samples": written,
        "n_videos": len(videos),
        "split_n_videos": len(videos),
        "n_classes": len(top_words),
        "feature_shape": [FIXED_SEQ_LEN, RTMPOSE_INPUT_DIM],
        "raw_dim": RTMPOSE_RAW_DIM,
        "total_points": RTMPOSE_TOTAL_POINTS,
        "elapsed_sec": round(time.time() - started, 1),
    }
    (RTMPOSE_FEATURE_CACHE_DIR / "videos.txt").write_text("\n".join(videos), encoding="utf-8")
    (RTMPOSE_FEATURE_CACHE_DIR / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not no_label_map and written > 0:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        LABEL_MAP_PATH.write_text(
            json.dumps({i: w for i, w in enumerate(top_words)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[*] label_map.json 저장 -> {LABEL_MAP_PATH}")

    print(
        f"[v] 캐시 완료 ({info['elapsed_sec']}s) | 샘플 {written:,}개 | 영상 {len(videos):,}개 "
        f"-> {RTMPOSE_FEATURE_CACHE_DIR}"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMPose-WholeBody 133점 추출 및 캐시 빌더")
    parser.add_argument("mode", choices=("extract", "cache", "all"), default="all", nargs="?")
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--morpheme-root", type=Path, default=DEFAULT_MORPHEME_ROOT)
    parser.add_argument("--npy-dir", type=Path, default=RTMPOSE_KEYPOINTS_DIR)
    parser.add_argument("--rtm-mode", choices=("performance", "balanced", "lightweight"), default="balanced")
    parser.add_argument("--device", default="cuda", help="cuda 또는 cpu")
    parser.add_argument("--det-interval", type=int, default=5, help="사람 검출기(yolox) 실행 주기(프레임 단위)")
    parser.add_argument("--limit", type=int, default=0, help="처리할 영상 수 상한(0=전체)")
    parser.add_argument("--classes", type=int, default=100, help="상위 클래스 수(0=전체)")
    parser.add_argument("--min-samples", type=int, default=2, help="클래스당 최소 샘플 수")
    parser.add_argument("--no-label-map", action="store_true")
    args = parser.parse_args()

    if args.mode in ("extract", "all"):
        extract_dataset(
            video_root=args.video_root,
            save_dir=args.npy_dir,
            mode=args.rtm_mode,
            device=args.device,
            limit=args.limit,
            det_interval=args.det_interval,
        )
    if args.mode in ("cache", "all"):
        build_cache(
            npy_dir=args.npy_dir,
            morpheme_root=args.morpheme_root,
            num_classes=args.classes,
            min_samples_per_class=args.min_samples,
            no_label_map=args.no_label_map,
        )


if __name__ == "__main__":
    main()
