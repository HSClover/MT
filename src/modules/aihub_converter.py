"""AIHub 수어 영상 OpenPose 137점(몸25 + 얼굴70 + 양손42) + 형태소 라벨(morpheme) 변환기.

AIHub 데이터 구조:
  - 01_crowd_keypoint/<shard>/<video_id>/<video_id>_<frame>_keypoints.json
      people: {pose_keypoints_2d(75), face_keypoints_2d(210), hand_left_keypoints_2d(63), hand_right_keypoints_2d(63)}
  - morpheme/<shard>/<video_id>_morpheme.json
      metaData: {name, duration, ...}
      data: [{start, end, attributes: [{name: "단어"}]}]

출력:
  1) --save-npy 옵션 시:
       data/processed/aihub_keypoints/<video_id>.npy   float32 (T, 411)  정규화 완료된 137점
  2) --build-cache (기본):
       data/processed/feat_cache_aihub/{features.bin, labels.bin, video_idx.bin, videos.txt, info.json}
       models/label_map.json
     word_extractor.py train --aihub 와 바로 호환되는 (N, 30, 822) 특징 캐시
"""

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIXED_SEQ_LEN, LABEL_MAP_PATH, MODELS_DIR, RAW_DATA_DIR
from src.modules.aihub_config import (
    AIHUB_FACE_COUNT,
    AIHUB_FEATURE_CACHE_DIR,
    AIHUB_HAND_LANDMARK_COUNT,
    AIHUB_INPUT_DIM,
    AIHUB_KEYPOINTS_DIR,
    AIHUB_LEFT_SHOULDER_IDX,
    AIHUB_POSE_COUNT,
    AIHUB_RAW_DIM,
    AIHUB_RIGHT_SHOULDER_IDX,
    AIHUB_TOTAL_POINTS,
)
from src.modules.features import extract_features_with_velocity

DEFAULT_KEYPOINT_ROOT = RAW_DATA_DIR / "수어 영상" / "1.Training" / "01_crowd_keypoint"
DEFAULT_MORPHEME_ROOT = RAW_DATA_DIR / "수어 영상" / "1.Training" / "morpheme"
DEFAULT_FPS = 30.0
FLUSH_EVERY = 2048

POSE_LEN = AIHUB_POSE_COUNT * 3
FACE_LEN = AIHUB_FACE_COUNT * 3
HAND_LEN = AIHUB_HAND_LANDMARK_COUNT * 3


def _as_people_dict(data: dict) -> dict:
    people = data.get("people")
    if isinstance(people, list):
        return people[0] if people else {}
    return people if isinstance(people, dict) else {}


def _copy_points(raw: list, expected_len: int, dst: np.ndarray, offset: int) -> None:
    if raw and len(raw) >= expected_len:
        dst[offset : offset + expected_len] = np.asarray(raw[:expected_len], dtype=np.float32)


def _parse_openpose_frame(json_path: Path) -> np.ndarray:
    """단일 프레임 OpenPose JSON -> (137, 3) float32 원본 좌표 배열."""
    with open(json_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    people = _as_people_dict(raw)

    flat = np.zeros(AIHUB_RAW_DIM, dtype=np.float32)
    off = 0
    _copy_points(people.get("pose_keypoints_2d"), POSE_LEN, flat, off)
    off += POSE_LEN
    _copy_points(people.get("face_keypoints_2d"), FACE_LEN, flat, off)
    off += FACE_LEN
    _copy_points(people.get("hand_left_keypoints_2d"), HAND_LEN, flat, off)
    off += HAND_LEN
    _copy_points(people.get("hand_right_keypoints_2d"), HAND_LEN, flat, off)
    return flat.reshape(AIHUB_TOTAL_POINTS, 3)


def normalize_openpose_137(points: np.ndarray) -> np.ndarray:
    """OpenPose BODY_25 양어깨(5=L, 2=R) 기준으로 137점 전체를 정규화한다.

    미검출 점(conf <= 0 또는 x=y=0)은 이동시키지 않고 (0, 0, 0)으로 유지한다.
    """
    out = np.zeros((AIHUB_TOTAL_POINTS, 3), dtype=np.float32)
    ls = points[AIHUB_LEFT_SHOULDER_IDX]
    rs = points[AIHUB_RIGHT_SHOULDER_IDX]

    if ls[2] > 0.1 and rs[2] > 0.1:
        center = (ls[:2] + rs[:2]) / 2.0
        scale = float(np.linalg.norm(ls[:2] - rs[:2]))
        if scale < 1e-5:
            scale = 1.0
    else:
        pose = points[:AIHUB_POSE_COUNT]
        valid_pose = pose[(pose[:, 2] > 0.1) & ((pose[:, 0] != 0.0) | (pose[:, 1] != 0.0)), :2]
        center = valid_pose.mean(axis=0) if len(valid_pose) else np.zeros(2, dtype=np.float32)
        scale = 1.0

    valid_mask = (points[:, 2] > 0.0) & ((points[:, 0] != 0.0) | (points[:, 1] != 0.0))
    if np.any(valid_mask):
        out[valid_mask, 0] = (points[valid_mask, 0] - center[0]) / scale
        out[valid_mask, 1] = (points[valid_mask, 1] - center[1]) / scale
        out[valid_mask, 2] = points[valid_mask, 2]

    return out.reshape(AIHUB_RAW_DIM)


def load_video_sequence(video_dir: Path, executor: ThreadPoolExecutor | None = None) -> np.ndarray:
    """영상 폴더의 모든 프레임 JSON을 읽어 정규화된 (T, 411) float32 배열을 반환한다."""
    frame_files = sorted(video_dir.glob("*_keypoints.json"))
    if not frame_files:
        return np.empty((0, AIHUB_RAW_DIM), dtype=np.float32)

    if executor is not None:
        raw_frames = list(executor.map(_parse_openpose_frame, frame_files))
    else:
        raw_frames = [_parse_openpose_frame(fp) for fp in frame_files]

    return np.asarray([normalize_openpose_137(f) for f in raw_frames], dtype=np.float32)


def index_morpheme_files(morpheme_root: Path) -> Dict[str, Path]:
    """<video_id> -> *_morpheme.json 경로 맵 생성."""
    index: Dict[str, Path] = {}
    if not morpheme_root.exists():
        return index
    for fp in morpheme_root.rglob("*_morpheme.json"):
        stem = fp.name[: -len("_morpheme.json")]
        index[stem] = fp
    return index


def parse_morpheme_labels(morpheme_path: Path) -> Tuple[float, List[Tuple[str, float, float]]]:
    """(duration_sec, [(label_name, start_sec, end_sec), ...]) 반환."""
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


def collect_video_dirs(keypoint_root: Path, limit: int = 0) -> List[Path]:
    """01_crowd_keypoint/<shard>/<video_id> 디렉터리 목록 수집."""
    dirs: List[Path] = []
    for shard_dir in sorted(keypoint_root.iterdir()):
        if not shard_dir.is_dir():
            continue
        for video_dir in sorted(shard_dir.iterdir()):
            if video_dir.is_dir():
                dirs.append(video_dir)
                if limit and len(dirs) >= limit:
                    return dirs
    return dirs


def pad_or_trim(seq: np.ndarray, target_len: int = FIXED_SEQ_LEN) -> np.ndarray:
    if len(seq) < target_len:
        pad_len = target_len - len(seq)
        return np.pad(seq, ((0, pad_len), (0, 0)), mode="constant")
    return seq[:target_len]


def convert_and_build(
    keypoint_root: Path,
    morpheme_root: Path,
    num_classes: int = 100,
    min_samples_per_class: int = 2,
    limit: int = 0,
    workers: int = 8,
    save_npy: bool = False,
    build_cache: bool = True,
    no_label_map: bool = False,
) -> Dict[str, object]:
    started = time.time()
    print(f"[*] AIHub 137점 변환 시작 (raw={AIHUB_RAW_DIM} -> velocity 포함={AIHUB_INPUT_DIM})")
    print(f"[*] 키포인트 경로: {keypoint_root}")
    print(f"[*] 형태소 라벨 경로: {morpheme_root}")

    if not keypoint_root.exists():
        raise FileNotFoundError(f"키포인트 경로가 없습니다: {keypoint_root}")

    morpheme_index = index_morpheme_files(morpheme_root)
    print(f"[*] 인덱싱된 morpheme 라벨: {len(morpheme_index):,}개")

    video_dirs = collect_video_dirs(keypoint_root, limit=limit)
    matched_dirs = [d for d in video_dirs if d.name in morpheme_index]
    print(f"[*] 키포인트 영상 폴더: {len(video_dirs):,}개 | 라벨 매칭 성공: {len(matched_dirs):,}개")

    if not matched_dirs:
        raise RuntimeError("매칭된 (키포인트 폴더, morpheme JSON) 쌍이 없습니다.")

    label_counter: Counter = Counter()
    parsed_meta: Dict[str, Tuple[float, List[Tuple[str, float, float]]]] = {}
    for vd in tqdm(matched_dirs, desc="1단계 라벨 집계"):
        duration, segs = parse_morpheme_labels(morpheme_index[vd.name])
        parsed_meta[vd.name] = (duration, segs)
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

    if save_npy:
        AIHUB_KEYPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_file = label_file = vidx_file = None
    if build_cache:
        AIHUB_FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        feat_file = open(AIHUB_FEATURE_CACHE_DIR / "features.bin", "wb")
        label_file = open(AIHUB_FEATURE_CACHE_DIR / "labels.bin", "wb")
        vidx_file = open(AIHUB_FEATURE_CACHE_DIR / "video_idx.bin", "wb")

    feat_buf: List[np.ndarray] = []
    label_buf: List[int] = []
    vidx_buf: List[int] = []
    videos: List[str] = []
    written = 0
    used_videos = 0
    skipped_videos = 0

    def flush() -> None:
        nonlocal written, feat_buf, label_buf, vidx_buf
        if not feat_buf or feat_file is None or label_file is None or vidx_file is None:
            return
        np.asarray(feat_buf, dtype=np.float32).tofile(feat_file)
        np.asarray(label_buf, dtype=np.int16).tofile(label_file)
        np.asarray(vidx_buf, dtype=np.int32).tofile(vidx_file)
        written += len(feat_buf)
        feat_buf, label_buf, vidx_buf = [], [], []

    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for vd in tqdm(matched_dirs, desc="2단계 137점 변환/캐시"):
            vid = vd.name
            duration, segs = parsed_meta[vid]
            selected_segs = [(n, s, e) for (n, s, e) in segs if n in label2id]
            if not save_npy and not selected_segs:
                continue

            npy_path = AIHUB_KEYPOINTS_DIR / f"{vid}.npy"
            try:
                if save_npy and npy_path.exists():
                    seq = np.load(npy_path, allow_pickle=False)
                else:
                    seq = load_video_sequence(vd, executor=executor)
                    if save_npy and len(seq) > 0:
                        np.save(npy_path, seq, allow_pickle=False)
            except Exception as exc:
                tqdm.write(f"[!] 건너뜀 ({vid}): {exc}")
                skipped_videos += 1
                continue

            total_frames = len(seq)
            if total_frames == 0:
                skipped_videos += 1
                continue

            if not build_cache or not selected_segs:
                continue

            fps = (total_frames / duration) if duration > 0.1 else DEFAULT_FPS
            video_idx = len(videos)
            vid_written = 0
            for name, start_s, end_s in selected_segs:
                sf = max(0, min(int(start_s * fps), total_frames - 1))
                ef = max(sf + 1, min(int(end_s * fps), total_frames))
                sub = seq[sf:ef]
                if len(sub) == 0:
                    continue
                feat = extract_features_with_velocity(sub)  # (len, 822)
                feat = pad_or_trim(feat, FIXED_SEQ_LEN)
                feat_buf.append(feat.astype(np.float32, copy=False))
                label_buf.append(label2id[name])
                vidx_buf.append(video_idx)
                vid_written += 1

            if vid_written > 0:
                videos.append(vid)
                used_videos += 1
            if len(feat_buf) >= FLUSH_EVERY:
                flush()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if build_cache:
            flush()
            if feat_file:
                feat_file.close()
            if label_file:
                label_file.close()
            if vidx_file:
                vidx_file.close()

    info: Dict[str, object] = {
        "source": "aihub_openpose_137",
        "aihub": True,
        "hand_aware": False,
        "keypoint_root": str(keypoint_root),
        "morpheme_root": str(morpheme_root),
        "n_samples": written,
        "n_videos": used_videos,
        "split_n_videos": used_videos,
        "n_classes": len(top_words),
        "feature_shape": [FIXED_SEQ_LEN, AIHUB_INPUT_DIM],
        "raw_dim": AIHUB_RAW_DIM,
        "total_points": AIHUB_TOTAL_POINTS,
        "skipped_videos": skipped_videos,
        "elapsed_sec": round(time.time() - started, 1),
    }

    if build_cache:
        (AIHUB_FEATURE_CACHE_DIR / "videos.txt").write_text("\n".join(videos), encoding="utf-8")
        (AIHUB_FEATURE_CACHE_DIR / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not no_label_map and written > 0:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            LABEL_MAP_PATH.write_text(
                json.dumps({i: w for i, w in enumerate(top_words)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"[*] label_map.json 저장 완료 -> {LABEL_MAP_PATH}")

    print(
        f"[v] 완료 ({info['elapsed_sec']}s) | 샘플 {written:,}개 | 사용 영상 {used_videos:,}개 | "
        f"건너뜀 {skipped_videos:,}개 -> {AIHUB_FEATURE_CACHE_DIR}"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="AIHub OpenPose 137점 -> 학습 캐시/npy 변환")
    parser.add_argument("--keypoint-root", type=Path, default=DEFAULT_KEYPOINT_ROOT)
    parser.add_argument("--morpheme-root", type=Path, default=DEFAULT_MORPHEME_ROOT)
    parser.add_argument("--classes", type=int, default=100, help="상위 클래스 수 (0=전체)")
    parser.add_argument("--min-samples", type=int, default=2, help="클래스당 최소 샘플 수")
    parser.add_argument("--limit", type=int, default=0, help="처리할 영상 폴더 상한(0=전체, 스모크용)")
    parser.add_argument("--workers", type=int, default=8, help="프레임 JSON 병렬 읽기 스레드 수")
    parser.add_argument("--save-npy", action="store_true", help="정규화 137점 .npy 파일도 함께 저장")
    parser.add_argument("--no-cache", action="store_true", help="특징 캐시 생성을 건너뛴다")
    parser.add_argument("--no-label-map", action="store_true", help="label_map.json을 갱신하지 않는다")
    args = parser.parse_args()

    convert_and_build(
        keypoint_root=args.keypoint_root,
        morpheme_root=args.morpheme_root,
        num_classes=args.classes,
        min_samples_per_class=args.min_samples,
        limit=args.limit,
        workers=args.workers,
        save_npy=args.save_npy,
        build_cache=not args.no_cache,
        no_label_map=args.no_label_map,
    )


if __name__ == "__main__":
    main()
