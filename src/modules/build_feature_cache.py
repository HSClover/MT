"""NIKL 병합 JSON(약 380MB)을 스트리밍해서 학습 특징 캐시를 디스크에 만든다.

merged_nikl_data.json은 한 줄짜리 JSON 객체(119,494개 항목)라 json.load()로 읽으면
수 GB의 RAM이 필요하다. 이 스크립트는 8MB씩 버퍼에 올려 raw_decode로 순회하고,
102차원 특징은 바이너리에 순차 기록한다. 학습은 features.bin을 memmap으로 읽는다.

생산 파일 (data/processed/feat_cache/):
  features.bin  float32 (N, FIXED_SEQ_LEN, INPUT_DIM)
  labels.bin    int16   (N,)
  video_idx.bin int32   (N,)  영상이 단위별 인덱스 -> 영상 기준 train/val 분리 가능
  videos.txt    video_idx 순서대로의 원본 영상 id
  info.json     캐시 메타(샘플 수, 클래스 수 등)
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, LABEL_MAP_PATH, FIXED_SEQ_LEN, INPUT_DIM
from src.modules.hand_config import HAND_FEATURE_CACHE_DIR, HAND_INPUT_DIM, HAND_LANDMARKS_DIR
from src.modules.hand_features import HAND_RAW_DIM
from src.modules.features import normalize_keypoints, extract_features_with_velocity

MERGED_JSON_PATH = PROCESSED_DATA_DIR / "merged_nikl_data.json"
CACHE_DIR = PROCESSED_DATA_DIR / "feat_cache"
FEATURES_BIN = CACHE_DIR / "features.bin"
LABELS_BIN = CACHE_DIR / "labels.bin"
VIDEO_IDX_BIN = CACHE_DIR / "video_idx.bin"
VIDEOS_TXT = CACHE_DIR / "videos.txt"
INFO_JSON = CACHE_DIR / "info.json"

READ_SIZE = 8 * 1024 * 1024
FLUSH_EVERY = 4096
DEFAULT_NUM_CLASSES = 100
FPS_FALLBACK = 30.0


def iter_json_object_items(path: Path) -> Iterator[Tuple[str, dict]]:
    """거대한 JSON 객체의 최상위 항목을 (key, value)로 하나씩 돌려준다 (통째 로딩 금지)."""
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as fh:
        buf = fh.read(READ_SIZE)
        pos = 0

        def refill() -> bool:
            # 이미 소비한 앞부분은 버리고 다음 블록만 붙인다 (O(n^2) 복사 방지).
            nonlocal buf, pos
            chunk = fh.read(READ_SIZE)
            if not chunk:
                buf, pos = buf[pos:], 0
                return False
            buf, pos = buf[pos:] + chunk, 0
            return True

        def skip_ws() -> None:
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < len(buf) or not refill():
                    return

        def decode_value() -> Tuple[object, int]:
            # 버퍼 끝에서 잘린 값은 추가 읽기 후 다시 파싱한다.
            nonlocal pos
            while True:
                try:
                    return decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if not refill():
                        raise

        skip_ws()
        if pos >= len(buf) or buf[pos] != "{":
            raise ValueError(f"최상위 JSON은 객체여야 합니다: {path}")
        pos += 1

        while True:
            skip_ws()
            if pos >= len(buf) or buf[pos] == "}":
                return
            if buf[pos] == ",":
                pos += 1
                continue
            key, pos = decode_value()
            skip_ws()
            if pos >= len(buf) or buf[pos] != ":":
                raise ValueError(f"키 '{key}' 뒤에 콜론이 없습니다")
            pos += 1
            skip_ws()
            value, pos = decode_value()
            yield str(key), value


def gestures_of(item: dict) -> List[dict]:
    content = item.get("content") or {}
    script = content.get("sign_script") or {}
    gestures = script.get("sign_gestures_strong") or []
    return gestures if isinstance(gestures, list) else []


def frame_range(gesture: dict, fps: float, total_frames: int) -> Tuple[int, int]:
    """word_extractor의 구간 추출 규칙과 동일하게 (start_frame, end_frame) 계산."""
    start_time = float(gesture.get("start", 0.0))
    end_time = float(gesture.get("end", 0.0))
    if not gesture.get("gloss_id") or end_time <= start_time:
        return -1, -1
    start_frame = max(0, min(int(start_time * fps), total_frames - 1))
    end_frame = max(start_frame + 1, min(int(end_time * fps), total_frames))
    return start_frame, end_frame


def count_glosses(limit: int) -> Tuple[Counter, int, int]:
    """1단계: .npy를 열지 않고 단어 발생 횟수만 센다 (클래스 선별용).

    프레임 경계 검증은 2단계에서 실제 .npy를 읽을 때 함께 수행한다. 이 단계에서
    119,494개 파일을 모두 열면 그 자체가 병목이 되어 전체 시간이 두 배가 된다.
    """
    counter: Counter = Counter()
    videos_seen = 0
    total_valid = 0

    for _stem, item in tqdm(iter_json_object_items(MERGED_JSON_PATH), desc="1단계 gloss 집계"):
        if limit and videos_seen >= limit:
            break
        videos_seen += 1

        for gesture in gestures_of(item):
            start_time = float(gesture.get("start", 0.0))
            end_time = float(gesture.get("end", 0.0))
            gloss_id = gesture.get("gloss_id")
            if not gloss_id or end_time <= start_time:
                continue
            counter[gloss_id] += 1
            total_valid += 1

    return counter, videos_seen, total_valid


def build_cache(label2id: Dict[str, int], limit: int, hand_aware: bool = False) -> Dict[str, object]:
    cache_dir = HAND_FEATURE_CACHE_DIR if hand_aware else CACHE_DIR
    input_dim = HAND_INPUT_DIM if hand_aware else INPUT_DIM
    features_bin = cache_dir / "features.bin"
    labels_bin = cache_dir / "labels.bin"
    video_idx_bin = cache_dir / "video_idx.bin"
    videos_txt = cache_dir / "videos.txt"
    info_json = cache_dir / "info.json"
    cache_dir.mkdir(parents=True, exist_ok=True)
    feat_file = open(features_bin, "wb")
    label_file = open(labels_bin, "wb")
    vidx_file = open(video_idx_bin, "wb")

    videos: List[str] = []
    feat_buf: List[np.ndarray] = []
    label_buf: List[int] = []
    vidx_buf: List[int] = []
    written = 0
    loaded_npy = 0
    skipped_npy = 0
    label_counter: Counter = Counter()
    split_video_count = 0

    def flush() -> None:
        nonlocal written, feat_buf, label_buf, vidx_buf
        if not feat_buf:
            return
        np.asarray(feat_buf, dtype=np.float32).tofile(feat_file)
        np.asarray(label_buf, dtype=np.int16).tofile(label_file)
        np.asarray(vidx_buf, dtype=np.int32).tofile(vidx_file)
        written += len(feat_buf)
        feat_buf, label_buf, vidx_buf = [], [], []

    videos_seen = 0
    for stem, item in tqdm(iter_json_object_items(MERGED_JSON_PATH), desc="2단계 특징 기록"):
        if limit and videos_seen >= limit:
            break
        videos_seen += 1

        gestures = gestures_of(item)
        if not any(g.get("gloss_id") in label2id for g in gestures):
            continue  # 캐시 대상 단어 없는 영상은 .npy를 읽지 않는다

        npy_path = PROCESSED_DATA_DIR / f"{stem}.npy"
        if not npy_path.exists():
            continue
        try:
            full_kpts = np.load(npy_path)
        except Exception:
            skipped_npy += 1
            continue
        if full_kpts.ndim != 2 or full_kpts.shape[1] != 51 or full_kpts.shape[0] == 0:
            skipped_npy += 1
            continue
        fps = float((item.get("content") or {}).get("metaData", {}).get("fps", FPS_FALLBACK) or FPS_FALLBACK)
        source_video_idx = None
        for gesture in gestures:
            if gesture.get("gloss_id") not in label2id:
                continue
            start_frame, end_frame = frame_range(gesture, fps, full_kpts.shape[0])
            if 0 <= start_frame < end_frame:
                source_video_idx = split_video_count
                split_video_count += 1
                break
        if source_video_idx is None:
            loaded_npy += 1
            continue

        full_hands = None
        if hand_aware:
            hands_path = HAND_LANDMARKS_DIR / f"{stem}.npy"
            if not hands_path.exists():
                skipped_npy += 1
                continue
            try:
                full_hands = np.load(hands_path, allow_pickle=False)
            except Exception:
                skipped_npy += 1
                continue
            if full_hands.shape != (len(full_kpts), HAND_RAW_DIM):
                skipped_npy += 1
                continue
        loaded_npy += 1

        video_idx = None

        for gesture in gestures:
            label_id = label2id.get(gesture.get("gloss_id"))
            if label_id is None:
                continue
            start_frame, end_frame = frame_range(gesture, fps, full_kpts.shape[0])
            if start_frame < 0 or start_frame >= end_frame:
                continue

            sub_kpts = full_kpts[start_frame:end_frame]
            if len(sub_kpts) == 0:
                continue

            normalized_body = normalize_keypoints(sub_kpts)
            if hand_aware:
                if full_hands is None:
                    raise RuntimeError(f"Hand landmarks missing after validation: {stem}")
                sub_hands = full_hands[start_frame:end_frame]
                normalized_points = np.concatenate((normalized_body, sub_hands), axis=1)
            else:
                normalized_points = normalized_body
            feat = extract_features_with_velocity(normalized_points)
            if len(feat) < FIXED_SEQ_LEN:
                feat = np.pad(feat, ((0, FIXED_SEQ_LEN - len(feat)), (0, 0)), mode="constant")
            else:
                feat = feat[:FIXED_SEQ_LEN]

            if video_idx is None:
                video_idx = source_video_idx
                videos.append(stem)

            feat_buf.append(np.ascontiguousarray(feat, dtype=np.float32))
            label_buf.append(label_id)
            vidx_buf.append(video_idx)
            label_counter[label_id] += 1
            if len(feat_buf) >= FLUSH_EVERY:
                flush()

    flush()
    for handle in (feat_file, label_file, vidx_file):
        handle.close()

    with open(videos_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(videos))

    info = {
        "n_samples": written,
        "n_videos": len(videos),
        "n_classes": len(label2id),
        "feature_shape": [FIXED_SEQ_LEN, input_dim],
        "feature_dtype": "float32",
        "label_dtype": "int16",
        "video_idx_dtype": "int32",
        "loaded_npy": loaded_npy,
        "skipped_npy": skipped_npy,
        "split_n_videos": split_video_count,
        "min_samples_per_class": min((label_counter.get(i, 0) for i in range(len(label2id))), default=0),
        "classes_with_zero_samples": [i for i in range(len(label2id)) if label_counter.get(i, 0) == 0],
        "limit": limit,
        "hand_aware": hand_aware,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(info_json, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


def verify(info: Dict[str, object], hand_aware: bool = False) -> bool:
    n = int(info["n_samples"])
    cache_dir = HAND_FEATURE_CACHE_DIR if hand_aware else CACHE_DIR
    input_dim = HAND_INPUT_DIM if hand_aware else INPUT_DIM
    expected = {
        cache_dir / "features.bin": n * FIXED_SEQ_LEN * input_dim * 4,
        cache_dir / "labels.bin": n * 2,
        cache_dir / "video_idx.bin": n * 4,
    }
    for path, size in expected.items():
        actual = path.stat().st_size if path.exists() else -1
        if actual != size:
            print(f"[!] 캐시 크기 불일치: {path.name} 실제 {actual} != 예상 {size}")
            return False
    print(f"[v] 캐시 검증 통과: 샘플 {n}개 / 영상 {info['n_videos']}개 / 클래스 {info['n_classes']}개")
    return True


def peak_working_set_mb() -> float:
    """이 프로세스의 최고 작업 세트(MB). 저메모리 설계인지 확인하기 위한 자기 점검."""
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(ProcessMemoryCountersEx)

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess() or ctypes.c_void_p(-1)

        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return -1.0
        return counters.PeakWorkingSetSize / 1024 / 1024
    except Exception:
        return -1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="저메모리 학습 특징 캐시 빌더")
    parser.add_argument("--limit", type=int, default=0, help="상한 개수(0=전체). 스모크 테스트용")
    parser.add_argument("--classes", type=int, default=DEFAULT_NUM_CLASSES, help="상위 단어 클래스 수")
    parser.add_argument("--no-label-map", action="store_true", help="label_map.json를 갱신하지 않는다(스모크 확인용)")
    parser.add_argument(
        "--hand-aware",
        action="store_true",
        help="기존 라벨 맵과 손 랜드마크 sidecar를 사용해 별도 특징 캐시를 만든다",
    )
    args = parser.parse_args()

    if not MERGED_JSON_PATH.exists():
        raise FileNotFoundError(f"[!] 병합 파일이 없습니다: {MERGED_JSON_PATH} (merge_json.py 먼저 실행)")

    started = time.time()
    if args.hand_aware:
        if not LABEL_MAP_PATH.exists():
            raise FileNotFoundError(f"기존 라벨 맵이 필요합니다: {LABEL_MAP_PATH}")
        id2label = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
        label2id = {str(label): int(index) for index, label in id2label.items()}
        if not label2id or sorted(label2id.values()) != list(range(len(label2id))):
            raise ValueError(f"라벨 맵 ID가 연속적이지 않습니다: {LABEL_MAP_PATH}")
        top_words = [label for label, _ in sorted(label2id.items(), key=lambda item: item[1])]
        print(f"[*] 기존 라벨 맵 유지: {len(top_words)}개 클래스")
    else:
        counter, videos_seen, total_valid = count_glosses(args.limit)
        print(f"[*] 1단계 완료: 영상 {videos_seen}개 순회 | 유효 단어 구간 {total_valid}개 | 어휘 {len(counter)}종")
        if total_valid == 0:
            print("[!] 유효 샘플이 없습니다. tracker.py로 .npy 키포인트를 먼저 추출해 주세요.")
            return
        top_words = [word for word, _ in counter.most_common(args.classes)]
        label2id = {word: i for i, word in enumerate(top_words)}
        print(f"[*] 상위 {len(top_words)}개 클래스 선별 (최소 샘플 {counter[top_words[-1]]}개)")

    info = build_cache(label2id, args.limit, hand_aware=args.hand_aware)
    print(f"[*] 2단계 완료: 특징 {info['n_samples']}개 기록 | 사용한 영상 {info['n_videos']}개 | 건너뜬 .npy {info['skipped_npy']}개")

    if not verify(info, hand_aware=args.hand_aware):
        return

    # 캐시가 온전히 만들어진 뒤에만 label_map을 교체한다 (추론 라벨과 학습 라벨 동기화).
    if args.hand_aware:
        print("[*] 손 인식 캐시에서는 기존 label_map.json를 유지합니다.")
    elif args.no_label_map:
        print("[*] --no-label-map: label_map.json는 그대로 둡니다.")
    else:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        backup = MODELS_DIR / "label_map.before_cache.json"
        if LABEL_MAP_PATH.exists() and not backup.exists():
            backup.write_bytes(LABEL_MAP_PATH.read_bytes())
        with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
            json.dump({i: w for i, w in enumerate(top_words)}, f, ensure_ascii=False, indent=2)
        print(f"[*] label_map 갱신 -> {LABEL_MAP_PATH} (직전 사본: {backup.name})")

    peak = peak_working_set_mb()
    peak_text = f", 이 프로세스 최고 RAM {peak:.0f}MB" if peak > 0 else ""
    output_dir = HAND_FEATURE_CACHE_DIR if args.hand_aware else CACHE_DIR
    print(f"[v] 캐시 빌드 완료 ({time.time() - started:.1f}s{peak_text}) -> {output_dir}")


if __name__ == "__main__":
    main()
