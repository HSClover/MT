import argparse
import sys
import json
import os
import time
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    SIGN_MODEL_PATH,
    LABEL_MAP_PATH,
    CONFIDENCE_THRESHOLD,
    FIXED_SEQ_LEN,
    INPUT_DIM,
    WORD_CLASSIFIER_EPOCHS,
    WORD_CLASSIFIER_BATCH_SIZE,
    LEARNING_RATE,
    RANDOM_SEED,
)
from src.modules.hand_config import HAND_FEATURE_CACHE_DIR, HAND_INPUT_DIM, HAND_SIGN_MODEL_PATH
from src.modules.aihub_config import AIHUB_FEATURE_CACHE_DIR, AIHUB_INPUT_DIM, AIHUB_SIGN_MODEL_PATH
from src.modules.rtmpose_config import (
    RTMPOSE_FEATURE_CACHE_DIR,
    RTMPOSE_INPUT_DIM,
    RTMPOSE_SIGN_MODEL_PATH,
)

MERGED_JSON_PATH = PROCESSED_DATA_DIR / "merged_nikl_data.json"
HIDDEN_DIM = 128

# 특징 전처리와 모델은 features.py / model.py 단일 구현체를 사용한다.
# 추론(main, app)이 임포트하는 구현과 학습 구현이 갈라지는 것을 막기 위한 목적이다.
from src.modules.features import normalize_keypoints, extract_features_with_velocity
from src.modules.model import SignLanguageClassifier


class SignDataset(Dataset):
    def __init__(self, features: List[np.ndarray], labels: List[int]):
        self.features = [torch.tensor(f, dtype=torch.float32) for f in features]
        self.labels = [torch.tensor(l, dtype=torch.long) for l in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


def load_and_process_merged_data() -> Tuple[List[np.ndarray], List[int], Dict[str, int]]:
    if not MERGED_JSON_PATH.exists():
        raise FileNotFoundError(f"[!] 병합 파일이 없습니다: {MERGED_JSON_PATH} (merge_json.py 먼저 실행)")

    with open(MERGED_JSON_PATH, "r", encoding="utf-8") as f:
        merged_data = json.load(f)

    raw_samples: List[Tuple[np.ndarray, str]] = []
    word_counter: Counter = Counter()
    matched_npy_count = 0

    for file_stem, item in tqdm(merged_data.items(), desc="[실데이터 .npy 매핑]"):
        npy_path = PROCESSED_DATA_DIR / f"{file_stem}.npy"
        if not npy_path.exists():
            continue

        try:
            full_kpts = np.load(npy_path)  # (Frames, 51)
        except Exception:
            continue

        if full_kpts.ndim != 2 or len(full_kpts) == 0:
            continue

        matched_npy_count += 1
        content = item.get("content", {})
        fps = float(content.get("metaData", {}).get("fps", 30.0) or 30.0)
        gestures = content.get("sign_script", {}).get("sign_gestures_strong", [])
        total_frames = len(full_kpts)

        for g in gestures:
            gloss_id = g.get("gloss_id")
            start_time = float(g.get("start", 0.0))
            end_time = float(g.get("end", 0.0))

            if not gloss_id or end_time <= start_time:
                continue

            start_frame = max(0, min(int(start_time * fps), total_frames - 1))
            end_frame = max(start_frame + 1, min(int(end_time * fps), total_frames))
            sub_kpts = full_kpts[start_frame:end_frame]

            if len(sub_kpts) == 0:
                continue

            norm_kpts = normalize_keypoints(sub_kpts)
            feat_102d = extract_features_with_velocity(norm_kpts)

            if len(feat_102d) < FIXED_SEQ_LEN:
                pad_len = FIXED_SEQ_LEN - len(feat_102d)
                feat_102d = np.pad(feat_102d, ((0, pad_len), (0, 0)), mode="constant")
            else:
                feat_102d = feat_102d[:FIXED_SEQ_LEN]

            raw_samples.append((feat_102d, gloss_id))
            word_counter[gloss_id] += 1

    print(f"[*] 매칭된 .npy 파일 수: {matched_npy_count}개 | 추출된 단어 구간 수: {len(raw_samples)}개")

    if not raw_samples:
        print("[!] 학습할 유효 샘플이 없습니다. tracker.py로 .npy 키포인트를 먼저 추출해 주세요.")
        return [], [], {}

    top_words = [w for w, _ in word_counter.most_common(100)]
    label2id = {w: i for i, w in enumerate(top_words)}
    id2label = {i: w for i, w in enumerate(top_words)}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(id2label, f, ensure_ascii=False, indent=2)

    features, labels = [], []
    for feat, gloss in raw_samples:
        if gloss in label2id:
            features.append(feat)
            labels.append(label2id[gloss])

    print(f"[v] 전처리 완료: {len(features)}개 샘플, {len(label2id)}개 클래스")
    return features, labels, label2id


CACHE_DIR = PROCESSED_DATA_DIR / "feat_cache"
CACHE_FEATURES_BIN = CACHE_DIR / "features.bin"
CACHE_LABELS_BIN = CACHE_DIR / "labels.bin"
CACHE_VIDEO_IDX_BIN = CACHE_DIR / "video_idx.bin"
CACHE_VIDEOS_TXT = CACHE_DIR / "videos.txt"
CACHE_INFO_JSON = CACHE_DIR / "info.json"
HAND_CACHE_FEATURES_BIN = HAND_FEATURE_CACHE_DIR / "features.bin"
HAND_CACHE_LABELS_BIN = HAND_FEATURE_CACHE_DIR / "labels.bin"
HAND_CACHE_VIDEO_IDX_BIN = HAND_FEATURE_CACHE_DIR / "video_idx.bin"
HAND_CACHE_VIDEOS_TXT = HAND_FEATURE_CACHE_DIR / "videos.txt"
HAND_CACHE_INFO_JSON = HAND_FEATURE_CACHE_DIR / "info.json"
AIHUB_CACHE_FEATURES_BIN = AIHUB_FEATURE_CACHE_DIR / "features.bin"
AIHUB_CACHE_LABELS_BIN = AIHUB_FEATURE_CACHE_DIR / "labels.bin"
AIHUB_CACHE_VIDEO_IDX_BIN = AIHUB_FEATURE_CACHE_DIR / "video_idx.bin"
AIHUB_CACHE_VIDEOS_TXT = AIHUB_FEATURE_CACHE_DIR / "videos.txt"
AIHUB_CACHE_INFO_JSON = AIHUB_FEATURE_CACHE_DIR / "info.json"
RTMPOSE_CACHE_FEATURES_BIN = RTMPOSE_FEATURE_CACHE_DIR / "features.bin"
RTMPOSE_CACHE_LABELS_BIN = RTMPOSE_FEATURE_CACHE_DIR / "labels.bin"
RTMPOSE_CACHE_VIDEO_IDX_BIN = RTMPOSE_FEATURE_CACHE_DIR / "video_idx.bin"
RTMPOSE_CACHE_VIDEOS_TXT = RTMPOSE_FEATURE_CACHE_DIR / "videos.txt"
RTMPOSE_CACHE_INFO_JSON = RTMPOSE_FEATURE_CACHE_DIR / "info.json"

VAL_SPLIT_RATIO = 0.2
READ_CHUNK = 4096
EARLY_STOPPING_PATIENCE = 5


class CachedFeatureReader:
    """features.bin을 seek + 순차 read로 블록만 RAM에 올리는 읽기 핸들.

    np.memmap은 접근마다 페이지 폴트를 만든다. 캐시 5GB / 물리 RAM 여유 1GB 미만
    / 캐시 디스크가 USB 외장 HDD인 환경에서는 폴트가 사실상 랜덤 접근으로 퍼져
    학습이 늦어진다. seek 후 블록을 통째로 읽으면 구간당 순차 읽기 한 번이고,
    페이지 캐시 의존도가 낮으며 사용 RAM도 블록 크기(약 50MB)로 제한된다.
    """

    def __init__(self, path: Path, n_samples: int, input_dim: int = INPUT_DIM):
        self.path = path
        self.n_samples = int(n_samples)
        self.input_dim = int(input_dim)
        self.bytes_per_sample = FIXED_SEQ_LEN * self.input_dim * 4
        self._handle = open(path, "rb")

    def rows(self, lo: int, hi: int) -> np.ndarray:
        """[lo, hi) 구간을 (hi-lo, FIXED_SEQ_LEN, INPUT_DIM) float32 배열로 읽는다."""
        count = int(hi) - int(lo)
        if count <= 0:
            return np.empty((0, FIXED_SEQ_LEN, self.input_dim), dtype=np.float32)
        self._handle.seek(int(lo) * self.bytes_per_sample)
        blob = self._handle.read(count * self.bytes_per_sample)
        if len(blob) != count * self.bytes_per_sample:
            raise RuntimeError(f"캐시 읽기 길이 오류: {self.path} [{lo}, {hi})")
        return np.frombuffer(blob, dtype=np.float32).reshape(count, FIXED_SEQ_LEN, self.input_dim)

    def close(self) -> None:
        self._handle.close()


def load_feature_cache(
    hand_aware: bool = False,
    aihub: bool = False,
    rtmpose: bool = False,
) -> Optional[Dict[str, object]]:
    """build_feature_cache.py / aihub_converter.py / rtmpose_extractor.py가 만든 디스크 캐시를 연다."""
    if rtmpose:
        cache_paths = (
            RTMPOSE_CACHE_FEATURES_BIN,
            RTMPOSE_CACHE_LABELS_BIN,
            RTMPOSE_CACHE_VIDEO_IDX_BIN,
            RTMPOSE_CACHE_VIDEOS_TXT,
            RTMPOSE_CACHE_INFO_JSON,
        )
        input_dim = RTMPOSE_INPUT_DIM
    elif aihub:
        cache_paths = (
            AIHUB_CACHE_FEATURES_BIN,
            AIHUB_CACHE_LABELS_BIN,
            AIHUB_CACHE_VIDEO_IDX_BIN,
            AIHUB_CACHE_VIDEOS_TXT,
            AIHUB_CACHE_INFO_JSON,
        )
        input_dim = AIHUB_INPUT_DIM
    elif hand_aware:
        cache_paths = (
            HAND_CACHE_FEATURES_BIN,
            HAND_CACHE_LABELS_BIN,
            HAND_CACHE_VIDEO_IDX_BIN,
            HAND_CACHE_VIDEOS_TXT,
            HAND_CACHE_INFO_JSON,
        )
        input_dim = HAND_INPUT_DIM
    else:
        cache_paths = (CACHE_FEATURES_BIN, CACHE_LABELS_BIN, CACHE_VIDEO_IDX_BIN, CACHE_VIDEOS_TXT, CACHE_INFO_JSON)
        input_dim = INPUT_DIM
    if not all(path.exists() for path in cache_paths):
        return None

    try:
        info = json.loads(cache_paths[4].read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[!] 캐시 info.json 읽기 실패: {exc}")
        return None

    n_samples = int(info.get("n_samples", 0))
    if (
        n_samples <= 0
        or tuple(info.get("feature_shape", ())) != (FIXED_SEQ_LEN, input_dim)
        or bool(info.get("hand_aware", False)) != (hand_aware and not aihub and not rtmpose)
        or bool(info.get("aihub", False)) != (aihub and not rtmpose)
        or bool(info.get("rtmpose", False)) != rtmpose
    ):
        print(f"[!] 캐시 형식이 현재 config와 불일치: {info}")
        return None

    labels = np.fromfile(cache_paths[1], dtype=np.int16)
    video_idx = np.fromfile(cache_paths[2], dtype=np.int32)
    if len(labels) != n_samples or len(video_idx) != n_samples:
        print("[!] 캐시 길이 불일치 -> 기존 RAM 방식으로 대체합니다.")
        return None

    expected_bytes = n_samples * FIXED_SEQ_LEN * input_dim * 4
    actual_bytes = cache_paths[0].stat().st_size
    if actual_bytes < expected_bytes:
        print(f"[!] 캐시 features.bin 크기 부족({actual_bytes} < {expected_bytes})")
        return None

    features = CachedFeatureReader(cache_paths[0], n_samples, input_dim)
    num_classes = max(int(info.get("n_classes", 0)), int(labels.max()) + 1)

    return {
        "features": features,
        "labels": labels,
        "video_idx": video_idx,
        "n_videos": int(info.get("n_videos", 0)),
        "split_n_videos": int(info.get("split_n_videos", info.get("n_videos", 0))),
        "n_samples": n_samples,
        "num_classes": num_classes,
        "input_dim": input_dim,
    }


class CacheBatchIterator:
    """features.bin을 연속 블록으로 읽어 배치를 만든다 (블록만 RAM에 올림).

    영상 단위(평균 4샘플)로 잘라 읽으면 에폭당 11만 번의 작은 읽기가 생겨 GPU가
    거의 놀면서 디스크 대기만 했다(실측 에폭 294초). 대신 id 목록을 "파일 구간
    길이가 READ_CHUNK 이하"가 되도록 잘라 구간마다 순차 읽기 한 번으로 읽고,
    RAM에 오른 블록 안에서 샘플 순서를 섞는다. 셔플 품질은 유지하고 읽기는 순차.
    """

    def __init__(self, features: CachedFeatureReader, labels: np.ndarray, sample_ids: np.ndarray,
                 batch_size: int, shuffle: bool, seed: int):
        self.features = features
        self.labels = labels
        self.sample_ids = np.sort(np.asarray(sample_ids, dtype=np.int64))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def _read_regions(self) -> List[Tuple[int, int, np.ndarray]]:
        """[(파일 시작, 파일 끝, 구간 id)] 읽기 단위를 만든다 (구간 길이는 READ_CHUNK 이하)."""
        ids = self.sample_ids
        regions: List[Tuple[int, int, np.ndarray]] = []
        start = 0
        total = len(ids)
        while start < total:
            end = min(start + READ_CHUNK, total)
            while end - start > 1 and int(ids[end - 1]) - int(ids[start]) >= READ_CHUNK:
                end = start + max(1, (end - start) // 2)
            regions.append((int(ids[start]), int(ids[end - 1]) + 1, ids[start:end]))
            start = end
        return regions

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1

        regions = self._read_regions()
        if self.shuffle:
            rng.shuffle(regions)

        carry_x: Optional[np.ndarray] = None
        carry_y: Optional[np.ndarray] = None

        for lo, hi, chunk_ids in regions:
            rows = chunk_ids - lo
            if self.shuffle:
                rows = rows[rng.permutation(len(rows))]
            block_x = np.ascontiguousarray(self.features.rows(lo, hi)[rows], dtype=np.float32)
            block_y = self.labels[lo:hi][rows]

            if carry_x is not None and len(carry_x):
                block_x = np.concatenate((carry_x, block_x))
                block_y = np.concatenate((carry_y, block_y))

            usable = (len(block_x) // self.batch_size) * self.batch_size
            for offset in range(0, usable, self.batch_size):
                stop = offset + self.batch_size
                yield (
                    torch.from_numpy(np.ascontiguousarray(block_x[offset:stop])),
                    torch.from_numpy(block_y[offset:stop].astype(np.int64)),
                )

            carry_x, carry_y = block_x[usable:], block_y[usable:]

        if carry_x is not None and len(carry_x):
            yield (
                torch.from_numpy(np.ascontiguousarray(carry_x)),
                torch.from_numpy(carry_y.astype(np.int64)),
            )


def prepare_data_sources(hand_aware: bool = False, aihub: bool = False, rtmpose: bool = False):
    """캐시가 있으면 디스크 기반(저메모리), 없으면 기존 JSON RAM 방식으로 데이터를 준비한다.

    캐시 경로는 샘플이 아니라 영상 단위로 학습/검증을 분리한다. 한 영상의 여러 단어
    구간이 학습과 검증에동시에 등장하는 누수를 막기 위한 목적이다.
    """
    cache = load_feature_cache(hand_aware=hand_aware, aihub=aihub, rtmpose=rtmpose)
    if cache is not None:
        features = cache["features"]
        labels = cache["labels"]
        video_idx = cache["video_idx"]

        unique_videos = np.unique(video_idx)
        split_videos = np.arange(cache["split_n_videos"], dtype=np.int32)
        rng = np.random.default_rng(RANDOM_SEED or 42)
        shuffled_videos = rng.permutation(split_videos)
        n_val_videos = max(1, int(len(split_videos) * VAL_SPLIT_RATIO))
        val_videos = np.sort(shuffled_videos[:n_val_videos])

        is_val = np.isin(video_idx, val_videos)
        train_ids = np.nonzero(~is_val)[0]
        val_ids = np.nonzero(is_val)[0]

        leaked = np.intersect1d(np.unique(video_idx[train_ids]), np.unique(video_idx[val_ids]))
        if len(leaked):
            print(f"[!] 영상 분리 실패(누수 {len(leaked)}개) -> 캐시를 다시 빌드하세요.")
            return None, None, 0

        if not len(train_ids) or not len(val_ids):
            print("[!] 원본 영상 분할에서 사용 가능한 학습 또는 검증 샘플이 없습니다.")
            features.close()
            return None, None, 0

        print(
            f"[*] 디스크 캐시 사용: 샘플 {cache['n_samples']}개 | 영상 {cache['n_videos']}개 "
            f"(분할 기준 {cache['split_n_videos']}개, 사용 가능 train/val "
            f"{len(np.unique(video_idx[~is_val]))}/{len(np.unique(video_idx[is_val]))}) | "
            f"클래스 {cache['num_classes']}개"
        )
        train_source = CacheBatchIterator(features, labels, train_ids, WORD_CLASSIFIER_BATCH_SIZE, True, RANDOM_SEED or 42)
        val_source = CacheBatchIterator(features, labels, val_ids, WORD_CLASSIFIER_BATCH_SIZE, False, RANDOM_SEED or 42)
        return train_source, val_source, cache["num_classes"]

    print("[*] 캐시가 없어 JSON 전체 로드(RAM) 방식으로 진행합니다. (build_feature_cache.py 실행 권장)")
    if rtmpose:
        raise FileNotFoundError(
            "RTMPose 133-point cache is missing. Run `python src/modules/rtmpose_extractor.py all` first."
        )
    if aihub:
        raise FileNotFoundError(
            "AIHub 137-point cache is missing. Run `python src/modules/aihub_converter.py` first."
        )
    if hand_aware:
        raise FileNotFoundError(
            "Hand-aware cache is missing. Run `python src/modules/build_feature_cache.py --hand-aware` first."
        )

    features, labels, label2id = load_and_process_merged_data()
    if not features:
        return None, None, 0

    full_dataset = SignDataset(features, labels)
    if len(full_dataset) >= 10:
        val_size = max(1, int(len(full_dataset) * VAL_SPLIT_RATIO))
        train_size = len(full_dataset) - val_size
        generator = torch.Generator().manual_seed(RANDOM_SEED or 42)
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)
    else:
        train_dataset, val_dataset = full_dataset, None

    train_loader = DataLoader(train_dataset, batch_size=WORD_CLASSIFIER_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=WORD_CLASSIFIER_BATCH_SIZE, shuffle=False) if val_dataset else None
    return train_loader, val_loader, len(label2id)


def train_word_classifier(hand_aware: bool = False, aihub: bool = False, rtmpose: bool = False):
    # GPU를 다른 프로그램이 대부분 점유한 경우를 대비해 환경 변수로 디바이스를 고를 수 있게 한다.
    requested_device = os.environ.get("MT_DEVICE", "").strip()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("[!] MT_DEVICE=cuda를 요구했지만 CUDA를 쓸 수 없어 cpu로 학습합니다.")
        requested_device = "cpu"
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] 학습 디바이스: {device}")

    if rtmpose:
        input_dim, model_path = RTMPOSE_INPUT_DIM, RTMPOSE_SIGN_MODEL_PATH
    elif aihub:
        input_dim, model_path = AIHUB_INPUT_DIM, AIHUB_SIGN_MODEL_PATH
    elif hand_aware:
        input_dim, model_path = HAND_INPUT_DIM, HAND_SIGN_MODEL_PATH
    else:
        input_dim, model_path = INPUT_DIM, SIGN_MODEL_PATH
    train_source, val_source, num_classes = prepare_data_sources(
        hand_aware=hand_aware, aihub=aihub, rtmpose=rtmpose
    )
    if num_classes == 0:
        return

    model = SignLanguageClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_acc = -1.0
    stale_epochs = 0
    learning_started = time.time()
    for epoch in range(1, WORD_CLASSIFIER_EPOCHS + 1):
        epoch_started = time.time()
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch_x, batch_y in train_source:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            correct += (torch.argmax(outputs, dim=1) == batch_y).sum().item()
            total += batch_y.size(0)

        if total == 0:
            print("[!] 학습용 샘플이 없습니다.")
            return

        train_loss = total_loss / total
        train_acc = (correct / total) * 100.0

        if val_source:
            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for vx, vy in val_source:
                    vx, vy = vx.to(device), vy.to(device)
                    v_out = model(vx)
                    val_correct += (torch.argmax(v_out, dim=1) == vy).sum().item()
                    val_total += vy.size(0)
            val_acc = (val_correct / val_total) * 100.0
            score_acc = val_acc
            summary = f"Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        else:
            score_acc = train_acc
            summary = f"Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%"

        improved = score_acc > best_acc
        if improved:
            best_acc = score_acc
            stale_epochs = 0
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
        else:
            stale_epochs += 1

        marker = "  <- 최고" if improved else f"  (개선 없음 {stale_epochs})"
        print(f"Epoch [{epoch:02d}/{WORD_CLASSIFIER_EPOCHS}] ({time.time() - epoch_started:.1f}s) - {summary}{marker}")

        if val_source and stale_epochs >= EARLY_STOPPING_PATIENCE:
            print(f"[*] 검증 정확도가 {EARLY_STOPPING_PATIENCE}에폭 동안 개선되지 않아 학습을 조기 중단합니다.")
            break

    print(f"[v] 학습 완료 (최고 정확도: {best_acc:.2f}% / 총 {time.time() - learning_started:.1f}s) -> {model_path}")


def evaluate_word_model(
    report_path: Optional[Path] = None,
    hand_aware: bool = False,
    aihub: bool = False,
    rtmpose: bool = False,
) -> float:
    """저장된 글로스 분류기를 검증 세트(학습에 쓰지 않은 영상)로 평가한다.

    전체 정확도만 보지 않고 클래스별 정확도를 보고한다. 어느 글로스가 데이터 부족
    때문에 약한지 다음 데이터 수집·보정의 기준으로 쓸 수 있다.
    """
    if rtmpose:
        model_path, input_dim = RTMPOSE_SIGN_MODEL_PATH, RTMPOSE_INPUT_DIM
    elif aihub:
        model_path, input_dim = AIHUB_SIGN_MODEL_PATH, AIHUB_INPUT_DIM
    elif hand_aware:
        model_path, input_dim = HAND_SIGN_MODEL_PATH, HAND_INPUT_DIM
    else:
        model_path, input_dim = SIGN_MODEL_PATH, INPUT_DIM
    if not model_path.exists():
        print(f"[!] 평가할 모델이 없습니다: {model_path}")
        return -1.0

    requested_device = os.environ.get("MT_DEVICE", "").strip()
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, val_source, num_classes = prepare_data_sources(
        hand_aware=hand_aware, aihub=aihub, rtmpose=rtmpose
    )
    if val_source is None:
        print("[!] 검증 세트가 없어 평가할 수 없습니다.")
        return -1.0

    model = SignLanguageClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    id2name: Dict[int, str] = {}
    if LABEL_MAP_PATH.exists():
        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            id2name = {int(k): str(v) for k, v in json.load(f).items()}

    correct = np.zeros(num_classes, dtype=np.int64)
    support = np.zeros(num_classes, dtype=np.int64)
    total_samples = 0

    with torch.no_grad():
        for batch_x, batch_y in val_source:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = torch.argmax(model(batch_x), dim=1)
            labels_np = batch_y.detach().cpu().numpy()
            preds_np = preds.detach().cpu().numpy()
            total_samples += len(labels_np)
            support += np.bincount(labels_np, minlength=num_classes)
            correct += np.bincount(labels_np[labels_np == preds_np], minlength=num_classes)

    if total_samples == 0:
        print("[!] 검증 샘플이 0개입니다.")
        return -1.0

    overall = float(correct.sum()) / total_samples * 100.0
    rows = sorted(
        (float(correct[i]) / support[i] * 100.0, int(support[i]), id2name.get(i, f"class{i}"))
        for i in range(num_classes) if support[i] > 0
    )

    print(f"[v] 검증 정확도 {overall:.2f}% (샘플 {total_samples:,}개 / 평가 클래스 {len(rows)}개)")
    print("[*] 가장 약한 10개")
    for acc, count, name in rows[:10]:
        print(f"    {name:<12} {acc:6.2f}%  (검증 {count}개)")
    print("[*] 가장 강한 5개")
    for acc, count, name in rows[-5:]:
        print(f"    {name:<12} {acc:6.2f}%  (검증 {count}개)")
    print(f"[*] 50% 미만 {sum(1 for acc, _, _ in rows if acc < 50.0)}개 / 90% 이상 {sum(1 for acc, _, _ in rows if acc >= 90.0)}개")

    if report_path is None:
        report_path = model_path.parent / ("eval_report_hands.txt" if hand_aware else "eval_report.txt")
    lines = [f"overall_acc={overall:.2f}", f"val_samples={total_samples}", ""]
    lines += [f"{name}\t{acc:.2f}\t{count}" for acc, count, name in rows]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[v] 클래스별 보고서 -> {report_path}")
    return float(overall)


def sweep_confidence_threshold(
    report_path: Optional[Path] = None,
    hand_aware: bool = False,
    aihub: bool = False,
    rtmpose: bool = False,
) -> Dict[float, Tuple[float, float]]:
    """실시간 추론의 신뢰도 게이트(CONFIDENCE_THRESHOLD)를 검증 세트에서 스윕한다.

    main.py / app.py는 softmax 확률이 이 값 이상인 윈도우만 글로스로 통과시킨다. 게이트를
    올리면 통과 단어가 줄지만 틀린 단어가 더 빨리 줄어든다. 통과율(coverage)과 정확도를
    함께 재서 config 기본값을 실측으로 정할 수 있게 한다.
    """
    if rtmpose:
        model_path, input_dim = RTMPOSE_SIGN_MODEL_PATH, RTMPOSE_INPUT_DIM
    elif aihub:
        model_path, input_dim = AIHUB_SIGN_MODEL_PATH, AIHUB_INPUT_DIM
    elif hand_aware:
        model_path, input_dim = HAND_SIGN_MODEL_PATH, HAND_INPUT_DIM
    else:
        model_path, input_dim = SIGN_MODEL_PATH, INPUT_DIM
    if not model_path.exists():
        print(f"[!] 평가할 모델이 없습니다: {model_path}")
        return {}

    requested_device = os.environ.get("MT_DEVICE", "").strip()
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, val_source, num_classes = prepare_data_sources(
        hand_aware=hand_aware, aihub=aihub, rtmpose=rtmpose
    )
    if val_source is None:
        print("[!] 검증 세트가 없어 스윕할 수 없습니다.")
        return {}

    model = SignLanguageClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    id2name: Dict[int, str] = {}
    if LABEL_MAP_PATH.exists():
        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            id2name = {int(k): str(v) for k, v in json.load(f).items()}

    conf_list: List[np.ndarray] = []
    right_list: List[np.ndarray] = []
    pred_list: List[np.ndarray] = []
    label_list: List[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in val_source:
            logits = model(batch_x.to(device))
            probs = torch.softmax(logits, dim=1)
            conf, preds = torch.max(probs, dim=1)
            conf_list.append(conf.detach().cpu().numpy())
            pred_list.append(preds.detach().cpu().numpy())
            labels_np = batch_y.detach().cpu().numpy()
            label_list.append(labels_np)
            right_list.append((preds.detach().cpu().numpy() == labels_np))

    conf_all = np.concatenate(conf_list)
    right_all = np.concatenate(right_list)
    pred_all = np.concatenate(pred_list)
    label_all = np.concatenate(label_list)
    total = len(conf_all)
    if total == 0:
        return {}

    thresholds = [
        0.0, 0.30, 0.40, 0.50, 0.55, 0.60, CONFIDENCE_THRESHOLD,
        0.68, 0.70, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.95,
    ]
    results: Dict[float, Tuple[float, float]] = {}
    print(f"[*] 신뢰도 스윕 (검증 {total:,}개, 모델 {model_path.name}, 디바이스 {device})")
    print("    gate   통과율   통과한 단어 정확도   100단어 중 틀린 단어")
    for t in thresholds:
        keep = conf_all >= t
        coverage = len(np.nonzero(keep)[0]) / total * 100.0
        acc = float(right_all[keep].mean()) * 100.0 if keep.any() else 0.0
        results[round(float(t), 3)] = (coverage, acc)
        marker = "  <- 현재 config 값" if abs(t - CONFIDENCE_THRESHOLD) < 1e-9 else ""
        wrong_per_100 = (100.0 - acc) if keep.any() else 0.0
        print(f"    {t:4.2f}  {coverage:6.2f}%   {acc:8.2f}%          {wrong_per_100:6.2f}{marker}")

    # 게이트가 특정 글로스를 과도하게 잘라내는지 확인한다(표본이 적은 클래스 불이익 점검).
    # 전역 통과율만 보면 게이트를 끝까지 올리는 게 유리해 보이지만, 그렇게 보면 어떤 글로스는
    # 아예 사라진다. 그래서 게이트마다 '통과율 25% 미만으로 떨어지는 글로스 수'를 함께 잰다.
    support = np.bincount(label_all, minlength=num_classes)
    gates = sorted(results.keys())
    survival: Dict[float, Tuple[float, int, float]] = {}
    for t in gates:
        keep = conf_all >= t
        kept_by_class = np.bincount(label_all[keep], minlength=num_classes)
        rates = [float(kept_by_class[i]) / support[i] * 100.0 for i in range(num_classes) if support[i] >= 50]
        starved = sum(1 for r in rates if r < 25.0)
        median_rate = float(np.median(rates)) if rates else 0.0
        survival[t] = (median_rate, starved, float(len(rates)))

    print("    gate   글로스별 통과율 중간값   통과율 25% 미만 글로스 수")
    for t in gates:
        median_rate, starved, n_eval = survival[t]
        marker = "  <- 현재 config 값" if abs(t - CONFIDENCE_THRESHOLD) < 1e-9 else ""
        print(f"    {t:4.2f}        {median_rate:8.2f}%               {int(starved):>3}/{int(n_eval):.0f}{marker}")

    # 권고: 전역 통과율 72% 이상, 통과율 25% 미만으로 떨어지는 글로스 3개 이하를 지키는 범위에서 정확도 최대.
    # 통과율을 더 올리면 자주 쓰는 글로스(사람1, 지시1#)가 잘려나가 문장이 오히려 망가진다.
    eligible = []
    for t in gates:
        cov, acc = results[t]
        _, starved, n_eval = survival[t]
        if cov >= 72.0 and starved <= 3:
            eligible.append((acc, t))
    if eligible:
        best_acc, best_t = max(eligible)
        cov_best, acc_best = results[best_t]
        med_best, starved_best, _ = survival[best_t]
        print(
            f"[*] 권고: gate={best_t:.2f} (통과율 {cov_best:.2f}%, 정확도 {acc_best:.2f}%, "
            f"글로스 통과율 중간값 {med_best:.1f}%, 25% 미만 {int(starved_best)}개)"
        )

    keep_rec = conf_all >= (max(eligible)[1] if eligible else CONFIDENCE_THRESHOLD)
    kept_rec_by_class = np.bincount(label_all[keep_rec], minlength=num_classes)
    ratios = [
        (float(kept_rec_by_class[i]) / support[i] * 100.0, int(support[i]), id2name.get(i, f"class{i}"))
        for i in range(num_classes) if support[i] >= 50
    ]
    ratios.sort()
    print("[*] 권고 게이트에서 통과율이 가장 낮은 글로스 5개")
    for ratio, count, name in ratios[:5]:
        print(f"    {name:<12} 통과 {ratio:6.2f}%  (검증 {count}개)")

    if report_path is None:
        report_name = (
            "confidence_sweep_rtmpose.txt"
            if rtmpose
            else ("confidence_sweep_aihub.txt" if aihub else ("confidence_sweep_hands.txt" if hand_aware else "confidence_sweep.txt"))
        )
        report_path = model_path.parent / report_name
    lines = [f"val_samples={total}", f"current_gate={CONFIDENCE_THRESHOLD}", ""]
    for t in gates:
        cov, acc = results[t]
        med, starved, n_eval = survival[t]
        lines.append(f"gate={t}\tcoverage={cov:.2f}\taccuracy={acc:.2f}\tmedian_class_pass={med:.2f}\tstarved={int(starved)}/{int(n_eval)}")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[*] 신뢰도 스윕 보고서 -> {report_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="몸/손/AIHub 137점/RTMPose 133점 랜드마크 수어 분류기 학습 및 평가")
    parser.add_argument("mode", choices=("train", "eval", "sweep"), nargs="?", default="train")
    parser.add_argument("--hand-aware", action="store_true", help="손 특징 캐시와 별도 체크포인트 사용")
    parser.add_argument("--aihub", action="store_true", help="AIHub OpenPose 137점(822차원) 캐시와 별도 체크포인트 사용")
    parser.add_argument("--rtmpose", action="store_true", help="RTMPose-WholeBody 133점(798차원) 캐시와 별도 체크포인트 사용")
    args = parser.parse_args()
    if args.mode == "eval":
        evaluate_word_model(hand_aware=args.hand_aware, aihub=args.aihub, rtmpose=args.rtmpose)
    elif args.mode == "sweep":
        sweep_confidence_threshold(hand_aware=args.hand_aware, aihub=args.aihub, rtmpose=args.rtmpose)
    else:
        train_word_classifier(hand_aware=args.hand_aware, aihub=args.aihub, rtmpose=args.rtmpose)