"""RTMPose-WholeBody 133점(798차원) 수어 단어 분류기 학습·평가·신뢰도 스윕."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CONFIDENCE_THRESHOLD,
    FIXED_SEQ_LEN,
    LABEL_MAP_PATH,
    LEARNING_RATE,
    MODELS_DIR,
    RANDOM_SEED,
    WORD_CLASSIFIER_BATCH_SIZE,
    WORD_CLASSIFIER_EPOCHS,
)
from src.modules.model import SignLanguageClassifier
from src.modules.rtmpose_config import (
    RTMPOSE_FEATURE_CACHE_DIR,
    RTMPOSE_INPUT_DIM,
    RTMPOSE_SIGN_MODEL_PATH,
)

CACHE_FEATURES_BIN = RTMPOSE_FEATURE_CACHE_DIR / "features.bin"
CACHE_LABELS_BIN = RTMPOSE_FEATURE_CACHE_DIR / "labels.bin"
CACHE_VIDEO_IDX_BIN = RTMPOSE_FEATURE_CACHE_DIR / "video_idx.bin"
CACHE_VIDEOS_TXT = RTMPOSE_FEATURE_CACHE_DIR / "videos.txt"
CACHE_INFO_JSON = RTMPOSE_FEATURE_CACHE_DIR / "info.json"

VAL_SPLIT_RATIO = 0.2
READ_CHUNK = 4096
EARLY_STOPPING_PATIENCE = 5


class CachedFeatureReader:
    """features.bin을 seek + 순차 read로 블록만 RAM에 올리는 읽기 핸들."""

    def __init__(self, path: Path, n_samples: int, input_dim: int = RTMPOSE_INPUT_DIM):
        self.path = path
        self.n_samples = int(n_samples)
        self.input_dim = int(input_dim)
        self.bytes_per_sample = FIXED_SEQ_LEN * self.input_dim * 4
        self._handle = open(path, "rb")

    def rows(self, lo: int, hi: int) -> np.ndarray:
        count = int(hi) - int(lo)
        if count <= 0:
            return np.empty((0, FIXED_SEQ_LEN, self.input_dim), dtype=np.float32)
        self._handle.seek(int(lo) * self.bytes_per_sample)
        raw = self._handle.read(count * self.bytes_per_sample)
        return np.frombuffer(raw, dtype=np.float32).reshape(count, FIXED_SEQ_LEN, self.input_dim)

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def load_feature_cache() -> Optional[Dict[str, object]]:
    """rtmpose_extractor.py가 만든 디스크 캐시를 연다."""
    cache_paths = (
        CACHE_FEATURES_BIN,
        CACHE_LABELS_BIN,
        CACHE_VIDEO_IDX_BIN,
        CACHE_VIDEOS_TXT,
        CACHE_INFO_JSON,
    )
    if not all(path.exists() for path in cache_paths):
        return None

    try:
        info = json.loads(CACHE_INFO_JSON.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[!] 캐시 info.json 읽기 실패: {exc}")
        return None

    n_samples = int(info.get("n_samples", 0))
    if (
        n_samples <= 0
        or tuple(info.get("feature_shape", ())) != (FIXED_SEQ_LEN, RTMPOSE_INPUT_DIM)
        or not bool(info.get("rtmpose", False))
    ):
        print(f"[!] 캐시 형식이 현재 RTMPose 설정과 불일치: {info}")
        return None

    labels = np.fromfile(CACHE_LABELS_BIN, dtype=np.int16)
    video_idx = np.fromfile(CACHE_VIDEO_IDX_BIN, dtype=np.int32)
    if len(labels) != n_samples or len(video_idx) != n_samples:
        print("[!] 캐시 길이 불일치")
        return None

    expected_bytes = n_samples * FIXED_SEQ_LEN * RTMPOSE_INPUT_DIM * 4
    actual_bytes = CACHE_FEATURES_BIN.stat().st_size
    if actual_bytes < expected_bytes:
        print(f"[!] 캐시 features.bin 크기 부족({actual_bytes} < {expected_bytes})")
        return None

    features = CachedFeatureReader(CACHE_FEATURES_BIN, n_samples, RTMPOSE_INPUT_DIM)
    num_classes = max(int(info.get("n_classes", 0)), int(labels.max()) + 1)

    return {
        "features": features,
        "labels": labels,
        "video_idx": video_idx,
        "n_videos": int(info.get("n_videos", 0)),
        "split_n_videos": int(info.get("split_n_videos", info.get("n_videos", 0))),
        "n_samples": n_samples,
        "num_classes": num_classes,
        "input_dim": RTMPOSE_INPUT_DIM,
    }


class CacheBatchIterator:
    """features.bin을 연속 블록으로 읽어 배치를 만든다 (순차 읽기 + 블록 내 셔플)."""

    def __init__(
        self,
        features: CachedFeatureReader,
        labels: np.ndarray,
        sample_ids: np.ndarray,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ):
        self.features = features
        self.labels = labels
        self.sample_ids = np.sort(np.asarray(sample_ids, dtype=np.int64))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def _read_regions(self) -> List[Tuple[int, int, np.ndarray]]:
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


def prepare_data_sources():
    """영상 단위로 학습/검증을 분리한 디스크 캐시 스트리밍 소스를 반환한다."""
    cache = load_feature_cache()
    if cache is None:
        raise FileNotFoundError(
            "RTMPose 133점 캐시가 없습니다. 먼저 `python src/modules/rtmpose_extractor.py cache`를 실행하세요."
        )

    features = cache["features"]
    labels = cache["labels"]
    video_idx = cache["video_idx"]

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
        features.close()
        return None, None, 0

    if not len(train_ids) or not len(val_ids):
        print("[!] 원본 영상 분할에서 사용 가능한 학습 또는 검증 샘플이 없습니다.")
        features.close()
        return None, None, 0

    print(
        f"[*] RTMPose 디스크 캐시 사용: 샘플 {cache['n_samples']:,}개 | 영상 {cache['n_videos']:,}개 "
        f"(train/val {len(np.unique(video_idx[~is_val])):,}/{len(np.unique(video_idx[is_val])):,}) | "
        f"클래스 {cache['num_classes']}개"
    )
    train_source = CacheBatchIterator(features, labels, train_ids, WORD_CLASSIFIER_BATCH_SIZE, True, RANDOM_SEED or 42)
    val_source = CacheBatchIterator(features, labels, val_ids, WORD_CLASSIFIER_BATCH_SIZE, False, RANDOM_SEED or 42)
    return train_source, val_source, cache["num_classes"]


def train_word_classifier():
    requested_device = os.environ.get("MT_DEVICE", "").strip()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("[!] MT_DEVICE=cuda를 요구했지만 CUDA를 쓸 수 없어 cpu로 학습합니다.")
        requested_device = "cpu"
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] 학습 디바이스: {device}")

    train_source, val_source, num_classes = prepare_data_sources()
    if num_classes == 0:
        return

    model = SignLanguageClassifier(input_dim=RTMPOSE_INPUT_DIM, num_classes=num_classes).to(device)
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

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for vx, vy in val_source:
                vx, vy = vx.to(device), vy.to(device)
                v_out = model(vx)
                val_correct += (torch.argmax(v_out, dim=1) == vy).sum().item()
                val_total += vy.size(0)
        val_acc = (val_correct / val_total) * 100.0
        summary = f"Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"

        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            stale_epochs = 0
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), RTMPOSE_SIGN_MODEL_PATH)
        else:
            stale_epochs += 1

        marker = "  <- 최고" if improved else f"  (개선 없음 {stale_epochs})"
        print(f"Epoch [{epoch:02d}/{WORD_CLASSIFIER_EPOCHS}] ({time.time() - epoch_started:.1f}s) - {summary}{marker}")

        if stale_epochs >= EARLY_STOPPING_PATIENCE:
            print(f"[*] 검증 정확도가 {EARLY_STOPPING_PATIENCE}에폭 동안 개선되지 않아 학습을 조기 중단합니다.")
            break

    print(f"[v] 학습 완료 (최고 정확도: {best_acc:.2f}% / 총 {time.time() - learning_started:.1f}s) -> {RTMPOSE_SIGN_MODEL_PATH}")


def evaluate_word_model(report_path: Optional[Path] = None) -> float:
    if not RTMPOSE_SIGN_MODEL_PATH.exists():
        print(f"[!] 평가할 모델이 없습니다: {RTMPOSE_SIGN_MODEL_PATH}")
        return -1.0

    requested_device = os.environ.get("MT_DEVICE", "").strip()
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, val_source, num_classes = prepare_data_sources()
    if val_source is None:
        print("[!] 검증 세트가 없어 평가할 수 없습니다.")
        return -1.0

    model = SignLanguageClassifier(input_dim=RTMPOSE_INPUT_DIM, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(RTMPOSE_SIGN_MODEL_PATH, map_location=device, weights_only=True))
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
        report_path = RTMPOSE_SIGN_MODEL_PATH.parent / "eval_report_rtmpose.txt"
    lines = [f"overall_acc={overall:.2f}", f"val_samples={total_samples}", ""]
    lines += [f"{name}\t{acc:.2f}\t{count}" for acc, count, name in rows]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[v] 클래스별 보고서 -> {report_path}")
    return float(overall)


def sweep_confidence_threshold(report_path: Optional[Path] = None) -> Dict[float, Tuple[float, float]]:
    if not RTMPOSE_SIGN_MODEL_PATH.exists():
        print(f"[!] 평가할 모델이 없습니다: {RTMPOSE_SIGN_MODEL_PATH}")
        return {}

    requested_device = os.environ.get("MT_DEVICE", "").strip()
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    _, val_source, num_classes = prepare_data_sources()
    if val_source is None:
        print("[!] 검증 세트가 없어 스윕할 수 없습니다.")
        return {}

    model = SignLanguageClassifier(input_dim=RTMPOSE_INPUT_DIM, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(RTMPOSE_SIGN_MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    id2name: Dict[int, str] = {}
    if LABEL_MAP_PATH.exists():
        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            id2name = {int(k): str(v) for k, v in json.load(f).items()}

    conf_list: List[np.ndarray] = []
    right_list: List[np.ndarray] = []
    label_list: List[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in val_source:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            probs = torch.softmax(model(batch_x), dim=1)
            max_prob, preds = torch.max(probs, dim=1)
            conf_list.append(max_prob.detach().cpu().numpy())
            right_list.append((preds == batch_y).detach().cpu().numpy())
            label_list.append(batch_y.detach().cpu().numpy())

    if not conf_list:
        print("[!] 검증 샘플이 0개입니다.")
        return {}

    conf_all = np.concatenate(conf_list)
    right_all = np.concatenate(right_list)
    label_all = np.concatenate(label_list)
    total = len(conf_all)
    support = np.bincount(label_all, minlength=num_classes)
    eval_classes = support >= 20

    gates = [0.0, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    results: Dict[float, Tuple[float, float]] = {}
    survival: Dict[float, Tuple[float, int, int]] = {}
    print(f"[*] 신뢰도 게이트 스윕 (검증 {total:,}개 / 현재 config={CONFIDENCE_THRESHOLD})")
    for t in gates:
        keep = conf_all >= t
        kept = int(keep.sum())
        cov = kept / total * 100.0
        acc = (float(right_all[keep].sum()) / kept * 100.0) if kept else 0.0
        kept_by_class = np.bincount(label_all[keep], minlength=num_classes)
        if eval_classes.any():
            class_cov = kept_by_class[eval_classes] / support[eval_classes] * 100.0
            median_cov = float(np.median(class_cov))
            starved = int((class_cov < 25.0).sum())
            n_eval = int(eval_classes.sum())
        else:
            median_cov, starved, n_eval = cov, 0, 0
        results[t] = (cov, acc)
        survival[t] = (median_cov, starved, n_eval)
        mark = " <- 현재" if abs(t - CONFIDENCE_THRESHOLD) < 1e-6 else ""
        print(
            f"    gate={t:4.2f}  통과율 {cov:6.2f}% ({kept:6,d}/{total:,})  "
            f"통과 정확도 {acc:6.2f}%  클래스 통과율 중앙값 {median_cov:5.1f}%  "
            f"25%미만 {starved:2d}/{n_eval}{mark}"
        )

    if report_path is None:
        report_path = RTMPOSE_SIGN_MODEL_PATH.parent / "confidence_sweep_rtmpose.txt"
    lines = [f"val_samples={total}", f"current_gate={CONFIDENCE_THRESHOLD}", ""]
    for t in gates:
        cov, acc = results[t]
        med, starved, n_eval = survival[t]
        lines.append(
            f"gate={t}\tcoverage={cov:.2f}\taccuracy={acc:.2f}\t"
            f"median_class_pass={med:.2f}\tstarved={int(starved)}/{int(n_eval)}"
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[*] 신뢰도 스윕 보고서 -> {report_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RTMPose 133점 수어 단어 분류기 학습 및 평가")
    parser.add_argument("mode", choices=("train", "eval", "sweep"), nargs="?", default="train")
    parser.add_argument("--rtmpose", action="store_true", help="하위 호환용 플래그 (항상 RTMPose 133점 사용)")
    args = parser.parse_args()
    if args.mode == "eval":
        evaluate_word_model()
    elif args.mode == "sweep":
        sweep_confidence_threshold()
    else:
        train_word_classifier()
