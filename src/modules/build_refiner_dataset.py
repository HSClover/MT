"""글로스 열차 -> 자연어 문장 병렬 데이터 생성 (3단계 문장 교정 학습용).

NIKL 병렬 코퍼스는 영상마다 자연어 문장(krlgg_sntenc.koreanText)과 글로스 열차
(sign_script.sign_gestures_strong)를 함께 담고 있다. 이 스크립트는 그 짝을 JSONL로
뽑아 KoBART 계열 seq2seq 파인튜닝에 바로 쓸 수 있게 한다.

생산 파일 (data/processed/):
  refiner_train.jsonl  {"id", "src", "ref"}  학습 짝
  refiner_val.jsonl    같은 형식 검증 짝
  refiner_stats.json   집계(짝 수, 평균 길이, 분류기 어휘 커버리지 등)
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, LABEL_MAP_PATH
from src.modules.gloss_text import gloss_surface as gloss_surface_of

MERGED_JSON_PATH = PROCESSED_DATA_DIR / "merged_nikl_data.json"
READ_SIZE = 8 * 1024 * 1024


def iter_json_object_items(path: Path) -> Iterator[Tuple[str, dict]]:
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as fh:
        buf = fh.read(READ_SIZE)
        pos = 0

        def refill() -> bool:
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

TRAIN_JSONL = PROCESSED_DATA_DIR / "refiner_train.jsonl"
VAL_JSONL = PROCESSED_DATA_DIR / "refiner_val.jsonl"
STATS_JSON = PROCESSED_DATA_DIR / "refiner_stats.json"

VAL_SPLIT_RATIO = 0.05
MIN_GLOSSES = 2
MAX_GLOSSES = 30
MIN_REF_CHARS = 5
MAX_REF_CHARS = 120
RANDOM_SEED = 42

HANGUL_RE = re.compile(r"[가-힣]")


def gloss_surface(gloss_id: str) -> str:
    """동음이의 번호를 떼어 사전 표기로 만든다 (gloss_text 규칙을 실시간 파이프라인과 공유)."""
    return gloss_surface_of(gloss_id)


def ordered_glosses(item: dict) -> List[str]:
    """시간순 정렬 + 연속 중복 제거(실시간 파이프라인도 연속 같은 단어를 접는다)."""
    gestures = [g for g in gestures_of(item) if isinstance(g, dict) and g.get("gloss_id")]
    gestures.sort(key=lambda g: float(g.get("start", 0.0)))
    sequence: List[str] = []
    for gesture in gestures:
        gloss = str(gesture["gloss_id"])
        if not sequence or sequence[-1] != gloss:
            sequence.append(gloss)
    return sequence


def natural_text(item: dict) -> str:
    content = item.get("content") or {}
    sentence = content.get("krlgg_sntenc") or {}
    text = sentence.get("koreanText") or ""
    return " ".join(str(text).split())


def build_pair(item: dict) -> Optional[Tuple[str, str, List[str]]]:
    """(모델 입력 글로스 열차, 목표 자연어 문장, 원본 글로스 id) 또는 None."""
    ref = natural_text(item)
    if len(ref) < MIN_REF_CHARS or not HANGUL_RE.search(ref):
        return None
    glosses = ordered_glosses(item)
    if len(glosses) < MIN_GLOSSES or len(glosses) > MAX_GLOSSES:
        return None

    # 사전 표기로 바꾼 뒤 연속 중복을 접는다('지시1' + '지시1#' -> '지시' 한 번).
    collapsed: List[str] = []
    for gloss in glosses:
        surface = gloss_surface(gloss)
        if surface and (not collapsed or collapsed[-1] != surface):
            collapsed.append(surface)

    src = " ".join(collapsed)
    if not HANGUL_RE.search(src):
        return None
    return src, ref, glosses


def load_known_glosses() -> List[str]:
    if not LABEL_MAP_PATH.exists():
        return []
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        return [str(v) for v in json.load(f).values()]


def build_dataset(limit: int, seed: int) -> Dict[str, object]:
    if not MERGED_JSON_PATH.exists():
        raise FileNotFoundError(f"[!] 병합 파일이 없습니다: {MERGED_JSON_PATH} (merge_json.py 먼저 실행)")

    known_glosses = set(load_known_glosses())
    pairs: List[Tuple[str, str]] = []
    seen_pairs = set()
    gloss_counter: Counter = Counter()
    drop_reasons: Counter = Counter()
    items_seen = 0
    covered_pairs = 0

    started = time.time()
    for _stem, item in iter_json_object_items(MERGED_JSON_PATH):
        if limit and items_seen >= limit:
            break
        items_seen += 1

        ref = natural_text(item)
        if len(ref) < MIN_REF_CHARS or not HANGUL_RE.search(ref):
            drop_reasons["natural_text_invalid"] += 1
            continue
        glosses = ordered_glosses(item)
        if not glosses:
            drop_reasons["no_glosses"] += 1
            continue
        if len(glosses) < MIN_GLOSSES:
            drop_reasons["too_few_glosses"] += 1
            continue
        if len(glosses) > MAX_GLOSSES:
            drop_reasons["too_many_glosses"] += 1
            continue

        src = " ".join(gloss_surface(g) for g in glosses)
        if not HANGUL_RE.search(src):
            drop_reasons["gloss_not_hangul"] += 1
            continue
        if (src, ref) in seen_pairs:
            drop_reasons["duplicate_pair"] += 1
            continue

        seen_pairs.add((src, ref))
        pairs.append((src, ref))
        gloss_counter.update(glosses)
        if known_glosses and all(g in known_glosses for g in glosses):
            covered_pairs += 1

    rng = random.Random(seed)
    rng.shuffle(pairs)
    val_count = int(len(pairs) * VAL_SPLIT_RATIO)
    val_part, train_part = pairs[:val_count], pairs[val_count:]

    for path, part in ((VAL_JSONL, val_part), (TRAIN_JSONL, train_part)):
        with open(path, "w", encoding="utf-8") as fh:
            for src, ref in part:
                fh.write(json.dumps({"src": src, "ref": ref}, ensure_ascii=False) + "\n")

    ref_chars = sum(len(ref) for src, ref in pairs)
    gloss_total = sum(len(src.split()) for src, _ in pairs)
    stats: Dict[str, object] = {
        "items_seen": items_seen,
        "pairs": len(pairs),
        "train_pairs": len(train_part),
        "val_pairs": len(val_part),
        "unique_glosses": len(gloss_counter),
        "drop_reasons": dict(drop_reasons),
        "avg_src_glosses": round(gloss_total / max(1, len(pairs)), 2),
        "avg_ref_chars": round(ref_chars / max(1, len(pairs)), 1),
        "classifier_classes": len(known_glosses),
        "pairs_fully_covered_by_classifier": covered_pairs,
        "top_glosses": gloss_counter.most_common(15),
        "elapsed_sec": round(time.time() - started, 1),
    }
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="글로스 열차 -> 자연어 문장 병렬 데이터 생성")
    parser.add_argument("--limit", type=int, default=0, help="읽을 항목 수 (0=전체)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="train/val 섞기 시드")
    args = parser.parse_args()

    stats = build_dataset(args.limit, args.seed)
    print(f"[*] 항목 {stats['items_seen']:,}개 -> 유효 짝 {stats['pairs']:,}개 (학습 {stats['train_pairs']:,} / 검증 {stats['val_pairs']:,})")
    print(f"[*] 평균 입력 {stats['avg_src_glosses']} 단어 / 평균 문장 {stats['avg_ref_chars']}자 / 고유 글로스 {stats['unique_glosses']:,}종")
    print(f"[*] 분류기 어휘({stats['classifier_classes']}클래스)로 완전 커버되는 짝: {stats['pairs_fully_covered_by_classifier']:,}개")
    print(f"[*] 제외 사유: {stats['drop_reasons']}")
    print(f"[*] 소요 {stats['elapsed_sec']}s -> {TRAIN_JSONL.name}, {VAL_JSONL.name}, {STATS_JSON.name}")


if __name__ == "__main__":
    main()
