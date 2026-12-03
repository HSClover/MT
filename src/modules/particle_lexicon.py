"""NIKL 원문에서 뽑은 '글로스 표면 -> 조사' 통계 사전(오프라인 분석 도구).

의도와 실측 결과:
KoBART 파인튜닝 모델이 없어 규칙 폴백이 동작할 때, 글로스 나열('오늘 학교 만들다')에
조사를 붙여 읽을 수 있게 만들 수 있는지 검증했다. 검증 원문(refiner_val.jsonl 5,973줄)의
명사 8,474개를 비교한 결과, 조사가 아예 없는 현재 폴백이 원문과 60.2%로 가장 잘 맞았고
종성 규칙만 쓰면 9.2%, 이 통계 사전은 17.6%에 그쳤다. 붙이는 조건을 가장 보수적으로
조여도 순이익은 +190/8,474(절대 +2.2%)이고, 붙인 조사 중 원문과 일치한 비율은 38~51%였다.
이유는 글로스 열거가 '인터넷 홈페이지 방문 계약 방법 정보' 같은 명사 연쇄라서, NIKL 원문도
그 자리에서 조사를 생략하기 때문이다(가능 Ø:3267, 신청 Ø:3692, 확인 Ø:3411).
그래서 조사 붙이기는 실시간 경로(refiner)에 연결하지 않았고, 이 파일은 측정 도구와 사전으로만 남긴다.
조사를 자연스럽게 잇는 일은 결국 글로스 열차 -> 자연어 문장을 학습한 seq2seq 모델이 맡는다.

실행 시점에는 아래 JSON만 읽으면 되므로 kiwipiepy를 앱에 올리지 않는다(사전은 빌드 단계에서만 사용).

사용법:
    python src/modules/particle_lexicon.py build    # 원문 113,498줄에서 사전 빌드
    python src/modules/particle_lexicon.py eval     # none / rule / lexicon 세 정책 비교
    python src/modules/particle_lexicon.py audit    # 앱 100개 글로스의 결정 점검
    python src/modules/particle_lexicon.py demo --words "오늘 학교 만들다"
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_MAP_PATH, MODELS_DIR, PROCESSED_DATA_DIR
from src.modules.gloss_text import gloss_surface

LEXICON_PATH = MODELS_DIR / "particle_lexicon.json"
TRAIN_JSONL = PROCESSED_DATA_DIR / "refiner_train.jsonl"
VAL_JSONL = PROCESSED_DATA_DIR / "refiner_val.jsonl"

NULL_PARTICLE = "Ø"  # 원문에서 조사가 생략된 경우

# 종성이 있는 명사 뒤에 붙는 조사 / 종성이 없는 명사 뒤에 붙는 조사
PATCHIM_PARTICLES = {"이", "은", "을", "과", "으로"}
NO_PATCHIM_PARTICLES = {"가", "는", "를", "와", "로"}
NEUTRAL_PARTICLES = {"에", "의", "도", "만", "부터", "까지", "에게", "처럼", "보다", "및", "로부"}
TOP_PARTICLES = 6


def _final_letter(word: str) -> str:
    """명사 표면의 마지막 글자(종성 포함)를 돌려준다. 한글이 아니면 ''."""
    if not word:
        return ""
    ch = word[-1]
    return ch if "\uac00" <= ch <= "\ud7a3" else ""


def has_patchim(word: str) -> bool:
    ch = _final_letter(word)
    if not ch:
        return False
    return (ord(ch) - 0xAC00) % 28 != 0


def ends_with_rieul(word: str) -> bool:
    ch = _final_letter(word)
    if not ch:
        return False
    return (ord(ch) - 0xAC00) % 28 == 8


def particle_allowed(particle: str, word: str) -> bool:
    """조사 형태음이 명사 표면과 맞는지만 본다('학생를' 같은 조합을 막는다)."""
    if particle in NEUTRAL_PARTICLES:
        return True
    if particle in NO_PATCHIM_PARTICLES:
        return not has_patchim(word)
    if particle in PATCHIM_PARTICLES:
        return has_patchim(word)
    if particle == "로":  # '학교로'는 가능, '학생로'는 부자연스럽지만 허용 범위에 둔다
        return True
    return True


def build_lexicon(train_jsonl: Path = TRAIN_JSONL, out_path: Path = LEXICON_PATH) -> Dict[str, Dict[str, int]]:
    """ref(원문) 문장을 형태소로 나눠 '명사 + 다음 조사' 횟수를 센다."""
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    refs: List[str] = []
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                refs.append(json.loads(line)["ref"])
            except (json.JSONDecodeError, KeyError):
                continue

    counts: Dict[str, Counter] = defaultdict(Counter)
    for batch_start in range(0, len(refs), 4096):
        batch = refs[batch_start : batch_start + 4096]
        for toks in kiwi.tokenize(batch):
            for i, tok in enumerate(toks):
                if not tok.tag.startswith("N"):
                    continue
                nxt = toks[i + 1] if i + 1 < len(toks) else None
                if nxt is not None and (nxt.tag.startswith("JK") or nxt.tag == "JX"):
                    counts[tok.form][nxt.form] += 1
                else:
                    counts[tok.form][NULL_PARTICLE] += 1

    lexicon: Dict[str, Dict[str, int]] = {}
    for stem, counter in counts.items():
        top = counter.most_common(TOP_PARTICLES)
        lexicon[stem] = {p: n for p, n in top if p != NULL_PARTICLE or n >= 3}
    lexicon["_meta"] = {"source": str(train_jsonl), "refs": len(refs), "stems": len(lexicon)}

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lexicon, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[v] 조사 사전 저장: {out_path} (명사 {len(lexicon):,}개, 원문 {len(refs):,}줄)")
    return lexicon


_CACHE: Optional[Dict[str, Dict[str, int]]] = None


def load_lexicon(path: Path = LEXICON_PATH) -> Optional[Dict[str, Dict[str, int]]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            _CACHE = json.load(f)
        return _CACHE
    except (json.JSONDecodeError, OSError):
        return None


def _pos_fallback(word: str, first: bool) -> str:
    """사전에 없는 명사: 문두는 주제 조사, 그 외는 목적격 조사."""
    if first:
        return "은" if has_patchim(word) else "는"
    if ends_with_rieul(word):
        return "을"
    return "을" if has_patchim(word) else "를"


def choose_particle(word: str, first: bool, lexicon: Optional[Dict[str, Dict[str, int]]] = None) -> str:
    """명사 뒤에 붙일 조사를 고른다. ''(빈 문자열)는 조사 생략을 뜻한다."""
    lex = lexicon if lexicon is not None else load_lexicon()
    entry = lex.get(word) if lex else None

    if entry:
        candidates = [
            (p, n) for p, n in entry.items() if p != NULL_PARTICLE and particle_allowed(p, word)
        ]
        null_count = entry.get(NULL_PARTICLE, 0)
        if not candidates:
            # 사전에 있지만 형태음에 맞는 조사가 없는 경우(외래어 등)
            return "" if null_count >= 2 else _pos_fallback(word, first)

        best_particle, best_count = max(candidates, key=lambda item: item[1])
        # 원문에서 조사가 붙는 빈도가 생략보다 많거나, 붙는 예가 충분히 많으면 붙인다.
        if best_count >= 5 or best_count >= max(null_count, 2):
            return best_particle
        return ""  # 원문에서도 조사가 자주 생략되는 명사

    return _pos_fallback(word, first)


def is_likely_verb(word: str) -> bool:
    """글로스 사전형('만들다', '가다')이 동사/형용사인지 대체로 판단한다."""
    return word.endswith("다") and len(word) > 1


def attach_particles(words: List[str], lexicon: Optional[Dict[str, Dict[str, int]]] = None) -> str:
    """글로스 나열을 조사까지 붙인 문장 한 줄로 바꾼다."""
    lex = lexicon if lexicon is not None else load_lexicon()
    parts: List[str] = []
    used_particles: Counter = Counter()

    for idx, word in enumerate(words):
        if not word:
            continue
        if is_likely_verb(word):
            parts.append(word)
            continue
        particle = choose_particle(word, first=not parts, lexicon=lex)
        # 같은 조사를 네 번 이상 반복하면 이후부터는 생략한다.
        if particle and used_particles[particle] >= 3:
            particle = ""
        if particle:
            used_particles[particle] += 1
        parts.append(word + particle)

    return "".join(parts) + "." if parts else ""


def _ref_particle_map(text: str, kiwi) -> Dict[str, str]:
    """원문에서 '명사 표면 -> 뒤에 붙은 조사(생략은 Ø)' 첫 occurrence만 남긴다."""
    mapping: Dict[str, str] = {}
    toks = kiwi.tokenize(text)
    for i, tok in enumerate(toks):
        if not tok.tag.startswith("N"):
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if nxt is not None and (nxt.tag.startswith("JK") or nxt.tag == "JX"):
            mapping.setdefault(tok.form, nxt.form)
        else:
            mapping.setdefault(tok.form, NULL_PARTICLE)
    return mapping


def evaluate(val_jsonl: Path = VAL_JSONL, lexicon_path: Path = LEXICON_PATH) -> Tuple[int, Dict[str, float]]:
    """세 정책을 원문 조사와 비교해 일치율을 낸다.
    - none   : 지금 폴백(조사 없음) -> 원문이 Ø일 때만 일치
    - rule   : 종성 규칙만 사용
    - lexicon: 통계 사전 + 종성 규칙
    """
    from kiwipiepy import Kiwi

    lex = load_lexicon(lexicon_path)
    if lex is None:
        print("[!] 사전이 없다. 먼저 build 를 실행하세요.")
        return 0, {}

    kiwi = Kiwi()
    rows = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    hit = {"none": 0, "rule": 0, "lexicon": 0}
    total = 0
    pairs_used = 0
    samples: List[Tuple[str, str]] = []

    for row in rows:
        ref_map = _ref_particle_map(row["ref"], kiwi)
        words = row["src"].split()
        comparable = 0
        for idx, word in enumerate(words):
            if is_likely_verb(word) or word not in ref_map:
                continue
            ref_p = ref_map[word]
            total += 1
            comparable += 1
            if ref_p == NULL_PARTICLE:
                hit["none"] += 1
            rule_p = _pos_fallback(word, first=idx == 0)
            lex_p = choose_particle(word, first=idx == 0, lexicon=lex)
            if rule_p == ref_p:
                hit["rule"] += 1
            if lex_p == ref_p:
                hit["lexicon"] += 1
        if comparable:
            pairs_used += 1
            if len(samples) < 6:
                samples.append((row["src"], attach_particles(words, lex)))

    print(f"[*] 비교 대상 명사 {total:,}개 / 비교 가능한 짝 {pairs_used:,}줄")
    rates = {}
    for name, cnt in hit.items():
        rates[name] = cnt / total if total else 0.0
        print(f"    {name:<8} 일치 {cnt:,}/{total:,} = {rates[name] * 100:.2f}%")
    print("[*] 생성 예시:")
    for src, out in samples:
        print(f"    {src}\n      -> {out}")
    return total, rates


STRICT_MIN_COUNT = 10
STRICT_MIN_SHARE = 0.80


def strict_particle(word: str, lexicon: Dict[str, Dict[str, int]]) -> str:
    """가장 보수적인 조건(원문에서 10회 이상, 그 조사가 80% 이상)에서만 조사를 붙인다."""
    entry = lexicon.get(word)
    if not entry:
        return ""
    candidates = [(p, n) for p, n in entry.items() if p != NULL_PARTICLE and particle_allowed(p, word)]
    if not candidates:
        return ""
    particle, count = max(candidates, key=lambda item: item[1])
    total_for_word = sum(entry.values())
    if count >= STRICT_MIN_COUNT and total_for_word and count / total_for_word >= STRICT_MIN_SHARE:
        return particle
    return ""


def audit(label_map_path: Path = LABEL_MAP_PATH, train_jsonl: Path = TRAIN_JSONL) -> None:
    """앱이 실제로 내는 100개 글로스에 대해 조사 붙이기 결정을 사람이 눈으로 점검할 수 있게 뽑는다.

    이 점검에서 붙일 수 있는 글로스가 극히 적었다(100개 중 2개). 원문에서도 조사 없이
    쓰이는 명사 연쇄('신청 확인', '예약 관련 정보')가 글로스 열거와 같기 때문이다.
    그래서 조사 붙이기는 실시간 경로에 연결하지 않았다.
    """
    lex = load_lexicon()
    if lex is None:
        print("[!] 사전이 없다. 먼저 build 를 실행하세요.")
        return

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = {int(k): str(v) for k, v in json.load(f).items()}

    freq: Counter = Counter()
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            for word in json.loads(line)["src"].split():
                freq[gloss_surface(word)] += 1

    rows = []
    for raw in label_map.values():
        surface = gloss_surface(raw)
        entry = lex.get(surface)
        if entry is None:
            verdict = "(동사)" if is_likely_verb(surface) else "(사전 없음)"
            top = ""
        else:
            chosen = strict_particle(surface, lex)
            verdict = chosen if chosen else "-"
            top = ", ".join(f"{k}:{v}" for k, v in sorted(entry.items(), key=lambda x: -x[1])[:4])
        rows.append((freq.get(surface, 0), surface, verdict, top))

    rows.sort(reverse=True)
    print(f"[*] 앱 글로스 {len(rows)}개 중 조사 붙이기 = "
          f"{sum(1 for r in rows if r[2] not in ('-', '(동사)', '(사전 없음)'))}개, "
          f"생략 = {sum(1 for r in rows if r[2] == '-')}개, "
          f"동사 = {sum(1 for r in rows if r[2] == '(동사)')}개, "
          f"사전 없음 = {sum(1 for r in rows if r[2] == '(사전 없음)')}개")
    print("[*] 코퍼스 빈도 상위 25개 결정")
    for freq_count, surface, verdict, top in rows[:25]:
        print(f"    {surface:<9} 빈도={freq_count:>6}  {verdict:<10} {top}")


def main():
    parser = argparse.ArgumentParser(description="NIKL 기반 조사 사전 빌드/평가")
    parser.add_argument("mode", choices=["build", "eval", "audit", "demo"], nargs="?", default="eval")
    parser.add_argument("--words", type=str, default="오늘 학교 만들다 행사 가능", help="demo 문장")
    args = parser.parse_args()

    if args.mode == "build":
        build_lexicon()
    elif args.mode == "audit":
        audit()
    elif args.mode == "demo":
        lex = load_lexicon()
        print(attach_particles(args.words.split(), lex))
    else:
        evaluate()


if __name__ == "__main__":
    main()
