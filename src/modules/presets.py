"""상황별 도메인 프리셋 정의 및 Top-K 후보 재순위화."""

from typing import Dict, List, Set, Tuple

import numpy as np

# 현재 models/label_map.json (200개 클래스) 어휘에 맞춘 실전 상황 프리셋
PRESETS: Dict[str, dict] = {
    "all": {
        "id": "all",
        "label": "전체",
        "boost": 1.0,
        "words": set(),
    },
    "transit": {
        "id": "transit",
        "label": "교통·길안내",
        "boost": 1.25,
        "words": {
            "곳", "다음", "내리다", "차내리다", "도착", "저기", "가다", "방법", "지하철",
            "길", "버스", "여기", "목적", "택시", "신호등", "공항", "우회전", "명동",
            "사거리", "건너다", "좌회전", "지름길", "기차", "시청", "종로", "시간",
            "갈아타다", "언덕", "여의도", "서울역", "터널", "대로", "육교", "영등포",
            "유턴", "엘리베이터", "차밀리다", "계단", "주차", "가깝다", "안내하다",
            "안내소", "지연되다", "철로", "몇호", "몇분", "지도", "천안아산역", "걷다",
            "10분", "타다", "서울", "첫차", "정기권", "막히다", "고속터미널", "고속",
            "1호", "8호", "9호", "차", "뒤", "전", "샛길", "송파",
        },
    },
    "emergency": {
        "id": "emergency",
        "label": "긴급·분실",
        "boost": 1.30,
        "words": {
            "실종", "잃어버리다", "찾다", "없다", "고장", "불량", "경찰", "119", "사라지다",
            "죽다", "응급실", "쓰러지다", "급하다", "도와주다", "도움받다", "떨어지다",
            "불편하다", "문안열리다", "안되다", "불가능", "틀리다", "잘못하다", "꺼지다",
            "가방", "아이", "지갑", "열쇠", "우산", "핸드폰", "물건", "사진기", "시계",
            "반지", "노트북", "짐", "안경", "보청기", "빨리", "확인", "필요", "부르다",
            "괜찮다", "지금", "나", "여기",
        },
    },
    "medical": {
        "id": "medical",
        "label": "병원·건강",
        "boost": 1.30,
        "words": {
            "병원", "보건소", "응급실", "약", "119", "쓰러지다", "급하다", "불편하다",
            "괜찮다", "도움받다", "보청기", "안경", "춥다", "따뜻하다", "어렵다",
            "필요", "확인", "설명", "알려주다", "알려받다", "기다리다", "시간", "몇분",
            "화장실", "의자", "엘리베이터", "가다", "어디", "있다", "없다", "나", "아이",
            "전화", "번호", "카드", "영수증", "계산", "안내소", "안내하다",
        },
    },
    "payment": {
        "id": "payment",
        "label": "결제·민원",
        "boost": 1.25,
        "words": {
            "카드", "사용", "은행", "자판기", "돈", "물품보관", "단말기터치", "영수증",
            "계산", "얼마", "만원", "사다", "교환하다", "충전", "표", "정기권", "돈주다",
            "기본", "확인", "가능", "불가능", "되다", "안되다", "원하다", "필요",
            "설명", "알려주다", "알려받다", "번호", "기다리다", "시간", "편의점",
            "백화점", "이마트", "스타벅스", "파리바게트", "맥도날드", "안내소", "군청",
            "시청", "물건", "받다", "다시", "맞다", "틀리다", "좋다",
        },
    },
}


def get_presets() -> List[Dict[str, object]]:
    """UI 드롭다운/칩 렌더링용 프리셋 메타데이터 목록."""
    return [
        {
            "id": meta["id"],
            "label": meta["label"],
            "word_count": len(meta["words"]),
        }
        for meta in PRESETS.values()
    ]


def normalize_preset_id(preset_id: str) -> str:
    pid = str(preset_id or "all").strip().lower()
    return pid if pid in PRESETS else "all"


def get_preset_words(preset_id: str) -> Set[str]:
    return PRESETS[normalize_preset_id(preset_id)]["words"]


def rank_topk_candidates(
    probs: np.ndarray,
    id2label: Dict[int, str],
    preset_id: str = "all",
    k: int = 3,
) -> Tuple[List[Dict[str, object]], str, float]:
    """확률 벡터에서 프리셋 가중치를 적용해 Top-K 후보 목록과 1위 단어/신뢰도를 반환한다.

    프리셋 외 단어라도 원래 확률이 매우 높으면 자연스럽게 1위로 올라올 수 있도록
    완전 차단 대신 소프트 부스트(재정규화)를 적용한다.
    """
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if p.size == 0:
        return [], "", 0.0

    pid = normalize_preset_id(preset_id)
    meta = PRESETS[pid]
    preset_words: Set[str] = meta["words"]
    boost = float(meta["boost"])

    weighted = p.copy()
    if preset_words and boost != 1.0:
        for idx, word in id2label.items():
            if 0 <= idx < weighted.size and word in preset_words:
                weighted[idx] *= boost
        total = float(np.sum(weighted))
        if total > 1e-8:
            weighted /= total

    top_k = max(1, min(int(k), weighted.size))
    top_indices = np.argsort(weighted)[::-1][:top_k]

    candidates: List[Dict[str, object]] = []
    for idx in top_indices:
        idx_int = int(idx)
        word = id2label.get(idx_int, str(idx_int))
        candidates.append(
            {
                "word": word,
                "prob": round(float(weighted[idx_int]), 4),
                "raw_prob": round(float(p[idx_int]), 4),
                "in_preset": (not preset_words) or (word in preset_words),
            }
        )

    top_word = str(candidates[0]["word"])
    top_conf = float(candidates[0]["prob"])
    return candidates, top_word, top_conf
