"""글로스 id를 문장 만들기에 알맞은 사전 표기로 바꾼다.

NIKL 글로스 id의 숫자는 두 종류다.
  1) 뜻이 여러 개인 신호를 구분하는 번호: '주다1', '확인2', '지시1#'
     -> 문장에서는 뜻만 쓴다: '주다', '확인', '지시'
  2) 단어 자체가 의미를 가진 숫자: '층:1층', '시:6시30분', '2002년', '119'
     -> 그대로 유지한다 (빼면 문장이 성립하지 않는다)
괄호 설명('(활용)')이나 상위 개념 표시('날짜(활용):3년')는 콜론 뒤의 실제 표기만 취한다.
"""

import re

BRACKET_RE = re.compile(r"[（(\[【][^)）\]】]*[)）\]】]")
COLON_TAIL_RE = re.compile(r"[:：]([^:：]*)$")
HOMONYM_INDEX_RE = re.compile(r"(?<=[가-힣])[#0-9]+$")


def gloss_surface(gloss_id: str) -> str:
    """'주다1#' -> '주다', '층:1층' -> '1층', '날짜(활용):3년' -> '3년', '2002년' -> '2002년'"""
    text = " ".join(str(gloss_id).split())
    if not text:
        return ""

    text = BRACKET_RE.sub("", text).strip()

    colon_tail = COLON_TAIL_RE.search(text)
    if colon_tail and colon_tail.group(1).strip():
        text = colon_tail.group(1).strip()

    # 한글 뒤에 달라붙은 번호만 지운다. '2002년', '1층'처럼 숫자가 단어 앞쪽에 있는 것은 건드리지 않는다.
    stripped = HOMONYM_INDEX_RE.sub("", text).strip()
    return stripped or text
