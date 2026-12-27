import os
import sys
import time
import queue
import threading
from pathlib import Path
from typing import List, Optional

import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LLM_MODEL_NAME, MODELS_DIR
from src.modules.gloss_text import gloss_surface


_NEGATION_WORDS = ("없다", "안되다", "안", "아니다", "불가능", "모르다", "못")


def apply_non_manual_nuance(sentence: str, tags: Optional[List[str]]) -> str:
    """비수지 태그(의문/부정/강조/긍정)를 최종 문장 뉘앙스와 문장부호에 반영한다."""
    text = sentence.strip()
    if not text or not tags:
        return text

    tag_set = set(tags)
    body = text.rstrip(".?!")

    if "부정" in tag_set:
        tokens = body.split()
        if not any(tok in _NEGATION_WORDS or tok.endswith(("없다", "없어요", "아님", "아닙니다", "않다")) for tok in tokens):
            body = f"{body} (부정)"

    if "의문" in tag_set:
        return body + "?"
    if "강조" in tag_set:
        return body + "!"
    if "긍정" in tag_set and not body.startswith("네,"):
        return f"네, {body}."
    return body + "."


class AsyncSignRefiner:
    def __init__(self, model_name: str = LLM_MODEL_NAME, use_llm: bool = True):
        self.word_queue: queue.Queue = queue.Queue()
        self.current_sentence: str = "수어 동작을 대기 중입니다..."
        self.current_tags: List[str] = []
        self._pending_tags: List[str] = []
        self.is_running: bool = True
        self._lock = threading.Lock()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

        if use_llm:
            self._load_kobart(model_name)

        self.worker_thread = threading.Thread(target=self._refine_worker, daemon=True)
        self.worker_thread.start()

    def _load_kobart(self, model_name: str):
        """로컬 파인튜닝 KoBART만 사용한다.

        사전학습만 된 기본 KoBART(gogamza/kobart-base-v2)은 글로스 열차를 자연어 문장으로
        바꾸지 못하고 입력 단어를 반복만 출력한다. 그래서 파인튜닝 폴더
        (models/kobart_sign_refiner)이 없을 때는 규칙 폴백으로 두고, 기본 모델 사용은
        MT_REFINER_ALLOW_BASE_KOBART=1 로 명시적으로 켜는 것만 허용한다.
        """
        local_finetuned = MODELS_DIR / "kobart_sign_refiner"
        allow_base = os.environ.get("MT_REFINER_ALLOW_BASE_KOBART", "").strip() == "1"

        if local_finetuned.exists():
            target_model = str(local_finetuned)
        elif allow_base:
            target_model = model_name
        else:
            print("[*] 파인튜닝 KoBART(models/kobart_sign_refiner)가 없어 규칙 기반 폴백으로 동작합니다.")
            return

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

            # GPU에서는 fp16으로 로드해 VRAM 사용을 절반으로 줄인다 (CPU는 fp32 유지).
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(target_model)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(target_model, dtype=dtype).to(self.device)
            self.model.eval()
            print(f"[*] KoBART 문장 교정 모델 로드 완료: {target_model} ({dtype})")
        except Exception as e:
            print(f"[!] KoBART 로드 건너뜀 (규칙 기반 폴백 모드 동작): {e}")
            self.tokenizer = None
            self.model = None

    def push_word(self, word: str, non_manual_tags: Optional[List[str]] = None):
        """분류기는 동음이의 번호가 붙은 id('주다1', '지시1#')를 내준다.
        문장을 만들 때는 뜻만 쓴다('주다', '지시'). 의미 숫자('1층', '6시30분')는 보존한다."""
        surface = gloss_surface(word)
        if non_manual_tags:
            self.push_non_manual(non_manual_tags)
        if surface:
            self.word_queue.put(surface)

    def push_non_manual(self, tags: List[str]) -> None:
        clean = [str(t).strip() for t in tags if str(t).strip()]
        if not clean:
            return
        with self._lock:
            for tag in clean:
                if tag not in self._pending_tags:
                    self._pending_tags.append(tag)
            self.current_tags = list(self._pending_tags)

    def get_non_manual_tags(self) -> List[str]:
        with self._lock:
            return list(self.current_tags)

    def get_sentence(self) -> str:
        with self._lock:
            return self.current_sentence

    def stop(self):
        self.is_running = False

    def _refine_worker(self):
        collected_words: List[str] = []
        last_input_time = time.time()

        while self.is_running:
            try:
                word = self.word_queue.get(timeout=0.4)
                if not collected_words or collected_words[-1] != word:
                    collected_words.append(word)
                last_input_time = time.time()
            except queue.Empty:
                if collected_words and (time.time() - last_input_time >= 1.0):
                    with self._lock:
                        tags = list(self._pending_tags)
                        self._pending_tags.clear()
                    refined = self._seq2seq_refine(collected_words, non_manual_tags=tags)
                    with self._lock:
                        self.current_sentence = refined
                        self.current_tags = tags
                    collected_words.clear()

    def _seq2seq_refine(self, words: List[str], non_manual_tags: Optional[List[str]] = None) -> str:
        raw_text = " ".join(words)
        use_nmm_tokens = os.environ.get("MT_REFINER_USE_NMM_TOKENS", "").strip() == "1"
        model_input = (
            " ".join(f"[{t}]" for t in non_manual_tags) + " " + raw_text
            if (non_manual_tags and use_nmm_tokens)
            else raw_text
        )

        if self.model is not None and self.tokenizer is not None:
            try:
                inputs = self.tokenizer(
                    model_input,
                    return_tensors="pt",
                    max_length=64,
                    truncation=True,
                ).to(self.device)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        inputs["input_ids"],
                        max_new_tokens=48,
                        num_beams=3,
                        early_stopping=True,
                    )
                decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
                if decoded:
                    return apply_non_manual_nuance(decoded, non_manual_tags)
            except Exception as exc:
                print(f"[!] KoBART 문장 교정 추론 오류 (규칙 폴백 사용): {exc}")

        return apply_non_manual_nuance(raw_text + ".", non_manual_tags)