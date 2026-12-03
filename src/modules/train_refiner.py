"""'글로스 열차 -> 자연어 문장'으로 KoBART 계열 seq2seq를 파인튜닝한다.

메모리 설계 (이 기계는 페이지 파일이 없어 커밋 한도가 물리 RAM과 같다):
  - 짝은 JSONL에서 문자열만 읽는다(119k 짝 ≈ 15MB), 토큰화는 배치 단위로만 수행한다.
  - 기본 학습 방식은 LoRA(peft): 기본 모델은 얼리고 어댑터만 학습해 기울기·AdamW 상태를
    약 1GB에서 수십 MB로 줄인다. 다른 프로그램이 VRAM의 85%를 점유 중이어도 학습된다.
  - VRAM 여유를 먼저 측정해 배치 크기를 자동으로 줄인다.
  - --full-finetune 으로 LoRA를 끄면 인코더 앞 레이어 동결로 메모리를 아낀다.
결과 저장 위치: models/kobart_sign_refiner (AsyncSignRefiner가 이 폴더를 우선 사용한다)
"""

import argparse
import json
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LLM_MODEL_NAME, MODELS_DIR
from src.modules.build_refiner_dataset import TRAIN_JSONL, VAL_JSONL

OUTPUT_DIR = MODELS_DIR / "kobart_sign_refiner"
RANDOM_SEED = 42
VRAM_SAFE_BATCH = {4: 1900, 2: 1200, 1: 700}  # MiB -> 배치 크기 후보


class PairDataset(Dataset):
    def __init__(self, path: Path, limit: int) -> None:
        if not path.exists():
            raise FileNotFoundError(f"[!] 짝 파일이 없습니다: {path} (build_refiner_dataset.py 먼저 실행)")
        self.rows: List[Tuple[str, str]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                src, ref = row.get("src", ""), row.get("ref", "")
                if src and ref:
                    self.rows.append((src, ref))
                    if limit and len(self.rows) >= limit:
                        break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Tuple[str, str]:
        return self.rows[index]


def collate(batch, tokenizer, max_src: int, max_ref: int):
    srcs = [item[0] for item in batch]
    refs = [item[1] for item in batch]
    encoded = tokenizer(srcs, max_length=max_src, truncation=True, padding=True, return_tensors="pt")
    target = tokenizer(refs, max_length=max_ref, truncation=True, padding=True, return_tensors="pt")
    labels = target["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return encoded["input_ids"], encoded["attention_mask"], target["input_ids"], labels


def measure_free_vram_mb() -> float:
    free_bytes, _total = torch.cuda.mem_get_info()
    return free_bytes / 1048576.0


def choose_batch_size(free_mb: float) -> int:
    for batch, required in sorted(VRAM_SAFE_BATCH.items(), reverse=True):
        if free_mb >= required:
            return batch
    return 1


ADAPTER_DIR = MODELS_DIR / "kobart_refiner_adapter"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def build_lora_model(model, args: argparse.Namespace):
    """기본 모델은 얼리고 LoRA 어댑터만 학습한다(기울기·AdamW 상태가 1GB -> 수십 MB)."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("[!] peft가 없어 전체 파인튜닝으로 진행합니다 (pip install peft 권장)")
        return model, False

    try:
        config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=LORA_TARGETS,
        )
        model = get_peft_model(model, config)
    except Exception as exc:
        print(f"[!] LoRA 적용 실패, 전체 파인튜닝으로 계속: {exc}")
        return model, False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[*] LoRA 어댑터 학습 (학습 대상 {trainable:,} / 전체 {total:,} = {trainable / total * 100:.2f}%)")
    return model, True


def apply_freezing(model, layers: int) -> Tuple[int, int]:
    """실패해도 학습은 계속된다: 동결은 메모리 절감 수단이지 필수 조건이 아니다."""
    try:
        encoder_layers = model.model.encoder.layers
    except AttributeError:
        return 0, 0
    frozen = 0
    for layer in list(encoder_layers)[:layers]:
        for param in layer.parameters():
            param.requires_grad_(False)
            frozen += param.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return frozen, trainable


def evaluate(model, tokenizer, rows: List[Tuple[str, str]], device, max_src: int, max_ref: int, limit: int, use_amp: bool) -> Tuple[float, float, List[Tuple[str, str, str]]]:
    """검증 loss + 단어 중복률(F1) + 샘플 3개 (gold/pred)를 돌려준다."""
    model.eval()
    losses: List[float] = []
    overlaps: List[float] = []
    samples: List[Tuple[str, str, str]] = []
    with torch.no_grad():
        for src, ref in rows[:limit]:
            encoded = tokenizer([src], max_length=max_src, truncation=True, padding=True, return_tensors="pt").to(device)
            target = tokenizer([ref], max_length=max_ref, truncation=True, padding=True, return_tensors="pt").to(device)
            labels = target["input_ids"].clone()
            labels[labels == tokenizer.pad_token_id] = -100
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"], labels=labels).loss
            losses.append(float(loss.item()))

            predicted = tokenizer.decode(
                model.generate(encoded["input_ids"], max_new_tokens=max_ref, num_beams=2, early_stopping=True)[0],
                skip_special_tokens=True,
            )
            gold_tokens, pred_tokens = set(ref.split()), set(predicted.split())
            if gold_tokens and pred_tokens:
                overlaps.append(2.0 * len(gold_tokens & pred_tokens) / (len(gold_tokens) + len(pred_tokens)))
            if len(samples) < 3:
                samples.append((src, ref, predicted))
    return sum(losses) / max(1, len(losses)), sum(overlaps) / max(1, len(overlaps)), samples


def train(args: argparse.Namespace) -> None:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"

    batch_size = args.batch_size
    if device.type == "cuda":
        free_mb = measure_free_vram_mb()
        batch_size = min(args.batch_size, choose_batch_size(free_mb))
        print(f"[*] CUDA 보고 기준 여유 {free_mb:.0f}MiB -> 배치 {batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base).to(device)

    if device.type == "cuda":
        used_mb = torch.cuda.memory_allocated() / 1048576.0
        print(f"[*] 모델 로드 후 실제 사용 {used_mb:.0f}MiB / 남은 여유 {measure_free_vram_mb():.0f}MiB")

    lora_mode = False
    if args.lora:
        model, lora_mode = build_lora_model(model, args)
    if not lora_mode:
        frozen, trainable = apply_freezing(model, args.freeze_encoder)
        if frozen:
            print(f"[*] 인코더 앞 {args.freeze_encoder}레이어 동결 ({frozen:,} 파라미터) / 학습 대상 {trainable:,}")

    train_rows = PairDataset(TRAIN_JSONL, args.limit)
    val_rows = PairDataset(VAL_JSONL, args.val_limit)
    print(f"[*] 짝 {len(train_rows):,}개 학습 / {len(val_rows):,}개 검증 (기준 모델 {args.base})")

    loader = DataLoader(
        train_rows,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=partial(collate, tokenizer=tokenizer, max_src=args.max_src, max_ref=args.max_ref),
    )

    # foreach=False: 멀티텐서 커널이 만드는 임시 버퍼를 없애 VRAM 피크를 낮춘다
    # (이 기계는 다른 프로그램이 VRAM의 85%를 점유하고 있어 여유가 2GB 남짓이다).
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, foreach=False
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    steps_per_epoch = (len(train_rows) + batch_size - 1) // batch_size
    global_step = 0
    best_val = float("inf")
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        epoch_started = time.time()

        for step, (input_ids, attention_mask, decoder_ids, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            decoder_ids = decoder_ids.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_ids,
                    labels=labels,
                ).loss / args.grad_accum

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == steps_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * args.grad_accum
            global_step += 1

            if step % args.log_every == 0 or step == steps_per_epoch:
                avg = running_loss / step
                print(f"    [{epoch}/{args.epochs}] {step}/{steps_per_epoch} loss {avg:.4f} ({time.time() - epoch_started:.0f}s)")

        val_loss, val_overlap, samples = evaluate(model, tokenizer, val_rows, device, args.max_src, args.max_ref, args.eval_samples, use_amp)
        print(f"[v] 에폭 {epoch} 검증 loss {val_loss:.4f} / 단어 중복률 {val_overlap * 100:.1f}% ({time.time() - epoch_started:.1f}s)")
        for src, ref, predicted in samples:
            print(f"    입력 {src}")
            print(f"    정답 {ref}")
            print(f"    출력 {predicted}")

        if val_loss < best_val:
            best_val = val_loss
            save_dir = ADAPTER_DIR if lora_mode else OUTPUT_DIR
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"[v] 최고 검증 loss {best_val:.4f} 저장 -> {save_dir}")

    if lora_mode and best_val < float("inf"):
        # 최고 어댑터를 기본 모델에 합쳐서 refiner가 추가 라이브러리 없이 읽을 수 있게 한다.
        from peft import PeftModel

        merged = PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(args.base), ADAPTER_DIR)
        merged = merged.merge_and_unload()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"[v] LoRA 어댑터를 기본 모델에 통합 저장 -> {OUTPUT_DIR}")

    print(f"[v] 파인튜닝 완료 (총 {time.time() - started:.1f}s / 검증 loss {best_val:.4f}) -> {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="글로스 열차 -> 자연어 문장 seq2seq 파인튜닝")
    parser.add_argument("--base", default=LLM_MODEL_NAME, help="출발 모델 (기본: config의 LLM_MODEL_NAME)")
    parser.add_argument("--device", default="", help="cuda / cpu (빈 값은 자동)")
    parser.add_argument("--limit", type=int, default=30000, help="학습 짝 수 (0=전체)")
    parser.add_argument("--val-limit", dest="val_limit", type=int, default=600, help="검증 짝 수")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=4)
    parser.add_argument("--grad-accum", dest="grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-src", dest="max_src", type=int, default=64)
    parser.add_argument("--max-ref", dest="max_ref", type=int, default=64)
    parser.add_argument("--lora", action="store_true", default=True, help="LoRA 어댑터만 학습 (기본)")
    parser.add_argument("--full-finetune", dest="lora", action="store_false", help="전체 파라미터 학습 (VRAM 여유 있을 때)")
    parser.add_argument("--lora-r", dest="lora_r", type=int, default=16)
    parser.add_argument("--lora-alpha", dest="lora_alpha", type=int, default=32)
    parser.add_argument("--freeze-encoder", dest="freeze_encoder", type=int, default=4)
    parser.add_argument("--log-every", dest="log_every", type=int, default=100)
    parser.add_argument("--eval-samples", dest="eval_samples", type=int, default=60)
    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if not TRAIN_JSONL.exists():
        raise FileNotFoundError(f"[!] {TRAIN_JSONL}이 없습니다. build_refiner_dataset.py를 먼저 실행하세요.")
    train(args)


if __name__ == "__main__":
    main()
