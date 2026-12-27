"""연속 수어 인식(CSLR) 파이프라인: RTMPose 133점 시퀀스 -> BiGRU + CTC.

AIHub `real_sen` 문장 단위 영상(2개 이상 글로스)의 `.npy` 전체 시퀀스를 그대로 사용해
별도 구간 분할 없이 글로스 순서열을 직접 학습/추론한다.

사용법:
  # 1) real_sen 매니페스트 & 어휘집 생성
  python src/modules/cslr.py build --classes 200 --min-glosses 2

  # 2) CTC 모델 학습
  python src/modules/cslr.py train --epochs 30 --batch-size 16

  # 3) 검증 및 WER 측정
  python src/modules/cslr.py eval
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from src.modules.features import extract_features_with_velocity
from src.modules.rtmpose_config import RTMPOSE_INPUT_DIM, RTMPOSE_KEYPOINTS_DIR, RTMPOSE_RAW_DIM
from src.modules.rtmpose_extractor import index_morpheme_files, parse_morpheme_labels

DEFAULT_SEN_MORPHEME_DIR = PROCESSED_DATA_DIR / "morpheme" / "real_sen"
CSLR_DATA_DIR = PROCESSED_DATA_DIR / "cslr_rtmpose"
CSLR_MANIFEST_PATH = CSLR_DATA_DIR / "manifest.jsonl"
CSLR_VOCAB_PATH = MODELS_DIR / "cslr_vocab.json"
CSLR_MODEL_PATH = MODELS_DIR / "cslr_model_rtmpose.pt"

BLANK_IDX = 0
MAX_FRAMES = 240  # 시간 축 다운샘플 후 최대 길이(stride=2 Conv1d 거쳐 최대 120 스텝)


def build_cslr_manifest(
    npy_dir: Path = RTMPOSE_KEYPOINTS_DIR,
    morpheme_root: Path = DEFAULT_SEN_MORPHEME_DIR,
    output_dir: Path = CSLR_DATA_DIR,
    vocab_path: Path = CSLR_VOCAB_PATH,
    num_classes: int = 200,
    min_glosses: int = 2,
    val_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """`real_sen` morpheme + 기존 `.npy`로 CTC 학습용 manifest.jsonl과 vocab.json을 만든다."""
    morpheme_index = index_morpheme_files(morpheme_root)
    npy_files = sorted(p for p in npy_dir.glob("*.npy") if p.stem in morpheme_index)

    raw_items: List[dict] = []
    freq: Counter = Counter()

    for npy_path in npy_files:
        try:
            _, segments = parse_morpheme_labels(morpheme_index[npy_path.stem])
        except Exception:
            continue
        segments.sort(key=lambda item: item[1])
        glosses: List[str] = []
        for name, _, _ in segments:
            if not glosses or glosses[-1] != name:
                glosses.append(name)
        if len(glosses) < min_glosses:
            continue
        raw_items.append({"stem": npy_path.stem, "npy": str(npy_path), "glosses": glosses})
        freq.update(glosses)

    top_words = [word for word, _ in freq.most_common(num_classes)]
    word2id: Dict[str, int] = {word: idx + 1 for idx, word in enumerate(top_words)}
    id2label: Dict[str, str] = {str(idx): word for word, idx in word2id.items()}

    # 어휘집에 없는 단어를 포함한 문장은 제외해 CTC 타깃 일관성을 보장한다.
    filtered: List[dict] = []
    for item in raw_items:
        if all(w in word2id for w in item["glosses"]):
            filtered.append(
                {
                    "stem": item["stem"],
                    "npy": item["npy"],
                    "glosses": item["glosses"],
                    "ids": [word2id[w] for w in item["glosses"]],
                }
            )

    # 같은 원본 문장(카메라 각도 F/D/L/R/U)끼리 train/val에 함께 섞이지 않도록 stem 접두로 분할
    def _group_key(stem: str) -> str:
        parts = stem.split("_")
        return "_".join(parts[:-1]) if len(parts) > 1 else stem

    groups = sorted({_group_key(x["stem"]) for x in filtered})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_count = max(1, int(round(len(groups) * val_ratio))) if len(groups) > 1 else 0
    val_groups = set(groups[:val_count])

    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    n_train = 0
    n_val = 0
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for item in filtered:
            split = "val" if _group_key(item["stem"]) in val_groups else "train"
            if split == "val":
                n_val += 1
            else:
                n_train += 1
            fh.write(json.dumps({**item, "split": split}, ensure_ascii=False) + "\n")

    vocab_payload = {
        "blank_idx": BLANK_IDX,
        "num_classes": len(word2id),
        "id2label": id2label,
        "n_train": n_train,
        "n_val": n_val,
    }
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[v] CSLR 매니페스트 생성 완료: train={n_train:,}, val={n_val:,}, "
        f"vocab={len(word2id):,} -> {manifest_path}"
    )
    return vocab_payload


class SignCSLRModel(nn.Module):
    """시간축 Conv1d(stride 2) + 2-layer BiGRU + CTC 출력 헤드."""

    def __init__(self, input_dim: int = RTMPOSE_INPUT_DIM, num_classes: int = 200, hidden_dim: int = 192):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Linear(hidden_dim * 2, num_classes + 1)  # +1 for CTC blank(0)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        # Conv1d(k=5, s=2, p=2) 출력 길이 공식: floor((L + 2*2 - 5) / 2) + 1 = floor((L - 1) / 2) + 1
        return torch.div(input_lengths - 1, 2, rounding_mode="floor") + 1

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T', 128)
        out_lens = torch.clamp(self.output_lengths(lengths), min=1, max=h.size(1))
        packed = pack_padded_sequence(h, out_lens.cpu(), batch_first=True, enforce_sorted=False)
        gru_out, _ = self.gru(packed)
        unpacked, _ = pad_packed_sequence(gru_out, batch_first=True, total_length=h.size(1))
        logits = self.head(unpacked)  # (B, T', C+1)
        log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T', B, C+1) for CTCLoss
        return log_probs, out_lens


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    lengths: torch.Tensor,
    id2label: Dict[int, str],
    blank: int = BLANK_IDX,
) -> List[List[str]]:
    """(T', B, C+1) log_probs -> 배치별 중복/blank 제거 글로스 시퀀스."""
    preds = torch.argmax(log_probs, dim=-1).permute(1, 0).detach().cpu().tolist()  # (B, T')
    lens = lengths.detach().cpu().tolist()
    decoded_batch: List[List[str]] = []
    for seq, seq_len in zip(preds, lens):
        out: List[str] = []
        prev = None
        for idx in seq[: max(0, int(seq_len))]:
            if idx != blank and idx != prev:
                out.append(id2label.get(int(idx), str(idx)))
            prev = idx
        decoded_batch.append(out)
    return decoded_batch


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """단어 시퀀스 간 Levenshtein 편집 거리."""
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_wer(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> float:
    """전체 단어 수 대비 Word Error Rate(WER)를 계산한다."""
    total_err = 0
    total_ref = 0
    for ref, hyp in zip(refs, hyps):
        total_err += edit_distance(ref, hyp)
        total_ref += len(ref)
    if total_ref == 0:
        return 0.0
    return round(total_err / total_ref, 4)


class CSLRDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, max_frames: int = MAX_FRAMES):
        self.max_frames = max_frames
        self.items: List[dict] = []
        with open(manifest_path, "r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("split") == split and Path(row["npy"]).is_file():
                    self.items.append(row)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        item = self.items[idx]
        seq = np.load(item["npy"], allow_pickle=False).astype(np.float32)
        if seq.ndim != 2 or seq.shape[1] < RTMPOSE_RAW_DIM:
            seq = np.zeros((max(4, len(item["ids"]) * 2), RTMPOSE_RAW_DIM), dtype=np.float32)
        else:
            seq = seq[:, :RTMPOSE_RAW_DIM]
        if len(seq) > self.max_frames:
            idxs = np.linspace(0, len(seq) - 1, num=self.max_frames).astype(np.int64)
            seq = seq[idxs]
        feat = extract_features_with_velocity(seq)
        target = np.asarray(item["ids"], dtype=np.int64)
        return feat, target, list(item["glosses"])


def _collate_cslr(batch):
    feats, targets, glosses = zip(*batch)
    in_lens = torch.tensor([len(f) for f in feats], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    max_t = int(in_lens.max().item())
    dim = feats[0].shape[1]
    padded = torch.zeros((len(feats), max_t, dim), dtype=torch.float32)
    for i, f in enumerate(feats):
        padded[i, : len(f)] = torch.from_numpy(f)
    flat_targets = torch.from_numpy(np.concatenate(targets))
    return padded, in_lens, flat_targets, tgt_lens, list(glosses)


def train_cslr(
    manifest_path: Path = CSLR_MANIFEST_PATH,
    vocab_path: Path = CSLR_VOCAB_PATH,
    model_path: Path = CSLR_MODEL_PATH,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> Dict[str, object]:
    if not manifest_path.exists() or not vocab_path.exists():
        raise FileNotFoundError("먼저 `python src/modules/cslr.py build`로 매니페스트와 어휘집을 생성하세요.")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = int(vocab["num_classes"])
    id2label = {int(k): str(v) for k, v in vocab["id2label"].items()}

    train_ds = CSLRDataset(manifest_path, "train")
    val_ds = CSLRDataset(manifest_path, "val")
    if len(train_ds) == 0:
        raise RuntimeError("학습 가능한 CSLR 샘플이 0개입니다.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_cslr)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_cslr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignCSLRModel(input_dim=RTMPOSE_INPUT_DIM, num_classes=num_classes).to(device)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_wer = float("inf")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for x, in_lens, targets, tgt_lens, _ in train_loader:
            x, in_lens = x.to(device), in_lens.to(device)
            targets, tgt_lens = targets.to(device), tgt_lens.to(device)
            optimizer.zero_grad()
            log_probs, out_lens = model(x, in_lens)
            loss = criterion(log_probs, targets, out_lens.cpu(), tgt_lens.cpu())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(1, steps)
        val_wer = evaluate_cslr_loader(model, val_loader, id2label, device) if len(val_ds) > 0 else avg_loss
        print(f"[Epoch {epoch:02d}/{epochs}] train_loss={avg_loss:.4f} | val_WER={val_wer:.4f}")
        if val_wer <= best_wer:
            best_wer = val_wer
            torch.save(model.state_dict(), model_path)

    print(f"[v] CSLR 학습 완료 ({time.time() - started:.1f}s) | best_val_WER={best_wer:.4f} -> {model_path}")
    return {"best_val_wer": best_wer, "model_path": str(model_path)}


def evaluate_cslr_loader(
    model: SignCSLRModel,
    loader: DataLoader,
    id2label: Dict[int, str],
    device: torch.device,
) -> float:
    model.eval()
    refs: List[List[str]] = []
    hyps: List[List[str]] = []
    with torch.no_grad():
        for x, in_lens, _, _, glosses in loader:
            log_probs, out_lens = model(x.to(device), in_lens.to(device))
            hyps.extend(ctc_greedy_decode(log_probs, out_lens, id2label))
            refs.extend(glosses)
    return compute_wer(refs, hyps)


def eval_cslr(
    manifest_path: Path = CSLR_MANIFEST_PATH,
    vocab_path: Path = CSLR_VOCAB_PATH,
    model_path: Path = CSLR_MODEL_PATH,
    batch_size: int = 16,
) -> float:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id2label = {int(k): str(v) for k, v in vocab["id2label"].items()}
    val_ds = CSLRDataset(manifest_path, "val")
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_cslr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignCSLRModel(input_dim=RTMPOSE_INPUT_DIM, num_classes=int(vocab["num_classes"])).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    wer = evaluate_cslr_loader(model, loader, id2label, device)
    print(f"[v] CSLR 검증 WER: {wer:.4f} (n_val={len(val_ds):,})")
    return wer


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMPose 133점 연속 수어 인식(CTC CSLR)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="real_sen 매니페스트 및 어휘집 생성")
    p_build.add_argument("--npy-dir", type=Path, default=RTMPOSE_KEYPOINTS_DIR)
    p_build.add_argument("--morpheme-root", type=Path, default=DEFAULT_SEN_MORPHEME_DIR)
    p_build.add_argument("--classes", type=int, default=200)
    p_build.add_argument("--min-glosses", type=int, default=2)

    p_train = sub.add_parser("train", help="CTC 모델 학습")
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=1e-3)

    sub.add_parser("eval", help="검증 WER 측정")

    args = parser.parse_args()
    if args.cmd == "build":
        build_cslr_manifest(
            npy_dir=args.npy_dir,
            morpheme_root=args.morpheme_root,
            num_classes=args.classes,
            min_glosses=args.min_glosses,
        )
    elif args.cmd == "train":
        train_cslr(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.cmd == "eval":
        eval_cslr()


if __name__ == "__main__":
    main()
