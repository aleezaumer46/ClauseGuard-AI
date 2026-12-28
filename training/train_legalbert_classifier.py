"""Deep clause classifier training: LegalBERT (GPU) or documented BiLSTM (CPU).

Follows Section 7.2 strictly:
- When a CUDA GPU is available (e.g., Colab/Kaggle/local GPU), fine-tunes
  ``nlpaueb/legal-bert-base-uncased`` with:
    max_length=512, batch_size=16, learning_rate=2e-5, epochs=5,
    early stopping on validation Macro F1, seed=42.
- When NO GPU is available, automatically substitutes the documented PyTorch
  BiLSTM classifier (unless ``--force-legalbert-cpu`` is passed) and records
  the exact substitution and reason in ``models/model_metadata.json`` so it is
  never silently skipped.

All model selection uses validation Macro F1 only; the locked test split is
never touched here.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classify import _build_bilstm_network, _tokenize_for_bilstm
from src.constants import MODEL_METADATA_PATH, RUBRIC_VERSION, SEED

LEDGAR_DIR = PROJECT_ROOT / "data" / "raw" / "ledgar"
LEGALBERT_OUT_DIR = PROJECT_ROOT / "models" / "legalbert_classifier"
BILSTM_OUT_DIR = PROJECT_ROOT / "models" / "bilstm_classifier"

BASE_MODEL_NAME = "nlpaueb/legal-bert-base-uncased"


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_ledgar_split(path: Path) -> tuple[list[str], list[int]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing LEDGAR split: {path}. Run: python -m training.prepare_data"
        )
    texts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label_id"]))
    return texts, labels


def _update_metadata(key: str, entry: dict[str, Any], val_macro_f1: float, val_acc: float) -> None:
    meta_path = PROJECT_ROOT / MODEL_METADATA_PATH
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    meta[key] = entry
    meta["rubric_version"] = RUBRIC_VERSION
    meta["seed"] = SEED

    current_serving = meta.get("serving_classifier", {})
    if val_macro_f1 > float(current_serving.get("val_macro_f1", -1.0)):
        meta["serving_classifier"] = {
            "type": entry["type"],
            "name": entry["name"],
            "path": entry["path"],
            "val_macro_f1": round(val_macro_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "selected_by": "validation_macro_f1",
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Path A: Documented PyTorch BiLSTM Fallback (CPU-feasible)
# ---------------------------------------------------------------------------
class _TokenDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int = 200):
        self.sequences: list[list[int]] = []
        self.labels = labels
        unk = vocab["<UNK>"]
        for txt in texts:
            toks = _tokenize_for_bilstm(txt)[:max_len]
            ids = [vocab.get(t, unk) for t in toks] or [unk]
            self.sequences.append(ids)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.sequences[idx], self.labels[idx]


def _collate_tokens(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


def train_bilstm(
    label_names: list[str],
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    epochs: int = 8,
    batch_size: int = 256,
    max_vocab: int = 25000,
    max_len: int = 80,
    embed_dim: int = 64,
    hidden_dim: int = 64,
) -> None:
    t0 = time.time()
    torch.set_num_threads(1)  # Avoid OpenMP contention on CPU LSTM
    print("=== ClauseGuard Phase 4: PyTorch BiLSTM Deep Classifier (CPU Fallback) ===", flush=True)
    print("Reason: No CUDA GPU detected locally (Section 7.2 documented fallback).", flush=True)
    print(f"Train={len(train_texts):,}, Val={len(val_texts):,}, Classes={len(label_names)}", flush=True)
    print(f"Config: embed_dim={embed_dim}, hidden_dim={hidden_dim}, max_len={max_len}, batch_size={batch_size}", flush=True)

    # Build vocabulary strictly from training texts
    counter: Counter[str] = Counter()
    for txt in train_texts:
        counter.update(_tokenize_for_bilstm(txt)[:max_len])
    vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for tok, _cnt in counter.most_common(max_vocab - 2):
        vocab[tok] = len(vocab)
    print(f"Vocabulary size: {len(vocab):,} (from train split only)", flush=True)

    train_ds = _TokenDataset(train_texts, train_labels, vocab, max_len=max_len)
    val_ds = _TokenDataset(val_texts, val_labels, vocab, max_len=max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_tokens)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_tokens)

    # Mildly dampened inverse-frequency class weights for imbalance
    counts = np.bincount(np.array(train_labels), minlength=len(label_names)).astype(np.float32)
    weights = np.where(counts > 0, (counts.sum() / (len(label_names) * counts)) ** 0.35, 0.0)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_bilstm_network(len(vocab), len(label_names), embed_dim=embed_dim, hidden_dim=hidden_dim).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    best_macro_f1 = -1.0
    best_acc = 0.0
    best_state: dict[str, Any] | None = None
    patience = 2
    bad_epochs = 0
    history: list[dict[str, float]] = []

    n_batches = len(train_loader)
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        total_loss = 0.0
        for b_idx, (x, lengths, y) in enumerate(train_loader, start=1):
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
            if b_idx % 50 == 0 or b_idx == n_batches:
                print(
                    f"    Epoch {epoch} batch {b_idx}/{n_batches} "
                    f"({time.time() - ep_start:.1f}s, loss={loss.item():.4f})",
                    flush=True,
                )
        avg_loss = total_loss / len(train_ds)

        model.eval()
        preds: list[int] = []
        with torch.no_grad():
            for x, lengths, _y in val_loader:
                logits = model(x.to(device), lengths.to(device))
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
        val_acc = float(accuracy_score(val_labels, preds))
        val_macro = float(f1_score(val_labels, preds, average="macro", zero_division=0))
        ep_time = time.time() - ep_start
        print(
            f"  Epoch {epoch}/{epochs} ({ep_time:.1f}s) | loss={avg_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro:.4f}",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_macro, 4),
            }
        )
        if val_macro > best_macro_f1:
            best_macro_f1 = val_macro
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch} (no val Macro F1 improvement for {patience} epochs).")
                break

    assert best_state is not None
    BILSTM_OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, BILSTM_OUT_DIR / "bilstm_model.pt")
    with (BILSTM_OUT_DIR / "vocab.pkl").open("wb") as f:
        pickle.dump(vocab, f)
    (BILSTM_OUT_DIR / "label_names.json").write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    (BILSTM_OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "embed_dim": embed_dim,
                "hidden_dim": hidden_dim,
                "max_len": max_len,
                "max_vocab": len(vocab),
                "seed": SEED,
                "substitution_reason": "No CUDA GPU available on local machine (Section 7.2 fallback).",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.time() - t0
    _update_metadata(
        key="deep_classifier",
        entry={
            "name": "PyTorch BiLSTM (CPU fallback)",
            "type": "bilstm",
            "path": "models/bilstm_classifier",
            "substitution_reason": (
                "No CUDA GPU detected locally; per Section 7.2, a documented PyTorch "
                "BiLSTM classifier was trained in place of LegalBERT fine-tuning. "
                "Run this script on a GPU (Colab/Kaggle) to fine-tune nlpaueb/legal-bert-base-uncased."
            ),
            "val_accuracy": round(best_acc, 4),
            "val_macro_f1": round(best_macro_f1, 4),
            "epochs_run": len(history),
            "history": history,
            "training_date": datetime.now(timezone.utc).isoformat(),
            "training_seconds": round(elapsed, 1),
            "split_sizes": {"train": len(train_texts), "validation": len(val_texts)},
        },
        val_macro_f1=best_macro_f1,
        val_acc=best_acc,
    )
    print(f"\nBest Val Accuracy={best_acc:.4f} | Best Val Macro F1={best_macro_f1:.4f}")
    print(f"Saved BiLSTM artifacts -> {BILSTM_OUT_DIR}")
    print(f"Total training time: {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Path B: LegalBERT Sequence Classifier Fine-Tuning (GPU / Colab / Kaggle)
# ---------------------------------------------------------------------------
def train_legalbert(
    label_names: list[str],
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
) -> None:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    t0 = time.time()
    print(f"=== ClauseGuard Phase 4: Fine-tuning {BASE_MODEL_NAME} ===")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    class _HFDataset(Dataset):
        def __init__(self, texts: list[str], labels: list[int]) -> None:
            self.texts = texts
            self.labels = labels

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                max_length=512,
                padding="max_length",
            )
            enc["labels"] = self.labels[idx]
            return {k: torch.tensor(v) for k, v in enc.items()}

    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }

    LEGALBERT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(LEGALBERT_OUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_HFDataset(train_texts, train_labels),
        eval_dataset=_HFDataset(val_texts, val_labels),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    eval_res = trainer.evaluate()

    trainer.save_model(str(LEGALBERT_OUT_DIR))
    tokenizer.save_pretrained(str(LEGALBERT_OUT_DIR))
    (LEGALBERT_OUT_DIR / "label_names.json").write_text(
        json.dumps(label_names, indent=2), encoding="utf-8"
    )

    elapsed = time.time() - t0
    val_macro = float(eval_res["eval_macro_f1"])
    val_acc = float(eval_res["eval_accuracy"])
    _update_metadata(
        key="deep_classifier",
        entry={
            "name": f"LegalBERT ({BASE_MODEL_NAME})",
            "type": "legalbert",
            "base_model": BASE_MODEL_NAME,
            "path": "models/legalbert_classifier",
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro, 4),
            "training_date": datetime.now(timezone.utc).isoformat(),
            "training_seconds": round(elapsed, 1),
            "split_sizes": {"train": len(train_texts), "validation": len(val_texts)},
        },
        val_macro_f1=val_macro,
        val_acc=val_acc,
    )
    print(f"\nBest Val Accuracy={val_acc:.4f} | Best Val Macro F1={val_macro:.4f}")
    print(f"Saved LegalBERT classifier -> {LEGALBERT_OUT_DIR}")
    print(f"Total training time: {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deep LEDGAR clause classifier.")
    parser.add_argument(
        "--fallback-bilstm",
        action="store_true",
        help="Train documented PyTorch BiLSTM CPU fallback instead of LegalBERT.",
    )
    parser.add_argument(
        "--force-legalbert-cpu",
        action="store_true",
        help="Force LegalBERT fine-tuning even without CUDA GPU (very slow).",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Epochs for BiLSTM fallback.")
    args = parser.parse_args()

    _set_seed(SEED)
    meta_file = LEDGAR_DIR / "ledgar_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(
            "LEDGAR metadata missing. Run: python -m training.prepare_data"
        )
    ledgar_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    label_names: list[str] = ledgar_meta["label_names"]
    train_texts, train_labels = _load_ledgar_split(LEDGAR_DIR / "train.jsonl")
    val_texts, val_labels = _load_ledgar_split(LEDGAR_DIR / "validation.jsonl")

    has_gpu = torch.cuda.is_available()
    if args.fallback_bilstm or (not has_gpu and not args.force_legalbert_cpu):
        train_bilstm(
            label_names,
            train_texts,
            train_labels,
            val_texts,
            val_labels,
            epochs=args.epochs,
        )
    else:
        train_legalbert(label_names, train_texts, train_labels, val_texts, val_labels)


if __name__ == "__main__":
    main()
