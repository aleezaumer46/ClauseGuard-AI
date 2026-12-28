"""Fine-tune LegalBERT for extractive QA on the 12 CUAD categories (Section 6.3, 7.3).

Uses:
- Base model: ``nlpaueb/legal-bert-base-uncased``
- Sliding window: ``max_length=512``, ``doc_stride=128``
- Exact SQuAD-v2-style unanswerable handling (CLS/CLS null span)
- No-answer score threshold tuned **exclusively on validation contracts** and
  recorded in ``models/model_metadata.json``.

Note on hardware: Full LegalBERT QA fine-tuning across 510 long contracts is
designed to run on a GPU (Colab/Kaggle or local CUDA). If invoked on CPU
without ``--allow-cpu``, it prints clear instructions and exits cleanly
without fabricating results.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import (
    CUAD_RISK_CATEGORIES,
    MODEL_METADATA_PATH,
    QA_DOC_STRIDE,
    QA_MAX_SEQ_LENGTH,
    SEED,
)
from src.extract import _extract_single_category_qa
from training.keyword_baseline import compute_span_prf

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "models" / "legalbert_qa"
BASE_MODEL_NAME = "nlpaueb/legal-bert-base-uncased"


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _flatten_cuad_examples(path: Path, neg_ratio: int = 2) -> list[dict[str, Any]]:
    """Flatten contract JSONL into QA examples for the 12 exact CUAD categories.

    Downsamples unanswerable windows conservatively during training only when
    ``neg_ratio > 0`` to avoid extreme positive/negative collapse.
    """
    rng = random.Random(SEED)
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ctx = rec["context"]
            for qa in rec["qas"]:
                if qa["category"] not in CUAD_RISK_CATEGORIES:
                    continue
                answers = qa.get("answers", [])
                ex = {
                    "id": qa["id"],
                    "category": qa["category"],
                    "question": qa["question"],
                    "context": ctx,
                    "answers": answers,
                }
                if answers:
                    positives.append(ex)
                else:
                    negatives.append(ex)

    if neg_ratio > 0 and len(negatives) > len(positives) * neg_ratio:
        rng.shuffle(negatives)
        negatives = negatives[: len(positives) * neg_ratio]
    combined = positives + negatives
    rng.shuffle(combined)
    return combined


def _tune_no_answer_threshold(
    val_records: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
) -> tuple[float, float]:
    """Tune SQuAD-v2 no-answer threshold strictly on validation contracts."""
    raw_pairs: list[tuple[float, str, list[str]]] = []
    for rec in val_records:
        ctx = rec["context"]
        for qa in rec["qas"]:
            cat = qa["category"]
            if cat not in CUAD_RISK_CATEGORIES:
                continue
            gold_texts = [a["text"] for a in qa.get("answers", []) if a.get("text")]
            # Run with threshold=-999 to retrieve best raw span + score
            res = _extract_single_category_qa(
                ctx, cat, model, tokenizer, threshold=-999.0
            )
            # Invert sigmoid to recover raw score diff approx
            p = max(1e-6, min(1.0 - 1e-6, res.score))
            score_diff = float(np.log(p / (1.0 - p)))
            span_text = res.span.text if res.span else ""
            raw_pairs.append((score_diff, span_text, gold_texts))

    best_thr = 0.0
    best_f1 = -1.0
    for thr in np.linspace(-3.0, 3.0, 25):
        f1_sum = 0.0
        for score_diff, span_text, gold_texts in raw_pairs:
            pred = span_text if score_diff >= thr else ""
            f1_sum += compute_span_prf(pred, gold_texts)[2]
        avg_f1 = f1_sum / max(len(raw_pairs), 1)
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_thr = float(thr)
    return round(best_thr, 3), round(best_f1, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LegalBERT QA on 12 CUAD categories.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running on CPU (very slow).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    train_path = PROCESSED_DIR / "cuad_train.jsonl"
    val_path = PROCESSED_DIR / "cuad_validation.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Processed CUAD splits missing. Run: python -m training.prepare_data"
        )

    if not torch.cuda.is_available() and not args.allow_cpu:
        print(
            "No CUDA GPU detected on this machine.\n"
            "LegalBERT extractive QA fine-tuning on 510 long contracts with sliding windows "
            "requires a GPU (e.g., Google Colab T4 or Kaggle GPU).\n"
            "To run the GPU script on Colab/Kaggle:\n"
            "  python -m training.train_extraction --epochs 3 --batch-size 8\n"
            "Then copy models/legalbert_qa/ back into this local repository.\n"
            "Exiting cleanly (use --allow-cpu to override)."
        )
        sys.exit(0)

    from datasets import Dataset as HFDataset
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        DefaultDataCollator,
        Trainer,
        TrainingArguments,
    )

    _set_seed(SEED)
    t0 = time.time()
    print(f"=== ClauseGuard Phase 6: Fine-tuning {BASE_MODEL_NAME} QA (12 CUAD categories) ===")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_examples = _flatten_cuad_examples(train_path, neg_ratio=2)
    print(f"Prepared {len(train_examples):,} QA examples from CUAD train split.")

    raw_ds = HFDataset.from_list(train_examples)

    def prepare_features(examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        tokenized = tokenizer(
            examples["question"],
            examples["context"],
            truncation="only_second",
            max_length=QA_MAX_SEQ_LENGTH,
            stride=QA_DOC_STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        sample_mapping = tokenized.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized.pop("offset_mapping")

        start_positions: list[int] = []
        end_positions: list[int] = []
        for i, offsets in enumerate(offset_mapping):
            input_ids = tokenized["input_ids"][i]
            cls_index = input_ids.index(tokenizer.cls_token_id)
            seq_ids = tokenized.sequence_ids(i)
            sample_idx = sample_mapping[i]
            answers = examples["answers"][sample_idx]

            if not answers:
                start_positions.append(cls_index)
                end_positions.append(cls_index)
                continue

            ans_start = int(answers[0]["answer_start"])
            ans_end = ans_start + len(answers[0]["text"])

            token_start = 0
            while seq_ids[token_start] != 1:
                token_start += 1
            token_end = len(input_ids) - 1
            while seq_ids[token_end] != 1:
                token_end -= 1

            if not (offsets[token_start][0] <= ans_start and offsets[token_end][1] >= ans_end):
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                while token_start < len(offsets) and offsets[token_start][0] <= ans_start:
                    token_start += 1
                start_positions.append(token_start - 1)
                while offsets[token_end][1] >= ans_end:
                    token_end -= 1
                end_positions.append(token_end + 1)

        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        return tokenized

    tokenized_train = raw_ds.map(
        prepare_features, batched=True, remove_columns=raw_ds.column_names
    )
    model = AutoModelForQuestionAnswering.from_pretrained(BASE_MODEL_NAME)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        save_strategy="epoch",
        save_total_limit=1,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        data_collator=DefaultDataCollator(),
    )
    trainer.train()
    trainer.save_model(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))

    # Tune no-answer threshold strictly on validation contracts
    val_records = [json.loads(line) for line in val_path.open("r", encoding="utf-8")]
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_thr, best_val_f1 = _tune_no_answer_threshold(val_records, model, tokenizer)

    meta_path = PROJECT_ROOT / MODEL_METADATA_PATH
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    meta["extraction_model"] = {
        "name": f"LegalBERT QA ({BASE_MODEL_NAME})",
        "method": "legalbert_qa",
        "base_model": BASE_MODEL_NAME,
        "path": "models/legalbert_qa",
        "max_length": QA_MAX_SEQ_LENGTH,
        "doc_stride": QA_DOC_STRIDE,
        "no_answer_threshold": best_thr,
        "val_span_f1": best_val_f1,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_seconds": round(time.time() - t0, 1),
        "status": "trained",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Tuned validation no-answer threshold={best_thr} | Val Span F1={best_val_f1:.4f}")
    print(f"Saved LegalBERT QA model -> {OUT_DIR}")


if __name__ == "__main__":
    main()
