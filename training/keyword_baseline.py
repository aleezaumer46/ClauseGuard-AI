"""Evaluate the keyword/regex retrieval baseline on CUAD validation contracts.

Provides exact SQuAD-style span P/R/F1, Exact Match, and no-answer accuracy on
the **validation split** only (locked test split is evaluated exclusively in
``training/evaluate.py``). Records the keyword baseline entry inside
``models/model_metadata.json``.
"""

from __future__ import annotations

import json
import re
import string
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import CUAD_RISK_CATEGORIES, MODEL_METADATA_PATH
from src.extract import KEYWORD_DEFAULT_THRESHOLD, extract_with_keyword_baseline

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def normalize_answer(s: str) -> str:
    """Standard SQuAD token normalization for span P/R/F1 & Exact Match."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_span_prf(prediction: str, gold_answers: list[str]) -> tuple[float, float, float, float]:
    """Return best ``(precision, recall, f1, exact_match)`` across gold spans."""
    pred_toks = normalize_answer(prediction).split()
    if not gold_answers:
        if not pred_toks:
            return 1.0, 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0, 0.0

    best = (0.0, 0.0, 0.0, 0.0)
    for gold in gold_answers:
        gold_toks = normalize_answer(gold).split()
        em = 1.0 if normalize_answer(prediction) == normalize_answer(gold) else 0.0
        if not pred_toks or not gold_toks:
            score = (1.0, 1.0, 1.0, em) if pred_toks == gold_toks else (0.0, 0.0, 0.0, em)
        else:
            common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
            if common == 0:
                score = (0.0, 0.0, 0.0, em)
            else:
                p = common / len(pred_toks)
                r = common / len(gold_toks)
                f1 = 2 * p * r / (p + r)
                score = (p, r, f1, em)
        if score[2] > best[2] or (score[2] == best[2] and score[3] > best[3]):
            best = score
    return best


def evaluate_keyword_on_split(
    records: list[dict[str, Any]],
    threshold: float = KEYWORD_DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Run keyword baseline extraction across CUAD records and return metrics."""
    per_cat_totals: dict[str, dict[str, float]] = {
        cat: {
            "p_sum": 0.0,
            "r_sum": 0.0,
            "f1_sum": 0.0,
            "em_sum": 0.0,
            "no_ans_correct": 0.0,
            "no_ans_total": 0.0,
            "count": 0.0,
            "support_answerable": 0.0,
        }
        for cat in CUAD_RISK_CATEGORIES
    }
    errors: list[dict[str, Any]] = []

    for rec in records:
        context = rec["context"]
        preds = {r.category: r for r in extract_with_keyword_baseline(context, threshold=threshold)}
        for qa in rec["qas"]:
            cat = qa["category"]
            if cat not in per_cat_totals:
                continue
            gold_texts = [a["text"] for a in qa.get("answers", []) if a.get("text")]
            pred = preds[cat]
            pred_text = pred.span.text if (pred.found and pred.span) else ""

            stats = per_cat_totals[cat]
            stats["count"] += 1
            if gold_texts:
                stats["support_answerable"] += 1
            else:
                stats["no_ans_total"] += 1
                if not pred.found:
                    stats["no_ans_correct"] += 1

            p, r, f1, em = compute_span_prf(pred_text, gold_texts)
            stats["p_sum"] += p
            stats["r_sum"] += r
            stats["f1_sum"] += f1
            stats["em_sum"] += em

            # Collect representative real errors
            if len(errors) < 30 and (f1 < 0.5 or (bool(gold_texts) != pred.found)):
                err_type = (
                    "missed_span"
                    if gold_texts and not pred.found
                    else "false_find"
                    if not gold_texts and pred.found
                    else "wrong_boundary"
                )
                errors.append(
                    {
                        "contract_id": rec["contract_id"],
                        "category": cat,
                        "error_type": err_type,
                        "gold_snippet": gold_texts[0][:180] if gold_texts else "(unanswerable)",
                        "pred_snippet": pred_text[:180] if pred_text else "(no answer)",
                        "span_f1": round(f1, 3),
                        "score": round(pred.score, 3),
                    }
                )

    per_category: dict[str, dict[str, Any]] = {}
    tot_p = tot_r = tot_f1 = tot_em = tot_n = 0.0
    tot_na_c = tot_na_t = 0.0
    annotated_categories = 0
    for cat, s in per_cat_totals.items():
        if s["count"] == 0:
            # Explicitly mark categories absent from CUAD v1 official 41-label schema
            per_category[cat] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "exact_match": None,
                "no_answer_accuracy": None,
                "support_total": 0,
                "support_answerable": 0,
                "support_unanswerable": 0,
                "note": "Not present in CUAD v1 official 41-label schema (verified during audit); excluded from gold mean.",
            }
            continue
        annotated_categories += 1
        n = s["count"]
        na_t = s["no_ans_total"]
        per_category[cat] = {
            "precision": round(s["p_sum"] / n, 4),
            "recall": round(s["r_sum"] / n, 4),
            "f1": round(s["f1_sum"] / n, 4),
            "exact_match": round(s["em_sum"] / n, 4),
            "no_answer_accuracy": round(s["no_ans_correct"] / na_t, 4) if na_t > 0 else 1.0,
            "support_total": int(s["count"]),
            "support_answerable": int(s["support_answerable"]),
            "support_unanswerable": int(na_t),
        }
        tot_p += s["p_sum"]
        tot_r += s["r_sum"]
        tot_f1 += s["f1_sum"]
        tot_em += s["em_sum"]
        tot_n += s["count"]
        tot_na_c += s["no_ans_correct"]
        tot_na_t += na_t

    denom = max(tot_n, 1.0)
    overall = {
        "span_precision": round(tot_p / denom, 4),
        "span_recall": round(tot_r / denom, 4),
        "span_f1": round(tot_f1 / denom, 4),
        "exact_match": round(tot_em / denom, 4),
        "no_answer_accuracy": round(tot_na_c / tot_na_t, 4) if tot_na_t > 0 else 1.0,
        "total_questions": int(tot_n),
        "categories_evaluated": annotated_categories,
    }
    return {"overall": overall, "per_category": per_category, "sample_errors": errors}


def main() -> None:
    t0 = time.time()
    print("=== ClauseGuard Phase 5: Keyword/Regex Extraction Baseline (Validation) ===")
    val_path = PROCESSED_DIR / "cuad_validation.jsonl"
    if not val_path.exists():
        raise FileNotFoundError(
            f"Missing CUAD validation split: {val_path}. Run: python -m training.prepare_data"
        )
    records = [json.loads(line) for line in val_path.open("r", encoding="utf-8")]
    print(f"Loaded {len(records)} CUAD validation contracts.")

    res = evaluate_keyword_on_split(records, threshold=KEYWORD_DEFAULT_THRESHOLD)
    ov = res["overall"]
    print(
        f"Validation Overall | Span P={ov['span_precision']:.4f} | "
        f"R={ov['span_recall']:.4f} | F1={ov['span_f1']:.4f} | "
        f"EM={ov['exact_match']:.4f} | No-Answer Acc={ov['no_answer_accuracy']:.4f}"
    )

    meta_path = PROJECT_ROOT / MODEL_METADATA_PATH
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    meta["keyword_extraction_baseline"] = {
        "name": "Keyword/Regex Retrieval Baseline",
        "method": "keyword_baseline",
        "keyword_threshold": KEYWORD_DEFAULT_THRESHOLD,
        "val_metrics": ov,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    if "extraction_model" not in meta:
        meta["extraction_model"] = {
            "name": "Keyword/Regex Retrieval Baseline (LegalBERT QA not trained yet)",
            "method": "keyword_baseline",
            "path": "models/legalbert_qa",
            "no_answer_threshold": KEYWORD_DEFAULT_THRESHOLD,
            "keyword_threshold": KEYWORD_DEFAULT_THRESHOLD,
            "status": "legalbert_qa_not_trained_yet",
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Updated metadata -> {meta_path}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
