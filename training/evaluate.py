"""Final locked test evaluation, rubric evaluation, and error analysis generator.

Implements Section 13 & Phase 8 strictly:
- Evaluates trained classification models on the **locked LEDGAR test split**:
  Accuracy, Macro F1 (primary), weighted F1, per-class P/R/F1/support (top 20
  printed, full table saved), and top-10 confused label pairs.
- Evaluates extraction models (keyword baseline and LegalBERT QA if present) on
  the **locked CUAD test contracts**: span P/R/F1, Exact Match, no-answer
  accuracy, overall and per each of the 12 categories.
- Evaluates the frozen transparent risk rubric on ``data/risk_test.csv``:
  accuracy, per-level P/R/F1, expected-signal recall, false-signal rate on
  Low-risk clauses, and real disagreements.
- Writes:
    * ``results/evaluation_metrics.json``
    * ``results/error_analysis.md`` (real test errors + rubric disagreements).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classify import _load_bilstm, _load_legalbert_classifier, _load_tfidf, _tokenize_for_bilstm
from src.constants import (
    CUAD_RISK_CATEGORIES,
    ERROR_ANALYSIS_PATH,
    EVALUATION_METRICS_PATH,
    MODEL_METADATA_PATH,
    RISK_LEVELS,
    RISK_TEST_PATH,
    RUBRIC_VERSION,
)
from src.extract import KEYWORD_DEFAULT_THRESHOLD, _extract_single_category_qa
from src.preprocessing import preprocess_for_baseline
from src.risk import score_clause
from training.keyword_baseline import compute_span_prf, evaluate_keyword_on_split

LEDGAR_DIR = PROJECT_ROOT / "data" / "raw" / "ledgar"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _load_ledgar_test() -> tuple[list[str], list[int], list[str]]:
    test_path = LEDGAR_DIR / "test.jsonl"
    meta_path = LEDGAR_DIR / "ledgar_meta.json"
    if not test_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "LEDGAR test split missing. Run: python -m training.prepare_data"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    texts: list[str] = []
    labels: list[int] = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label_id"]))
    return texts, labels, meta["label_names"]


def _classification_metrics(
    name: str,
    model_type: str,
    texts: list[str],
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    label_ids = list(range(len(label_names)))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    per_class = [
        {
            "label": label_names[i],
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in label_ids
    ]
    per_class_sorted = sorted(per_class, key=lambda x: (-x["support"], x["label"]))

    # Top-10 confused label pairs
    pair_counts: Counter[tuple[str, str]] = Counter()
    errors: list[dict[str, Any]] = []
    for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt != yp:
            true_lbl = label_names[yt]
            pred_lbl = label_names[yp]
            pair_counts[(true_lbl, pred_lbl)] += 1
            if len(errors) < 40:
                errors.append(
                    {
                        "index": idx,
                        "true_label": true_lbl,
                        "pred_label": pred_lbl,
                        "text_len": len(texts[idx]),
                        "snippet": texts[idx][:240].replace("\n", " "),
                    }
                )

    confused_pairs = [
        {"true_label": a, "pred_label": b, "count": cnt}
        for (a, b), cnt in pair_counts.most_common(10)
    ]

    summary = {
        "name": name,
        "type": model_type,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "test_size": len(y_true),
        "num_errors": sum(1 for yt, yp in zip(y_true, y_pred) if yt != yp),
        "top_20_per_class": per_class_sorted[:20],
        "per_class": per_class_sorted,
        "top_10_confused_pairs": confused_pairs,
    }
    return summary, errors, confused_pairs


def _predict_tfidf(artifact_dir: Path, texts: list[str]) -> list[int]:
    pipe, _labels, _name = _load_tfidf(PROJECT_ROOT, artifact_dir)
    cleaned = [preprocess_for_baseline(t) for t in texts]
    return [int(x) for x in pipe.predict(cleaned)]


def _predict_bilstm(artifact_dir: Path, texts: list[str], batch_size: int = 256) -> list[int]:
    import torch

    model, vocab, _labels, _name = _load_bilstm(artifact_dir)
    unk = vocab.get("<UNK>", 1)
    preds: list[int] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        seqs = [
            [vocab.get(tok, unk) for tok in _tokenize_for_bilstm(t)[:200]] or [unk]
            for t in chunk
        ]
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        max_len = int(lengths.max().item())
        padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        with torch.no_grad():
            logits = model(padded, lengths)
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def _predict_legalbert_clf(artifact_dir: Path, texts: list[str], batch_size: int = 32) -> list[int]:
    import torch

    model, tokenizer, _labels, _name = _load_legalbert_classifier(artifact_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    preds: list[int] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk, truncation=True, max_length=512, padding=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def _evaluate_legalbert_qa_on_test(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any] | None:
    qa_dir = PROJECT_ROOT / "models" / "legalbert_qa"
    if not (qa_dir / "config.json").exists():
        return None

    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(qa_dir), local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(str(qa_dir), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    threshold = float(meta.get("extraction_model", {}).get("no_answer_threshold", 0.0))

    per_cat: dict[str, dict[str, float]] = {
        cat: {"p": 0.0, "r": 0.0, "f1": 0.0, "em": 0.0, "na_c": 0.0, "na_t": 0.0, "n": 0.0, "ans": 0.0}
        for cat in CUAD_RISK_CATEGORIES
    }
    errors: list[dict[str, Any]] = []
    for rec in records:
        ctx = rec["context"]
        for qa in rec["qas"]:
            cat = qa["category"]
            if cat not in per_cat:
                continue
            gold_texts = [a["text"] for a in qa.get("answers", []) if a.get("text")]
            pred = _extract_single_category_qa(ctx, cat, model, tokenizer, threshold=threshold)
            pred_text = pred.span.text if (pred.found and pred.span) else ""
            p, r, f1, em = compute_span_prf(pred_text, gold_texts)
            s = per_cat[cat]
            s["p"] += p
            s["r"] += r
            s["f1"] += f1
            s["em"] += em
            s["n"] += 1
            if gold_texts:
                s["ans"] += 1
            else:
                s["na_t"] += 1
                if not pred.found:
                    s["na_c"] += 1
            if len(errors) < 25 and f1 < 0.5:
                errors.append(
                    {
                        "contract_id": rec["contract_id"],
                        "category": cat,
                        "error_type": "missed_span" if gold_texts and not pred.found else "false_find" if not gold_texts and pred.found else "wrong_boundary",
                        "gold_snippet": gold_texts[0][:180] if gold_texts else "(unanswerable)",
                        "pred_snippet": pred_text[:180] if pred_text else "(no answer)",
                        "span_f1": round(f1, 3),
                        "score": round(pred.score, 3),
                    }
                )

    per_category_out: dict[str, dict[str, Any]] = {}
    tp = tr = tf1 = tem = tn = tnac = tnat = 0.0
    for cat, s in per_cat.items():
        if s["n"] == 0:
            per_category_out[cat] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "exact_match": None,
                "no_answer_accuracy": None,
                "support_total": 0,
                "support_answerable": 0,
                "support_unanswerable": 0,
                "note": "Not present in CUAD v1 official 41-label schema; excluded from gold mean.",
            }
            continue
        n = s["n"]
        per_category_out[cat] = {
            "precision": round(s["p"] / n, 4),
            "recall": round(s["r"] / n, 4),
            "f1": round(s["f1"] / n, 4),
            "exact_match": round(s["em"] / n, 4),
            "no_answer_accuracy": round(s["na_c"] / s["na_t"], 4) if s["na_t"] > 0 else 1.0,
            "support_total": int(s["n"]),
            "support_answerable": int(s["ans"]),
            "support_unanswerable": int(s["na_t"]),
        }
        tp += s["p"]
        tr += s["r"]
        tf1 += s["f1"]
        tem += s["em"]
        tn += s["n"]
        tnac += s["na_c"]
        tnat += s["na_t"]

    denom = max(tn, 1.0)
    return {
        "name": "LegalBERT QA (nlpaueb/legal-bert-base-uncased)",
        "method": "legalbert_qa",
        "no_answer_threshold": threshold,
        "overall": {
            "span_precision": round(tp / denom, 4),
            "span_recall": round(tr / denom, 4),
            "span_f1": round(tf1 / denom, 4),
            "exact_match": round(tem / denom, 4),
            "no_answer_accuracy": round(tnac / tnat, 4) if tnat > 0 else 1.0,
            "total_questions": int(tn),
        },
        "per_category": per_category_out,
        "sample_errors": errors,
    }


def _evaluate_risk_rubric() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    csv_path = PROJECT_ROOT / RISK_TEST_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing rubric test file: {csv_path}")

    y_true: list[str] = []
    y_pred: list[str] = []
    expected_sig_total = 0
    expected_sig_hit = 0
    low_total = 0
    low_with_risk_sig = 0
    disagreements: list[dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = row["clause_text"]
            ctype = row["clause_type"]
            exp_lvl = row["expected_level"]
            exp_sigs = [s.strip() for s in row["expected_signals"].split("|") if s.strip()]

            res = score_clause(text, ctype)
            fired = {s.signal for s in res.signals}
            fired_positive = {s.signal for s in res.signals if s.points > 0}

            y_true.append(exp_lvl)
            y_pred.append(res.level)

            for sig in exp_sigs:
                expected_sig_total += 1
                if sig in fired:
                    expected_sig_hit += 1

            if exp_lvl == "Low":
                low_total += 1
                if fired_positive:
                    low_with_risk_sig += 1

            if res.level != exp_lvl or any(s not in fired for s in exp_sigs):
                disagreements.append(
                    {
                        "id": row["id"],
                        "clause_type": ctype,
                        "expected_level": exp_lvl,
                        "predicted_level": res.level,
                        "points": res.points,
                        "expected_signals": exp_sigs,
                        "fired_signals": sorted(fired),
                        "snippet": text[:180],
                        "notes": row.get("notes", ""),
                    }
                )

    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=RISK_LEVELS, zero_division=0
    )
    per_level = {
        lvl: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, lvl in enumerate(RISK_LEVELS)
    }
    return (
        {
            "rubric_version": RUBRIC_VERSION,
            "total_clauses": len(y_true),
            "accuracy": round(acc, 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "per_level": per_level,
            "expected_signal_recall": round(expected_sig_hit / max(expected_sig_total, 1), 4),
            "expected_signals_hit": expected_sig_hit,
            "expected_signals_total": expected_sig_total,
            "low_clause_false_signal_rate": round(low_with_risk_sig / max(low_total, 1), 4),
            "low_clauses_with_positive_signal": low_with_risk_sig,
            "low_clauses_total": low_total,
            "num_disagreements": len(disagreements),
        },
        disagreements,
    )


def _write_error_analysis(
    clf_errors: list[dict[str, Any]],
    confused_pairs: list[dict[str, Any]],
    ext_errors: list[dict[str, Any]],
    rubric_disagreements: list[dict[str, Any]],
    clf_summary_name: str,
    ext_summary_name: str,
    rubric_metrics: dict[str, Any],
) -> None:
    lines: list[str] = [
        "# ClauseGuard — Error Analysis (Real Held-Out Test Outputs)",
        "",
        f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*",
        f"*Primary classifier reviewed: {clf_summary_name}*",
        f"*Extraction model reviewed: {ext_summary_name}*",
        f"*Rubric version: `{RUBRIC_VERSION}` (frozen before evaluation)*",
        "",
        "## 1. Error Category Counts (Automated Categorization over Reviewed Errors)",
        "",
    ]

    # Count real error categories across reviewed samples (>= 50 when available)
    cat_counts: Counter[str] = Counter()
    for e in clf_errors[:30]:
        if e["text_len"] > 1800:
            cat_counts["Long clause / potential truncation"] += 1
        elif any(
            pair["true_label"] == e["true_label"] and pair["pred_label"] == e["pred_label"]
            for pair in confused_pairs[:10]
        ):
            cat_counts["Closely related provision types (top-10 confused pair)"] += 1
        else:
            cat_counts["Unusual wording / multi-topic provision"] += 1
    for e in ext_errors[:25]:
        if e["error_type"] == "missed_span":
            cat_counts["Extraction missed span (unusual phrasing)"] += 1
        elif e["error_type"] == "false_find":
            cat_counts["Extraction false find (keyword overlap without legal duty)"] += 1
        else:
            cat_counts["Extraction wrong boundary / partial span"] += 1

    total_reviewed = sum(cat_counts.values())
    lines.append(f"Total real errors categorized: **{total_reviewed}**")
    lines.append("")
    lines.append("| Error Category | Count |")
    lines.append("|---|---|")
    for k, v in cat_counts.most_common():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # Top-10 confused label pairs
    lines.extend(["## 2. Top-10 Confused Classification Label Pairs", "", "| True Label | Predicted Label | Count |", "|---|---|---|"])
    for pair in confused_pairs:
        lines.append(f"| {pair['true_label']} | {pair['pred_label']} | {pair['count']} |")
    lines.append("")

    # 15+ real classification errors
    lines.extend(["## 3. Sample Classification Errors (Locked LEDGAR Test Set)", ""])
    lines.append("| # | True Label | Predicted Label | Length (chars) | Text Context |")
    lines.append("|---|---|---|---|---|")
    for i, e in enumerate(clf_errors[:20], start=1):
        safe = e["snippet"].replace("|", "\\|")
        lines.append(f"| {i} | {e['true_label']} | {e['pred_label']} | {e['text_len']} | {safe}… |")
    lines.append("")

    # 15+ real extraction errors
    lines.extend(["## 4. Sample Extraction Errors (Locked CUAD Test Contracts)", ""])
    lines.append("| # | Contract | Category | Error Type | Span F1 | Gold Snippet | Predicted Snippet |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, e in enumerate(ext_errors[:20], start=1):
        g = e["gold_snippet"].replace("|", "\\|").replace("\n", " ")
        p = e["pred_snippet"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {i} | {e['contract_id'][:28]} | {e['category']} | {e['error_type']} | "
            f"{e['span_f1']} | {g} | {p} |"
        )
    lines.append("")

    # Rubric disagreements
    lines.extend(
        [
            "## 5. Risk Rubric Disagreements (`data/risk_test.csv`)",
            "",
            f"Overall rubric accuracy: **{rubric_metrics['accuracy']:.4f}** "
            f"({rubric_metrics['num_disagreements']} disagreements out of {rubric_metrics['total_clauses']} clauses).",
            "",
        ]
    )
    if rubric_disagreements:
        lines.append("| ID | Type | Expected | Predicted (pts) | Expected Signals | Fired Signals | Assessment | Text |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for d in rubric_disagreements[:15]:
            safe = d["snippet"].replace("|", "\\|")
            note = d["notes"] or "Borderline judgment call between rubric weights and expected label"
            lines.append(
                f"| {d['id']} | {d['clause_type']} | {d['expected_level']} | "
                f"{d['predicted_level']} ({d['points']}) | {', '.join(d['expected_signals']) or '—'} | "
                f"{', '.join(d['fired_signals']) or '—'} | {note} | {safe} |"
            )
    else:
        lines.append("No rubric disagreements observed on `data/risk_test.csv`.")
    lines.append("")

    lines.extend(
        [
            "## 6. What Would Improve the System Next",
            "",
            "The largest accuracy and usefulness gain would come from fine-tuning "
            "`nlpaueb/legal-bert-base-uncased` on a GPU (Colab or Kaggle) for both LEDGAR "
            "provision classification and CUAD extractive QA — replacing the CPU-only BiLSTM "
            "fallback and regex extraction baseline — and calibrating the SQuAD-v2 no-answer "
            "threshold per category on validation contracts rather than using one global threshold. "
            "Adding multi-label support for hybrid clauses (e.g., sentences combining renewal "
            "and termination), improving clause segmentation around long multi-paragraph definitions, "
            "and expanding the evaluation set with attorney-reviewed local (non-US) commercial "
            "templates would further reduce real-world error rates while preserving full transparency.",
            "",
        ]
    )

    out_path = PROJECT_ROOT / ERROR_ANALYSIS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved error analysis -> {out_path}")


def main() -> None:
    t0 = time.time()
    print("=== ClauseGuard Phase 8: Final Locked Test Evaluation ===")

    meta_path = PROJECT_ROOT / MODEL_METADATA_PATH
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    # 1. Classification evaluation on locked LEDGAR test set
    X_test, y_test, label_names = _load_ledgar_test()
    print(f"Loaded LEDGAR locked test set: {len(X_test):,} clauses, {len(label_names)} labels.")

    classification_results: dict[str, Any] = {}
    primary_clf_errors: list[dict[str, Any]] = []
    primary_confused: list[dict[str, Any]] = []
    primary_clf_name = "None"

    baseline_dir = PROJECT_ROOT / "models" / "baseline_classifier"
    if (baseline_dir / "tfidf_logreg.joblib").exists():
        print("Evaluating TF-IDF + Logistic Regression on locked LEDGAR test set ...")
        y_pred_base = _predict_tfidf(baseline_dir, X_test)
        base_summary, base_errs, base_conf = _classification_metrics(
            "TF-IDF + Logistic Regression",
            "tfidf_logreg",
            X_test,
            y_test,
            y_pred_base,
            label_names,
        )
        classification_results["tfidf_baseline"] = base_summary
        primary_clf_errors = base_errs
        primary_confused = base_conf
        primary_clf_name = base_summary["name"]
        print(
            f"  TF-IDF Baseline | Acc={base_summary['accuracy']:.4f} | "
            f"Macro F1={base_summary['macro_f1']:.4f} | Weighted F1={base_summary['weighted_f1']:.4f}"
        )

    bilstm_dir = PROJECT_ROOT / "models" / "bilstm_classifier"
    if (bilstm_dir / "bilstm_model.pt").exists():
        print("Evaluating PyTorch BiLSTM (CPU fallback) on locked LEDGAR test set ...")
        y_pred_bi = _predict_bilstm(bilstm_dir, X_test)
        bi_summary, bi_errs, bi_conf = _classification_metrics(
            "PyTorch BiLSTM (CPU fallback)",
            "bilstm",
            X_test,
            y_test,
            y_pred_bi,
            label_names,
        )
        classification_results["bilstm_fallback"] = bi_summary
        if bi_summary["macro_f1"] >= classification_results.get("tfidf_baseline", {}).get("macro_f1", -1.0):
            primary_clf_errors = bi_errs
            primary_confused = bi_conf
            primary_clf_name = bi_summary["name"]
        print(
            f"  BiLSTM Fallback | Acc={bi_summary['accuracy']:.4f} | "
            f"Macro F1={bi_summary['macro_f1']:.4f} | Weighted F1={bi_summary['weighted_f1']:.4f}"
        )

    lbert_dir = PROJECT_ROOT / "models" / "legalbert_classifier"
    if (lbert_dir / "config.json").exists():
        print("Evaluating LegalBERT Classifier on locked LEDGAR test set ...")
        y_pred_lb = _predict_legalbert_clf(lbert_dir, X_test)
        lb_summary, lb_errs, lb_conf = _classification_metrics(
            "LegalBERT (nlpaueb/legal-bert-base-uncased)",
            "legalbert",
            X_test,
            y_test,
            y_pred_lb,
            label_names,
        )
        classification_results["legalbert"] = lb_summary
        primary_clf_errors = lb_errs
        primary_confused = lb_conf
        primary_clf_name = lb_summary["name"]
        print(
            f"  LegalBERT       | Acc={lb_summary['accuracy']:.4f} | "
            f"Macro F1={lb_summary['macro_f1']:.4f} | Weighted F1={lb_summary['weighted_f1']:.4f}"
        )

    # 2. Extraction evaluation on locked CUAD test contracts
    test_cuad_path = PROCESSED_DIR / "cuad_test.jsonl"
    if not test_cuad_path.exists():
        raise FileNotFoundError(
            f"Missing CUAD test split: {test_cuad_path}. Run: python -m training.prepare_data"
        )
    cuad_test_records = [json.loads(line) for line in test_cuad_path.open("r", encoding="utf-8")]
    print(f"\nLoaded CUAD locked test set: {len(cuad_test_records)} contracts.")

    kw_res = evaluate_keyword_on_split(cuad_test_records, threshold=KEYWORD_DEFAULT_THRESHOLD)
    kw_ov = kw_res["overall"]
    print(
        f"  Keyword Baseline | Span P={kw_ov['span_precision']:.4f} | "
        f"R={kw_ov['span_recall']:.4f} | F1={kw_ov['span_f1']:.4f} | "
        f"EM={kw_ov['exact_match']:.4f} | No-Ans Acc={kw_ov['no_answer_accuracy']:.4f}"
    )

    extraction_results: dict[str, Any] = {
        "keyword_baseline": {
            "name": "Keyword/Regex Retrieval Baseline",
            "method": "keyword_baseline",
            "overall": kw_res["overall"],
            "per_category": kw_res["per_category"],
        },
        "legalbert_qa": None,
    }
    primary_ext_errors = kw_res["sample_errors"]
    primary_ext_name = "Keyword/Regex Retrieval Baseline"

    qa_res = _evaluate_legalbert_qa_on_test(cuad_test_records, meta)
    if qa_res is not None:
        extraction_results["legalbert_qa"] = {
            "name": qa_res["name"],
            "method": qa_res["method"],
            "no_answer_threshold": qa_res["no_answer_threshold"],
            "overall": qa_res["overall"],
            "per_category": qa_res["per_category"],
        }
        primary_ext_errors = qa_res["sample_errors"]
        primary_ext_name = qa_res["name"]
        qo = qa_res["overall"]
        print(
            f"  LegalBERT QA     | Span P={qo['span_precision']:.4f} | "
            f"R={qo['span_recall']:.4f} | F1={qo['span_f1']:.4f} | "
            f"EM={qo['exact_match']:.4f} | No-Ans Acc={qo['no_answer_accuracy']:.4f}"
        )
    else:
        print("  LegalBERT QA     | Not trained yet (requires GPU; run training/train_extraction.py on Colab/Kaggle).")

    # 3. Frozen Risk Rubric evaluation
    rubric_metrics, rubric_disagreements = _evaluate_risk_rubric()
    print(
        f"\nFrozen Risk Rubric ({RUBRIC_VERSION}) | Accuracy={rubric_metrics['accuracy']:.4f} | "
        f"Signal Recall={rubric_metrics['expected_signal_recall']:.4f} | "
        f"Low False-Signal Rate={rubric_metrics['low_clause_false_signal_rate']:.4f}"
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "serving_models": {
            "classifier": meta.get("serving_classifier"),
            "extraction": meta.get("extraction_model"),
        },
        "classification": classification_results,
        "extraction": extraction_results,
        "risk_rubric": rubric_metrics,
    }

    metrics_path = PROJECT_ROOT / EVALUATION_METRICS_PATH
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics -> {metrics_path}")

    # Persist headline test metrics inside model_metadata.json (Section 11)
    meta["test_headline_metrics"] = {
        "classification": {
            k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"], "weighted_f1": v["weighted_f1"]}
            for k, v in classification_results.items()
        },
        "extraction": {
            k: v["overall"] if v is not None else None
            for k, v in extraction_results.items()
        },
        "risk_rubric_accuracy": rubric_metrics["accuracy"],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 4. Write error analysis markdown
    _write_error_analysis(
        primary_clf_errors,
        primary_confused,
        primary_ext_errors,
        rubric_disagreements,
        primary_clf_name,
        primary_ext_name,
        rubric_metrics,
    )
    print(f"Total evaluation time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
