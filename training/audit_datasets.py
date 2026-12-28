"""Audit downloaded LEDGAR and CUAD v1 datasets -> results/dataset_audit.json.

Records exact counts from the downloaded files (Section 6.1):
- LEDGAR split sizes, label count, top-10 / bottom-10 label counts, average
  clause length (characters & words), and >512-word truncation rate estimate.
- CUAD contract counts per split, question/answer counts, answerable vs
  unanswerable per each of the 12 categories, average answer span length,
  contract IDs per split, and disjointness check.
- Segmentation quality check on 5 CUAD test contracts (Section 6.2.3):
  percentage of gold answer spans falling completely inside a single segment.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import (
    CUAD_RISK_CATEGORIES,
    DATASET_AUDIT_PATH,
    SPLIT_MANIFEST_PATH,
)
from src.preprocessing import segment_contract

LEDGAR_DIR = PROJECT_ROOT / "data" / "raw" / "ledgar"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _audit_ledgar() -> dict[str, Any]:
    meta_path = LEDGAR_DIR / "ledgar_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            "LEDGAR data missing. Run: python -m training.prepare_data"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    split_sizes: dict[str, int] = {}
    label_counts: Counter[str] = Counter()
    total_chars = 0
    total_words = 0
    total_rows = 0
    over_512_words = 0

    for split in ("train", "validation", "test"):
        path = LEDGAR_DIR / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run: python -m training.prepare_data")
        count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                txt = row["text"]
                count += 1
                total_rows += 1
                total_chars += len(txt)
                wc = len(txt.split())
                total_words += wc
                if wc > 400:  # ~512 subword tokens conservative proxy
                    over_512_words += 1
                if split == "train":
                    label_counts[row["label"]] += 1
        split_sizes[split] = count

    sorted_labels = label_counts.most_common()
    top_10 = [{"label": k, "count": v} for k, v in sorted_labels[:10]]
    bottom_10 = [{"label": k, "count": v} for k, v in sorted_labels[-10:]]

    return {
        "source": meta["source"],
        "url": meta["url"],
        "split_sizes": split_sizes,
        "total_clauses": total_rows,
        "num_labels": meta["num_labels"],
        "avg_clause_chars": round(total_chars / max(total_rows, 1), 1),
        "avg_clause_words": round(total_words / max(total_rows, 1), 1),
        "approx_truncation_rate_512tok": round(over_512_words / max(total_rows, 1), 4),
        "top_10_labels_train": top_10,
        "bottom_10_labels_train": bottom_10,
    }


def _audit_cuad() -> dict[str, Any]:
    manifest_path = PROJECT_ROOT / SPLIT_MANIFEST_PATH
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Split manifest missing. Run: python -m training.prepare_data"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    contract_ids_by_split: dict[str, list[str]] = {}
    per_cat: dict[str, dict[str, int]] = {
        cat: {"answerable": 0, "unanswerable": 0, "total_answers": 0}
        for cat in CUAD_RISK_CATEGORIES
    }
    total_questions = 0
    total_answers = 0
    total_answer_chars = 0
    contracts_total = 0

    test_records_for_seg_check: list[dict[str, Any]] = []

    for split in ("train", "validation", "test"):
        path = PROCESSED_DIR / f"cuad_{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run: python -m training.prepare_data")
        ids_seen: set[str] = set()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                ids_seen.add(rec["contract_id"])
                if split == "test" and len(test_records_for_seg_check) < 5:
                    test_records_for_seg_check.append(rec)
                for qa in rec["qas"]:
                    cat = qa["category"]
                    if cat not in per_cat:
                        continue
                    total_questions += 1
                    answers = qa.get("answers", [])
                    if answers:
                        per_cat[cat]["answerable"] += 1
                        per_cat[cat]["total_answers"] += len(answers)
                        total_answers += len(answers)
                        for ans in answers:
                            total_answer_chars += len(ans["text"])
                    else:
                        per_cat[cat]["unanswerable"] += 1
        contract_ids_by_split[split] = sorted(ids_seen)
        contracts_total += len(ids_seen)

    # Disjointness sanity check
    t_s = set(contract_ids_by_split["train"])
    v_s = set(contract_ids_by_split["validation"])
    te_s = set(contract_ids_by_split["test"])
    disjoint_ok = t_s.isdisjoint(v_s) and t_s.isdisjoint(te_s) and v_s.isdisjoint(te_s)
    if not disjoint_ok:
        raise RuntimeError("Contract ID leakage detected across CUAD splits!")

    # Segmentation quality check on 5 CUAD test contracts (Section 6.2.3)
    spans_checked = 0
    spans_inside_single_segment = 0
    seg_examples: list[dict[str, Any]] = []
    for rec in test_records_for_seg_check:
        context = rec["context"]
        clauses = segment_contract(context)
        for qa in rec["qas"]:
            for ans in qa.get("answers", []):
                a_start = int(ans["answer_start"])
                a_end = a_start + len(ans["text"])
                spans_checked += 1
                contained = any(c.start <= a_start and a_end <= c.end for c in clauses)
                if contained:
                    spans_inside_single_segment += 1
                elif len(seg_examples) < 5:
                    seg_examples.append(
                        {
                            "contract_id": rec["contract_id"],
                            "category": qa["category"],
                            "span_len": len(ans["text"]),
                            "snippet": ans["text"][:100],
                        }
                    )

    return {
        "source": manifest["cuad"]["source"],
        "url": manifest["cuad"]["url"],
        "licence": "CC BY 4.0",
        "split_method": manifest["cuad"]["source_split_method"],
        "total_contracts": contracts_total,
        "contract_counts": {k: len(v) for k, v in contract_ids_by_split.items()},
        "splits_disjoint": disjoint_ok,
        "total_questions_12_categories": total_questions,
        "total_answer_spans_12_categories": total_answers,
        "avg_answer_span_chars": round(total_answer_chars / max(total_answers, 1), 1),
        "per_category_counts": per_cat,
        "segmentation_check_5_test_contracts": {
            "contracts_checked": len(test_records_for_seg_check),
            "gold_spans_checked": spans_checked,
            "spans_inside_single_segment": spans_inside_single_segment,
            "containment_pct": round(
                100.0 * spans_inside_single_segment / max(spans_checked, 1), 2
            ),
            "sample_split_spans": seg_examples,
        },
        "contract_ids_per_split": contract_ids_by_split,
    }


def main() -> None:
    print("=== ClauseGuard Dataset Audit ===")
    ledgar_audit = _audit_ledgar()
    cuad_audit = _audit_cuad()

    report = {
        "ledgar": ledgar_audit,
        "cuad": cuad_audit,
    }
    out_path = PROJECT_ROOT / DATASET_AUDIT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- LEDGAR Summary ---")
    print(f"  Splits: {ledgar_audit['split_sizes']} (total: {ledgar_audit['total_clauses']:,})")
    print(f"  Labels: {ledgar_audit['num_labels']}")
    print(f"  Avg clause length: {ledgar_audit['avg_clause_chars']} chars / {ledgar_audit['avg_clause_words']} words")
    print(f"  Approx >400-word (~512 tok) rate: {ledgar_audit['approx_truncation_rate_512tok']*100:.2f}%")
    print(f"  Top-3 labels: {ledgar_audit['top_10_labels_train'][:3]}")
    print(f"  Bottom-3 labels: {ledgar_audit['bottom_10_labels_train'][-3:]}")

    print("\n--- CUAD v1 Summary (12 In-Scope Categories) ---")
    print(f"  Contracts: {cuad_audit['contract_counts']} (total: {cuad_audit['total_contracts']})")
    print(f"  Splits disjoint (no leakage): {cuad_audit['splits_disjoint']}")
    print(f"  Questions: {cuad_audit['total_questions_12_categories']:,} | Answer spans: {cuad_audit['total_answer_spans_12_categories']:,}")
    print(f"  Avg answer span length: {cuad_audit['avg_answer_span_chars']} chars")
    seg = cuad_audit["segmentation_check_5_test_contracts"]
    print(
        f"  Segmentation check (5 test contracts): {seg['spans_inside_single_segment']}/{seg['gold_spans_checked']} "
        f"spans inside single segment ({seg['containment_pct']}%)"
    )
    print(f"\nSaved dataset audit -> {out_path}")


if __name__ == "__main__":
    main()
