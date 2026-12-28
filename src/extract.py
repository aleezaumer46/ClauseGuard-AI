"""Risk-clause extraction for the 12 CUAD categories (Section 5.3, 6.3, 7.3).

Supports:
1. ``legalbert_qa`` — fine-tuned LegalBERT extractive QA model using
   sliding-window inference (512 tokens, 128-token stride) and a SQuAD-v2-style
   no-answer threshold tuned on validation contracts only.
2. ``keyword_baseline`` — transparent regex/keyword retrieval baseline over
   the exact same 12 CUAD categories so extraction always reports honest method
   provenance and exact character offsets into the original input text.

All returned character offsets ``[start, end)`` index directly into the
*original* ``contract_text`` string so ``contract_text[start:end] == span.text``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.constants import (
    CUAD_CATEGORY_QUESTIONS,
    CUAD_RISK_CATEGORIES,
    MODEL_METADATA_PATH,
    NEAR_THRESHOLD_MARGIN,
    QA_DOC_STRIDE,
    QA_MAX_SEQ_LENGTH,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_EXTRACTION_TRAINING_CMD = (
    "python -m training.train_extraction && python -m training.keyword_baseline"
)


@dataclass(frozen=True)
class ExtractedSpan:
    """Exact evidence span inside the original contract text."""

    text: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class CategoryResult:
    """Extraction result for one of the 12 CUAD risk categories."""

    category: str
    found: bool
    score: float
    span: ExtractedSpan | None
    uncertain: bool
    uncertainty_note: str | None
    method: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON format matching Appendix B."""
        return {
            "category": self.category,
            "found": self.found,
            "score": round(self.score, 4),
            "span": self.span.to_dict() if self.span else None,
            "uncertain": self.uncertain,
            "uncertainty_note": self.uncertainty_note,
            "method": self.method,
        }


# ---------------------------------------------------------------------------
# Keyword / Regex Retrieval Baseline (Section 7.3 & Phase 5)
# ---------------------------------------------------------------------------
# Each category maps to ordered regex patterns (stronger/more specific first)
# and an associated confidence weight reflecting pattern specificity.
KEYWORD_PATTERNS: dict[str, list[tuple[re.Pattern[str], float]]] = {
    "Termination For Convenience": [
        (re.compile(r"\bterminat(?:e|ion)\b[^.\n]{0,120}\b(?:without\s+cause|for\s+(?:its\s+|either\s+party's\s+)?convenience|at\s+any\s+time)\b", re.IGNORECASE), 0.85),
        (re.compile(r"\b(?:without\s+cause|for\s+convenience)\b[^.\n]{0,100}\bterminat(?:e|ion)\b", re.IGNORECASE), 0.80),
        (re.compile(r"\bmay\s+terminat(?:e|ion)\b[^.\n]{0,80}\b\d+\s+days?'?\s+(?:prior\s+)?written\s+notice\b", re.IGNORECASE), 0.65),
    ],
    "Change Of Control": [
        (re.compile(r"\bchange\s+(?:of|in)\s+control\b", re.IGNORECASE), 0.88),
        (re.compile(r"\b(?:merger|acquisition|consolidation|sale\s+of\s+(?:all\s+or\s+)?substantially\s+all\s+assets)\b[^.\n]{0,120}\b(?:consent|notice|terminat(?:e|ion)|assign)\b", re.IGNORECASE), 0.72),
    ],
    "Anti-Assignment": [
        (re.compile(r"\b(?:may|shall)\s+not\s+assign\b|\banti[\-\s]?assignment\b|\bno\s+assignment\s+without\b", re.IGNORECASE), 0.88),
        (re.compile(r"\bassign(?:ment|ed)?\b[^.\n]{0,100}\bprior\s+written\s+consent\b", re.IGNORECASE), 0.80),
    ],
    "Non-Compete": [
        (re.compile(r"\b(?:non[\-\s]?compet(?:e|ition)|shall\s+not\s+compete|agrees?\s+not\s+to\s+compete)\b", re.IGNORECASE), 0.90),
        (re.compile(r"\bengage\s+in\s+(?:any\s+)?competing\s+(?:business|activity|enterprise|product)\b", re.IGNORECASE), 0.82),
    ],
    "Exclusivity": [
        (re.compile(r"\bexclusive\s+(?:dealing|distributor|reseller|supplier|right|license|provider|supply|arrangement|relationship)\b", re.IGNORECASE), 0.82),
        (re.compile(r"\bexclusiv(?:ely|ity)\b[^.\n]{0,100}\b(?:purchase|procure|supply|sell|license|market|distribute)\b", re.IGNORECASE), 0.78),
    ],
    "Most Favored Nation": [
        (re.compile(r"\bmost[\-\s]?favored[\-\s]?(?:nation|customer|pricing)\b|\bmfn\b", re.IGNORECASE), 0.90),
        (re.compile(r"\b(?:better|lower|more\s+favorable)\s+(?:pricing|terms|rates?)\b[^.\n]{0,100}\b(?:third\s+part(?:y|ies)|other\s+customers?|comparable\s+customers?)\b", re.IGNORECASE), 0.78),
    ],
    "IP Ownership Assignment": [
        (re.compile(r"\b(?:hereby\s+assigns?|irrevocably\s+assigns?|shall\s+assign)\b[^.\n]{0,120}\b(?:intellectual\s+property|ip\s+rights|inventions?|deliverables?|copyrights?|patents?|works?\s+of\s+authorship)\b", re.IGNORECASE), 0.88),
        (re.compile(r"\bip\s+ownership\s+assignment\b|\bwork\s+(?:made\s+)?for\s+hire\b", re.IGNORECASE), 0.82),
        (re.compile(r"\ball\s+(?:right,?\s+title,?\s+and\s+interest|intellectual\s+property)\b[^.\n]{0,100}\b(?:vest\s+in|belong\s+to|sole\s+property\s+of|owned\s+by)\b", re.IGNORECASE), 0.78),
    ],
    "Indemnification": [
        (re.compile(r"\bindemnify\s+and\s+hold\s+harmless\b", re.IGNORECASE), 0.90),
        (re.compile(r"\b(?:shall|will|agrees?\s+to)\s+indemnify\b|\bindemnification\s+obligation\b", re.IGNORECASE), 0.84),
        (re.compile(r"\bhold\s+harmless\b[^.\n]{0,80}\b(?:claims?|losses?|damages?|liability)\b", re.IGNORECASE), 0.74),
    ],
    "Limitation Of Liability": [
        (re.compile(r"\b(?:total\s+)?aggregate\s+liability\b[^.\n]{0,120}\b(?:shall\s+not\s+exceed|limited\s+to|capped\s+at)\b", re.IGNORECASE), 0.90),
        (re.compile(r"\bliability\s+(?:of\s+(?:either|each)\s+party\s+)?shall\s+not\s+exceed\b", re.IGNORECASE), 0.88),
        (re.compile(r"\blimitation\s+of\s+liability\b|\bcap\s+on\s+liability\b", re.IGNORECASE), 0.75),
    ],
    "Governing Law": [
        (re.compile(r"\bgoverned\s+by(?:\s+and\s+construed\s+in\s+accordance\s+with)?\s+the\s+laws?\s+of\b", re.IGNORECASE), 0.92),
        (re.compile(r"\bconstrued\s+(?:in\s+accordance\s+with|under)\s+the\s+laws?\s+of\b", re.IGNORECASE), 0.86),
        (re.compile(r"\bchoice\s+of\s+law\b|\bgoverning\s+law\b", re.IGNORECASE), 0.72),
    ],
    "Renewal Term": [
        (re.compile(r"\bautomatically\s+renew(?:s|ed|ing)?\b|\bauto[\-\s]?renew(?:s|al|ed)?\b", re.IGNORECASE), 0.90),
        (re.compile(r"\b(?:successive|additional|renewal)\s+(?:one|two|three|four|five|\d+)[\-\s]?(?:year|month)\s+(?:terms?|periods?)\b", re.IGNORECASE), 0.82),
        (re.compile(r"\brenewal\s+term\b", re.IGNORECASE), 0.76),
    ],
    "Uncapped Liability": [
        (re.compile(r"\b(?:uncapped|unlimited)\s+liability\b|\bliability\b[^.\n]{0,60}\b(?:uncapped|unlimited|not\s+be\s+limited|without\s+limitation)\b", re.IGNORECASE), 0.90),
        (re.compile(r"\bno\s+cap\s+on\s+liability\b", re.IGNORECASE), 0.88),
        (re.compile(r"\b(?:indemnif(?:y|ication)|confidentiality|intellectual\s+property)\b[^.\n]{0,80}\b(?:shall\s+not\s+be\s+subject\s+to\s+(?:any|the)\s+(?:liability\s+)?cap|unlimited\s+liability|uncapped)\b", re.IGNORECASE), 0.84),
    ],
}

KEYWORD_DEFAULT_THRESHOLD: float = 0.60


def _expand_to_sentence_bounds(text: str, match_start: int, match_end: int) -> tuple[int, int]:
    """Expand a regex match to the surrounding sentence while keeping offsets exact."""
    n = len(text)
    s = match_start
    while s > 0 and text[s - 1] not in "\n" and not (text[s - 1] in ".!?" and (s == n or text[s].isspace())):
        s -= 1
    e = match_end
    while e < n and text[e] not in "\n":
        if text[e] in ".!?":
            e += 1
            break
        e += 1
    # Trim whitespace cleanly
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    # Cap overly long single-line spans around match window
    if e - s > 480:
        s = max(0, match_start - 120)
        e = min(n, match_end + 240)
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
    return s, e


def extract_with_keyword_baseline(
    contract_text: str,
    threshold: float = KEYWORD_DEFAULT_THRESHOLD,
) -> list[CategoryResult]:
    """Extract evidence spans for the 12 CUAD categories using regex patterns."""
    text = contract_text or ""
    results: list[CategoryResult] = []

    for category in CUAD_RISK_CATEGORIES:
        if not text.strip():
            results.append(
                CategoryResult(
                    category=category,
                    found=False,
                    score=0.0,
                    span=None,
                    uncertain=False,
                    uncertainty_note=None,
                    method="keyword_baseline",
                )
            )
            continue

        best_score = 0.0
        best_span: tuple[int, int] | None = None
        for pattern, weight in KEYWORD_PATTERNS.get(category, []):
            match = pattern.search(text)
            if match and weight > best_score:
                best_score = weight
                best_span = _expand_to_sentence_bounds(text, match.start(), match.end())

        found = best_span is not None and best_score >= threshold
        uncertain = found and (best_score - threshold) < NEAR_THRESHOLD_MARGIN
        note = (
            "Uncertain — near threshold; verify manually in the contract text."
            if uncertain
            else None
        )
        span_obj = (
            ExtractedSpan(
                text=text[best_span[0] : best_span[1]],
                start=best_span[0],
                end=best_span[1],
            )
            if found and best_span is not None
            else None
        )
        results.append(
            CategoryResult(
                category=category,
                found=found,
                score=best_score,
                span=span_obj,
                uncertain=uncertain,
                uncertainty_note=note,
                method="keyword_baseline",
            )
        )
    return results


# ---------------------------------------------------------------------------
# Cached LegalBERT QA Loader & Sliding-Window Inference (Section 6.3 & 7.3)
# ---------------------------------------------------------------------------
_QA_CACHE: dict[str, Any] = {
    "loaded": False,
    "model": None,
    "tokenizer": None,
    "threshold": 0.0,
    "method": None,
    "model_name": None,
}


def _read_extraction_metadata(root: Path) -> dict[str, Any]:
    meta_path = root / MODEL_METADATA_PATH
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_extraction_model(root: Path | None = None, force_reload: bool = False) -> dict[str, Any]:
    """Load fine-tuned LegalBERT QA model if present; record active threshold."""
    if _QA_CACHE["loaded"] and not force_reload:
        return _QA_CACHE

    repo_root = root or PROJECT_ROOT
    meta = _read_extraction_metadata(repo_root)
    ext_meta = meta.get("extraction_model", {})
    model_dir = repo_root / ext_meta.get("path", "models/legalbert_qa")

    _QA_CACHE.update(
        {
            "loaded": True,
            "model": None,
            "tokenizer": None,
            "threshold": float(ext_meta.get("no_answer_threshold", 0.5)),
            "method": None,
            "model_name": None,
        }
    )

    if model_dir.exists() and (model_dir / "config.json").exists():
        try:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForQuestionAnswering.from_pretrained(
                str(model_dir), local_files_only=True
            )
            model.eval()
            _QA_CACHE.update(
                {
                    "model": model,
                    "tokenizer": tokenizer,
                    "method": "legalbert_qa",
                    "model_name": ext_meta.get("name", "LegalBERT QA"),
                    "threshold": float(ext_meta.get("no_answer_threshold", 0.5)),
                }
            )
            return _QA_CACHE
        except Exception:
            pass

    # If no trained LegalBERT QA checkpoint exists locally, use keyword baseline
    # honestly labeled as "keyword_baseline" (never claim it is LegalBERT).
    _QA_CACHE["method"] = "keyword_baseline"
    _QA_CACHE["model_name"] = "Keyword/Regex Retrieval Baseline"
    _QA_CACHE["threshold"] = float(
        ext_meta.get("keyword_threshold", KEYWORD_DEFAULT_THRESHOLD)
    )
    return _QA_CACHE


def _extract_single_category_qa(
    contract_text: str,
    category: str,
    model: Any,
    tokenizer: Any,
    threshold: float,
    max_length: int = QA_MAX_SEQ_LENGTH,
    doc_stride: int = QA_DOC_STRIDE,
    max_answer_chars: int = 800,
) -> CategoryResult:
    """Run sliding-window extractive QA for one category with exact char offsets."""
    import numpy as np
    import torch

    question = CUAD_CATEGORY_QUESTIONS[category]
    inputs = tokenizer(
        question,
        contract_text,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="pt",
    )

    offset_mappings = inputs.pop("offset_mapping").tolist()
    inputs.pop("overflow_to_sample_mapping", None)

    best_score = float("-inf")
    best_null_score = float("inf")
    best_span: tuple[int, int] | None = None

    n_windows = inputs["input_ids"].size(0)
    with torch.no_grad():
        for w in range(n_windows):
            batch_w = {k: v[w : w + 1] for k, v in inputs.items()}
            outputs = model(**batch_w)
            start_logits = outputs.start_logits[0].cpu().numpy()
            end_logits = outputs.end_logits[0].cpu().numpy()
            seq_ids = inputs.sequence_ids(w)
            offsets = offset_mappings[w]

            null_score = float(start_logits[0] + end_logits[0])
            if null_score < best_null_score:
                best_null_score = null_score

            # Restrict candidate tokens to context tokens (sequence_id == 1)
            context_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
            if not context_indices:
                continue

            top_starts = np.argsort(start_logits[context_indices])[-10:]
            top_ends = np.argsort(end_logits[context_indices])[-10:]

            for s_rel in top_starts:
                s_idx = context_indices[int(s_rel)]
                s_char = offsets[s_idx][0]
                for e_rel in top_ends:
                    e_idx = context_indices[int(e_rel)]
                    if e_idx < s_idx or (e_idx - s_idx) > 120:
                        continue
                    e_char = offsets[e_idx][1]
                    if e_char <= s_char or (e_char - s_char) > max_answer_chars:
                        continue
                    score = float(start_logits[s_idx] + end_logits[e_idx])
                    if score > best_score:
                        best_score = score
                        best_span = (s_char, e_char)

    # SQuAD-v2 style score difference: positive => answer stronger than null
    score_diff = (best_score - best_null_score) if best_span is not None else -10.0
    # Convert to smooth [0, 1] confidence for UI readability
    clipped = max(-15.0, min(15.0, score_diff))
    prob_score = float(1.0 / (1.0 + np.exp(-clipped)))

    found = best_span is not None and score_diff >= threshold
    margin = abs(score_diff - threshold)
    uncertain = found and margin < 0.8
    note = (
        "Uncertain — near the no-answer threshold; verify manually in the contract text."
        if uncertain
        else None
    )

    if found and best_span is not None:
        s_char, e_char = best_span
        span_obj = ExtractedSpan(
            text=contract_text[s_char:e_char],
            start=s_char,
            end=e_char,
        )
    else:
        span_obj = None

    return CategoryResult(
        category=category,
        found=found,
        score=prob_score,
        span=span_obj,
        uncertain=uncertain,
        uncertainty_note=note,
        method="legalbert_qa",
    )


def extract_risk_clauses(
    contract_text: str,
    use_keyword_baseline: bool = False,
) -> list[CategoryResult]:
    """Extract all 12 CUAD risk categories from ``contract_text``.

    Uses the trained LegalBERT QA checkpoint if present in ``models/``,
    otherwise falls back honestly to the documented keyword/regex baseline
    (and sets ``method="keyword_baseline"`` on every item).
    """
    text = contract_text or ""
    if use_keyword_baseline:
        return extract_with_keyword_baseline(text)

    qa_state = load_extraction_model()
    if qa_state["method"] == "legalbert_qa" and qa_state["model"] is not None:
        if not text.strip():
            return [
                CategoryResult(
                    category=cat,
                    found=False,
                    score=0.0,
                    span=None,
                    uncertain=False,
                    uncertainty_note=None,
                    method="legalbert_qa",
                )
                for cat in CUAD_RISK_CATEGORIES
            ]
        return [
            _extract_single_category_qa(
                text,
                cat,
                qa_state["model"],
                qa_state["tokenizer"],
                qa_state["threshold"],
            )
            for cat in CUAD_RISK_CATEGORIES
        ]

    return extract_with_keyword_baseline(text, threshold=qa_state["threshold"])
