"""Tests for 12-category risk-clause extraction (Section 14)."""

from __future__ import annotations

from src.constants import CUAD_RISK_CATEGORIES
from src.extract import (
    KEYWORD_DEFAULT_THRESHOLD,
    extract_risk_clauses,
    extract_with_keyword_baseline,
)


def test_keyword_baseline_returns_exact_12_categories() -> None:
    results = extract_with_keyword_baseline("Nothing relevant here.")
    assert [r.category for r in results] == CUAD_RISK_CATEGORIES
    assert all(not r.found for r in results)
    assert all(r.span is None for r in results)


def test_found_span_offsets_match_original_substring_exactly() -> None:
    contract = (
        "1. Governing Law\n"
        "This Agreement shall be governed by the laws of the State of Delaware.\n\n"
        "2. Non-Compete\n"
        "Consultant agrees not to compete with Company in the payroll sector for two years.\n\n"
        "3. Indemnification\n"
        "Vendor shall indemnify and hold harmless Client from any and all third-party claims.\n\n"
        "4. Limitation Of Liability\n"
        "Each party's total aggregate liability shall not exceed fees paid in the prior 12 months.\n"
    )
    results = extract_with_keyword_baseline(contract)
    by_cat = {r.category: r for r in results}

    for expected_found in ("Governing Law", "Non-Compete", "Indemnification", "Limitation Of Liability"):
        res = by_cat[expected_found]
        assert res.found, f"Expected {expected_found} to be found"
        assert res.span is not None
        assert contract[res.span.start : res.span.end] == res.span.text
        assert 0.0 <= res.score <= 1.0


def test_contract_with_no_risk_categories_returns_all_missing() -> None:
    plain_text = (
        "Hello team,\n\n"
        "The weekly project meeting will take place every Tuesday at ten o'clock. "
        "Please bring status slides and updated delivery milestones."
    )
    results = extract_risk_clauses(plain_text)
    assert len(results) == 12
    assert all(not r.found for r in results)
    assert all(r.span is None for r in results)


def test_near_threshold_uncertainty_flag() -> None:
    # "may terminate ... 30 days written notice" has weight 0.65 (within 0.12 of 0.60)
    contract = "Either party may terminate upon 30 days written notice to the other party."
    results = extract_with_keyword_baseline(contract, threshold=KEYWORD_DEFAULT_THRESHOLD)
    term_res = next(r for r in results if r.category == "Termination For Convenience")
    assert term_res.found
    assert term_res.uncertain
    assert term_res.uncertainty_note is not None
    assert "verify manually" in term_res.uncertainty_note.lower()


def test_empty_contract_handled_cleanly() -> None:
    results = extract_risk_clauses("")
    assert len(results) == 12
    assert all(not r.found for r in results)
