"""Tests for offset-preserving preprocessing and clause segmentation."""

from __future__ import annotations

from src.constants import PDF_SUPPORT_ENABLED, PDF_SUPPORT_DECISION
from src.preprocessing import normalize_with_offsets, segment_contract


def test_empty_and_whitespace_input() -> None:
    assert segment_contract("") == []
    assert segment_contract("   \n\t\r\n  ") == []
    norm = normalize_with_offsets("")
    assert norm.normalized == ""
    assert norm.original_indices == []
    assert norm.to_original_span(0, 0) == (0, 0)


def test_normalize_preserves_offsets_and_defined_terms() -> None:
    raw = 'The  "Company"\r\n\tshall   pay\u00a0Effective Date fees.'
    norm = normalize_with_offsets(raw)
    assert '"Company"' in norm.normalized
    assert "Effective Date" in norm.normalized

    for target in ['"Company"', "Effective Date", "fees."]:
        n_start = norm.normalized.index(target)
        n_end = n_start + len(target)
        o_start, o_end = norm.to_original_span(n_start, n_end)
        assert raw[o_start:o_end] == target


def test_numbered_and_article_heading_segmentation() -> None:
    contract = (
        "This Services Agreement is entered into as of January 1, 2026.\n\n"
        "ARTICLE I - DEFINITIONS\n"
        '"Company" means Example Corp.\n\n'
        "1. Confidentiality\n"
        "Each party shall keep confidential information secret for three years.\n\n"
        "1.1 Exceptions\n"
        "Publicly available information is excluded.\n\n"
        "Section 2. Termination\n"
        "Either party may terminate upon 30 days written notice.\n"
    )
    clauses = segment_contract(contract)
    assert len(clauses) >= 5
    # Every clause must reconstruct its exact original substring
    for clause in clauses:
        assert contract[clause.start : clause.end] == clause.text
        assert clause.start >= 0
        assert clause.end <= len(contract)
        assert clause.start < clause.end

    joined_headings = " | ".join(c.heading for c in clauses)
    assert "Preamble" in joined_headings
    assert "ARTICLE I" in joined_headings
    assert "1. Confidentiality" in joined_headings
    assert "1.1 Exceptions" in joined_headings
    assert "Section 2" in joined_headings


def test_all_caps_heading_segmentation() -> None:
    contract = (
        "CONFIDENTIALITY\n"
        "Each party agrees to protect Confidential Information.\n\n"
        "INDEMNIFICATION\n\n"
        "Provider shall indemnify Client against third-party claims.\n\n"
        "GOVERNING LAW\n"
        "This Agreement shall be governed by the laws of Delaware.\n"
    )
    clauses = segment_contract(contract)
    assert len(clauses) == 3
    for clause in clauses:
        assert contract[clause.start : clause.end] == clause.text
    assert clauses[0].heading == "CONFIDENTIALITY"
    assert clauses[1].heading == "INDEMNIFICATION"
    assert clauses[2].heading == "GOVERNING LAW"


def test_fallback_paragraph_segmentation_without_headings() -> None:
    contract = (
        "First paragraph explaining the commercial purpose of the arrangement.\n\n"
        "Second paragraph covering delivery timelines and acceptance criteria.\n\n"
        "Third paragraph explaining invoicing and payment schedule.\n"
    )
    clauses = segment_contract(contract)
    assert len(clauses) == 3
    for clause in clauses:
        assert contract[clause.start : clause.end] == clause.text
    assert "First paragraph" in clauses[0].text
    assert "Third paragraph" in clauses[2].text


def test_single_block_without_headings_or_blank_lines() -> None:
    single = "The meeting notes will be shared after the call."
    clauses = segment_contract(single)
    assert len(clauses) == 1
    assert clauses[0].text == single
    assert single[clauses[0].start : clauses[0].end] == single


def test_inline_numbered_clauses_exact_offsets() -> None:
    contract = (
        "1. Payment. Client shall pay invoices within 30 days.\n"
        "2. Governing Law. This Agreement is governed by Delaware law."
    )
    clauses = segment_contract(contract)
    assert len(clauses) == 2
    assert clauses[0].heading == "1. Payment"
    assert clauses[1].heading == "2. Governing Law"
    for clause in clauses:
        assert contract[clause.start : clause.end] == clause.text


def test_pdf_decision_documented() -> None:
    assert PDF_SUPPORT_ENABLED is False
    assert "offset" in PDF_SUPPORT_DECISION.lower()
