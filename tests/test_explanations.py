"""Tests for plain-English explanation templates and neutrality wording."""

from __future__ import annotations

from src.constants import CUAD_RISK_CATEGORIES
from src.explanations import (
    CLAUSE_TYPE_EXPLANATIONS,
    FORBIDDEN_ADVICE_PHRASES,
    GENERIC_CLAUSE_TEMPLATE,
    SIGNAL_EXPLANATIONS,
    explain_clause_type,
    explain_signal,
    has_curated_template,
)


def test_at_least_30_curated_clause_templates() -> None:
    assert len(CLAUSE_TYPE_EXPLANATIONS) >= 30


def test_all_12_cuad_categories_have_curated_templates() -> None:
    for cat in CUAD_RISK_CATEGORIES:
        assert has_curated_template(cat), f"Missing curated template for {cat}"
        text = explain_clause_type(cat)
        assert len(text) > 20


def test_unknown_label_uses_documented_fallback() -> None:
    label = "Obscure Maritime Salvage Provision"
    text = explain_clause_type(label)
    assert "fallback" in text.lower()
    assert label in text
    assert not has_curated_template(label)


def test_empty_label_returns_general_template() -> None:
    text = explain_clause_type("")
    assert "provision" in text.lower() or "segment" in text.lower()


def test_all_signals_have_explanations_and_fallback() -> None:
    assert len(SIGNAL_EXPLANATIONS) >= 15
    for sig, text in SIGNAL_EXPLANATIONS.items():
        assert explain_signal(sig) == text
        assert len(text) > 15
    unknown = explain_signal("nonexistent_signal_xyz")
    assert "nonexistent_signal_xyz" in unknown


def test_templates_contain_no_legal_advice_wording() -> None:
    all_texts = (
        list(CLAUSE_TYPE_EXPLANATIONS.values())
        + list(SIGNAL_EXPLANATIONS.values())
        + [GENERIC_CLAUSE_TEMPLATE]
    )
    for text in all_texts:
        low = text.lower()
        for forbidden in FORBIDDEN_ADVICE_PHRASES:
            assert forbidden not in low, f"Forbidden advice phrase '{forbidden}' in: {text}"
