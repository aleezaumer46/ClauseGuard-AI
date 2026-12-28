"""Tests for clause classification serving module (Section 14)."""

from __future__ import annotations

import pytest

from src.classify import (
    ModelNotTrainedError,
    classify_clause,
    get_classifier_label_set,
    load_models,
)


def _require_trained_classifier():
    bundle = load_models(force_reload=True)
    if not bundle.is_classifier_ready:
        pytest.skip("Classifier artifacts not trained yet; run training scripts first.")
    return bundle


def test_missing_artifacts_raises_clean_error(tmp_path) -> None:
    empty_bundle = load_models(root=tmp_path, force_reload=True)
    assert not empty_bundle.is_classifier_ready
    with pytest.raises(ModelNotTrainedError) as exc:
        classify_clause("Each party shall keep information confidential.", bundle=empty_bundle)
    assert "train" in str(exc.value).lower()
    # Restore cached bundle so later tests see real artifacts if present
    load_models(force_reload=True)


def test_empty_clause_rejected() -> None:
    bundle = _require_trained_classifier()
    with pytest.raises(ValueError):
        classify_clause("   ", bundle=bundle)


def test_output_shape_confidence_and_top3() -> None:
    bundle = _require_trained_classifier()
    label_set = set(get_classifier_label_set(bundle))
    res = classify_clause(
        "This Agreement shall be governed by and construed in accordance with the laws of Delaware.",
        bundle=bundle,
    )
    assert res.label in label_set
    assert 0.0 <= res.confidence <= 1.0
    assert 1 <= len(res.top3) <= 3
    total_prob = sum(item["confidence"] for item in res.top3)
    assert total_prob <= 1.0 + 1e-6
    for item in res.top3:
        assert item["label"] in label_set
        assert 0.0 <= item["confidence"] <= 1.0


def test_very_long_clause_does_not_crash() -> None:
    bundle = _require_trained_classifier()
    long_clause = (
        "The Supplier shall indemnify and hold harmless the Customer from third-party "
        "claims arising from breach of warranty. "
    ) * 50  # > 5,000 characters
    assert len(long_clause) >= 5000
    res = classify_clause(long_clause, bundle=bundle)
    assert 0.0 <= res.confidence <= 1.0
    assert res.label in set(get_classifier_label_set(bundle))
