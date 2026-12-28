"""Tests for bulk processing, exports, Flask API errors, and split leakage guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.classify import load_models
from src.constants import (
    BULK_CONTRACT_DELIMITER,
    DISCLAIMER_SHORT,
    MAX_BULK_CONTRACTS,
    MAX_UPLOAD_BYTES,
    SPLIT_MANIFEST_PATH,
)
from src.report import (
    analyze_bulk,
    analyze_contract,
    bulk_to_csv,
    parse_bulk_csv,
    parse_bulk_txt,
    report_to_csv,
    report_to_html,
)


def _require_trained_classifier():
    bundle = load_models(force_reload=True)
    if not bundle.is_classifier_ready:
        pytest.skip("Classifier artifacts not trained yet; run training scripts first.")
    return bundle


def test_parse_bulk_txt_delimiter_and_oversized() -> None:
    raw = f"Contract A text.\n{BULK_CONTRACT_DELIMITER}\n\n{BULK_CONTRACT_DELIMITER}\nContract B text.".encode("utf-8")
    items = parse_bulk_txt(raw, filename="batch.txt")
    assert len(items) == 3
    assert items[1]["text"] == ""  # empty item preserved

    with pytest.raises(ValueError, match="5 MB"):
        parse_bulk_txt(b"x" * (MAX_UPLOAD_BYTES + 1), filename="big.txt")


def test_parse_bulk_csv_autodetect_bom_and_errors() -> None:
    csv_bytes = (
        "\ufeffid,clause,owner\n"
        "c1,\"Each party keeps info confidential.\",legal\n"
        "c2,,ops\n"
    ).encode("utf-8")
    items, col, fieldnames = parse_bulk_csv(csv_bytes)
    assert col == "clause"
    assert fieldnames == ["id", "clause", "owner"]
    assert len(items) == 2
    assert items[0]["extra"]["owner"] == "legal"
    assert items[1]["text"] == ""

    # Missing text column produces clear error
    bad_csv = b"id,notes\n1,hello\n"
    with pytest.raises(ValueError, match="Text column not found"):
        parse_bulk_csv(bad_csv)

    # Empty CSV produces clear error
    with pytest.raises(ValueError, match="empty"):
        parse_bulk_csv(b"   \n")


def test_bulk_limit_enforced_before_processing() -> None:
    bundle = _require_trained_classifier()
    too_many = [{"id": f"d{i}", "text": "Notice by email."} for i in range(MAX_BULK_CONTRACTS + 1)]
    with pytest.raises(ValueError, match="Too many items"):
        analyze_bulk(too_many, mode="contract", bundle=bundle)


def test_bulk_and_exports_end_to_end() -> None:
    bundle = _require_trained_classifier()
    items = [
        {
            "id": "doc_1",
            "text": (
                "1. Indemnification\n"
                "Vendor shall indemnify and hold harmless Client from any and all claims, without limitation.\n\n"
                "2. Governing Law\n"
                "This Agreement shall be governed by the laws of Delaware."
            ),
        },
        {"id": "doc_empty", "text": "   "},
    ]
    bulk = analyze_bulk(items, mode="contract", bundle=bundle)
    assert bulk["summary"]["total_items"] == 2
    assert bulk["summary"]["processed"] == 1
    assert bulk["summary"]["skipped_empty"] == 1
    assert bulk["items"][1]["status"] == "skipped_empty"
    assert DISCLAIMER_SHORT in bulk["disclaimer"]

    # Validate Appendix B JSON shape on single contract report
    report = analyze_contract(items[0]["text"], document_id="doc_1", bundle=bundle).to_dict()
    assert "contract_risk" in report
    assert "categories" in report and len(report["categories"]) == 12
    assert "clauses" in report and len(report["clauses"]) == 2
    assert report["disclaimer"] == DISCLAIMER_SHORT

    # Verify JSON round-trip
    parsed = json.loads(json.dumps(report))
    assert parsed["contract_risk"]["level"] in {"Low", "Medium", "High"}

    # CSV & HTML exports must include disclaimer
    csv_out = report_to_csv(report)
    assert "document_id,clause_index,heading,type,confidence,risk_level" in csv_out
    assert DISCLAIMER_SHORT in csv_out

    bulk_csv_out = bulk_to_csv(bulk)
    assert "skipped_empty" in bulk_csv_out
    assert DISCLAIMER_SHORT in bulk_csv_out

    html_out = report_to_html(report)
    assert "not legal advice" in html_out.lower()
    assert "12-Category Risk Checklist" in html_out


def test_split_manifest_has_disjoint_contract_ids() -> None:
    """Leakage guard (Section 14): no contract ID may appear in two CUAD splits."""
    manifest_path = Path(SPLIT_MANIFEST_PATH)
    if not manifest_path.exists():
        pytest.skip("split_manifest.json not generated yet; run python -m training.prepare_data")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cuad_splits = manifest["cuad"]["contract_ids"]
    train_ids = set(cuad_splits["train"])
    val_ids = set(cuad_splits["validation"])
    test_ids = set(cuad_splits["test"])

    assert len(train_ids) > 0
    assert len(val_ids) > 0
    assert len(test_ids) > 0
    assert train_ids.isdisjoint(val_ids), "Leakage between CUAD train and validation!"
    assert train_ids.isdisjoint(test_ids), "Leakage between CUAD train and test!"
    assert val_ids.isdisjoint(test_ids), "Leakage between CUAD validation and test!"
