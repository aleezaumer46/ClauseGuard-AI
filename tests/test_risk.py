"""Tests for the transparent, frozen risk rubric (Section 7.4 & Section 14)."""

from __future__ import annotations

import csv
from pathlib import Path

from src.risk import (
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
    points_to_level,
    score_clause,
    score_contract,
)


def _signal_names(text: str, clause_type: str = "General / Unclassified") -> set[str]:
    return {s.signal for s in score_clause(text, clause_type).signals}


def test_each_signal_fires_on_positive_and_not_neutral() -> None:
    cases = [
        (
            "sole_discretion",
            "Company may adjust fees in its sole discretion.",
            "Both parties will agree on fees in writing.",
            "Fees",
        ),
        (
            "unilateral",
            "Provider may unilaterally modify the service terms.",
            "Modifications require mutual written signature.",
            "Amendments",
        ),
        (
            "without_notice",
            "Vendor may suspend access without notice.",
            "Vendor will give 30 days written notice before suspending access.",
            "Termination",
        ),
        (
            "without_cause",
            "Company may terminate this Agreement without cause.",
            "Company may terminate for uncured material breach.",
            "Termination",
        ),
        (
            "at_any_time",
            "Client may revoke access at any time.",
            "Client may revoke access after written breach notice.",
            "Termination",
        ),
        (
            "unlimited_scope",
            "Contractor accepts unlimited liability for all claims.",
            "Contractor liability is capped at fees paid in the prior year.",
            "Limitation Of Liability",
        ),
        (
            "perpetual_irrevocable",
            "Licensor grants a perpetual, irrevocable license.",
            "Licensor grants a one-year renewable license.",
            "Licenses",
        ),
        (
            "worldwide_restriction",
            "Consultant shall not compete worldwide for two years.",
            "Consultant shall not compete within Lahore for one year.",
            "Non-Compete",
        ),
        (
            "auto_renewal",
            "This Agreement shall automatically renew for one-year terms.",
            "This Agreement expires after one year unless renewed in writing.",
            "Renewal Term",
        ),
        (
            "long_renewal_term",
            "This Agreement shall renew for successive five-year terms.",
            "This Agreement shall renew for a one-year term.",
            "Renewal Term",
        ),
        (
            "long_notice_window",
            "Either party must give 120 days prior written notice to opt out.",
            "Either party must give 30 days prior written notice to opt out.",
            "Renewal Term",
        ),
        (
            "waiver_clause",
            "Each party waives all right to a waiver of jury trial.",
            "Disputes shall be heard by a court of competent jurisdiction.",
            "Dispute Resolution",
        ),
        (
            "binding_arbitration",
            "Disputes shall be settled by binding arbitration.",
            "Disputes shall first go to informal executive negotiation.",
            "Dispute Resolution",
        ),
        (
            "broad_indemnity",
            "Consultant shall indemnify and hold harmless Company from any and all claims.",
            "Consultant will cooperate in resolving customer questions.",
            "Indemnification",
        ),
        (
            "liquidated_damages",
            "Late delivery triggers liquidated damages of $50,000.",
            "Late delivery entitles Client to a delivery timeline update.",
            "Payments",
        ),
        (
            "high_late_fee",
            "Overdue invoices accrue a late fee of 3% per month.",
            "Overdue invoices accrue a late fee of 1% per month.",
            "Payments",
        ),
    ]
    for sig, pos, neg, ctype in cases:
        assert sig in _signal_names(pos, ctype), f"{sig} did not fire on: {pos}"
        assert sig not in _signal_names(neg, ctype), f"{sig} falsely fired on: {neg}"


def test_balanced_clause_scores_lower_than_one_sided() -> None:
    one_sided = (
        "The Company may terminate this Agreement without cause and without notice "
        "in its sole discretion."
    )
    balanced = (
        "Each party may terminate this Agreement upon 30 days prior written notice "
        "for an uncured material breach."
    )
    high_res = score_clause(one_sided, "Termination For Convenience")
    low_res = score_clause(balanced, "Termination For Convenience")
    assert low_res.points < high_res.points
    assert high_res.level == "High"


def test_appendix_a_illustrative_cases() -> None:
    r1 = score_clause(
        "This Agreement shall automatically renew for successive five-year terms "
        "unless terminated by the Company in its sole discretion.",
        "Renewal Term",
    )
    assert r1.level == "High"
    assert {"auto_renewal", "long_renewal_term", "sole_discretion"}.issubset(
        {s.signal for s in r1.signals}
    )

    r2 = score_clause(
        "Each party agrees to keep the other party's confidential information secret "
        "for three years.",
        "Confidentiality",
    )
    assert r2.level == "Low"

    r3 = score_clause(
        "The Consultant shall indemnify and hold harmless the Company from any and "
        "all claims, without limitation.",
        "Indemnification",
    )
    assert r3.level == "High"
    assert {"broad_indemnity", "unlimited_scope"}.issubset({s.signal for s in r3.signals})

    r4 = score_clause(
        "This Agreement shall be governed by the laws of the State of Delaware.",
        "Governing Law",
    )
    assert r4.level == "Low"

    r5 = score_clause(
        "The meeting notes will be shared after the call.",
        "General / Unclassified",
    )
    assert r5.level == "Low"
    assert r5.base_type == "General / Unclassified"
    assert r5.base_points > 0


def test_contract_aggregation_cannot_average_away_single_high_clause() -> None:
    clauses = [
        {"heading": f"Boilerplate {i}", "type": "Notices", "risk": score_clause("Notice by email.", "Notices").to_dict()}
        for i in range(1, 25)
    ]
    clauses.append(
        {
            "heading": "25. Indemnification",
            "type": "Indemnification",
            "risk": score_clause(
                "Vendor shall indemnify and hold harmless Client from any and all claims, without limitation.",
                "Indemnification",
            ).to_dict(),
        }
    )
    agg = score_contract(clauses, category_results=None)
    assert agg.level == "High"
    assert agg.points >= HIGH_THRESHOLD
    assert agg.counts_by_level["High"] == 1
    assert agg.counts_by_level["Low"] == 24
    assert len(agg.top_reasons) >= 1


def test_missing_protections_flagged_on_contract() -> None:
    clauses = [
        {"heading": "1. Notices", "type": "Notices", "risk": score_clause("Send notice in writing.", "Notices").to_dict()}
    ]
    categories = [
        {"category": "Limitation Of Liability", "found": False, "score": 0.1},
        {"category": "Termination For Convenience", "found": False, "score": 0.1},
        {"category": "Governing Law", "found": False, "score": 0.1},
        {"category": "Uncapped Liability", "found": False, "score": 0.1},
    ]
    agg = score_contract(clauses, category_results=categories)
    missing_sigs = {s.signal for s in agg.missing_protection_signals}
    assert "missing_limitation_of_liability" in missing_sigs
    assert "missing_termination" in missing_sigs
    assert "missing_governing_law" in missing_sigs
    assert any("No Limitation Of Liability found" in r for r in agg.top_reasons)


def test_thresholds_consistent() -> None:
    assert points_to_level(0) == "Low"
    assert points_to_level(LOW_THRESHOLD - 1) == "Low"
    assert points_to_level(LOW_THRESHOLD) == "Medium"
    assert points_to_level(HIGH_THRESHOLD - 1) == "Medium"
    assert points_to_level(HIGH_THRESHOLD) == "High"


def test_risk_test_csv_exists_and_meets_minimum_counts() -> None:
    csv_path = Path("data/risk_test.csv")
    assert csv_path.exists(), "data/risk_test.csv is missing"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 120
    counts: dict[str, int] = {"High": 0, "Medium": 0, "Low": 0}
    for row in rows:
        counts[row["expected_level"]] += 1
    assert counts["High"] >= 35
    assert counts["Medium"] >= 45
    assert counts["Low"] >= 40
