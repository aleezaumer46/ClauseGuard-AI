"""Transparent, frozen risk-scoring rubric (Section 7.4).

Risk is **NOT** a model-learned legal gold label. Every Low / Medium / High
level produced by this module comes deterministically from:
    1. Base risk points assigned by clause/category type.
    2. Linguistic risk signals matched in the text (with exact offsets and
       matched phrases).
    3. Documented score-to-level thresholds and contract-level aggregation
       where a single High-risk clause cannot be averaged away by Low clauses.

Version: 1.0.0-frozen (designed before test evaluation; never tuned on
CUAD/LEDGAR test splits).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from src.constants import RUBRIC_VERSION
from src.explanations import explain_signal

# ---------------------------------------------------------------------------
# A. Base risk points by clause / category type (Section 7.4.A)
# ---------------------------------------------------------------------------
# Thresholds:
#   Low    : points < 15
#   Medium : 15 <= points < 30
#   High   : points >= 30
LOW_THRESHOLD: int = 15
HIGH_THRESHOLD: int = 30

# High base types (start near/in Medium-High; one-sided signals push to High)
# Medium base types (start in low-Medium)
# Low base types (start low; risky signals can still escalate them)
BASE_RISK_POINTS: dict[str, int] = {
    # Exact 12 CUAD risk categories
    "uncapped liability": 32,
    "indemnification": 18,
    "non-compete": 20,
    "ip ownership assignment": 18,
    "termination for convenience": 16,
    "exclusivity": 15,
    "most favored nation": 15,
    "change of control": 15,
    "anti-assignment": 12,
    "renewal term": 12,
    "limitation of liability": 8,
    "governing law": 4,
    # Common LEDGAR provision labels (including exact plural forms)
    "indemnifications": 18,
    "indemnity": 18,
    "non-solicitation": 14,
    "terminations": 10,
    "termination": 10,
    "terms": 6,
    "term": 6,
    "insurances": 4,
    "litigations": 8,
    "further assurances": 2,
    "general": 3,
    "use of proceeds": 4,
    "waiver of jury trials": 14,
    "no conflicts": 3,
    "financial statements": 4,
    "remedies": 10,
    "base salary": 4,
    "releases": 14,
    "authorizations": 3,
    "disclosures": 4,
    "binding effects": 3,
    "confidentiality": 4,
    "confidential information": 4,
    "governing laws": 4,
    "notices": 2,
    "severability": 2,
    "counterparts": 2,
    "headings": 1,
    "entire agreements": 4,
    "amendments": 5,
    "modifications": 5,
    "assignments": 10,
    "assignability": 10,
    "waivers": 12,
    "arbitration": 14,
    "dispute resolution": 8,
    "jurisdiction": 6,
    "force majeure": 5,
    "payments": 5,
    "fees": 5,
    "expenses": 3,
    "taxes": 3,
    "warranties": 10,
    "representations": 6,
    "insurance": 4,
    "compliance with laws": 3,
    "independent contractors": 3,
    "survival": 5,
    "publicity": 4,
    "licenses": 8,
    "audits": 8,
    "records": 3,
    "definitions": 2,
    "general / unclassified": 2,
}

DEFAULT_BASE_POINTS: int = 5

# Contract-level missing-protection penalties (Section 7.4.B)
MISSING_PROTECTION_PENALTIES: dict[str, tuple[str, int]] = {
    "Limitation Of Liability": ("missing_limitation_of_liability", 15),
    "Termination For Convenience": ("missing_termination", 8),
    "Governing Law": ("missing_governing_law", 6),
}

# Threshold for documented late-fee penalty signal
LATE_FEE_MONTHLY_THRESHOLD_PCT: float = 1.5
LATE_FEE_ANNUAL_THRESHOLD_PCT: float = 18.0


@dataclass(frozen=True)
class FiredSignal:
    """A single rubric rule that fired, with exact character span if matched."""

    signal: str
    matched: str
    points: int
    explanation: str
    start: int | None = None
    end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RiskResult:
    """Clause-level transparent risk score."""

    level: str
    points: int
    base_type: str
    base_points: int
    signals: list[FiredSignal]
    rubric_version: str = RUBRIC_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary matching Appendix B."""
        return {
            "level": self.level,
            "points": self.points,
            "base_type": self.base_type,
            "base_points": self.base_points,
            "rubric_version": self.rubric_version,
            "signals": [s.to_dict() for s in self.signals],
        }


@dataclass(frozen=True)
class ContractRisk:
    """Contract-level aggregated risk score."""

    level: str
    points: int
    counts_by_level: dict[str, int]
    top_reasons: list[str]
    missing_protection_signals: list[FiredSignal]
    rubric_version: str = RUBRIC_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "level": self.level,
            "points": self.points,
            "counts_by_level": self.counts_by_level,
            "top_reasons": self.top_reasons,
            "missing_protection_signals": [
                s.to_dict() for s in self.missing_protection_signals
            ],
            "rubric_version": self.rubric_version,
        }


# ---------------------------------------------------------------------------
# B. Linguistic risk signal patterns (Section 7.4.B)
# ---------------------------------------------------------------------------
# Each entry: (signal_name, compiled_regex, points, description_for_table)
_SIGNAL_SPECS: list[tuple[str, re.Pattern[str], int, str]] = [
    (
        "sole_discretion",
        re.compile(r"\bsole\s+discretion\b", re.IGNORECASE),
        12,
        "One-sided decision authority ('sole discretion')",
    ),
    (
        "unilateral",
        re.compile(r"\bunilateral(?:ly)?\b", re.IGNORECASE),
        10,
        "One-sided action ('unilateral' / 'unilaterally')",
    ),
    (
        "without_notice",
        re.compile(r"\bwithout\s+(?:prior\s+)?notice\b", re.IGNORECASE),
        10,
        "Action permitted with no advance warning ('without notice')",
    ),
    (
        "without_cause",
        re.compile(r"\bwithout\s+cause\b", re.IGNORECASE),
        8,
        "Termination or action allowed with no breach ('without cause')",
    ),
    (
        "at_any_time",
        re.compile(r"\bat\s+any\s+time\b", re.IGNORECASE),
        6,
        "Unconstrained timing ('at any time')",
    ),
    (
        "unlimited_scope",
        re.compile(
            r"\b(?:unlimited|uncapped|without\s+limitation|no\s+cap\s+on\s+liability|any\s+and\s+all)\b",
            re.IGNORECASE,
        ),
        12,
        "Uncapped or unbounded scope ('unlimited', 'uncapped', 'without limitation', 'any and all')",
    ),
    (
        "perpetual_irrevocable",
        re.compile(r"\b(?:perpetual|irrevocable|in\s+perpetuity)\b", re.IGNORECASE),
        10,
        "Indefinite or irreversible commitment ('perpetual', 'irrevocable', 'in perpetuity')",
    ),
    (
        "auto_renewal",
        re.compile(
            r"\b(?:automatically\s+renew(?:s|ed|ing)?|auto[\-\s]?renew(?:s|al|ed)?)\b",
            re.IGNORECASE,
        ),
        12,
        "Automatic renewal unless opted out",
    ),
    (
        "waiver_clause",
        re.compile(
            r"\b(?:waiver\s+of\s+jury\s+trial|waives?\s+(?:all|any|the\s+right\s+to|its\s+right\s+to))\b",
            re.IGNORECASE,
        ),
        10,
        "Explicit waiver of rights or jury trial",
    ),
    (
        "binding_arbitration",
        re.compile(r"\bbinding\s+arbitration\b", re.IGNORECASE),
        8,
        "Disputes forced into private binding arbitration",
    ),
    (
        "liquidated_damages",
        re.compile(r"\bliquidated\s+damages\b", re.IGNORECASE),
        12,
        "Predetermined breach penalty ('liquidated damages')",
    ),
]

_BROAD_INDEMNITY_RE = re.compile(r"\bindemnify\s+and\s+hold\s+harmless\b", re.IGNORECASE)
_ANY_AND_ALL_RE = re.compile(r"\bany\s+and\s+all\b", re.IGNORECASE)
_WORLDWIDE_RE = re.compile(r"\bworldwide\b", re.IGNORECASE)

_RESTRICTIVE_TYPES = frozenset(
    {
        "non-compete",
        "non-solicitation",
        "exclusivity",
        "ip ownership assignment",
        "intellectual property",
        "licenses",
    }
)

# Renewal term >= 3 years (digits or words: three/four/five/... years)
_WORD_TO_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_RENEWAL_YEARS_RE = re.compile(
    r"\b(?:renew(?:s|al|ing)?|successive|additional|extension)\b[^.;]{0,60}?"
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[\s\-]+years?\b",
    re.IGNORECASE,
)

# Notice window > 90 days (e.g. "120 days", "6 months")
_NOTICE_DAYS_RE = re.compile(
    r"\b(\d{2,3})\s+days?\b[^.;]{0,40}\b(?:notice|prior\s+written\s+notice)\b",
    re.IGNORECASE,
)
_NOTICE_DAYS_REV_RE = re.compile(
    r"\b(?:notice|prior\s+written\s+notice)\b[^.;]{0,40}\b(\d{2,3})\s+days?\b",
    re.IGNORECASE,
)
_NOTICE_MONTHS_RE = re.compile(
    r"\b(\d+|four|five|six|nine|twelve)\s+months?\b[^.;]{0,40}\bnotice\b",
    re.IGNORECASE,
)

# Late fee percentage check
_LATE_FEE_RE = re.compile(
    r"\blate\s+(?:fee|charge|interest)\b[^.;]{0,50}?(\d+(?:\.\d+)?)\s*%\s*(?:per\s+(month|annum|year)|monthly|annual(?:ly)?)?",
    re.IGNORECASE,
)

# Mitigating balance checks (only modest reductions so serious signals stay visible)
_MUTUAL_BALANCE_RE = re.compile(
    r"\b(?:each\s+party|both\s+parties|mutual(?:ly)?)\b", re.IGNORECASE
)
_CAP_PRESENT_RE = re.compile(
    r"\b(?:total\s+aggregate\s+liability|liability\s+shall\s+not\s+exceed|limited\s+to\s+the\s+fees\s+paid|capped\s+at)\b",
    re.IGNORECASE,
)


def _parse_int(token: str) -> int | None:
    low = token.lower()
    if low.isdigit():
        return int(low)
    return _WORD_TO_NUM.get(low)


def points_to_level(points: int) -> str:
    """Map numeric rubric points to ``Low``, ``Medium``, or ``High``."""
    if points >= HIGH_THRESHOLD:
        return "High"
    if points >= LOW_THRESHOLD:
        return "Medium"
    return "Low"


def _base_points_for_type(clause_type: str) -> tuple[str, int]:
    cleaned = (clause_type or "General / Unclassified").strip()
    key = cleaned.lower()
    if key in BASE_RISK_POINTS:
        return cleaned, BASE_RISK_POINTS[key]
    return cleaned, DEFAULT_BASE_POINTS


def score_clause(clause_text: str, clause_type: str = "General / Unclassified") -> RiskResult:
    """Score a single clause using the frozen transparent rubric.

    Returns a ``RiskResult`` containing the base-type reason plus every
    linguistic signal that fired (with exact matched substring and character
    offsets into ``clause_text``).
    """
    text = clause_text or ""
    base_label, base_pts = _base_points_for_type(clause_type)
    base_key = base_label.lower()

    signals: list[FiredSignal] = []
    seen_signal_names: set[str] = set()

    # 1. Core pattern-based linguistic signals
    for sig_name, pattern, pts, _desc in _SIGNAL_SPECS:
        match = pattern.search(text)
        if match and sig_name not in seen_signal_names:
            seen_signal_names.add(sig_name)
            signals.append(
                FiredSignal(
                    signal=sig_name,
                    matched=match.group(0),
                    points=pts,
                    explanation=explain_signal(sig_name),
                    start=match.start(),
                    end=match.end(),
                )
            )

    # 2. Broad indemnity: "indemnify and hold harmless" (+ extra weight with "any and all")
    indem_match = _BROAD_INDEMNITY_RE.search(text)
    if indem_match:
        bonus_any_all = bool(_ANY_AND_ALL_RE.search(text))
        pts = 15 if bonus_any_all else 10
        signals.append(
            FiredSignal(
                signal="broad_indemnity",
                matched=indem_match.group(0),
                points=pts,
                explanation=explain_signal("broad_indemnity"),
                start=indem_match.start(),
                end=indem_match.end(),
            )
        )

    # 3. Worldwide scope when inside restrictive covenant / IP clause
    if base_key in _RESTRICTIVE_TYPES or "non-compet" in text.lower() or "assign" in text.lower():
        ww_match = _WORLDWIDE_RE.search(text)
        if ww_match:
            signals.append(
                FiredSignal(
                    signal="worldwide_restriction",
                    matched=ww_match.group(0),
                    points=8,
                    explanation=explain_signal("worldwide_restriction"),
                    start=ww_match.start(),
                    end=ww_match.end(),
                )
            )

    # 4. Long renewal term (>= 3 years)
    for m in _RENEWAL_YEARS_RE.finditer(text):
        years = _parse_int(m.group(1))
        if years is not None and years >= 3:
            signals.append(
                FiredSignal(
                    signal="long_renewal_term",
                    matched=m.group(0),
                    points=10,
                    explanation=explain_signal("long_renewal_term"),
                    start=m.start(),
                    end=m.end(),
                )
            )
            break

    # 5. Long opt-out / termination notice window (> 90 days)
    notice_fired = False
    for pattern in (_NOTICE_DAYS_RE, _NOTICE_DAYS_REV_RE):
        m = pattern.search(text)
        if m:
            days = _parse_int(m.group(1))
            if days is not None and days > 90:
                signals.append(
                    FiredSignal(
                        signal="long_notice_window",
                        matched=m.group(0),
                        points=8,
                        explanation=explain_signal("long_notice_window"),
                        start=m.start(),
                        end=m.end(),
                    )
                )
                notice_fired = True
                break
    if not notice_fired:
        m = _NOTICE_MONTHS_RE.search(text)
        if m:
            months = _parse_int(m.group(1))
            if months is not None and months > 3:
                signals.append(
                    FiredSignal(
                        signal="long_notice_window",
                        matched=m.group(0),
                        points=8,
                        explanation=explain_signal("long_notice_window"),
                        start=m.start(),
                        end=m.end(),
                    )
                )

    # 6. Late fee above documented threshold (>1.5%/month or >18%/year)
    lf_match = _LATE_FEE_RE.search(text)
    if lf_match:
        rate = float(lf_match.group(1))
        unit = (lf_match.group(2) or "").lower()
        is_annual = unit in ("annum", "year") or "annual" in lf_match.group(0).lower()
        exceeds = (
            rate > LATE_FEE_ANNUAL_THRESHOLD_PCT
            if is_annual
            else rate > LATE_FEE_MONTHLY_THRESHOLD_PCT
        )
        if exceeds:
            signals.append(
                FiredSignal(
                    signal="high_late_fee",
                    matched=lf_match.group(0),
                    points=8,
                    explanation=explain_signal("high_late_fee"),
                    start=lf_match.start(),
                    end=lf_match.end(),
                )
            )

    # 7. Mitigating balance signals (documented small point reductions)
    one_sided_fired = bool(
        seen_signal_names
        & {"sole_discretion", "unilateral", "without_notice", "without_cause"}
    )
    if not one_sided_fired:
        mut_match = _MUTUAL_BALANCE_RE.search(text)
        if mut_match and base_pts >= 8:
            signals.append(
                FiredSignal(
                    signal="mutual_balance",
                    matched=mut_match.group(0),
                    points=-5,
                    explanation=explain_signal("mutual_balance"),
                    start=mut_match.start(),
                    end=mut_match.end(),
                )
            )

    if base_key in ("limitation of liability", "indemnification", "indemnity"):
        cap_match = _CAP_PRESENT_RE.search(text)
        if cap_match and "unlimited_scope" not in seen_signal_names:
            signals.append(
                FiredSignal(
                    signal="liability_cap_present",
                    matched=cap_match.group(0),
                    points=-6,
                    explanation=explain_signal("liability_cap_present"),
                    start=cap_match.start(),
                    end=cap_match.end(),
                )
            )

    total_points = max(0, base_pts + sum(s.points for s in signals))
    level = points_to_level(total_points)

    return RiskResult(
        level=level,
        points=total_points,
        base_type=base_label,
        base_points=base_pts,
        signals=signals,
        rubric_version=RUBRIC_VERSION,
    )


def score_contract(
    clause_results: list[dict[str, Any]],
    category_results: list[dict[str, Any]] | None = None,
) -> ContractRisk:
    """Aggregate clause-level and category-level results into contract risk.

    Aggregation guarantees (Section 7.4.C):
    - Highest-risk clauses dominate: **any single High clause or found Uncapped
      Liability category yields a High contract risk level** — it can never be
      averaged away by many Low clauses.
    - Contract score combines the maximum clause score (dominant weight) with
      top-risk clause contributions and missing-protection penalties.
    """
    counts: dict[str, int] = {"Low": 0, "Medium": 0, "High": 0}
    clause_points: list[int] = []
    top_reasons: list[str] = []

    for item in clause_results:
        risk_obj = item.get("risk", item)
        lvl = risk_obj.get("level", "Low")
        pts = int(risk_obj.get("points", 0))
        if lvl in counts:
            counts[lvl] += 1
        clause_points.append(pts)

    # Check CUAD category findings & missing protections (Section 7.4.B)
    missing_signals: list[FiredSignal] = []
    cat_bonus_points = 0
    has_uncapped_category = False

    if category_results:
        cat_map: dict[str, dict[str, Any]] = {
            c["category"]: c for c in category_results if "category" in c
        }

        # Found Uncapped Liability escalates contract immediately
        uncapped = cat_map.get("Uncapped Liability")
        if uncapped and uncapped.get("found"):
            has_uncapped_category = True
            cat_bonus_points += 25
            top_reasons.append("Uncapped Liability found")

        # Documented missing-protection checks
        for cat_name, (sig_name, penalty_pts) in MISSING_PROTECTION_PENALTIES.items():
            entry = cat_map.get(cat_name)
            if entry is not None and not entry.get("found", False):
                cat_bonus_points += penalty_pts
                reason_text = f"No {cat_name} found"
                top_reasons.append(reason_text)
                missing_signals.append(
                    FiredSignal(
                        signal=sig_name,
                        matched=f"Not found in contract above threshold",
                        points=penalty_pts,
                        explanation=explain_signal(sig_name),
                        start=None,
                        end=None,
                    )
                )

    # Collect highest-risk clause reasons
    sorted_clauses = sorted(
        clause_results,
        key=lambda c: int(c.get("risk", c).get("points", 0)),
        reverse=True,
    )
    for item in sorted_clauses:
        risk_obj = item.get("risk", item)
        if risk_obj.get("level") == "High" and len(top_reasons) < 5:
            heading = item.get("heading") or item.get("type") or "Clause"
            ctype = item.get("type") or risk_obj.get("base_type", "")
            reason = f"High-risk clause: {heading} ({ctype}, {risk_obj.get('points', 0)} pts)"
            if reason not in top_reasons:
                top_reasons.append(reason)

    # Dominant-clause weighted score (cannot average away a single High clause)
    max_clause_pts = max(clause_points) if clause_points else 0
    secondary_pts = sum(sorted(clause_points, reverse=True)[1:4])
    # Take max clause directly + 20% of next 3 highest clauses + category/missing penalties
    raw_total = int(round(max_clause_pts + 0.20 * secondary_pts + cat_bonus_points))
    total_points = min(100, max(0, raw_total))

    # Strict dominance rule: a single High clause or Uncapped Liability -> High
    if counts["High"] >= 1 or has_uncapped_category:
        level = "High"
        total_points = max(total_points, HIGH_THRESHOLD)
    elif counts["Medium"] >= 1:
        level = points_to_level(total_points)
        if level == "Low":
            level = "Medium"
    else:
        level = points_to_level(total_points)

    if not top_reasons:
        if sorted_clauses:
            top = sorted_clauses[0]
            top_risk = top.get("risk", top)
            top_reasons.append(
                f"Highest clause risk: {top_risk.get('base_type', 'Clause')} "
                f"({top_risk.get('level', 'Low')}, {top_risk.get('points', 0)} pts)"
            )
        else:
            top_reasons.append("No clauses analyzed")

    return ContractRisk(
        level=level,
        points=total_points,
        counts_by_level=counts,
        top_reasons=top_reasons,
        missing_protection_signals=missing_signals,
        rubric_version=RUBRIC_VERSION,
    )


def get_rubric_documentation() -> dict[str, Any]:
    """Return the complete rubric table for display on the About page & README."""
    return {
        "version": RUBRIC_VERSION,
        "thresholds": {
            "Low": f"0 to {LOW_THRESHOLD - 1} points",
            "Medium": f"{LOW_THRESHOLD} to {HIGH_THRESHOLD - 1} points",
            "High": f"{HIGH_THRESHOLD}+ points",
        },
        "base_risk_points": [
            {"type": k.title(), "points": v}
            for k, v in sorted(BASE_RISK_POINTS.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "linguistic_signals": [
            {"signal": name, "points": pts, "description": desc}
            for name, _re, pts, desc in _SIGNAL_SPECS
        ]
        + [
            {
                "signal": "broad_indemnity",
                "points": "10 (15 with 'any and all')",
                "description": "Broad indemnification ('indemnify and hold harmless')",
            },
            {
                "signal": "worldwide_restriction",
                "points": 8,
                "description": "'worldwide' scope inside a restrictive covenant or IP clause",
            },
            {
                "signal": "long_renewal_term",
                "points": 10,
                "description": "Renewal term of 3 years or longer",
            },
            {
                "signal": "long_notice_window",
                "points": 8,
                "description": "Notice window longer than 90 days (or > 3 months)",
            },
            {
                "signal": "high_late_fee",
                "points": 8,
                "description": f"Late fee above {LATE_FEE_MONTHLY_THRESHOLD_PCT}%/month or {LATE_FEE_ANNUAL_THRESHOLD_PCT}%/year",
            },
            {
                "signal": "mutual_balance",
                "points": -5,
                "description": "Mutual/reciprocal wording when no one-sided signal fired (base >= 8)",
            },
            {
                "signal": "liability_cap_present",
                "points": -6,
                "description": "Explicit liability cap wording in liability/indemnity clause",
            },
        ],
        "missing_protections": [
            {
                "category": cat,
                "signal": sig,
                "points": pts,
                "explanation": explain_signal(sig),
            }
            for cat, (sig, pts) in MISSING_PROTECTION_PENALTIES.items()
        ],
        "aggregation_rule": (
            "Contract points = min(100, round(max_clause_points + 0.20 * sum(next 3 highest clauses) "
            "+ category/missing-protection penalties)). Dominance rule: any single High-risk clause "
            "or found Uncapped Liability category forces overall contract risk to High so a risky "
            "clause can never be averaged away by many Low-risk clauses."
        ),
    }
