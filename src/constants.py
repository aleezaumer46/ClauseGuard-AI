"""Shared constants for ClauseGuard.

Contains the exact 12 CUAD risk categories (Section 5.3), official CUAD
question phrasings, privacy/size limits (Section 9), reproducibility seed,
and the mandatory legal disclaimer.
"""

from __future__ import annotations

SEED: int = 42

RUBRIC_VERSION: str = "1.0.0-frozen"

# Legal disclaimer (Section 0 rule 4, Section 15, Appendix B)
DISCLAIMER_SHORT: str = (
    "ClauseGuard is a document-analysis and risk-triage tool, not legal advice."
)
DISCLAIMER_FULL: str = (
    "ClauseGuard is a document-analysis and risk-triage tool, not legal advice. "
    "It does not replace review by a qualified lawyer and must never be used as "
    "a recommendation to sign or not sign a contract."
)

# Phase 1 decision on PDF support (Section 2.2, Section 17)
PDF_SUPPORT_ENABLED: bool = False
PDF_SUPPORT_DECISION: str = (
    "TXT, CSV, and pasted text only (PDF disabled). "
    "Text extraction from multi-column or scanned PDFs can introduce hyphenation, "
    "reading-order, and whitespace drift that breaks exact character offsets. "
    "Limiting input to UTF-8 TXT/CSV and pasted text guarantees exact offset "
    "preservation into the original contract text."
)

# Bulk & upload limits (Section 9)
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB
MAX_BULK_CONTRACTS: int = 200
MAX_BULK_CLAUSES: int = 2000
BULK_CONTRACT_DELIMITER: str = "---CONTRACT---"

# Confidence / uncertainty thresholds (Section 7.6)
LOW_CLASSIFICATION_CONFIDENCE_THRESHOLD: float = 0.50
NEAR_THRESHOLD_MARGIN: float = 0.12

# Sliding-window QA defaults (Section 6.3)
QA_MAX_SEQ_LENGTH: int = 512
QA_DOC_STRIDE: int = 128

# Exact 12 CUAD risk categories (Section 5.3)
CUAD_RISK_CATEGORIES: list[str] = [
    "Termination For Convenience",
    "Change Of Control",
    "Anti-Assignment",
    "Non-Compete",
    "Exclusivity",
    "Most Favored Nation",
    "IP Ownership Assignment",
    "Indemnification",
    "Limitation Of Liability",
    "Governing Law",
    "Renewal Term",
    "Uncapped Liability",
]

# Official CUAD v1 question phrasing for each of the 12 categories.
# Category names match the exact text inside CUAD's SQuAD-style questions
# (verified during dataset audit in training/audit_datasets.py).
CUAD_CATEGORY_QUESTIONS: dict[str, str] = {
    "Termination For Convenience": (
        'Highlight the parts (if any) of this contract related to '
        '"Termination For Convenience" that should be reviewed by a lawyer. '
        'Details: Can one party terminate this contract without cause '
        '(solely by giving a notice and allowing a waiting period to expire)?'
    ),
    "Change Of Control": (
        'Highlight the parts (if any) of this contract related to '
        '"Change Of Control" that should be reviewed by a lawyer. '
        'Details: Does one party have the right to terminate or is consent '
        'or notice required of the counterparty if such party undergoes a '
        'change of control, such as a merger, stock sale, transfer of all '
        'or substantially all of its assets or business, or assignment by '
        'operation of law?'
    ),
    "Anti-Assignment": (
        'Highlight the parts (if any) of this contract related to '
        '"Anti-Assignment" that should be reviewed by a lawyer. '
        'Details: Is consent or notice required of a party if the contract '
        'is assigned to a third party?'
    ),
    "Non-Compete": (
        'Highlight the parts (if any) of this contract related to '
        '"Non-Compete" that should be reviewed by a lawyer. '
        'Details: Is there a restriction on the ability of a party to compete '
        'with the counterparty or operate in a certain geography or business '
        'or technology sector?'
    ),
    "Exclusivity": (
        'Highlight the parts (if any) of this contract related to '
        '"Exclusivity" that should be reviewed by a lawyer. '
        'Details: Is there an exclusive dealing commitment with the '
        'counterparty? This includes a commitment to procure all '
        '"requirements" from one party of certain technology, goods, or '
        'services or a prohibition on licensing or selling technology, '
        'goods or services to third parties, or a prohibition on '
        'collaborating or working with other parties, whether during the '
        'contract or after the contract ends (or both).'
    ),
    "Most Favored Nation": (
        'Highlight the parts (if any) of this contract related to '
        '"Most Favored Nation" that should be reviewed by a lawyer. '
        'Details: Is there a clause that if a third party gets better terms '
        'on the licensing or sale of technology/goods/services described in '
        'the contract, the buyer of such technology/goods/services under '
        'the contract shall be entitled to those better terms?'
    ),
    "IP Ownership Assignment": (
        'Highlight the parts (if any) of this contract related to '
        '"IP Ownership Assignment" that should be reviewed by a lawyer. '
        'Details: Does intellectual property created by one party become '
        'the property of the counterparty, either per the terms of the '
        'contract or upon the occurrence of certain events?'
    ),
    "Indemnification": (
        'Highlight the parts (if any) of this contract related to '
        '"Indemnification" that should be reviewed by a lawyer. '
        'Details: Is there a clause that grants indemnification for losses '
        'or third-party claims?'
    ),
    "Limitation Of Liability": (
        'Highlight the parts (if any) of this contract related to '
        '"Limitation Of Liability" that should be reviewed by a lawyer. '
        'Details: Does the contract include a cap on liability upon the '
        'breach of a party\'s obligation? This includes time limitation for '
        'the counterparty to bring claims or maximum amount for recovery.'
    ),
    "Governing Law": (
        'Highlight the parts (if any) of this contract related to '
        '"Governing Law" that should be reviewed by a lawyer. '
        'Details: Which state/country\'s law governs the interpretation of '
        'the contract?'
    ),
    "Renewal Term": (
        'Highlight the parts (if any) of this contract related to '
        '"Renewal Term" that should be reviewed by a lawyer. '
        'Details: What is the renewal term after the initial term expires? '
        'This includes automatic extensions and unilateral extensions with '
        'prior notice.'
    ),
    "Uncapped Liability": (
        'Highlight the parts (if any) of this contract related to '
        '"Uncapped Liability" that should be reviewed by a lawyer. '
        'Details: Is a party\'s liability uncapped upon the breach of its '
        'obligation in the contract? This also includes uncap liability for '
        'a particular type of breach such as IP infringement or breach of '
        'confidentiality obligation.'
    ),
}

# Mapping note for CUAD v1 exact question labels.
# Note: In CUAD v1 SQuAD JSON, "Cap On Liability" is the official label for
# capped liability (Section 5.3 explicitly instructs: "Limitation Of Liability
# (where present in the chosen CUAD label set; otherwise the closest liability
# category, documented)"). We also map "Liquidated Damages" / "Audit Rights"
# never silently — only exact matches or explicitly documented aliases below.
CUAD_CATEGORY_ALIASES: dict[str, list[str]] = {
    "Termination For Convenience": ["Termination For Convenience"],
    "Change Of Control": ["Change Of Control"],
    "Anti-Assignment": ["Anti-Assignment"],
    "Non-Compete": ["Non-Compete"],
    "Exclusivity": ["Exclusivity"],
    "Most Favored Nation": ["Most Favored Nation"],
    "IP Ownership Assignment": ["Ip Ownership Assignment", "IP Ownership Assignment"],
    "Indemnification": ["Indemnification"],
    "Limitation Of Liability": ["Limitation Of Liability", "Cap On Liability"],
    "Governing Law": ["Governing Law"],
    "Renewal Term": ["Renewal Term"],
    "Uncapped Liability": ["Uncapped Liability"],
}

# Risk levels ordered from lowest to highest
RISK_LEVELS: list[str] = ["Low", "Medium", "High"]

# Canonical project paths (relative to repo root)
DATASET_AUDIT_PATH: str = "results/dataset_audit.json"
EVALUATION_METRICS_PATH: str = "results/evaluation_metrics.json"
ERROR_ANALYSIS_PATH: str = "results/error_analysis.md"
SPLIT_MANIFEST_PATH: str = "data/processed/split_manifest.json"
MODEL_METADATA_PATH: str = "models/model_metadata.json"
RISK_TEST_PATH: str = "data/risk_test.csv"
