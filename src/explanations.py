"""Plain-English, neutral template explanations for clause types and risk signals.

No LLM or external API is used (Section 0 rule 2, Section 7.5). Every template
uses strictly neutral triage language — it explains what a provision or signal
typically means and never advises a user to sign or refuse a contract.
"""

from __future__ import annotations

# At least 30 frequent LEDGAR labels + the 12 CUAD risk categories.
# Keys are normalized to lowercase when looking up.
CLAUSE_TYPE_EXPLANATIONS: dict[str, str] = {
    # --- High-importance / CUAD categories & overlapping LEDGAR labels ---
    "indemnifications": (
        "This provision describes an obligation for one party to cover the other "
        "party's losses, legal costs, or third-party claims. Review who owes "
        "indemnity, which events trigger it, and whether any cap applies."
    ),
    "indemnification": (
        "This provision describes an obligation for one party to cover the other "
        "party's losses, legal costs, or third-party claims. Review who owes "
        "indemnity, which events trigger it, and whether any cap applies."
    ),
    "indemnity": (
        "This provision describes an obligation for one party to cover the other "
        "party's losses, legal costs, or third-party claims. Check whether the "
        "duty is mutual and limited to specific types of claims."
    ),
    "terminations": (
        "This clause explains how and when the agreement can be ended before its "
        "natural expiration. Review notice periods, whether cause is required, "
        "and what happens to unpaid fees or surviving obligations."
    ),
    "termination": (
        "This clause explains how and when the agreement can be ended before its "
        "natural expiration. Review notice periods, whether cause is required, "
        "and what happens to unpaid fees or surviving obligations."
    ),
    "termination for convenience": (
        "This clause lets a party end the agreement without alleging a breach, "
        "typically after giving written notice. Check whether both parties have "
        "this right and whether any early-termination fee applies."
    ),
    "limitation of liability": (
        "This clause limits the type or dollar amount of damages a party can "
        "recover if something goes wrong. Confirm whether a clear financial cap "
        "exists and which claims are excluded from it."
    ),
    "uncapped liability": (
        "This language removes or carves out a cap on financial exposure for "
        "certain obligations or breaches. Because potential losses are not "
        "capped by contract text, legal review is commonly recommended."
    ),
    "non-compete": (
        "This clause restricts a party from engaging in competing business "
        "activities, products, or markets. Check the scope, geographic area, "
        "and duration of the restriction."
    ),
    "non-solicitation": (
        "This clause restricts a party from recruiting employees or pursuing "
        "customers of the other party for a set period. Review the duration "
        "and whether it applies equally to both sides."
    ),
    "exclusivity": (
        "This clause creates an exclusive dealing obligation, limiting a party's "
        "freedom to work with, buy from, or sell to competitors. Verify the "
        "length and scope of the exclusivity commitment."
    ),
    "most favored nation": (
        "This clause requires one party to offer pricing or terms at least as "
        "favorable as those offered to other customers. Confirm how comparisons "
        "are measured and whether exceptions exist."
    ),
    "change of control": (
        "This clause addresses what happens if a party is acquired, merged, or "
        "sells substantially all of its assets, such as consent or termination "
        "rights. Check whether notice or prior approval is triggered."
    ),
    "anti-assignment": (
        "This clause limits whether a party can transfer the contract to someone "
        "else without the other party's consent. Note any carve-outs for "
        "affiliates, mergers, or acquisitions."
    ),
    "assignments": (
        "This clause governs when and how rights or obligations under the "
        "contract may be transferred to a third party. Check whether prior "
        "written consent is required."
    ),
    "assignability": (
        "This clause governs whether the contract can be transferred to another "
        "party. Confirm whether consent is required and whether exceptions apply "
        "for corporate reorganizations."
    ),
    "ip ownership assignment": (
        "This clause transfers ownership of intellectual property (such as code, "
        "designs, or inventions) from one party to another. Verify whether "
        "pre-existing background IP is carved out."
    ),
    "intellectual property": (
        "This clause defines ownership, licensing, or restrictions covering "
        "patents, copyrights, trademarks, or trade secrets. Check what IP is "
        "transferred versus licensed."
    ),
    "renewal term": (
        "This clause explains whether and how the contract extends after the "
        "initial term ends, including automatic renewals. Check the renewal "
        "length and the deadline to opt out."
    ),
    "term": (
        "This clause specifies how long the agreement stays in effect and when "
        "it begins and ends. Check whether it renews automatically or requires "
        "active extension."
    ),
    "governing law": (
        "This clause specifies which jurisdiction's laws will be used to "
        "interpret the agreement. Consider whether that legal system is "
        "familiar and practical for your location."
    ),
    "governing laws": (
        "This clause specifies which jurisdiction's laws will be used to "
        "interpret the agreement. Note that a foreign governing law can add "
        "cost or complexity if a dispute arises."
    ),
    "confidentiality": (
        "This clause requires one or both parties to protect non-public "
        "information shared during the relationship. Check how long the duty "
        "lasts and what standard exclusions apply."
    ),
    "confidential information": (
        "This clause defines what counts as confidential information and how it "
        "must be protected. Confirm whether the obligation is mutual and has a "
        "clear time limit."
    ),
    "notices": (
        "This clause specifies how formal legal notices (such as breach or "
        "termination notices) must be delivered and to which addresses. Missing "
        "the required method can affect whether notice is valid."
    ),
    "severability": (
        "This standard boilerplate clause states that if one provision is held "
        "invalid, the rest of the agreement remains in effect. It is generally "
        "intended to preserve contract stability."
    ),
    "amendments": (
        "This clause explains how the agreement can be modified—typically only "
        "by a written document signed by both parties. Check whether either "
        "party can change terms unilaterally."
    ),
    "modifications": (
        "This clause sets the rules for changing the contract after signing. "
        "Confirm that changes require mutual written agreement rather than "
        "one-sided updates."
    ),
    "waivers": (
        "This clause explains when a party gives up a right or when failing to "
        "enforce a term does not permanently forfeit that right. Watch for "
        "clauses that waive specific legal remedies."
    ),
    "entire agreements": (
        "This integration clause states that the written contract represents "
        "the complete agreement and supersedes prior emails or discussions. "
        "Confirm that any verbal promises are written into the document."
    ),
    "counterparts": (
        "This administrative clause allows parties to sign separate copies of "
        "the contract (including electronically) that together form one binding "
        "agreement."
    ),
    "force majeure": (
        "This clause excuses performance when extraordinary events outside a "
        "party's control (such as natural disasters) occur. Check which events "
        "qualify and whether payment obligations remain."
    ),
    "arbitration": (
        "This clause requires disputes to be resolved through private "
        "arbitration instead of regular court proceedings. Check the seat, "
        "rules, cost allocation, and whether arbitration is binding."
    ),
    "dispute resolution": (
        "This clause outlines the process for resolving disagreements, such as "
        "negotiation, mediation, arbitration, or litigation. Note the required "
        "venue and governing rules."
    ),
    "jurisdiction": (
        "This clause names the courts or venues where legal disputes may be "
        "filed. Review whether traveling to or litigating in that venue would "
        "be burdensome."
    ),
    "payments": (
        "This clause covers how, when, and in what amount fees or expenses must "
        "be paid. Check invoicing deadlines, currency, taxes, and any late-fee "
        "provisions."
    ),
    "fees": (
        "This clause defines the pricing, billing schedule, or fee structure "
        "under the agreement. Confirm whether fees can increase during renewal "
        "terms."
    ),
    "expenses": (
        "This clause describes which out-of-pocket costs are reimbursable and "
        "whether advance approval or receipts are required."
    ),
    "taxes": (
        "This clause allocates responsibility for sales, VAT, withholding, or "
        "other taxes connected to payments under the agreement."
    ),
    "warranties": (
        "This clause records promises about the quality, legality, or "
        "performance of goods or services. Notice any broad disclaimers that "
        "limit implied warranties."
    ),
    "representations": (
        "This clause records factual statements that a party confirms are true "
        "when signing the agreement, such as having authority to enter into it."
    ),
    "insurance": (
        "This clause requires one or both parties to maintain specified types "
        "and amounts of insurance coverage during the agreement."
    ),
    "compliance with laws": (
        "This clause obligates the parties to follow applicable laws and "
        "regulations while performing the contract."
    ),
    "independent contractors": (
        "This clause states that the parties are independent businesses rather "
        "than employer and employee, partners, or joint venturers."
    ),
    "survival": (
        "This clause lists which obligations (such as confidentiality or "
        "indemnity) continue to apply even after the contract ends."
    ),
    "publicity": (
        "This clause governs whether a party may use the other party's name, "
        "logo, or press releases for marketing purposes."
    ),
    "licenses": (
        "This clause grants permission to use software, content, or other "
        "intellectual property under defined terms. Check whether the license "
        "is exclusive, revocable, or perpetual."
    ),
    "audits": (
        "This clause allows one party to inspect records or systems to verify "
        "compliance or payments. Review notice requirements, frequency, and "
        "who pays for the audit."
    ),
    "records": (
        "This clause requires a party to maintain accurate books, logs, or "
        "documentation for a specified retention period."
    ),
    "definitions": (
        "This clause defines capitalized terms used throughout the contract. "
        "Definitions can materially narrow or expand obligations elsewhere in "
        "the document."
    ),
    "headings": (
        "This administrative clause states that section titles are for "
        "convenience only and do not alter the legal meaning of the text."
    ),
    "terms": (
        "This clause defines the duration, start date, or renewal framework of "
        "the agreement. Check the initial commitment length and opt-out deadlines."
    ),
    "insurances": (
        "This clause sets out required insurance policies, coverage amounts, "
        "or proof-of-insurance obligations for one or both parties."
    ),
    "litigations": (
        "This clause addresses pending, threatened, or potential lawsuits and "
        "legal proceedings affecting a party's representations or obligations."
    ),
    "further assurances": (
        "This boilerplate clause asks parties to sign follow-up documents or take "
        "reasonable extra steps needed to carry out the agreed terms."
    ),
    "general": (
        "This miscellaneous provision covers general contractual mechanics such "
        "as interpretation, relationship of the parties, or administrative rules."
    ),
    "use of proceeds": (
        "This finance-related clause explains how funds raised or paid under "
        "the agreement are permitted to be spent."
    ),
    "waiver of jury trials": (
        "This clause states that the parties give up the right to have a civil "
        "dispute decided by a jury, leaving decisions to a judge or arbitrator."
    ),
    "no conflicts": (
        "This representation confirms that signing the agreement does not violate "
        "another contract, corporate charter, or law binding on the party."
    ),
    "financial statements": (
        "This clause requires delivery or accuracy of balance sheets, income "
        "statements, or periodic financial reporting."
    ),
    "remedies": (
        "This clause outlines what legal or practical actions a party may pursue "
        "if the other side breaches the agreement, such as injunctive relief."
    ),
    "base salary": (
        "This employment-compensation clause states the fixed periodic pay rate "
        "and payroll frequency before bonuses or benefits."
    ),
    "releases": (
        "This clause records a party giving up existing or potential legal claims "
        "against the other party. Review the scope and timing carefully."
    ),
    "authorizations": (
        "This clause confirms that the signatory or entity has obtained internal "
        "or regulatory approvals needed to enter into the agreement."
    ),
    "disclosures": (
        "This clause describes information a party must disclose to the other "
        "side or carve-outs explaining what has already been disclosed."
    ),
    "binding effects": (
        "This clause states that the contract binds the signing parties and, "
        "typically, their permitted successors and assigns."
    ),
    "general / unclassified": (
        "This segment did not clearly match a standard legal provision type. "
        "Manual review is recommended if the text appears operationally important."
    ),
}

# Documented generic fallback for labels outside the curated dictionary (Section 7.5)
GENERIC_CLAUSE_TEMPLATE: str = (
    "Predicted provision type: '{label}'. No curated plain-English template is "
    "defined for this specific label yet (documented generic fallback); review "
    "the clause wording directly to confirm its obligations and scope."
)

# One neutral plain-English explanation per risk rubric signal (Section 7.5)
SIGNAL_EXPLANATIONS: dict[str, str] = {
    "sole_discretion": (
        "'Sole discretion' means one party can make a decision on its own "
        "without needing the other party's agreement or a stated reason."
    ),
    "unilateral": (
        "This language suggests an action or change can be taken by one side "
        "only, rather than mutually by both parties."
    ),
    "without_notice": (
        "'Without notice' means a party may take the stated action immediately "
        "without giving advance warning to the other side."
    ),
    "without_cause": (
        "'Without cause' means an agreement may be ended even if the other "
        "party has fulfilled all of its obligations."
    ),
    "at_any_time": (
        "'At any time' allows an action or termination whenever the acting "
        "party chooses, reducing schedule predictability."
    ),
    "unlimited_scope": (
        "Terms such as 'unlimited', 'uncapped', or 'without limitation' mean "
        "no dollar ceiling or upper boundary is stated for the exposure or scope."
    ),
    "perpetual_irrevocable": (
        "Terms like 'perpetual' or 'irrevocable' indicate a right or duty "
        "that lasts indefinitely and generally cannot be taken back later."
    ),
    "worldwide_restriction": (
        "A 'worldwide' geographic restriction in a restrictive covenant or IP "
        "clause can limit activities across all markets without regional bounds."
    ),
    "auto_renewal": (
        "'Automatically renew' means the contract extends itself for another "
        "term unless someone actively cancels before the deadline."
    ),
    "long_renewal_term": (
        "A renewal period of three years or longer can lock parties into the "
        "agreement for an extended time after the initial term."
    ),
    "long_notice_window": (
        "A notice window longer than 90 days requires canceling far in advance "
        "to avoid being locked into another term."
    ),
    "waiver_clause": (
        "Waiver language indicates a party is giving up a legal right, claim, "
        "or procedural protection such as a jury trial."
    ),
    "binding_arbitration": (
        "'Binding arbitration' moves disputes out of public courts into a "
        "private forum with limited grounds for appeal."
    ),
    "broad_indemnity": (
        "'Indemnify and hold harmless' combined with broad phrasing ('any and "
        "all') shifts wide responsibility for claims and losses onto one side."
    ),
    "liquidated_damages": (
        "'Liquidated damages' sets a predetermined payout amount for breach, "
        "which can create significant fixed financial exposure."
    ),
    "high_late_fee": (
        "A late fee above the documented rubric threshold (1.5% per month or "
        "18% per year) can accumulate substantial extra cost on overdue amounts."
    ),
    "foreign_governing_law": (
        "This clause selects a specific US state or foreign jurisdiction's law, "
        "which may add complexity or legal cost for local parties."
    ),
    "mutual_balance": (
        "Balanced wording such as 'each party' or 'mutual' indicates the "
        "obligation appears to apply symmetrically to both sides."
    ),
    "liability_cap_present": (
        "This wording indicates an explicit ceiling or cap on liability is "
        "present in the clause."
    ),
    "missing_limitation_of_liability": (
        "No Limitation Of Liability (Cap On Liability) provision was found "
        "above the model threshold. Without an explicit cap, financial exposure "
        "may not be bounded in the contract text."
    ),
    "missing_termination": (
        "No Termination For Convenience clause was found above the threshold. "
        "Check whether the contract provides another exit mechanism."
    ),
    "missing_governing_law": (
        "No Governing Law provision was found above the threshold. An omitted "
        "governing-law clause can leave dispute rules uncertain."
    ),
    "uncapped_liability_category": (
        "Text matching Uncapped Liability was found in the contract, which "
        "flags potentially unbounded financial responsibility for review."
    ),
}

GENERIC_SIGNAL_TEMPLATE: str = (
    "Risk signal '{signal}' was triggered by the matched wording. Review this "
    "phrase in context to confirm its practical impact."
)

# Forbidden advice phrases checked by tests/test_explanations.py (Section 14)
FORBIDDEN_ADVICE_PHRASES: tuple[str, ...] = (
    "you should sign",
    "do not sign",
    "don't sign",
    "this is illegal",
    "refuse to sign",
    "definitely sign",
    "must sign",
)


def explain_clause_type(label: str) -> str:
    """Return a neutral plain-English explanation for a clause/provision label.

    Uses the documented generic fallback template (and states so explicitly)
    if ``label`` is not in ``CLAUSE_TYPE_EXPLANATIONS``.
    """
    cleaned = (label or "").strip()
    if not cleaned:
        return CLAUSE_TYPE_EXPLANATIONS["general / unclassified"]
    key = cleaned.lower()
    if key in CLAUSE_TYPE_EXPLANATIONS:
        return CLAUSE_TYPE_EXPLANATIONS[key]
    return GENERIC_CLAUSE_TEMPLATE.format(label=cleaned)


def explain_signal(signal: str) -> str:
    """Return a neutral plain-English explanation for a fired risk signal."""
    key = (signal or "").strip().lower()
    if key in SIGNAL_EXPLANATIONS:
        return SIGNAL_EXPLANATIONS[key]
    return GENERIC_SIGNAL_TEMPLATE.format(signal=signal)


def has_curated_template(label: str) -> bool:
    """Return True if ``label`` has a curated (non-fallback) explanation template."""
    return (label or "").strip().lower() in CLAUSE_TYPE_EXPLANATIONS
