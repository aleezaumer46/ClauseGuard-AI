"""Full contract analysis orchestration and JSON/CSV/HTML report exports.

Implements Section 9 (bulk processing), Section 10 (internal API), and
Appendix B (canonical JSON output shape with mandatory legal disclaimer).
All processing runs strictly in memory — nothing is written to disk or sent
to any external service.
"""

from __future__ import annotations

import csv
import html
import io
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.classify import (
    ModelBundle,
    ModelNotTrainedError,
    classify_clause,
    get_cached_bundle,
)
from src.constants import (
    BULK_CONTRACT_DELIMITER,
    DISCLAIMER_FULL,
    DISCLAIMER_SHORT,
    MAX_BULK_CLAUSES,
    MAX_BULK_CONTRACTS,
    MAX_UPLOAD_BYTES,
)
from src.explanations import explain_clause_type
from src.extract import extract_risk_clauses, load_extraction_model
from src.preprocessing import segment_contract
from src.risk import score_clause, score_contract


@dataclass(frozen=True)
class ContractReport:
    """Structured analysis result for a full contract."""

    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.data


def analyze_single_clause(
    text: str,
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Analyze a single clause: classify, risk-score with offsets, and explain."""
    if not text or not text.strip():
        raise ValueError("Clause text must not be empty.")

    active = bundle if bundle is not None else get_cached_bundle()
    classification = classify_clause(text, bundle=active)
    risk = score_clause(text, classification.label)

    return {
        "text": text,
        "type": classification.label,
        "confidence": classification.confidence,
        "top3": classification.top3,
        "low_confidence": classification.low_confidence,
        "confidence_note": classification.confidence_note,
        "model_name": classification.model_name,
        "model_type": classification.model_type,
        "risk": risk.to_dict(),
        "explanation": explain_clause_type(classification.label),
        "disclaimer": DISCLAIMER_SHORT,
    }


def analyze_contract(
    text: str,
    document_id: str = "contract_1",
    bundle: ModelBundle | None = None,
) -> ContractReport:
    """Run the full pipeline on a contract text while preserving exact offsets.

    Pipeline steps:
    1. Segment into clauses with exact character offsets.
    2. Classify each clause (top-3 + confidence + uncertainty note).
    3. Score each clause with the frozen transparent risk rubric.
    4. Extract the 12 CUAD risk categories (with exact evidence spans or
       explicitly flagged as not found above threshold).
    5. Aggregate into contract-level risk (dominant clause + missing checks).
    """
    if not text or not text.strip():
        raise ValueError("Contract text must not be empty.")

    active = bundle if bundle is not None else get_cached_bundle()
    if not active.is_classifier_ready:
        raise ModelNotTrainedError(
            active.load_error or "Model not trained yet."
        )

    clauses = segment_contract(text)
    clause_results: list[dict[str, Any]] = []

    for clause in clauses:
        cls = classify_clause(clause.text, bundle=active)
        risk = score_clause(clause.text, cls.label)
        clause_results.append(
            {
                "index": clause.index,
                "heading": clause.heading,
                "text": clause.text,
                "start": clause.start,
                "end": clause.end,
                "type": cls.label,
                "confidence": cls.confidence,
                "top3": cls.top3,
                "low_confidence": cls.low_confidence,
                "confidence_note": cls.confidence_note,
                "risk": risk.to_dict(),
                "explanation": explain_clause_type(cls.label),
            }
        )

    categories_raw = extract_risk_clauses(text)
    category_results = [c.to_dict() for c in categories_raw]
    extraction_meta = load_extraction_model()

    contract_risk = score_contract(clause_results, category_results=category_results)

    payload: dict[str, Any] = {
        "document_id": document_id,
        "contract_risk": contract_risk.to_dict(),
        "categories": category_results,
        "clauses": clause_results,
        "models_used": {
            "classifier": active.classifier_name or active.classifier_type,
            "classifier_type": active.classifier_type,
            "extraction": extraction_meta.get("model_name"),
            "extraction_method": extraction_meta.get("method"),
        },
        "summary": {
            "total_clauses": len(clause_results),
            "found_categories": sum(1 for c in category_results if c["found"]),
            "missing_categories": sum(1 for c in category_results if not c["found"]),
            "risk_counts": contract_risk.counts_by_level,
        },
        "disclaimer": DISCLAIMER_SHORT,
        "disclaimer_full": DISCLAIMER_FULL,
    }
    return ContractReport(data=payload)


def parse_bulk_txt(
    raw_bytes: bytes,
    filename: str = "upload.txt",
    delimiter: str = BULK_CONTRACT_DELIMITER,
) -> list[dict[str, str]]:
    """Parse a UTF-8 TXT file into contract items (delimiter-separated or single)."""
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File '{filename}' exceeds the 5 MB upload limit.")
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File '{filename}' is not valid UTF-8 text.") from exc

    if delimiter in decoded:
        parts = decoded.split(delimiter)
        return [
            {"id": f"{filename}#part_{idx}", "text": part.strip()}
            for idx, part in enumerate(parts, start=1)
        ]
    return [{"id": filename, "text": decoded.strip()}]


def parse_bulk_csv(
    raw_bytes: bytes,
    text_column: str | None = None,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Parse a UTF-8 (BOM accepted) CSV into items, preserving extra columns.

    Auto-detects ``text``, ``contract``, or ``clause`` when ``text_column`` is
    omitted. Raises ``ValueError`` with a clear message on malformed CSV or
    missing text column.
    """
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded CSV exceeds the 5 MB upload limit.")
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV file is not valid UTF-8 text.") from exc

    if not decoded.strip():
        raise ValueError("CSV file is empty.")

    try:
        reader = csv.DictReader(io.StringIO(decoded))
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("CSV file has no header row.")
        rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV file: {exc}") from exc

    chosen = (text_column or "").strip()
    if not chosen:
        lower_map = {col.lower().strip(): col for col in fieldnames}
        for candidate in ("text", "contract", "clause"):
            if candidate in lower_map:
                chosen = lower_map[candidate]
                break

    if not chosen or chosen not in fieldnames:
        raise ValueError(
            f"Text column not found. Available columns: {', '.join(fieldnames)}. "
            "Include a 'text', 'contract', or 'clause' column or specify it explicitly."
        )

    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        extra = {k: v for k, v in row.items() if k != chosen}
        item_id = str(row.get("id") or row.get("doc_id") or f"row_{idx}")
        items.append(
            {
                "id": item_id,
                "text": (row.get(chosen) or "").strip(),
                "extra": extra,
            }
        )
    return items, chosen, list(fieldnames)


def analyze_bulk(
    items: list[dict[str, Any]],
    mode: str = "contract",
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Analyze multiple contracts or clauses with strict size/count guards.

    Empty items are preserved in the output with ``status = "skipped_empty"``
    (Section 9). Returns per-item results plus aggregated chart counts.
    """
    limit = MAX_BULK_CONTRACTS if mode == "contract" else MAX_BULK_CLAUSES
    if len(items) > limit:
        raise ValueError(
            f"Too many items ({len(items)}). Maximum allowed in {mode} mode is {limit}."
        )

    active = bundle if bundle is not None else get_cached_bundle()
    if not active.is_classifier_ready:
        raise ModelNotTrainedError(
            active.load_error or "Model not trained yet."
        )

    risk_dist: Counter[str] = Counter({"Low": 0, "Medium": 0, "High": 0})
    clause_type_counts: Counter[str] = Counter()
    signal_counts: Counter[str] = Counter()
    missing_cat_counts: Counter[str] = Counter()

    results: list[dict[str, Any]] = []
    processed = 0
    skipped = 0

    for idx, item in enumerate(items, start=1):
        doc_id = str(item.get("id") or f"item_{idx}")
        text = str(item.get("text") or "")
        extra = item.get("extra", {})

        if not text.strip():
            skipped += 1
            results.append(
                {
                    "id": doc_id,
                    "status": "skipped_empty",
                    "risk_level": None,
                    "risk_points": None,
                    "total_clauses": 0,
                    "extra": extra,
                }
            )
            continue

        processed += 1
        if mode == "clause":
            res = analyze_single_clause(text, bundle=active)
            lvl = res["risk"]["level"]
            risk_dist[lvl] += 1
            clause_type_counts[res["type"]] += 1
            for sig in res["risk"]["signals"]:
                signal_counts[sig["signal"]] += 1
            results.append(
                {
                    "id": doc_id,
                    "status": "ok",
                    "type": res["type"],
                    "confidence": res["confidence"],
                    "risk_level": lvl,
                    "risk_points": res["risk"]["points"],
                    "signals": res["risk"]["signals"],
                    "explanation": res["explanation"],
                    "total_clauses": 1,
                    "report": {
                        "document_id": doc_id,
                        "clauses": [
                            {
                                "index": 1,
                                "heading": "Clause",
                                "type": res["type"],
                                "confidence": res["confidence"],
                                "risk": res["risk"],
                            }
                        ],
                    },
                    "extra": extra,
                }
            )
        else:
            report = analyze_contract(text, document_id=doc_id, bundle=active).to_dict()
            lvl = report["contract_risk"]["level"]
            risk_dist[lvl] += 1
            for cl in report["clauses"]:
                clause_type_counts[cl["type"]] += 1
                for sig in cl["risk"]["signals"]:
                    signal_counts[sig["signal"]] += 1
            for cat in report["categories"]:
                if not cat["found"]:
                    missing_cat_counts[cat["category"]] += 1
            results.append(
                {
                    "id": doc_id,
                    "status": "ok",
                    "risk_level": lvl,
                    "risk_points": report["contract_risk"]["points"],
                    "total_clauses": report["summary"]["total_clauses"],
                    "found_categories": report["summary"]["found_categories"],
                    "missing_categories": report["summary"]["missing_categories"],
                    "top_reasons": report["contract_risk"]["top_reasons"],
                    "report": report,
                    "extra": extra,
                }
            )

    return {
        "mode": mode,
        "summary": {
            "total_items": len(items),
            "processed": processed,
            "skipped_empty": skipped,
        },
        "charts": {
            "risk_distribution": dict(risk_dist),
            "top_clause_types": clause_type_counts.most_common(12),
            "top_risk_signals": signal_counts.most_common(12),
            "missing_categories": missing_cat_counts.most_common(12),
        },
        "items": results,
        "disclaimer": DISCLAIMER_SHORT,
        "disclaimer_full": DISCLAIMER_FULL,
    }


def report_to_csv(report: dict[str, Any]) -> str:
    """Export a single contract report as CSV (one row per clause + disclaimer)."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "document_id",
            "clause_index",
            "heading",
            "type",
            "confidence",
            "risk_level",
            "risk_points",
            "fired_signals",
            "disclaimer",
        ]
    )
    doc_id = report.get("document_id", "contract_1")
    for cl in report.get("clauses", []):
        sigs = "; ".join(
            f"{s['signal']} ({s['matched']}, {s['points']:+d})"
            for s in cl.get("risk", {}).get("signals", [])
        )
        writer.writerow(
            [
                doc_id,
                cl.get("index", ""),
                cl.get("heading", ""),
                cl.get("type", ""),
                cl.get("confidence", ""),
                cl.get("risk", {}).get("level", ""),
                cl.get("risk", {}).get("points", ""),
                sigs,
                DISCLAIMER_SHORT,
            ]
        )
    return output.getvalue()


def bulk_to_csv(bulk_result: dict[str, Any]) -> str:
    """Export bulk analysis results as CSV (one row per clause, keeping skipped)."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "document_id",
            "status",
            "clause_index",
            "heading",
            "type",
            "confidence",
            "risk_level",
            "risk_points",
            "fired_signals",
            "disclaimer",
        ]
    )
    for item in bulk_result.get("items", []):
        doc_id = item.get("id", "")
        if item.get("status") == "skipped_empty":
            writer.writerow(
                [doc_id, "skipped_empty", "", "", "", "", "", "", "", DISCLAIMER_SHORT]
            )
            continue
        clauses = item.get("report", {}).get("clauses", [])
        for cl in clauses:
            sigs = "; ".join(
                f"{s['signal']} ({s['matched']}, {s['points']:+d})"
                for s in cl.get("risk", {}).get("signals", [])
            )
            writer.writerow(
                [
                    doc_id,
                    "ok",
                    cl.get("index", ""),
                    cl.get("heading", ""),
                    cl.get("type", ""),
                    cl.get("confidence", ""),
                    cl.get("risk", {}).get("level", ""),
                    cl.get("risk", {}).get("points", ""),
                    sigs,
                    DISCLAIMER_SHORT,
                ]
            )
    return output.getvalue()


def _badge_color(level: str) -> str:
    return {"High": "#c62828", "Medium": "#b45309", "Low": "#15803d"}.get(level, "#475569")


def _badge_bg(level: str) -> str:
    return {"High": "#fef2f2", "Medium": "#fffbeb", "Low": "#f0fdf4"}.get(level, "#f1f5f9")


def report_to_html(report: dict[str, Any]) -> str:
    """Render a standalone, printable HTML contract risk report with disclaimer."""
    cr = report.get("contract_risk", {})
    lvl = cr.get("level", "Low")
    reasons_html = "".join(
        f"<li>{html.escape(str(r))}</li>" for r in cr.get("top_reasons", [])
    )

    cat_rows: list[str] = []
    for c in report.get("categories", []):
        status = "Found" if c.get("found") else "Not found above threshold"
        span_txt = html.escape(c["span"]["text"]) if c.get("span") else "—"
        note = f" <em>({html.escape(c['uncertainty_note'])})</em>" if c.get("uncertainty_note") else ""
        cat_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(c['category'])}</strong></td>"
            f"<td>{status}{note}</td>"
            f"<td>{c.get('score', 0):.2f}</td>"
            f"<td>{span_txt}</td>"
            f"</tr>"
        )

    clause_rows: list[str] = []
    for cl in report.get("clauses", []):
        r = cl.get("risk", {})
        c_lvl = r.get("level", "Low")
        sigs = ", ".join(
            f"{html.escape(s['signal'])} ('{html.escape(s['matched'])}', {s['points']:+d})"
            for s in r.get("signals", [])
        ) or "Base type score only"
        clause_rows.append(
            f"<tr>"
            f"<td>{cl.get('index', '')}</td>"
            f"<td>{html.escape(cl.get('heading', ''))}</td>"
            f"<td>{html.escape(cl.get('type', ''))}<br><small>{cl.get('confidence', 0)*100:.1f}%</small></td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"font-weight:600;color:{_badge_color(c_lvl)};background:{_badge_bg(c_lvl)};'>"
            f"{html.escape(c_lvl)} ({r.get('points', 0)} pts)</span></td>"
            f"<td>{sigs}</td>"
            f"<td>{html.escape(cl.get('explanation', ''))}</td>"
            f"</tr>"
        )

    models_used = report.get("models_used", {})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ClauseGuard Report — {html.escape(str(report.get('document_id', 'Contract')))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; max-width: 1050px; margin: 24px auto; padding: 0 20px; line-height: 1.5; }}
  h1, h2 {{ color: #0f172a; }}
  .header {{ border-bottom: 2px solid #0f766e; padding-bottom: 12px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: baseline; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 1rem; color: {_badge_color(lvl)}; background: {_badge_bg(lvl)}; border: 1px solid {_badge_color(lvl)}; }}
  .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .disclaimer {{ margin-top: 32px; padding: 12px 16px; background: #fffbeb; border-left: 4px solid #b45309; font-size: 0.85rem; }}
  @media print {{ body {{ margin: 0; max-width: none; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>ClauseGuard — Contract Risk Report</h1>
      <p>Document: <strong>{html.escape(str(report.get('document_id', 'Contract')))}</strong> | Rubric: {html.escape(str(cr.get('rubric_version', '')))}</p>
    </div>
    <div><span class="badge">{html.escape(lvl)} Risk ({cr.get('points', 0)} pts)</span></div>
  </div>

  <div class="box">
    <h2>Summary &amp; Top Reasons</h2>
    <p><strong>Models used:</strong> Classifier = {html.escape(str(models_used.get('classifier', 'N/A')))} | Extraction = {html.escape(str(models_used.get('extraction', 'N/A')))}</p>
    <p><strong>Counts:</strong> High: {cr.get('counts_by_level', {}).get('High', 0)} &bull; Medium: {cr.get('counts_by_level', {}).get('Medium', 0)} &bull; Low: {cr.get('counts_by_level', {}).get('Low', 0)}</p>
    <ul>{reasons_html}</ul>
  </div>

  <h2>12-Category Risk Checklist (CUAD Scope)</h2>
  <table>
    <thead><tr><th>Category</th><th>Status</th><th>Score</th><th>Extracted Evidence Span</th></tr></thead>
    <tbody>{"".join(cat_rows)}</tbody>
  </table>

  <h2>Clause-by-Clause Analysis</h2>
  <table>
    <thead><tr><th>#</th><th>Heading</th><th>Type &amp; Conf.</th><th>Risk</th><th>Fired Signals</th><th>Plain-English Explanation</th></tr></thead>
    <tbody>{"".join(clause_rows)}</tbody>
  </table>

  <div class="disclaimer">
    <strong>Important Disclaimer:</strong> {html.escape(DISCLAIMER_FULL)}
    Risk levels come from a transparent, documented rubric applied to the contract text — not from lawyer-labelled risk data.
    "Not found above threshold" means the extraction method did not locate the category above its confidence threshold; it does not guarantee absence.
  </div>
</body>
</html>"""
