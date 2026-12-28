"""ClauseGuard — Local Flask Web Application (No Streamlit, No Cloud, No DB).

Run locally:
    python app.py
Then open:
    http://127.0.0.1:5000

Privacy (Section 15):
- No database, no user accounts, no analytics tracking.
- Uploaded files and pasted contracts are processed strictly in memory and
  never saved to disk or logged with content.
- No external AI API calls; all inference runs locally.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
)

from src.classify import ModelNotTrainedError, get_cached_bundle, load_models
from src.constants import (
    BULK_CONTRACT_DELIMITER,
    CUAD_RISK_CATEGORIES,
    DATASET_AUDIT_PATH,
    DISCLAIMER_FULL,
    DISCLAIMER_SHORT,
    ERROR_ANALYSIS_PATH,
    EVALUATION_METRICS_PATH,
    MAX_BULK_CLAUSES,
    MAX_BULK_CONTRACTS,
    MAX_UPLOAD_BYTES,
    PDF_SUPPORT_DECISION,
    RUBRIC_VERSION,
)
from src.extract import load_extraction_model
from src.report import (
    analyze_bulk,
    analyze_contract,
    analyze_single_clause,
    bulk_to_csv,
    parse_bulk_csv,
    parse_bulk_txt,
    report_to_csv,
    report_to_html,
)
from src.risk import get_rubric_documentation

PROJECT_ROOT = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 64  # tiny margin for multipart headers

# Keep Werkzeug request logs minimal and never log request bodies (Section 15)
logging.getLogger("werkzeug").setLevel(logging.WARNING)

# One-click example clauses (FR-05: at least 6 required)
EXAMPLE_CLAUSES: list[dict[str, str]] = [
    {
        "id": "auto_renewal",
        "title": "High-Risk Auto-Renewal",
        "tag": "High signal",
        "text": (
            "This Agreement shall automatically renew for successive five-year terms "
            "unless terminated by the Company in its sole discretion upon 120 days prior "
            "written notice."
        ),
    },
    {
        "id": "unlimited_liability",
        "title": "Unlimited Liability",
        "tag": "High signal",
        "text": (
            "The Consultant shall indemnify and hold harmless the Company from any and all "
            "claims, damages, losses, and legal expenses, with unlimited and uncapped "
            "liability, without limitation."
        ),
    },
    {
        "id": "non_compete",
        "title": "Worldwide Non-Compete",
        "tag": "High signal",
        "text": (
            "During the term and for three years thereafter, Contractor shall not compete "
            "with the Company worldwide in any related software or consulting business "
            "and waives any right to seek relief against this restriction."
        ),
    },
    {
        "id": "balanced_confidentiality",
        "title": "Balanced Confidentiality",
        "tag": "Balanced",
        "text": (
            "Each party agrees to keep the other party's Confidential Information secret "
            "for three years using the same degree of care it uses to protect its own "
            "similar information."
        ),
    },
    {
        "id": "governing_law",
        "title": "Governing Law",
        "tag": "Standard",
        "text": (
            "This Agreement shall be governed by and construed in accordance with the "
            "laws of the State of Delaware, without regard to its conflict of law rules."
        ),
    },
    {
        "id": "low_risk_standard",
        "title": "Low-Risk Standard Clause",
        "tag": "Low signal",
        "text": (
            "If any provision of this Agreement is held invalid or unenforceable by a "
            "court of competent jurisdiction, the remaining provisions shall continue in "
            "full force and effect."
        ),
    },
]

# Sample full contract for instant one-click demo on /analyze-contract
SAMPLE_FULL_CONTRACT: str = """MASTER SERVICES AGREEMENT

This Master Services Agreement is entered into as of January 15, 2026 between Acme Holdings Inc. ("Company") and Studio North LLC ("Consultant").

1. Confidentiality
Each party agrees to keep the other party's Confidential Information secret for three years using reasonable care and shall not disclose it except to authorized personnel under similar obligations.

2. IP Ownership Assignment
Consultant hereby irrevocably assigns to the Company in perpetuity all worldwide right, title, and interest in and to all deliverables, source code, and inventions created under this Agreement.

3. Non-Compete
During the term of this Agreement and for two years following expiration, Consultant agrees not to compete with the Company worldwide in any overlapping software product category.

4. Indemnification
The Consultant shall indemnify and hold harmless the Company from any and all claims, damages, losses, and expenses, without limitation, arising out of or relating to the Services.

5. Term and Renewal
This Agreement shall have an initial term of twelve months and shall automatically renew for successive five-year terms unless either party provides 120 days prior written notice of non-renewal.

6. Termination
The Company may terminate this Agreement at any time without cause and without notice in its sole discretion.

7. Payment Terms
Company shall pay undisputed invoices within thirty days of receipt. Overdue amounts shall accrue a late fee of 3% per month until paid in full.

8. Notices
All formal notices under this Agreement shall be in writing and delivered by registered mail or confirmed email to the addresses specified on the signature page.

9. Severability
If any provision of this Agreement is found unenforceable, the remaining provisions shall remain in full force and effect.
"""


def _read_json_if_exists(rel_path: str) -> dict[str, Any] | None:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_text_if_exists(rel_path: str) -> str | None:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


@app.context_processor
def inject_globals() -> dict[str, Any]:
    """Expose shared disclaimer, model status, and version info to all templates."""
    bundle = get_cached_bundle()
    ext_meta = load_extraction_model()
    return {
        "disclaimer_short": DISCLAIMER_SHORT,
        "disclaimer_full": DISCLAIMER_FULL,
        "rubric_version": RUBRIC_VERSION,
        "classifier_ready": bundle.is_classifier_ready,
        "classifier_name": bundle.classifier_name or "Model not trained yet",
        "extraction_name": ext_meta.get("model_name") or "Not initialized",
        "extraction_method": ext_meta.get("method") or "untrained",
        "pdf_decision": PDF_SUPPORT_DECISION,
    }


# ---------------------------------------------------------------------------
# Safe error handlers (never return stack traces — FR-10)
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def handle_too_large(_err: Any):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Upload exceeds the maximum allowed size of 5 MB."}), 413
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    return (
        render_template(
            "home.html",
            active_page="home",
            audit=audit,
            metrics=metrics,
            dashboard=_build_dashboard_context(audit, metrics),
            error="Upload exceeds 5 MB limit.",
        ),
        413,
    )


@app.errorhandler(404)
def handle_not_found(_err: Any):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    return (
        render_template(
            "home.html",
            active_page="home",
            audit=audit,
            metrics=metrics,
            dashboard=_build_dashboard_context(audit, metrics),
            error="The requested page was not found.",
        ),
        404,
    )


@app.errorhandler(500)
def handle_server_error(_err: Any):
    if request.path.startswith("/api/"):
        return jsonify({"error": "An unexpected internal error occurred. Please check your input format."}), 500
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    return (
        render_template(
            "home.html",
            active_page="home",
            audit=audit,
            metrics=metrics,
            dashboard=_build_dashboard_context(audit, metrics),
            error="An unexpected error occurred while processing the request.",
        ),
        500,
    )


# ---------------------------------------------------------------------------
# HTML Page Routes (Section 8 — 6 pages)
# ---------------------------------------------------------------------------
def _build_dashboard_context(
    audit: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble real, pre-sorted dashboard series directly from disk artifacts."""
    cuad_categories: list[dict[str, Any]] = []
    if metrics:
        ext = metrics.get("extraction", {})
        active_ext = ext.get("legalbert_qa") or ext.get("keyword_baseline")
        if active_ext and isinstance(active_ext.get("per_category"), dict):
            for cat, row in active_ext["per_category"].items():
                if row.get("f1") is not None:
                    cuad_categories.append(
                        {
                            "category": cat,
                            "f1": float(row["f1"]),
                            "precision": float(row.get("precision", 0.0)),
                            "recall": float(row.get("recall", 0.0)),
                            "answerable": int(row.get("support_answerable", 0)),
                            "total": int(row.get("support_total", 0)),
                        }
                    )
            cuad_categories.sort(key=lambda x: (-x["f1"], x["category"]))

    top_ledgar: list[dict[str, Any]] = []
    if audit and isinstance(audit.get("ledgar", {}).get("top_10_labels_train"), list):
        top_ledgar = list(audit["ledgar"]["top_10_labels_train"])

    return {
        "cuad_categories": cuad_categories,
        "top_ledgar": top_ledgar,
    }


@app.route("/")
def home() -> str:
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    dashboard = _build_dashboard_context(audit, metrics)
    return render_template(
        "home.html",
        active_page="home",
        audit=audit,
        metrics=metrics,
        dashboard=dashboard,
    )


@app.route("/analyze-clause")
def analyze_clause_page() -> str:
    return render_template(
        "analyze_clause.html",
        active_page="clause",
        examples=EXAMPLE_CLAUSES,
    )


@app.route("/analyze-contract")
def analyze_contract_page() -> str:
    return render_template(
        "analyze_contract.html",
        active_page="contract",
        categories=CUAD_RISK_CATEGORIES,
        sample_contract=SAMPLE_FULL_CONTRACT,
        max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
    )


@app.route("/bulk")
def bulk_page() -> str:
    return render_template(
        "bulk.html",
        active_page="bulk",
        max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
        max_contracts=MAX_BULK_CONTRACTS,
        max_clauses=MAX_BULK_CLAUSES,
        delimiter=BULK_CONTRACT_DELIMITER,
    )


@app.route("/performance")
def performance_page() -> str:
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    error_analysis_md = _read_text_if_exists(ERROR_ANALYSIS_PATH)
    return render_template(
        "performance.html",
        active_page="performance",
        metrics=metrics,
        audit=audit,
        error_analysis_md=error_analysis_md,
    )


@app.route("/about")
def about_page() -> str:
    rubric = get_rubric_documentation()
    audit = _read_json_if_exists(DATASET_AUDIT_PATH)
    metrics = _read_json_if_exists(EVALUATION_METRICS_PATH)
    return render_template(
        "about.html",
        active_page="about",
        rubric=rubric,
        audit=audit,
        metrics=metrics,
        categories=CUAD_RISK_CATEGORIES,
    )


# ---------------------------------------------------------------------------
# JSON API Routes (Section 10)
# ---------------------------------------------------------------------------
@app.route("/api/analyze-clause", methods=["POST"])
def api_analyze_clause():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400
    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please enter a legal clause before analyzing."}), 400
    if len(text.encode("utf-8")) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "Input text exceeds the 5 MB limit."}), 413

    try:
        result = analyze_single_clause(text)
        return jsonify(result)
    except ModelNotTrainedError as exc:
        return (
            jsonify(
                {
                    "error": "Model not trained yet.",
                    "detail": str(exc),
                    "training_command": exc.training_command,
                }
            ),
            503,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/analyze-contract", methods=["POST"])
def api_analyze_contract():
    text = ""
    doc_id = "pasted_contract"

    if request.content_type and "multipart/form-data" in request.content_type:
        uploaded = request.files.get("file")
        if uploaded and uploaded.filename:
            fname = uploaded.filename
            if not fname.lower().endswith(".txt"):
                return (
                    jsonify(
                        {
                            "error": (
                                "Unsupported file format. Upload a UTF-8 .txt file or paste text. "
                                f"({PDF_SUPPORT_DECISION})"
                            )
                        }
                    ),
                    400,
                )
            raw = uploaded.read()
            if len(raw) > MAX_UPLOAD_BYTES:
                return jsonify({"error": "Uploaded file exceeds the 5 MB limit."}), 413
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                return jsonify({"error": "Uploaded file is not valid UTF-8 text."}), 400
            doc_id = Path(fname).name
        else:
            text = request.form.get("text", "")
            doc_id = request.form.get("document_id", "pasted_contract").strip() or "pasted_contract"
    else:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400
        text = data.get("text", "")
        doc_id = str(data.get("document_id") or "pasted_contract").strip() or "pasted_contract"

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please paste contract text or upload a non-empty UTF-8 .txt file."}), 400
    if len(text.encode("utf-8")) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "Contract text exceeds the 5 MB limit."}), 413

    try:
        report = analyze_contract(text, document_id=doc_id).to_dict()
        # Include original text echo in memory-only response so browser can render exact offsets
        report["original_text"] = text
        return jsonify(report)
    except ModelNotTrainedError as exc:
        return (
            jsonify(
                {
                    "error": "Model not trained yet.",
                    "detail": str(exc),
                    "training_command": exc.training_command,
                }
            ),
            503,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/bulk", methods=["POST"])
def api_bulk():
    files = request.files.getlist("files")
    if not files or all(not f.filename for f in files):
        return jsonify({"error": "Please upload one or more UTF-8 .txt or .csv files."}), 400

    mode = request.form.get("mode", "contract").strip().lower()
    if mode not in ("contract", "clause"):
        return jsonify({"error": "Invalid mode. Choose 'contract' or 'clause'."}), 400
    text_column = request.form.get("text_column", "").strip() or None

    total_bytes = 0
    items: list[dict[str, Any]] = []
    detected_column: str | None = None

    try:
        for f in files:
            if not f.filename:
                continue
            fname = Path(f.filename).name
            lower = fname.lower()
            raw = f.read()
            total_bytes += len(raw)
            if total_bytes > MAX_UPLOAD_BYTES:
                return jsonify({"error": "Total upload size exceeds the 5 MB limit."}), 413

            if lower.endswith(".csv"):
                csv_items, chosen_col, _cols = parse_bulk_csv(raw, text_column=text_column)
                detected_column = chosen_col
                for it in csv_items:
                    it["id"] = f"{fname}:{it['id']}"
                items.extend(csv_items)
            elif lower.endswith(".txt"):
                txt_items = parse_bulk_txt(raw, filename=fname)
                items.extend(txt_items)
            else:
                return (
                    jsonify(
                        {
                            "error": (
                                f"Unsupported file '{fname}'. Only UTF-8 .txt and .csv files are accepted."
                            )
                        }
                    ),
                    400,
                )

        if not items:
            return jsonify({"error": "No items found in uploaded file(s)."}), 400

        result = analyze_bulk(items, mode=mode)
        if detected_column:
            result["detected_text_column"] = detected_column
        return jsonify(result)
    except ModelNotTrainedError as exc:
        return (
            jsonify(
                {
                    "error": "Model not trained yet.",
                    "detail": str(exc),
                    "training_command": exc.training_command,
                }
            ),
            503,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------------------------------------------
# Export Routes (in-memory downloads; never written to disk — Section 9 & 15)
# ---------------------------------------------------------------------------
@app.route("/api/export/json", methods=["POST"])
def api_export_json():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid report JSON."}), 400
    clean = {k: v for k, v in payload.items() if k != "original_text"}
    clean.setdefault("disclaimer", DISCLAIMER_SHORT)
    doc_id = str(clean.get("document_id", "clauseguard_report")).replace(" ", "_")
    return Response(
        json.dumps(clean, indent=2, ensure_ascii=False),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{doc_id}.json"'},
    )


@app.route("/api/export/csv", methods=["POST"])
def api_export_csv():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid report JSON."}), 400
    csv_text = report_to_csv(payload)
    doc_id = str(payload.get("document_id", "clauseguard_report")).replace(" ", "_")
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{doc_id}.csv"'},
    )


@app.route("/api/export/html", methods=["POST"])
def api_export_html():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid report JSON."}), 400
    html_text = report_to_html(payload)
    doc_id = str(payload.get("document_id", "clauseguard_report")).replace(" ", "_")
    return Response(
        html_text,
        mimetype="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{doc_id}.html"'},
    )


@app.route("/api/export/bulk-csv", methods=["POST"])
def api_export_bulk_csv():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid bulk result JSON."}), 400
    csv_text = bulk_to_csv(payload)
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="clauseguard_bulk_results.csv"'},
    )


if __name__ == "__main__":
    # Load models ONCE at startup and cache in memory (Section 10)
    bundle = load_models()
    ext = load_extraction_model()
    print("=" * 60)
    print("ClauseGuard — Local Legal Contract Risk Triage")
    print(f"  Classifier : {bundle.classifier_name or 'NOT TRAINED YET'}")
    print(f"  Extraction : {ext.get('model_name') or 'NOT INITIALIZED'}")
    print(f"  Rubric     : {RUBRIC_VERSION}")
    print("  URL        : http://127.0.0.1:5000")
    print("  Privacy    : In-memory only. No DB, no external APIs.")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
