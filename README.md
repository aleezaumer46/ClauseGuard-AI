# ClauseGuard

**Local legal clause classification, risk-clause extraction, and transparent contract risk triage.**

> **Not legal advice.** ClauseGuard is a document-analysis and risk-triage tool, not legal advice. It does not replace review by a qualified lawyer and must never be used as a recommendation to sign or not sign a contract.

---

## 1. Problem

High-impact commercial terms—such as uncapped indemnification, perpetual IP assignments, worldwide non-competes, five-year automatic renewals, unilateral termination rights, or missing liability caps—often sit buried inside dense multi-page contracts. Manual review is slow and expensive, and naive keyword search misses phrasing variation while failing to flag what is *missing* from an agreement.

**ClauseGuard** runs **100% locally** on your machine (Flask + HTML/CSS/JavaScript; **no Streamlit, no database, no external AI APIs**) to segment contracts with exact character offsets, classify legal provisions, extract high-importance risk categories, and score risk through a transparent, frozen rubric with plain-English neutral explanations.

---

## 2. Key Features

- **Offset-preserving preprocessing & clause segmentation** (`src/preprocessing.py`) — splits numbered headings (`1.`, `1.1`, `Section 5`, `ARTICLE II`), ALL-CAPS headings, and paragraphs while preserving exact character offsets back to the original input text.
- **Multi-class clause classification** (LEDGAR, 100 labels) — TF-IDF + Logistic Regression baseline (`C=4.0`, balanced class weights) compared against a documented PyTorch BiLSTM deep fallback (CPU), plus full GPU-ready LegalBERT fine-tuning script (`nlpaueb/legal-bert-base-uncased`).
- **Risk-clause extraction** (12 CUAD categories) — sliding-window LegalBERT QA script (`512` tokens / `128` stride with validation-tuned SQuAD-v2 no-answer threshold) plus a transparent keyword/regex retrieval baseline reporting exact spans and explicit missing-category status.
- **Frozen transparent risk rubric** (`src/risk.py`, version `1.0.0-frozen`) — deterministic clause-level and contract-level `Low` / `Medium` / `High` scoring combining base provision type, matched linguistic risk signals (with exact offsets), mitigating balance adjustments, and missing-protection checks. A single `High` clause can never be averaged away by many `Low` clauses.
- **Neutral plain-English explanation templates** (`src/explanations.py`) — curated explanations for all top-35 LEDGAR labels, all 12 CUAD categories, and every rubric signal, plus a documented generic fallback. Zero LLMs, zero legal-advice wording.
- **Local Flask web app with 6 pages** (`app.py`):
  - `/` Home (overview, active models, audited dataset sizes)
  - `/analyze-clause` Single-clause analysis + 6 one-click examples + highlighted signals
  - `/analyze-contract` Full-contract analysis + 12-category checklist + JSON/CSV/HTML export
  - `/bulk` Bulk TXT/CSV upload (max 5 MB, 200 contracts / 2,000 clauses) + offline bar charts + exports
  - `/performance` Real held-out test metrics, per-class/per-category tables, rubric metrics, error analysis
  - `/about` Methodology, licences, full rubric table, privacy guarantees, honest limitations

**Phase 1 Input Format Decision:** TXT, CSV, and pasted text only (**PDF disabled**). Multi-column or scanned PDF parsers can introduce hyphenation and reading-order drift that break exact character offsets.

---

## 3. Datasets, Licences & Attribution

| Dataset | Task | Licence | Source | Audited Counts |
|---|---|---|---|---|
| **LEDGAR (LexGLUE)** | Provision classification | CC BY 4.0 *(verify on card)* | [coastalcph/lex_glue (`ledgar`)](https://huggingface.co/datasets/coastalcph/lex_glue) | 80,000 clauses (60,000 train / 10,000 val / 10,000 test), **100 labels**, avg 113.0 words |
| **CUAD v1** | Extractive QA (12 categories) | **CC BY 4.0** (attribution required) | [The Atticus Project / GitHub](https://github.com/TheAtticusProject/cuad) | 510 contracts (347 train / 61 val / 102 test; **disjoint**), 6,852 questions, 3,691 spans |

> **CUAD Attribution (CC BY 4.0):** Contract Understanding Atticus Dataset (CUAD) v1 by The Atticus Project, Inc. — Hendrycks, D. et al. (2021), *NeurIPS 2021 Datasets & Benchmarks* (`arXiv:2103.06268`).

**Explicit Schema Mapping & Finding (documented in [data/README.md](data/README.md)):**
- `Limitation Of Liability` maps explicitly to CUAD v1's official label `Cap On Liability`.
- `IP Ownership Assignment` matches CUAD v1's case variant `Ip Ownership Assignment`.
- `Indemnification` is **not** included in CUAD v1's official 41-label schema (verified directly in `data/raw/cuad/test.json`). It is transparently reported as `N/A` (excluded from the 11-category CUAD gold mean) while remaining active in the runtime checklist via heuristic/keyword check, LEDGAR `Indemnifications` classification (936 train clauses), and the risk rubric.
- **Segmentation quality check (5 CUAD test contracts):** **53 / 53 (100.0%)** gold answer spans fall cleanly inside a single segmented clause.

---

## 4. Method Flow

```text
Input text (UTF-8 paste / TXT / CSV — in memory only)
  ├── Clause Segmentation (src/preprocessing.py) ── exact [start, end) offsets
  │     ├── Clause Classification (src/classify.py) ── label, confidence, top-3
  │     ├── Transparent Risk Rubric (src/risk.py) ── Low / Medium / High + signals
  │     └── Neutral Explanations (src/explanations.py) ── static templates
  ├── 12-Category Risk Extraction (src/extract.py) ── exact span or "not found above threshold"
  └── Contract Aggregation & Export (src/report.py) ── JSON / CSV / printable HTML
```

---

## 5. Real Held-Out Evaluation Results

All metrics below come verbatim from [`results/evaluation_metrics.json`](results/evaluation_metrics.json) generated on locked test splits by `python -m training.evaluate`.

### 5.1 Clause Classification (Locked LEDGAR Test Set — 10,000 Clauses, 100 Labels)

| Task | Model | Accuracy | Macro F1 (Primary) | Weighted F1 | Serving? |
|---|---|---:|---:|---:|---|
| Clause classification | **TF-IDF + Logistic Regression (`C=4.0`)** | **0.8739** | **0.8213** | **0.8699** | **Yes** (best val Macro F1: `0.8145`) |
| Clause classification | PyTorch BiLSTM (CPU fallback) | 0.8061 | 0.7103 | 0.7999 | No (val Macro F1: `0.7149`) |
| Clause classification | LegalBERT (`nlpaueb/legal-bert-base-uncased`) | *Not trained locally (no GPU)* | *—* | *—* | Run script on GPU |

> **Hardware substitution note (Section 7.2):** This machine has no CUDA GPU (`cpu`-only). Per the specification, a documented PyTorch BiLSTM classifier was trained in place of LegalBERT fine-tuning and recorded in `models/model_metadata.json`. The full Hugging Face LegalBERT script (`training/train_legalbert_classifier.py`) is ready to run on Colab/Kaggle GPU.

### 5.2 Risk-Clause Extraction (Locked CUAD v1 Test Set — 102 Contracts)

| Extraction (11 Annotated CUAD Categories) | Span P | Span R | Span F1 | Exact Match | No-Answer Acc |
|---|---:|---:|---:|---:|---:|
| Keyword/regex baseline | 0.7759 | 0.7568 | 0.7585 | 0.7005 | 0.9598 |
| LegalBERT QA | *Not trained locally (no GPU)* | *—* | *—* | *—* | *—* |

**Per-category test breakdown (Keyword/Regex Baseline):**

| CUAD Category | P | R | F1 | Answerable / Total |
|---|---:|---:|---:|---:|
| Termination For Convenience | 0.7669 | 0.7719 | 0.7654 | 29 / 102 |
| Change Of Control | 0.8111 | 0.7710 | 0.7797 | 26 / 102 |
| Anti-Assignment | 0.6243 | 0.6166 | 0.6180 | 72 / 102 |
| Non-Compete | 0.7773 | 0.7563 | 0.7582 | 23 / 102 |
| Exclusivity | 0.7511 | 0.7473 | 0.7459 | 33 / 102 |
| Most Favored Nation | 0.9706 | 0.9706 | 0.9706 | 3 / 102 |
| IP Ownership Assignment | 0.8207 | 0.8013 | 0.8040 | 23 / 102 |
| Indemnification | *N/A* | *N/A* | *N/A* | 0 / 0 *(not in CUAD v1)* |
| Limitation Of Liability (`Cap On Liability`) | 0.6101 | 0.5531 | 0.5583 | 44 / 102 |
| Governing Law | 0.6511 | 0.6063 | 0.6079 | 83 / 102 |
| Renewal Term | 0.8988 | 0.8771 | 0.8824 | 26 / 102 |
| Uncapped Liability | 0.8529 | 0.8529 | 0.8529 | 13 / 102 |

### 5.3 Frozen Risk Rubric Evaluation (`data/risk_test.csv` — 125 Curated Clauses)

- **Overall Accuracy:** `0.8400` (Macro F1: `0.8431`) — rubric `1.0.0-frozen` was kept untouched after evaluation.
- **Per-level F1:** Low `0.8632` (41 clauses) &bull; Medium `0.7674` (46 clauses) &bull; High `0.8986` (38 clauses).
- **Expected signal recall:** `0.9669` (117 / 121 expected signals fired).
- **False-signal rate on Low-risk clauses:** **`0.0000`** (0 / 41 Low clauses triggered a positive risk signal).
- Full error breakdown, top-10 confused label pairs, real extraction errors, and rubric disagreements live in [`results/error_analysis.md`](results/error_analysis.md).

---

## 6. Risk Rubric Summary (`1.0.0-frozen`)

| Level | Clause Score Threshold | Contract Dominance Rule |
|---|---|---|
| **Low** (green) | `0–14` points | Only when no clause is Medium/High and penalties remain `< 15` |
| **Medium** (amber) | `15–29` points | At least one Medium clause or missing-protection score in `15–29` |
| **High** (red) | `30+` points | **Any single High clause or found Uncapped Liability forces High** |

Key signal groups: one-sided discretion (`sole discretion`, `unilateral`, `without notice`, `without cause`, `at any time`), unlimited/perpetual scope (`unlimited`, `uncapped`, `perpetual`, `irrevocable`, `worldwide`), auto-renewal & lock-in (`automatically renew`, renewal ≥ 3 years, notice > 90 days), waivers & binding arbitration, broad indemnity (`indemnify and hold harmless` + `any and all`), penalties (`liquidated damages`, late fee > 1.5%/mo or 18%/yr), and missing-protection checks (`Limitation Of Liability`, `Termination For Convenience`, `Governing Law`).

The complete table is rendered live at `/about` in the Flask app.

---

## 7. Exact Local Setup & Run Commands (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv env
.\env\Scripts\Activate.ps1

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Download datasets, build disjoint contract-level splits, and audit
python -m training.prepare_data
python -m training.audit_datasets

# 4. Train classification baseline, then deep model (BiLSTM auto-fallback on CPU; LegalBERT on GPU)
python -m training.train_baseline
python -m training.train_legalbert_classifier

# 5. Evaluate extraction keyword baseline (and run LegalBERT QA on GPU if available)
python -m training.keyword_baseline
python -m training.train_extraction

# 6. Evaluate on locked test sets + rubric test + error analysis
python -m training.evaluate

# 7. Run automated test suite (35 tests including leakage guard)
python -m pytest -v

# 8. Start the local Flask web app (open http://127.0.0.1:5000)
python app.py
```

---

## 8. Honest Limitations & Future Work

- **Domain gap:** Training data comes from US commercial SEC EDGAR filings. Accuracy on Pakistani contracts, employment offer letters, residential leases, and informal agreements will be lower.
- **Rubric subjectivity:** Risk levels reflect transparent, documented rules—not lawyer-labelled gold risk data. Human reviewers can inspect and override every score.
- **Extraction limitations:** "Not found above threshold" means the extractor did not locate a match above its confidence threshold, not that a clause is definitely absent.
- **Language & input scope:** English only; UTF-8 TXT/CSV/paste only (no OCR or PDF parsing).
- **Future work:** Fine-tune `nlpaueb/legal-bert-base-uncased` on a Colab/Kaggle GPU for both LEDGAR classification and CUAD extractive QA, add per-category validation threshold calibration, support multi-label hybrid clauses, and build an optional NDA mode using ContractNLI (evaluated separately).

---

## 9. Privacy & Disclaimer

- No accounts, no database, no analytics tracking, no external AI APIs.
- Pasted text and uploaded files are processed **in memory only** and never written to disk or logged.
- **Not legal advice.** ClauseGuard is a document-analysis and risk-triage tool only. Always consult a qualified lawyer before signing or acting on a contract.

## 10. References

1. Hendrycks, D. et al. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS 2021 Datasets & Benchmarks (`arXiv:2103.06268`). CC BY 4.0.
2. Tuggener, D. et al. (2020). *LEDGAR: A Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in Contracts.* LREC 2020.
3. Chalkidis, I. et al. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English.* ACL 2022 (`arXiv:2110.00976`).
4. Chalkidis, I. et al. (2020). *LEGAL-BERT: The Muppets Straight Out of Law School.* Findings of EMNLP 2020 (`arXiv:2010.02559`).
5. Rajpurkar, P. et al. (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD.* ACL 2018 (`arXiv:1806.03822`).
