# ClauseGuard Datasets

This directory stores downloaded datasets (excluded from git via `.gitignore`),
processed contract-level splits with a leakage-audit manifest, and the curated
rubric evaluation set (`risk_test.csv`).

## 1. LEDGAR (LexGLUE distribution) — Clause Classification

- **Source:** Hugging Face `coastalcph/lex_glue`, configuration `ledgar`
- **URL:** https://huggingface.co/datasets/coastalcph/lex_glue
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0) — verify on the dataset card before publishing.
- **Citation:**
  - Tuggener, D. et al. (2020). "LEDGAR: A Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in Contracts." *LREC 2020*.
  - Chalkidis, I. et al. (2022). "LexGLUE: A Benchmark Dataset for Legal Language Understanding in English." *ACL 2022* (arXiv:2110.00976).
- **Splits:** Uses the official LexGLUE fixed `train`, `validation`, and `test` splits (never reshuffled).
- **Download command:** Automatically fetched by `python -m training.prepare_data` into `data/raw/ledgar/`.

## 2. CUAD v1 — Risk-Clause Extraction (Extractive QA)

- **Source:** The Atticus Project — official GitHub / website / Hugging Face distribution
  - Official: https://www.atticusprojectai.org/cuad
  - GitHub: https://github.com/TheAtticusProject/cuad
  - Hugging Face: https://huggingface.co/datasets/theatticusproject/cuad-qa
- **Licence / Attribution (required):** **CC BY 4.0** — *Contract Understanding Atticus Dataset (CUAD) v1* by The Atticus Project, Inc. (Hendrycks et al., 2021).
- **Citation:**
  - Hendrycks, D. et al. (2021). "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review." *NeurIPS 2021 Datasets & Benchmarks* (arXiv:2103.06268).
- **Splitting:** Official CUAD train/test splits are preserved at the **contract level**. Validation contracts are carved exclusively from the official training contracts using seed `42`. All contract IDs per split are recorded in `data/processed/split_manifest.json` so leakage can be audited.
- **Download command:** Automatically fetched by `python -m training.prepare_data` into `data/raw/cuad/`.

### The 12 In-Scope Risk Categories & Explicit Mapping

ClauseGuard extracts and checks **exactly** these 12 categories (the remaining CUAD categories are out of scope and are not claimed in the UI):

| # | ClauseGuard Category | Exact CUAD v1 Label Used | Mapping Note |
|---|---|---|---|
| 1 | Termination For Convenience | `Termination For Convenience` | Exact match |
| 2 | Change Of Control | `Change Of Control` | Exact match |
| 3 | Anti-Assignment | `Anti-Assignment` | Exact match |
| 4 | Non-Compete | `Non-Compete` | Exact match |
| 5 | Exclusivity | `Exclusivity` | Exact match |
| 6 | Most Favored Nation | `Most Favored Nation` | Exact match |
| 7 | IP Ownership Assignment | `Ip Ownership Assignment` / `IP Ownership Assignment` | Case-variant handled explicitly |
| 8 | Indemnification | *(Not in CUAD v1 41-label schema)* | Verified absent from official `data/raw/cuad/test.json`. Kept in runtime checklist via heuristic/keyword check + LEDGAR `Indemnifications` classification (936 train clauses) + risk rubric. Reported as N/A (0 gold support) in CUAD gold extraction metrics. |
| 9 | Limitation Of Liability | `Cap On Liability` | CUAD v1 uses `Cap On Liability` for capped liability; mapped explicitly per Section 5.3 |
| 10 | Governing Law | `Governing Law` | Exact match |
| 11 | Renewal Term | `Renewal Term` | Exact match |
| 12 | Uncapped Liability | `Uncapped Liability` | Exact match |

## 3. Rubric Evaluation Set (`data/risk_test.csv`)

- At least 120 hand-written / development-style clauses (minimum 35 High, 45 Medium, 40 Low), including balanced/fair versions of risky clause types.
- Columns: `id,clause_text,clause_type,expected_level,expected_signals,notes`
- Used strictly to evaluate the frozen transparent risk rubric (`src/risk.py`). Never tuned on CUAD/LEDGAR test sets.

## 4. Exact Local Download & Audit Commands

```powershell
python -m training.prepare_data
python -m training.audit_datasets
```

Every dataset-size statistic displayed in the UI and README comes from `results/dataset_audit.json`, generated directly from the downloaded files.
