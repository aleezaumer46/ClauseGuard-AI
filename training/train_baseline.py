"""Train classical baseline for LEDGAR clause classification (Section 7.1).

Pipeline:
- ``TfidfVectorizer`` (word n-grams 1-2, sublinear TF, max_features=50,000,
  token pattern preserving alphanumeric legal terms).
- ``LogisticRegression`` with ``class_weight="balanced"`` for label imbalance.
- Regularization strength ``C`` tuned ONLY on the validation split over a
  small documented grid ``[0.5, 1.0, 2.0, 4.0]`` with seed 42.

Saves artifacts to ``models/baseline_classifier/`` and updates
``models/model_metadata.json`` (never touches the locked test split).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import MODEL_METADATA_PATH, RUBRIC_VERSION, SEED
from src.preprocessing import preprocess_for_baseline

LEDGAR_DIR = PROJECT_ROOT / "data" / "raw" / "ledgar"
OUT_DIR = PROJECT_ROOT / "models" / "baseline_classifier"

C_GRID = [0.5, 1.0, 2.0, 4.0]
MAX_FEATURES = 50000


def _load_split(path: Path) -> tuple[list[str], list[int]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing LEDGAR split: {path}. Run: python -m training.prepare_data"
        )
    texts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(preprocess_for_baseline(row["text"]))
            labels.append(int(row["label_id"]))
    return texts, labels


def _update_metadata(entry: dict[str, Any], val_macro_f1: float, val_acc: float) -> None:
    meta_path = PROJECT_ROOT / MODEL_METADATA_PATH
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    meta["baseline_classifier"] = entry
    meta["rubric_version"] = RUBRIC_VERSION
    meta["seed"] = SEED

    # Select best classifier by validation Macro F1 (Section 7.7)
    current_serving = meta.get("serving_classifier", {})
    if val_macro_f1 >= float(current_serving.get("val_macro_f1", -1.0)):
        meta["serving_classifier"] = {
            "type": "tfidf_logreg",
            "name": "TF-IDF + Logistic Regression",
            "path": "models/baseline_classifier",
            "val_macro_f1": round(val_macro_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "selected_by": "validation_macro_f1",
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== ClauseGuard Phase 3: TF-IDF + Logistic Regression Baseline ===")

    meta_file = LEDGAR_DIR / "ledgar_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(
            "LEDGAR metadata missing. Run: python -m training.prepare_data"
        )
    ledgar_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    label_names: list[str] = ledgar_meta["label_names"]

    X_train, y_train = _load_split(LEDGAR_DIR / "train.jsonl")
    X_val, y_val = _load_split(LEDGAR_DIR / "validation.jsonl")
    print(f"Loaded LEDGAR train={len(X_train):,}, val={len(X_val):,}, labels={len(label_names)}")

    # Fit vectorizer ONCE on training data only (no validation leakage)
    print(f"Fitting TfidfVectorizer (ngram=(1,2), sublinear_tf=True, max_features={MAX_FEATURES:,}) ...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=MAX_FEATURES,
        min_df=2,
        token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9\-']+\b",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    best_c = C_GRID[0]
    best_macro_f1 = -1.0
    best_acc = 0.0
    best_clf: LogisticRegression | None = None
    grid_results: list[dict[str, Any]] = []

    for c_val in C_GRID:
        step_t0 = time.time()
        print(
            f"  Training LogisticRegression(C={c_val}, class_weight='balanced', "
            f"solver='liblinear', OvR parallel, seed={SEED}) ...",
            flush=True,
        )
        base_lr = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            max_iter=200,
            solver="liblinear",
            random_state=SEED,
        )
        clf = OneVsRestClassifier(base_lr, n_jobs=-1)
        clf.fit(X_train_vec, y_train)
        val_preds = clf.predict(X_val_vec)
        val_acc = float(accuracy_score(y_val, val_preds))
        val_macro = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        val_weighted = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
        print(
            f"    ({time.time() - step_t0:.1f}s) val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_macro:.4f} | val_weighted_f1={val_weighted:.4f}",
            flush=True,
        )
        grid_results.append(
            {
                "C": c_val,
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_macro, 4),
                "val_weighted_f1": round(val_weighted, 4),
            }
        )
        if val_macro > best_macro_f1:
            best_macro_f1 = val_macro
            best_acc = val_acc
            best_c = c_val
            best_clf = clf

    assert best_clf is not None
    pipeline = Pipeline([("tfidf", vectorizer), ("clf", best_clf)])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, OUT_DIR / "tfidf_logreg.joblib")
    (OUT_DIR / "label_names.json").write_text(
        json.dumps(label_names, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "val_grid_results.json").write_text(
        json.dumps(grid_results, indent=2), encoding="utf-8"
    )

    elapsed = time.time() - t0
    _update_metadata(
        entry={
            "name": "TF-IDF + Logistic Regression",
            "type": "tfidf_logreg",
            "path": "models/baseline_classifier",
            "best_C": best_c,
            "max_features": MAX_FEATURES,
            "ngram_range": [1, 2],
            "class_weight": "balanced",
            "val_accuracy": round(best_acc, 4),
            "val_macro_f1": round(best_macro_f1, 4),
            "training_date": datetime.now(timezone.utc).isoformat(),
            "training_seconds": round(elapsed, 1),
            "split_sizes": {"train": len(X_train), "validation": len(X_val)},
            "grid_results": grid_results,
        },
        val_macro_f1=best_macro_f1,
        val_acc=best_acc,
    )

    print(f"\nBest C={best_c} | Validation Accuracy={best_acc:.4f} | Validation Macro F1={best_macro_f1:.4f}")
    print(f"Saved artifacts -> {OUT_DIR}")
    print(f"Total training time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
