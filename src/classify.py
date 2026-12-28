"""Clause type classification serving module (Section 7.1, 7.2, 7.6, 7.7, 10).

Supports three local model types (no external APIs):
1. ``legalbert`` — fine-tuned ``nlpaueb/legal-bert-base-uncased`` sequence classifier.
2. ``bilstm`` — documented PyTorch BiLSTM deep fallback (used when no GPU is
   available for LegalBERT fine-tuning; Section 7.2).
3. ``tfidf_logreg`` — TF-IDF + Logistic Regression classical baseline.

Models are loaded once at Flask startup via :func:`load_models` and cached in
memory. If model artifacts are missing, :func:`classify_clause` raises
``ModelNotTrainedError`` with the exact training command so the app shows
"Model not trained yet" instead of crashing or returning fake numbers.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.constants import (
    LOW_CLASSIFICATION_CONFIDENCE_THRESHOLD,
    MODEL_METADATA_PATH,
)
from src.preprocessing import preprocess_for_baseline

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CLASSIFIER_TRAINING_CMD = (
    "python -m training.train_baseline && python -m training.train_legalbert_classifier"
)


class ModelNotTrainedError(RuntimeError):
    """Raised when a required trained model artifact is not present on disk."""

    def __init__(self, message: str, training_command: str = DEFAULT_CLASSIFIER_TRAINING_CMD):
        super().__init__(message)
        self.training_command = training_command


@dataclass(frozen=True)
class Classification:
    """Single-clause classification prediction with top-3 alternatives."""

    label: str
    confidence: float
    top3: list[dict[str, Any]]
    low_confidence: bool
    confidence_note: str | None
    model_name: str
    model_type: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ModelBundle:
    """In-memory cache of loaded classification and metadata state."""

    classifier_type: str | None = None
    classifier_name: str | None = None
    classifier_model: Any = None
    classifier_tokenizer: Any = None
    classifier_vocab: dict[str, int] | None = None
    label_names: list[str] | None = None
    metadata: dict[str, Any] | None = None
    device: str = "cpu"
    load_error: str | None = None

    @property
    def is_classifier_ready(self) -> bool:
        """Return True if a trained classification model is loaded in memory."""
        return self.classifier_model is not None and self.label_names is not None


# Module-level cache populated by load_models() at app startup
_CACHED_BUNDLE: ModelBundle | None = None

_SIMPLE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def _tokenize_for_bilstm(text: str) -> list[str]:
    return [tok.lower() for tok in _SIMPLE_TOKEN_RE.findall(text)]


def _read_metadata(root: Path) -> dict[str, Any]:
    meta_path = root / MODEL_METADATA_PATH
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_bilstm_network(vocab_size: int, num_classes: int, embed_dim: int = 128, hidden_dim: int = 128):
    """Instantiate the documented BiLSTM architecture (shared with training)."""
    import torch
    import torch.nn as nn

    class ClauseBiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.dropout_in = nn.Dropout(0.2)
            self.lstm = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout_out = nn.Dropout(0.3)
            self.classifier = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            emb = self.dropout_in(self.embedding(input_ids))
            outputs, _ = self.lstm(emb)
            # Masked mean pooling over non-padding timesteps (fast unpacked CPU path)
            max_len = outputs.size(1)
            mask = (
                torch.arange(max_len, device=outputs.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            summed = (outputs * mask).sum(dim=1)
            denom = lengths.clamp(min=1).unsqueeze(1).to(outputs.dtype)
            pooled = summed / denom
            return self.classifier(self.dropout_out(pooled))

    return ClauseBiLSTM()


def _load_tfidf(root: Path, artifact_dir: Path) -> tuple[Any, list[str], str]:
    pipe_path = artifact_dir / "tfidf_logreg.joblib"
    labels_path = artifact_dir / "label_names.json"
    if not pipe_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"Missing baseline artifacts in {artifact_dir}")
    pipeline = joblib.load(pipe_path)
    label_names = json.loads(labels_path.read_text(encoding="utf-8"))
    return pipeline, label_names, "TF-IDF + Logistic Regression"


def _load_bilstm(artifact_dir: Path) -> tuple[Any, dict[str, int], list[str], str]:
    import torch

    ckpt_path = artifact_dir / "bilstm_model.pt"
    vocab_path = artifact_dir / "vocab.pkl"
    labels_path = artifact_dir / "label_names.json"
    cfg_path = artifact_dir / "config.json"
    if not (ckpt_path.exists() and vocab_path.exists() and labels_path.exists() and cfg_path.exists()):
        raise FileNotFoundError(f"Missing BiLSTM artifacts in {artifact_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    label_names = json.loads(labels_path.read_text(encoding="utf-8"))
    with vocab_path.open("rb") as f:
        vocab = pickle.load(f)

    model = _build_bilstm_network(
        vocab_size=len(vocab),
        num_classes=len(label_names),
        embed_dim=int(cfg.get("embed_dim", 128)),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, vocab, label_names, "PyTorch BiLSTM (CPU fallback)"


def _load_legalbert_classifier(artifact_dir: Path) -> tuple[Any, Any, list[str], str]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not (artifact_dir / "config.json").exists():
        raise FileNotFoundError(f"Missing LegalBERT classifier in {artifact_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(artifact_dir), local_files_only=True
    )
    model.eval()
    labels_path = artifact_dir / "label_names.json"
    if labels_path.exists():
        label_names = json.loads(labels_path.read_text(encoding="utf-8"))
    else:
        id2label = getattr(model.config, "id2label", {})
        label_names = [id2label[i] for i in range(len(id2label))]
    return model, tokenizer, label_names, "LegalBERT (nlpaueb/legal-bert-base-uncased)"


def load_models(root: Path | None = None, force_reload: bool = False) -> ModelBundle:
    """Load the best trained classification model recorded in ``model_metadata.json``.

    Caches the loaded bundle in memory so inference runs without reloading from
    disk. Never raises if artifacts are missing — records a clear message so the
    UI displays "Model not trained yet".
    """
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None and not force_reload:
        return _CACHED_BUNDLE

    repo_root = root or PROJECT_ROOT
    metadata = _read_metadata(repo_root)
    bundle = ModelBundle(metadata=metadata)

    # Determine serving classifier from metadata (Section 7.7)
    serving_info = metadata.get("serving_classifier", {})
    preferred_type = serving_info.get("type")
    preferred_path_str = serving_info.get("path")

    # Build ordered candidates (metadata choice first, then fallback to whatever exists)
    candidates: list[tuple[str, Path]] = []
    if preferred_type and preferred_path_str:
        candidates.append((preferred_type, repo_root / preferred_path_str))

    candidates.extend(
        [
            ("legalbert", repo_root / "models" / "legalbert_classifier"),
            ("bilstm", repo_root / "models" / "bilstm_classifier"),
            ("tfidf_logreg", repo_root / "models" / "baseline_classifier"),
        ]
    )

    seen: set[tuple[str, str]] = set()
    errors: list[str] = []

    for c_type, c_path in candidates:
        key = (c_type, str(c_path))
        if key in seen:
            continue
        seen.add(key)
        if not c_path.exists():
            continue
        try:
            if c_type == "legalbert":
                model, tokenizer, labels, name = _load_legalbert_classifier(c_path)
                bundle.classifier_model = model
                bundle.classifier_tokenizer = tokenizer
                bundle.label_names = labels
                bundle.classifier_type = "legalbert"
                bundle.classifier_name = serving_info.get("name") or name
                break
            if c_type == "bilstm":
                model, vocab, labels, name = _load_bilstm(c_path)
                bundle.classifier_model = model
                bundle.classifier_vocab = vocab
                bundle.label_names = labels
                bundle.classifier_type = "bilstm"
                bundle.classifier_name = serving_info.get("name") or name
                break
            if c_type == "tfidf_logreg":
                model, labels, name = _load_tfidf(repo_root, c_path)
                bundle.classifier_model = model
                bundle.label_names = labels
                bundle.classifier_type = "tfidf_logreg"
                bundle.classifier_name = serving_info.get("name") or name
                break
        except Exception as exc:
            errors.append(f"{c_type} ({c_path.name}): {exc}")

    if not bundle.is_classifier_ready:
        if errors:
            bundle.load_error = "Model artifacts could not be loaded: " + "; ".join(errors)
        else:
            bundle.load_error = (
                "Model not trained yet. Run: " + DEFAULT_CLASSIFIER_TRAINING_CMD
            )

    _CACHED_BUNDLE = bundle
    return bundle


def get_cached_bundle() -> ModelBundle:
    """Return the cached ``ModelBundle``, loading it lazily if needed."""
    if _CACHED_BUNDLE is None:
        return load_models()
    return _CACHED_BUNDLE


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    total = np.sum(exps)
    if total <= 0 or not math.isfinite(float(total)):
        return np.ones_like(logits) / max(len(logits), 1)
    return exps / total


def _predict_probabilities(text: str, bundle: ModelBundle) -> np.ndarray:
    if bundle.classifier_type == "tfidf_logreg":
        cleaned = preprocess_for_baseline(text)
        probs = bundle.classifier_model.predict_proba([cleaned])[0]
        return np.asarray(probs, dtype=np.float64)

    if bundle.classifier_type == "bilstm":
        import torch

        assert bundle.classifier_vocab is not None
        tokens = _tokenize_for_bilstm(text)[:256]
        unk_id = bundle.classifier_vocab.get("<UNK>", 1)
        ids = [bundle.classifier_vocab.get(tok, unk_id) for tok in tokens] or [unk_id]
        tensor = torch.tensor([ids], dtype=torch.long)
        lengths = torch.tensor([len(ids)], dtype=torch.long)
        with torch.no_grad():
            logits = bundle.classifier_model(tensor, lengths).squeeze(0).cpu().numpy()
        return _softmax(logits)

    if bundle.classifier_type == "legalbert":
        import torch

        encoded = bundle.classifier_tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = bundle.classifier_model(**encoded).logits.squeeze(0).cpu().numpy()
        return _softmax(logits)

    raise ModelNotTrainedError(
        "No supported classification model is loaded.",
        DEFAULT_CLASSIFIER_TRAINING_CMD,
    )


def classify_clause(text: str, bundle: ModelBundle | None = None) -> Classification:
    """Classify a single legal clause and return top-3 predictions with confidence.

    Raises:
        ModelNotTrainedError: if no trained classification model is available.
        ValueError: if ``text`` is empty or whitespace-only.
    """
    if not text or not text.strip():
        raise ValueError("Clause text must not be empty.")

    active = bundle if bundle is not None else get_cached_bundle()
    if not active.is_classifier_ready or active.label_names is None:
        raise ModelNotTrainedError(
            active.load_error or "Model not trained yet.",
            DEFAULT_CLASSIFIER_TRAINING_CMD,
        )

    probs = _predict_probabilities(text, active)
    # Guard against any floating-point drift and ensure probabilities sum to <= 1.0
    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    if total > 1.0:
        probs = probs / total

    k = min(3, len(probs))
    top_indices = np.argsort(probs)[::-1][:k]
    top3: list[dict[str, Any]] = []
    for idx in top_indices:
        label = active.label_names[int(idx)]
        conf = round(float(probs[int(idx)]), 4)
        top3.append({"label": label, "confidence": conf})

    # Re-clamp rounded top-3 sum strictly <= 1.0 (Section 14 test guarantee)
    sum_top3 = sum(item["confidence"] for item in top3)
    if sum_top3 > 1.0 and top3:
        excess = round(sum_top3 - 1.0, 4)
        top3[0]["confidence"] = round(max(0.0, top3[0]["confidence"] - excess), 4)

    top_label = top3[0]["label"]
    top_conf = top3[0]["confidence"]
    is_low = top_conf < LOW_CLASSIFICATION_CONFIDENCE_THRESHOLD
    note = (
        "Low confidence — clause may belong to multiple provision types or fall "
        "outside training distribution."
        if is_low
        else None
    )

    return Classification(
        label=top_label,
        confidence=top_conf,
        top3=top3,
        low_confidence=is_low,
        confidence_note=note,
        model_name=active.classifier_name or active.classifier_type or "unknown",
        model_type=active.classifier_type or "unknown",
    )


def get_classifier_label_set(bundle: ModelBundle | None = None) -> list[str]:
    """Return the loaded classifier's label inventory (or empty list if untrained)."""
    active = bundle if bundle is not None else get_cached_bundle()
    return list(active.label_names) if active.label_names else []
