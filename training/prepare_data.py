"""Download LEDGAR (LexGLUE) and CUAD v1 datasets and build contract-level splits.

Sources (Section 5):
- LEDGAR: Hugging Face ``coastalcph/lex_glue``, config ``ledgar``
  (official fixed train / validation / test splits).
- CUAD v1: Official Atticus Project GitHub release (``TheAtticusProject/cuad``)
  ``data.zip`` containing official contract-level ``train_separate_questions.json``
  and ``test.json`` in SQuAD-style format. Licensed CC BY 4.0.

Honesty rule (Section 0 rule 8): If a download fails, this script prints the
exact error and exits non-zero. It never substitutes synthetic or alternate data.
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import (
    CUAD_CATEGORY_ALIASES,
    CUAD_RISK_CATEGORIES,
    SEED,
    SPLIT_MANIFEST_PATH,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
LEDGAR_DIR = RAW_DIR / "ledgar"
CUAD_DIR = RAW_DIR / "cuad"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CUAD_ZIP_URLS = [
    "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1",
    "https://github.com/TheAtticusProject/cuad/raw/main/data.zip",
]


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ClauseGuard-Research/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        read = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            read += len(chunk)
            if total > 0:
                pct = read * 100.0 / total
                print(f"  {read / (1024*1024):.1f} / {total / (1024*1024):.1f} MB ({pct:.0f}%)", end="\r")
    print(f"\n  Saved {dest} ({dest.stat().st_size / (1024*1024):.2f} MB)")


def download_ledgar() -> dict[str, Any]:
    """Download LexGLUE LEDGAR via Hugging Face ``datasets`` and save locally."""
    from datasets import load_dataset

    meta_path = LEDGAR_DIR / "ledgar_meta.json"
    if (LEDGAR_DIR / "train.jsonl").exists() and (LEDGAR_DIR / "validation.jsonl").exists() and (LEDGAR_DIR / "test.jsonl").exists() and meta_path.exists():
        print("LEDGAR already downloaded in data/raw/ledgar/. Skipping re-download.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    print("Loading coastalcph/lex_glue (configuration: ledgar) from Hugging Face ...")
    ds = load_dataset("coastalcph/lex_glue", "ledgar")
    label_names: list[str] = list(ds["train"].features["label"].names)

    LEDGAR_DIR.mkdir(parents=True, exist_ok=True)
    split_sizes: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        out_path = LEDGAR_DIR / f"{split}.jsonl"
        count = 0
        with out_path.open("w", encoding="utf-8") as f:
            for row in ds[split]:
                rec = {
                    "text": row["text"],
                    "label_id": int(row["label"]),
                    "label": label_names[int(row["label"])],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        split_sizes[split] = count
        print(f"  Saved LEDGAR {split}: {count:,} clauses -> {out_path}")

    meta = {
        "source": "huggingface:coastalcph/lex_glue (config=ledgar)",
        "url": "https://huggingface.co/datasets/coastalcph/lex_glue",
        "num_labels": len(label_names),
        "label_names": label_names,
        "split_sizes": split_sizes,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _extract_cuad_zip(zip_path: Path) -> None:
    CUAD_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        print(f"Extracting CUAD archive ({len(members)} entries) ...")
        # Extract JSON annotation files only (avoid cluttering disk with 510 PDFs)
        extracted = 0
        for member in members:
            low = member.lower()
            if low.endswith(".json"):
                target_name = Path(member).name
                target_path = CUAD_DIR / target_name
                with zf.open(member) as src, target_path.open("wb") as dst:
                    dst.write(src.read())
                extracted += 1
                print(f"  Extracted {target_name}")
        if extracted == 0:
            raise RuntimeError("CUAD archive did not contain any JSON annotation files.")


def download_cuad() -> dict[str, Path]:
    """Download CUAD v1 JSON files from official Atticus Project source."""
    CUAD_DIR.mkdir(parents=True, exist_ok=True)
    train_sep = CUAD_DIR / "train_separate_questions.json"
    test_json = CUAD_DIR / "test.json"
    full_json = CUAD_DIR / "CUAD_v1.json"

    if (train_sep.exists() and test_json.exists()) or full_json.exists():
        print("CUAD v1 JSON files already present in data/raw/cuad/. Skipping re-download.")
    else:
        zip_dest = CUAD_DIR / "cuad_download.zip"
        last_err: Exception | None = None
        for url in CUAD_ZIP_URLS:
            try:
                _download_file(url, zip_dest)
                # Extract inner data.zip if Zenodo wraps it
                with zipfile.ZipFile(zip_dest, "r") as outer:
                    data_zips = [m for m in outer.namelist() if m.endswith("data.zip")]
                    if data_zips:
                        inner_zip = CUAD_DIR / "inner_data.zip"
                        with outer.open(data_zips[0]) as src, inner_zip.open("wb") as dst:
                            dst.write(src.read())
                        _extract_cuad_zip(inner_zip)
                        inner_zip.unlink(missing_ok=True)
                    else:
                        _extract_cuad_zip(zip_dest)
                zip_dest.unlink(missing_ok=True)
                break
            except Exception as exc:
                last_err = exc
                print(f"  WARNING: Failed from {url}: {exc}")
                zip_dest.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"All CUAD download URLs failed. Last error: {last_err}")

    found: dict[str, Path] = {}
    for candidate_key, path in (
        ("train_separate", train_sep),
        ("test", test_json),
        ("full", full_json),
    ):
        if path.exists():
            found[candidate_key] = path
    if not found:
        raise RuntimeError("CUAD JSON files missing after extraction.")
    return found


def _parse_category_from_question(question: str) -> str | None:
    """Match a CUAD SQuAD-style question string to one of our 12 exact categories."""
    q_low = question.lower()
    for canonical in CUAD_RISK_CATEGORIES:
        aliases = CUAD_CATEGORY_ALIASES.get(canonical, [canonical])
        for alias in aliases:
            if f'"{alias.lower()}"' in q_low:
                return canonical
    return None


def _load_cuad_entries(json_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return raw["data"]


def _filter_12_categories(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter CUAD contracts to the exact 12 in-scope categories, keeping exact offsets."""
    records: list[dict[str, Any]] = []
    for doc in entries:
        contract_id = doc["title"]
        for para in doc.get("paragraphs", []):
            context = para["context"]
            qa_items: list[dict[str, Any]] = []
            for qa in para.get("qas", []):
                canonical = _parse_category_from_question(qa["question"])
                if canonical is None:
                    continue
                answers = [
                    {"text": ans["text"], "answer_start": int(ans["answer_start"])}
                    for ans in qa.get("answers", [])
                    if ans.get("text")
                ]
                qa_items.append(
                    {
                        "id": qa.get("id", f"{contract_id}::{canonical}"),
                        "category": canonical,
                        "question": qa["question"],
                        "is_impossible": bool(qa.get("is_impossible", len(answers) == 0)),
                        "answers": answers,
                    }
                )
            records.append(
                {
                    "contract_id": contract_id,
                    "context": context,
                    "qas": qa_items,
                }
            )
    return records


def build_cuad_splits(cuad_files: dict[str, Path]) -> dict[str, Any]:
    """Create strict contract-level train/validation/test splits and manifest."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    if "train_separate" in cuad_files and "test" in cuad_files:
        source_used = "official_cuad_v1_train_test_json"
        train_entries = _load_cuad_entries(cuad_files["train_separate"])
        test_entries = _load_cuad_entries(cuad_files["test"])
        all_train_records = _filter_12_categories(train_entries)
        test_records = _filter_12_categories(test_entries)

        train_contract_ids = sorted({r["contract_id"] for r in all_train_records})
        test_contract_ids = sorted({r["contract_id"] for r in test_records})

        # Ensure official split itself has zero contract overlap
        overlap_official = set(train_contract_ids) & set(test_contract_ids)
        if overlap_official:
            raise RuntimeError(f"Official train/test overlap detected: {sorted(overlap_official)[:5]}")

        # Carve ~15% validation EXCLUSIVELY from training contracts (Section 5.2)
        shuffled_train = list(train_contract_ids)
        rng.shuffle(shuffled_train)
        n_val = max(1, int(round(0.15 * len(shuffled_train))))
        val_ids_set = set(shuffled_train[:n_val])

        train_records = [r for r in all_train_records if r["contract_id"] not in val_ids_set]
        val_records = [r for r in all_train_records if r["contract_id"] in val_ids_set]
    elif "full" in cuad_files:
        source_used = "official_cuad_v1_full_json_custom_contract_split"
        all_entries = _load_cuad_entries(cuad_files["full"])
        all_records = _filter_12_categories(all_entries)
        all_ids = sorted({r["contract_id"] for r in all_records})
        rng.shuffle(all_ids)
        n_test = max(1, int(round(0.20 * len(all_ids))))
        n_val = max(1, int(round(0.12 * len(all_ids))))
        test_ids_set = set(all_ids[:n_test])
        val_ids_set = set(all_ids[n_test : n_test + n_val])
        test_records = [r for r in all_records if r["contract_id"] in test_ids_set]
        val_records = [r for r in all_records if r["contract_id"] in val_ids_set]
        train_records = [
            r
            for r in all_records
            if r["contract_id"] not in test_ids_set and r["contract_id"] not in val_ids_set
        ]
    else:
        raise RuntimeError("No usable CUAD JSON files found.")

    splits = {
        "train": train_records,
        "validation": val_records,
        "test": test_records,
    }
    split_ids: dict[str, list[str]] = {}
    for split_name, recs in splits.items():
        out_path = PROCESSED_DIR / f"cuad_{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ids = sorted({r["contract_id"] for r in recs})
        split_ids[split_name] = ids
        print(f"  Saved CUAD {split_name}: {len(ids)} contracts -> {out_path}")

    # Assert strict disjointness before writing manifest
    t_set, v_set, te_set = set(split_ids["train"]), set(split_ids["validation"]), set(split_ids["test"])
    assert t_set.isdisjoint(v_set), "CUAD train/validation leakage!"
    assert t_set.isdisjoint(te_set), "CUAD train/test leakage!"
    assert v_set.isdisjoint(te_set), "CUAD validation/test leakage!"

    return {
        "source_split_method": source_used,
        "seed": SEED,
        "contract_counts": {k: len(v) for k, v in split_ids.items()},
        "contract_ids": split_ids,
    }


def main() -> None:
    print("=== ClauseGuard Phase 2: Dataset Preparation ===")
    try:
        ledgar_meta = download_ledgar()
    except Exception as exc:
        print(f"ERROR downloading LEDGAR: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        cuad_files = download_cuad()
        cuad_manifest = build_cuad_splits(cuad_files)
    except Exception as exc:
        print(f"ERROR preparing CUAD v1: {exc}", file=sys.stderr)
        sys.exit(1)

    manifest = {
        "seed": SEED,
        "ledgar": {
            "source": ledgar_meta["source"],
            "url": ledgar_meta["url"],
            "split_method": "official_lexglue_fixed_splits",
            "num_labels": ledgar_meta["num_labels"],
            "split_sizes": ledgar_meta["split_sizes"],
        },
        "cuad": {
            "source": "TheAtticusProject/cuad (CUAD v1, CC BY 4.0)",
            "url": "https://github.com/TheAtticusProject/cuad",
            "categories_in_scope": CUAD_RISK_CATEGORIES,
            **cuad_manifest,
        },
    }
    manifest_path = PROJECT_ROOT / SPLIT_MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved split manifest -> {manifest_path}")
    print("Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()
