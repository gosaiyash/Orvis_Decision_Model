"""
dataset.py  --  Load, validate and batch CSV data.

Validation checks (all printed with warnings/errors):
  - No missing labels, no unknown label (not in config.json).
  - No empty text.
  - No duplicate text within a split.
  - No duplicate text across splits (template-grouped split guarantee).
  - Class counts per head and per split.
  - Warn if any class has < 20 training rows.

DO NOT re-split randomly. The CSVs are template-grouped by generate_dataset.py.
"""

from __future__ import annotations
import csv
import json
import os
from labels import LabelSet

HEADS = LabelSet.HEADS


def load_csv(path: str) -> list[dict]:
    """Read a CSV file and return a list of row dicts."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def validate_split(
    rows: list[dict],
    label_set: LabelSet,
    split_name: str,
    seen_texts: set[str] | None = None,
) -> list[dict]:
    """
    Validate a single split. Prints warnings/errors. Returns clean rows.

    seen_texts: if provided, check for cross-split text duplicates.
    """
    errors = 0
    warnings = 0
    clean = []

    for i, row in enumerate(rows):
        # Check required columns exist
        if "text" not in row:
            print(f"  [ERROR] {split_name} row {i}: missing 'text' column")
            errors += 1
            continue

        text = row["text"].strip()

        # No empty text
        if not text:
            print(f"  [ERROR] {split_name} row {i}: empty text")
            errors += 1
            continue

        # No unknown labels
        ok = True
        for head in HEADS:
            if head not in row:
                print(f"  [ERROR] {split_name} row {i}: missing head '{head}'")
                errors += 1
                ok = False
                continue
            lbl = row[head].strip()
            if lbl not in label_set[head].class2idx:
                print(f"  [ERROR] {split_name} row {i}: unknown label '{lbl}' for head '{head}'")
                errors += 1
                ok = False

        if not ok:
            continue

        # Cross-split duplicate check
        if seen_texts is not None and text in seen_texts:
            print(f"  [WARNING] {split_name} row {i}: text also appears in another split: '{text[:60]}'")
            warnings += 1

        clean.append({
            "text": text,
            **{head: row[head].strip() for head in HEADS}
        })

    # Within-split duplicate check
    texts_in_split = [r["text"] for r in clean]
    dup_count = len(texts_in_split) - len(set(texts_in_split))
    if dup_count > 0:
        print(f"  [WARNING] {split_name}: {dup_count} duplicate texts within split")
        warnings += 1

    print(f"  {split_name}: {len(clean)} rows, {errors} errors, {warnings} warnings")
    return clean


def class_counts(rows: list[dict], label_set: LabelSet) -> dict[str, dict[str, int]]:
    """Count occurrences of each class for each head."""
    counts = {head: {} for head in HEADS}
    for row in rows:
        for head in HEADS:
            lbl = row[head]
            counts[head][lbl] = counts[head].get(lbl, 0) + 1
    return counts


def print_class_counts(rows: list[dict], label_set: LabelSet, split_name: str, min_warn: int = 20):
    """Print class counts per head and warn if any class has < min_warn training rows."""
    counts = class_counts(rows, label_set)
    print(f"\n  Class counts for {split_name}:")
    for head in HEADS:
        enc = label_set[head]
        line_parts = []
        for cls in enc.classes:
            cnt = counts[head].get(cls, 0)
            flag = " (!)" if (split_name == "train" and cnt < min_warn) else ""
            line_parts.append(f"{cls}={cnt}{flag}")
        print(f"    {head}: {', '.join(line_parts)}")


def load_all(config: dict, label_set: LabelSet, verbose: bool = True) -> dict[str, list[dict]]:
    """
    Load train/validation/test/challenge splits.
    Returns {'train': [...], 'validation': [...], 'test': [...], 'challenge': [...]}.
    """
    paths = config["paths"]
    split_files = {
        "train": paths["train_csv"],
        "validation": paths["validation_csv"],
        "test": paths["test_csv"],
        "challenge": paths["challenge_csv"],
    }

    if verbose:
        print("\n=== Dataset Validation ===")

    all_texts: set[str] = set()
    splits: dict[str, list[dict]] = {}

    for split_name, path in split_files.items():
        if not os.path.exists(path):
            print(f"  [WARNING] {split_name}: file not found at '{path}' — skipping")
            splits[split_name] = []
            continue

        rows = load_csv(path)
        clean = validate_split(rows, label_set, split_name, seen_texts=all_texts)
        all_texts.update(r["text"] for r in clean)
        splits[split_name] = clean

        if verbose:
            print_class_counts(clean, label_set, split_name)

    return splits


def make_batches(rows: list[dict], batch_size: int, shuffle: bool = True, rng=None):
    """
    Yield (texts, labels_dict) batches.
    labels_dict: {head: list[str]}
    """
    import numpy as np
    indices = np.arange(len(rows))
    if shuffle:
        if rng is not None:
            rng.shuffle(indices)
        else:
            np.random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start: start + batch_size]
        batch_rows = [rows[i] for i in batch_idx]
        texts = [r["text"] for r in batch_rows]
        labels = {head: [r[head] for r in batch_rows] for head in HEADS}
        yield texts, labels
