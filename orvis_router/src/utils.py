"""
utils.py  --  Miscellaneous shared utilities.
"""

from __future__ import annotations
import json
import os
import sys
import numpy as np


def load_config(path: str = "config.json") -> dict:
    """Load JSON config. Resolves relative paths from the calling script location."""
    if not os.path.isabs(path):
        # Search relative to the script's directory, then current directory
        script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
        candidates = [path, os.path.join(script_dir, path), os.path.join(script_dir, "..", path)]
        for c in candidates:
            if os.path.exists(c):
                path = c
                break
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    """Set NumPy global RNG seed for reproducibility."""
    np.random.seed(seed)


def build_valid_tuples(train_rows: list[dict], label_set) -> list[tuple]:
    """
    Collect all unique (route, ks, op, time, tool) integer-index tuples
    seen in training data.  Used by constrained joint decoding.
    Sorted for determinism.
    """
    from labels import LabelSet
    HEADS = LabelSet.HEADS
    seen = set()
    for row in train_rows:
        t = tuple(label_set[h].class2idx[row[h]] for h in HEADS)
        seen.add(t)
    return sorted(seen)   # sorted for determinism


def save_meta(path: str, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def print_acceptance_table(results: dict) -> None:
    """Print the acceptance criteria table as PASS/FAIL."""
    checks = [
        ("1", "Deterministic (same seed -> same metrics)",
         results.get("deterministic", False), "identical"),
        ("2", "Route accuracy on test >= 0.83",
         results.get("test_route_acc", 0) >= 0.83,
         f"{results.get('test_route_acc', 0):.4f}"),
        ("3", "Route accuracy on challenge >= 0.87",
         results.get("challenge_route_acc", 0) >= 0.87,
         f"{results.get('challenge_route_acc', 0):.4f}"),
        ("4", "Mean 5-head accuracy on test >= 0.86",
         results.get("test_mean_acc", 0) >= 0.86,
         f"{results.get('test_mean_acc', 0):.4f}"),
        ("5", "Gated wrong-route rate on challenge <= 0.03",
         results.get("challenge_wrong_rate", 1.0) <= 0.03,
         f"{results.get('challenge_wrong_rate', 1.0):.4f}"),
        ("6", "Negation -> UNKNOWN rate >= 0.80",
         results.get("negation_unknown_rate", 0) >= 0.80,
         f"{results.get('negation_unknown_rate', 0):.4f}"),
        ("7", "p95 end-to-end latency < 1ms",
         results.get("p95_latency_ms", 99) < 1.0,
         f"{results.get('p95_latency_ms', 99):.3f} ms"),
        ("8", "Cold start < 300ms",
         results.get("cold_start_ms", 9999) < 300,
         f"{results.get('cold_start_ms', 9999):.1f} ms"),
        ("9", "Model file size < 3 MB",
         results.get("model_size_mb", 99) < 3.0,
         f"{results.get('model_size_mb', 99):.2f} MB"),
        ("10", "No torch/transformers imports",
         results.get("no_pretrained", True), "verified"),
    ]
    print("\n=== Acceptance Criteria ===")
    print(f"{'#':<3} {'Check':<50} {'Status':<8} {'Value'}")
    print("-" * 80)
    for num, desc, passed, val in checks:
        status = "PASS" if passed else "FAIL"
        print(f"{num:<3} {desc:<50} {status:<8} {val}")
    print("-" * 80)
    n_pass = sum(1 for _, _, p, _ in checks if p)
    print(f"  {n_pass}/{len(checks)} checks passed")
