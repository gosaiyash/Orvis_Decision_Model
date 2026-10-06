"""
evaluate.py  --  Comprehensive evaluation of a trained Orvis Router.

Outputs:
  - Per-head accuracy on val / test / challenge
  - Per-class precision / recall / F1 (via sklearn.metrics)
  - Confusion matrix per head (CSV)
  - "All 5 heads correct" rate
  - Gated metrics (correct / safe-fallback / wrong-route)
  - Top confused pairs
  - Per-route misclassified sentences
  - Writes reports/ directory

Usage:
  python evaluate.py [--split test|challenge|validation|all] [--config config.json]
"""

import os
import sys
import json
import csv
import argparse
from collections import Counter, defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "src"))

import numpy as np

from utils import load_config, build_valid_tuples
from labels import LabelSet
from dataset import load_all
from vocabulary import Vocabulary
from model import OrvisModel
from predictor import Predictor
from trainer import _encode_split, evaluate_split
from confidence import gate_route, _softmax, apply_temperature

HEADS = LabelSet.HEADS


def load_predictor(cfg):
    """Load trained model and build a Predictor instance."""
    paths = cfg["paths"]
    label_set = LabelSet.load(paths["labels_json"])
    vocab = Vocabulary.load(paths["vocab_json"])

    with open(paths["meta_json"], encoding="utf-8") as f:
        meta = json.load(f)

    H1 = meta["hidden_size"]
    H2 = meta["h2"]
    n_classes = [label_set[h].n_classes for h in HEADS]
    model = OrvisModel.load(paths["model_npz"], vocab.size, H1, H2, n_classes, dropout=0.0)

    temperatures = cfg.get("temperature", {h: 1.0 for h in HEADS})
    thresholds = cfg["thresholds"]

    # Rebuild valid tuples from training data
    splits = load_all(cfg, label_set, verbose=False)
    valid_tuples = build_valid_tuples(splits["train"], label_set)

    predictor = Predictor(
        model=model, vocab=vocab, label_set=label_set,
        temperatures=temperatures, valid_tuples=valid_tuples,
        thresholds=thresholds,
        confidence_agg=cfg["model"].get("confidence_agg", "geometric_mean"),
    )
    return predictor, splits, label_set


def evaluate_split_detailed(predictor, rows, split_name, reports_dir):
    """Full per-head evaluation with confusion matrices and error listing."""
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

    print(f"\n{'='*60}")
    print(f"  Split: {split_name}  (N={len(rows)})")
    print(f"{'='*60}")

    # Collect predictions
    y_true = {h: [] for h in HEADS}
    y_pred = {h: [] for h in HEADS}
    all_correct = []
    misclassified = defaultdict(list)   # route -> list of (text, true, pred)

    n_correct = n_fallback = n_wrong = 0
    n_neg_unknown = n_neg_total = 0
    neg_prefixes = ("do not", "don't", "never ", "no ", "cannot", "can't", "won't")

    for row in rows:
        text = row["text"]
        result = predictor.predict(text)

        # Track gated metrics
        true_route = row["route"]
        pred_route = result["route"]
        if result["fallback"]:
            if true_route == "UNKNOWN":
                n_correct += 1
            else:
                n_fallback += 1
        else:
            if pred_route == true_route:
                n_correct += 1
            else:
                n_wrong += 1

        # Negation check
        tl = text.lower()
        is_neg = any(tl.startswith(p) or (" " + p) in tl for p in neg_prefixes)
        if is_neg:
            n_neg_total += 1
            if pred_route == "UNKNOWN" or result["fallback"]:
                n_neg_unknown += 1

        # Per-head arrays
        row_all_correct = True
        for h in HEADS:
            true_lbl = row[h]
            pred_lbl = result[h]
            y_true[h].append(true_lbl)
            y_pred[h].append(pred_lbl)
            if true_lbl != pred_lbl:
                row_all_correct = False
                if h == "route":
                    misclassified[true_route].append((text, true_lbl, pred_lbl))

        all_correct.append(row_all_correct)

    N = len(rows)
    all5_rate = sum(all_correct) / N
    print(f"\n  All 5 heads correct: {all5_rate:.4f}")
    print(f"  Gated: correct={n_correct/N:.3f}  safe_fallback={n_fallback/N:.3f}  WRONG={n_wrong/N:.3f}")
    if n_neg_total:
        print(f"  Negation -> UNKNOWN: {n_neg_unknown}/{n_neg_total} = {n_neg_unknown/n_neg_total:.3f}")

    # Per-head metrics
    report_lines = [f"=== {split_name} ===\n", f"N={N}  all_5_correct={all5_rate:.4f}\n",
                    f"Gated: correct={n_correct/N:.3f} fallback={n_fallback/N:.3f} wrong={n_wrong/N:.3f}\n\n"]

    for h in HEADS:
        enc = predictor.label_set[h]
        classes = enc.classes
        yt = y_true[h]
        yp = y_pred[h]
        acc = sum(a == b for a, b in zip(yt, yp)) / N

        prec, rec, f1, support = precision_recall_fscore_support(
            yt, yp, labels=classes, average=None, zero_division=0
        )

        print(f"\n  [{h}]  accuracy={acc:.4f}")
        report_lines.append(f"[{h}]  accuracy={acc:.4f}\n")
        header = f"  {'class':<20} {'prec':>6} {'rec':>6} {'f1':>6} {'support':>8}"
        print(header)
        report_lines.append(header + "\n")
        for i, cls in enumerate(classes):
            line = f"  {cls:<20} {prec[i]:>6.3f} {rec[i]:>6.3f} {f1[i]:>6.3f} {int(support[i]):>8}"
            print(line)
            report_lines.append(line + "\n")

        # Confusion matrix -> CSV
        cm = confusion_matrix(yt, yp, labels=classes)
        cm_path = os.path.join(reports_dir, f"confusion_{split_name}_{h}.csv")
        os.makedirs(reports_dir, exist_ok=True)
        with open(cm_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + classes)
            for i, cls in enumerate(classes):
                writer.writerow([cls] + list(cm[i]))

        # Top confusion pairs
        pairs = []
        for i, tc in enumerate(classes):
            for j, pc in enumerate(classes):
                if i != j and cm[i, j] > 0:
                    pairs.append((cm[i, j], tc, pc))
        pairs.sort(reverse=True)
        if pairs:
            top = pairs[:5]
            print(f"    Top confusions: " + ", ".join(f"{tc}->{pc}({cnt})" for cnt, tc, pc in top))

    # Per-route error listing
    print(f"\n  --- Misclassified sentences by route ---")
    report_lines.append("\n--- Misclassified sentences ---\n")
    for route, errors in sorted(misclassified.items()):
        print(f"  [{route}]  {len(errors)} errors:")
        report_lines.append(f"[{route}]  {len(errors)} errors:\n")
        for text, true, pred in errors[:10]:  # show first 10
            line = f"    '{text[:80]}' -> true={true}, pred={pred}"
            print(line)
            report_lines.append(line + "\n")

    # Write report
    report_path = os.path.join(reports_dir, f"evaluation_{split_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(report_lines)
    print(f"\n  Report written: {report_path}")

    return {
        "all5_rate": all5_rate,
        "wrong_rate": n_wrong / N,
        "fallback_rate": n_fallback / N,
        "correct_rate": n_correct / N,
        "neg_unknown_rate": n_neg_unknown / n_neg_total if n_neg_total > 0 else 1.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all", choices=["all", "test", "challenge", "validation", "train"])
    p.add_argument("--config", default="config.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    reports_dir = cfg["paths"]["reports_dir"]

    predictor, splits, label_set = load_predictor(cfg)

    target_splits = (
        ["validation", "test", "challenge"] if args.split == "all"
        else [args.split]
    )

    all_results = {}
    for split_name in target_splits:
        rows = splits.get(split_name, [])
        if not rows:
            print(f"  [{split_name}]: no data, skipping")
            continue
        result = evaluate_split_detailed(predictor, rows, split_name, reports_dir)
        all_results[split_name] = result

    # Save summary JSON
    summary_path = os.path.join(reports_dir, "metrics.json")
    os.makedirs(reports_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary written: {summary_path}")


if __name__ == "__main__":
    main()
