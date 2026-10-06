"""
quick_baseline.py  --  Reference baseline: same tokenizer, same model, minimal code.

This is the reference implementation mentioned in the spec.
Used to verify that the full orvis_router package produces equivalent results.

Usage:
  python quick_baseline.py
"""

import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "src"))

import numpy as np
from utils import load_config
from labels import LabelSet
from dataset import load_all
from vocabulary import Vocabulary
from vectorizer import Vectorizer
from model import OrvisModel
from trainer import train, evaluate_split, _encode_split
from utils import build_valid_tuples

HEADS = LabelSet.HEADS


def main():
    cfg = load_config("config.json")
    seed = cfg["model"]["seed"]
    np.random.seed(seed)

    label_set = LabelSet.from_config("config.json")
    splits = load_all(cfg, label_set, verbose=False)

    train_rows = splits["train"]
    val_rows   = splits["validation"]
    test_rows  = splits["test"]
    chal_rows  = splits["challenge"]

    if not train_rows:
        print("No training data. Run: python generate_dataset.py")
        return

    vocab = Vocabulary.build([r["text"] for r in train_rows], min_freq=cfg["model"]["min_freq"])
    vectorizer = Vectorizer(vocab)

    H1 = cfg["model"]["hidden_size"]
    H2 = cfg["model"]["h2"]
    n_classes = [label_set[h].n_classes for h in HEADS]
    model = OrvisModel(vocab.size, H1, H2, n_classes, dropout=cfg["model"]["dropout"], seed=seed)

    t0 = time.perf_counter()
    model, best_epoch, val_history, temps = train(
        model, train_rows, val_rows, vocab, vectorizer, label_set, cfg, verbose=True
    )
    elapsed = time.perf_counter() - t0

    print(f"\nTrained in {elapsed:.1f}s | Vocab={vocab.size} | Params={model.n_params:,} | Best epoch={best_epoch}")

    for split_name, rows in [("validation", val_rows), ("test", test_rows), ("challenge", chal_rows)]:
        if not rows:
            continue
        ids_list, labels_dict = _encode_split(rows, vocab, label_set)
        accs = evaluate_split(model, ids_list, labels_dict)
        mean = sum(accs.values()) / len(accs)
        row = " | ".join(f"{h[:4]}={v:.3f}" for h, v in accs.items())
        print(f"  {split_name:12s}: [{row}] mean={mean:.4f}")


if __name__ == "__main__":
    main()
