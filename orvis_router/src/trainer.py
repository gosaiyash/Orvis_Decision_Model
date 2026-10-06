"""
trainer.py  --  Training loop with early stopping and temperature scaling.

Responsibilities:
  1. Set OMP/MKL thread counts to 1 *before* using NumPy (latency).
  2. Encode all splits into id-lists and dense X matrices once.
  3. Mini-batch SGD with Adam + L2, feature dropout.
  4. Monitor validation mean-head-accuracy; keep best weights; stop early.
  5. After training, grid-search temperature T per head on validation.
  6. Return trained model, best epoch, val history, and fitted temperatures.
"""

from __future__ import annotations
import os
import copy
import time

# Set single-thread BLAS before importing numpy to avoid thread spin-up latency
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from model import OrvisModel
from vocabulary import Vocabulary
from vectorizer import Vectorizer
from labels import LabelSet
from dataset import make_batches

HEADS = LabelSet.HEADS


def _encode_split(rows: list[dict], vocab: Vocabulary, label_set: LabelSet):
    """
    Pre-encode a split into id-lists and integer label arrays.
    Returns (id_lists, labels_dict).
    id_lists : list of sorted int lists
    labels_dict: {head: np.ndarray of int shape (N,)}
    """
    id_lists = [vocab.encode(r["text"]) for r in rows]
    labels_dict = {
        head: np.array(label_set[head].transform([r[head] for r in rows]), dtype=np.int32)
        for head in HEADS
    }
    return id_lists, labels_dict


def _accuracy(logits_batch: np.ndarray, targets: np.ndarray) -> float:
    """Per-head accuracy: fraction of correct argmax predictions."""
    preds = np.argmax(logits_batch, axis=1)
    return float((preds == targets).mean())


def evaluate_split(model: OrvisModel, id_lists: list, labels_dict: dict) -> dict[str, float]:
    """
    Run sparse inference on all examples in a split.
    Returns dict of {head: accuracy}.
    """
    logits_all = model.predict_logits_batch(id_lists)   # (N, sum_C)
    accs = {}
    for k, head in enumerate(HEADS):
        sl = model._slices[k]
        accs[head] = _accuracy(logits_all[:, sl], labels_dict[head])
    return accs


def temperature_grid_search(
    model: OrvisModel,
    id_lists: list,
    labels_dict: dict,
    temperatures: np.ndarray | None = None,
) -> dict[str, float]:
    """
    For each head, grid-search T in [0.5, 3.0] to minimise validation NLL.
    Returns dict {head: best_T}.

    This is post-training calibration only; model weights are not changed.
    Scaling logits by 1/T before softmax makes the distribution less peaked
    (T>1) or more peaked (T<1).  Over-confident nets usually need T>1.
    """
    if temperatures is None:
        temperatures = np.linspace(0.5, 3.0, 51)   # 51 candidate values

    logits_all = model.predict_logits_batch(id_lists)   # (N, sum_C)
    best_temps = {}

    for k, head in enumerate(HEADS):
        sl = model._slices[k]
        lk = logits_all[:, sl].astype(np.float64)      # (N, C_k)
        tk = labels_dict[head]                          # (N,)
        N = len(tk)

        best_T = 1.0
        best_nll = float("inf")

        for T in temperatures:
            scaled = lk / T                             # scale by temperature
            # Numerically stable softmax
            shifted = scaled - scaled.max(axis=1, keepdims=True)
            exp_s = np.exp(shifted)
            p = exp_s / exp_s.sum(axis=1, keepdims=True)
            nll = -np.log(np.clip(p[np.arange(N), tk], 1e-9, 1.0)).mean()
            if nll < best_nll:
                best_nll = nll
                best_T = float(T)

        best_temps[head] = best_T

    return best_temps


def train(
    model: OrvisModel,
    train_rows: list[dict],
    val_rows: list[dict],
    vocab: Vocabulary,
    vectorizer: Vectorizer,
    label_set: LabelSet,
    config: dict,
    verbose: bool = True,
) -> tuple[OrvisModel, int, list[float], dict[str, float]]:
    """
    Main training loop.

    Returns:
      best_model  : model with best validation weights
      best_epoch  : epoch at which best val accuracy was achieved
      val_history : list of mean-head-accuracy per epoch
      temperatures: dict {head: T} from calibration on val set
    """
    cfg = config["model"]
    lr = cfg["lr"]
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    patience = cfg["patience"]
    dropout = cfg["dropout"]
    input_dropout = cfg["input_dropout"]
    weight_decay = cfg["weight_decay"]
    loss_weights = [cfg["loss_weights"][h] for h in HEADS]

    model.set_input_dropout(input_dropout)
    rng = np.random.default_rng(cfg["seed"])

    # Pre-encode all rows to id-lists (done once, not per epoch)
    train_ids, train_labels = _encode_split(train_rows, vocab, label_set)
    val_ids, val_labels = _encode_split(val_rows, vocab, label_set)

    # Build dense training matrix (B, V) for mini-batch matmul
    # We'll slice it per batch using pre-sorted indices.
    # For memory efficiency, encode per-batch during iteration.

    best_val_acc = -1.0
    best_weights = None
    best_epoch = 0
    no_improve = 0
    val_history = []

    if verbose:
        print(f"\n=== Training ===")
        print(f"  Model: {model}")
        print(f"  Epochs={epochs}, batch={batch_size}, lr={lr}, patience={patience}")

    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Shuffle training indices
        idx = rng.permutation(len(train_rows))
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start: start + batch_size]
            batch_ids = [train_ids[i] for i in batch_idx]
            batch_labels = {
                head: train_labels[head][batch_idx]
                for head in HEADS
            }

            # Build dense batch matrix from id-lists
            B = len(batch_ids)
            X = vectorizer.transform(batch_ids)   # (B, V) dense

            # Forward pass (training mode: dropout active)
            logits, cache = model.forward_train(X, training=True)

            # Convert string targets to int arrays (already ints here)
            int_targets = [batch_labels[h] for h in HEADS]

            # Backward pass: compute gradients
            loss, grads = model.backward(logits, int_targets, cache, loss_weights, weight_decay)

            # Adam parameter update
            model.adam_step(grads, lr)

            epoch_loss += loss
            n_batches += 1

        # Evaluate on validation (no dropout, sparse inference)
        val_accs = evaluate_split(model, val_ids, val_labels)
        mean_acc = sum(val_accs.values()) / len(val_accs)
        val_history.append(mean_acc)

        if mean_acc > best_val_acc:
            best_val_acc = mean_acc
            best_epoch = epoch
            # Deep-copy weights (not the whole model, just the arrays)
            best_weights = {
                "W1": model.W1.copy(), "b1": model.b1.copy(),
                "W2": model.W2.copy(), "b2": model.b2.copy(),
                "Wh": model.Wh.copy(), "bh": model.bh.copy(),
            }
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            loss_str = f"{epoch_loss / n_batches:.4f}"
            accs_str = " ".join(f"{h[:3]}={v:.3f}" for h, v in val_accs.items())
            print(f"  Epoch {epoch:3d}: loss={loss_str}  val[{accs_str}]  mean={mean_acc:.4f}"
                  f"  {'*BEST*' if no_improve == 0 else ''}")

        # Early stopping
        if no_improve >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"  Training time: {elapsed:.1f}s | Best epoch: {best_epoch} | Best val mean acc: {best_val_acc:.4f}")

    # Restore best weights
    if best_weights is not None:
        model.W1 = best_weights["W1"]
        model.b1 = best_weights["b1"]
        model.W2 = best_weights["W2"]
        model.b2 = best_weights["b2"]
        model.Wh = best_weights["Wh"]
        model.bh = best_weights["bh"]

    # Temperature calibration on validation set
    if verbose:
        print("\n=== Temperature Scaling (grid search on validation) ===")
    temps = temperature_grid_search(model, val_ids, val_labels)
    if verbose:
        for h, T in temps.items():
            print(f"  {h}: T = {T:.2f}")

    return model, best_epoch, val_history, temps
