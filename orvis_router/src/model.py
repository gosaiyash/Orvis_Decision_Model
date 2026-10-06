"""
model.py  --  Pure-NumPy multi-head text classification network.

Architecture:
  text -> features -> vocab ids (sparse) -> embedding-bag sum -> h1 -> h2 -> logits per head

Layers:
  W1 (V, H1)      -- embedding / first projection
  b1 (H1,)
  W2 (H1, H2)     -- shared hidden
  b2 (H2,)
  Wh (H2, sum_C)  -- all head logits in one matrix; sliced per head
  bh (sum_C,)

Forward pass (training, dense X):
  z1 = X @ W1 + b1              # (B, H1)  -- dense matmul OK here (batch)
  h1 = ReLU(z1)                 # (B, H1)
  h1_drop = dropout(h1)         # (B, H1)  -- 20% dropout during training
  z2 = h1_drop @ W2 + b2       # (B, H2)
  h2 = ReLU(z2)                 # (B, H2)
  logits = h2 @ Wh + bh        # (B, sum_C)  -- all heads at once

Forward pass (inference, sparse ids):
  h1 = ReLU(W1[ids].sum(0) + b1)  # no big matmul
  h2 = ReLU(h1 @ W2 + b2)
  logits = h2 @ Wh + bh

Backprop (all by hand):
  dL/d_logits = (softmax(logits) - one_hot) / B   per head, then concatenated
  dL/d_h2     = dL/d_logits @ Wh.T
  dL/d_z2     = dL/d_h2 * (z2 > 0)               ReLU gradient
  dL/d_h1_drop= dL/d_z2 @ W2.T
  dL/d_h1     = dL/d_h1_drop * dropout_mask / (1 - p)  inverted dropout
  dL/d_z1     = dL/d_h1 * (z1 > 0)               ReLU gradient
  dL/d_W1     = X.T @ dL/d_z1
  (etc. for all weights and biases)

Weight updates: Adam (b1=0.9, b2=0.999, eps=1e-8) + L2 weight decay.
Initialisation: He (W1, W2), sqrt(1/H2) (Wh).
"""

from __future__ import annotations
import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation: max(0, x). Operates in-place-safe manner."""
    return np.maximum(0.0, x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax along axis=-1.
    Subtract max before exp to prevent overflow.
    """
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class OrvisModel:
    """
    Multi-head BoW classification model implemented in NumPy.

    Parameters
    ----------
    vocab_size : int    -- V (includes <UNK> at 0)
    hidden_size : int   -- H1 (embedding-bag output dim)
    h2 : int            -- H2 (shared hidden layer dim)
    n_classes : list    -- [C_route, C_ks, C_op, C_time, C_tool]
    dropout : float     -- hidden dropout rate (applied to h1)
    seed : int          -- RNG seed for reproducibility
    """

    HEAD_NAMES = ["route", "knowledge_source", "operation", "time_dependency", "tool_required"]

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        h2: int,
        n_classes: list[int],
        dropout: float = 0.2,
        seed: int = 42,
    ):
        self.V = vocab_size
        self.H1 = hidden_size
        self.H2 = h2
        self.n_classes = n_classes          # list of C_k per head
        self.sum_C = sum(n_classes)         # total output neurons
        self.dropout = dropout              # applied to h1 during training
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Slices into the Wh / bh matrix for each head
        self._slices = self._make_slices(n_classes)

        self._init_weights()
        self._init_adam()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        """
        He initialisation for ReLU layers: std = sqrt(2 / fan_in).
        Wh uses sqrt(1/H2) as spec'd.
        """
        rng = self.rng

        # W1: (V, H1)  -- embedding matrix / first projection
        # He: std = sqrt(2 / V)
        self.W1 = rng.standard_normal((self.V, self.H1)).astype(np.float32) * np.sqrt(2.0 / self.V)
        self.b1 = np.zeros(self.H1, dtype=np.float32)

        # W2: (H1, H2)  -- shared hidden layer
        # He: std = sqrt(2 / H1)
        self.W2 = rng.standard_normal((self.H1, self.H2)).astype(np.float32) * np.sqrt(2.0 / self.H1)
        self.b2 = np.zeros(self.H2, dtype=np.float32)

        # Wh: (H2, sum_C)  -- all head logits in one matrix
        self.Wh = rng.standard_normal((self.H2, self.sum_C)).astype(np.float32) * np.sqrt(1.0 / self.H2)
        self.bh = np.zeros(self.sum_C, dtype=np.float32)

    def _init_adam(self):
        """Initialise first and second moment estimates for all parameters."""
        def _z(*shape):
            return np.zeros(shape, dtype=np.float32)

        self.mW1, self.vW1 = _z(self.V, self.H1), _z(self.V, self.H1)
        self.mb1, self.vb1 = _z(self.H1), _z(self.H1)
        self.mW2, self.vW2 = _z(self.H1, self.H2), _z(self.H1, self.H2)
        self.mb2, self.vb2 = _z(self.H2), _z(self.H2)
        self.mWh, self.vWh = _z(self.H2, self.sum_C), _z(self.H2, self.sum_C)
        self.mbh, self.vbh = _z(self.sum_C), _z(self.sum_C)
        self.t = 0  # Adam step counter

    @staticmethod
    def _make_slices(n_classes: list[int]) -> list[slice]:
        """Build index slices into the concatenated logit vector for each head."""
        slices = []
        start = 0
        for n in n_classes:
            slices.append(slice(start, start + n))
            start += n
        return slices

    # ------------------------------------------------------------------
    # Forward pass (training mode, dense input)
    # ------------------------------------------------------------------

    def forward_train(self, X: np.ndarray, training: bool = True):
        """
        X: (B, V) dense float32 binary/TF-IDF matrix.
        Returns (logits_per_head, cache) where cache holds intermediates for backprop.
        """
        B = X.shape[0]

        # --- Input feature dropout ---
        # During training, randomly zero out input features (not weights).
        # This prevents over-reliance on any single keyword.
        if training and self._input_dropout > 0.0:
            mask_in = (self.rng.random(X.shape) > self._input_dropout).astype(np.float32)
            X_drop = X * mask_in / (1.0 - self._input_dropout)  # inverted dropout (scale)
        else:
            X_drop = X
            mask_in = None

        # --- Layer 1: embedding-bag ---
        # z1 = X_drop @ W1 + b1   shape: (B, H1)
        z1 = X_drop @ self.W1 + self.b1   # standard dense matmul for training batch

        # h1 = ReLU(z1)            shape: (B, H1)
        h1 = _relu(z1)

        # --- Hidden dropout on h1 ---
        # Independently zero each activation with probability `dropout`.
        # Inverted dropout: divide by (1-p) so expected sum is unchanged.
        if training and self.dropout > 0.0:
            mask_h1 = (self.rng.random(h1.shape) > self.dropout).astype(np.float32)
            h1_drop = h1 * mask_h1 / (1.0 - self.dropout)
        else:
            h1_drop = h1
            mask_h1 = None

        # --- Layer 2: shared hidden ---
        # z2 = h1_drop @ W2 + b2  shape: (B, H2)
        z2 = h1_drop @ self.W2 + self.b2

        # h2 = ReLU(z2)            shape: (B, H2)
        h2 = _relu(z2)

        # --- Output layer (all heads) ---
        # logits = h2 @ Wh + bh   shape: (B, sum_C)
        logits_all = h2 @ self.Wh + self.bh

        # Split logits per head
        logits = [logits_all[:, s] for s in self._slices]

        # Cache everything needed for backprop
        cache = dict(
            X_drop=X_drop, mask_in=mask_in,
            z1=z1, h1=h1, mask_h1=mask_h1, h1_drop=h1_drop,
            z2=z2, h2=h2, logits_all=logits_all,
        )
        return logits, cache

    # ------------------------------------------------------------------
    # Backward pass (hand-written; each line commented)
    # ------------------------------------------------------------------

    def backward(self, logits: list, targets: list[np.ndarray], cache: dict,
                 loss_weights: list[float], weight_decay: float = 1e-4):
        """
        Compute gradients and return total loss.

        logits  : list of (B, C_k) arrays (one per head)
        targets : list of (B,) int arrays with class indices (one per head)
        cache   : intermediates from forward_train()
        loss_weights : scalar weight per head (e.g. route gets 1.5)
        weight_decay : L2 regularisation coefficient
        """
        B = logits[0].shape[0]
        total_loss = 0.0

        # We'll accumulate the gradient w.r.t. the full logit vector (B, sum_C)
        d_logits_all = np.zeros_like(cache["logits_all"])   # (B, sum_C)

        for k, (sl, lw) in enumerate(zip(self._slices, loss_weights)):
            lk = logits[k]              # (B, C_k)
            tk = targets[k]             # (B,) int

            # Softmax probabilities for head k
            # p shape: (B, C_k)
            p = _softmax(lk)

            # Cross-entropy loss: -log(p[b, t_b]) averaged over batch
            # Clip for numerical safety
            loss_k = -np.log(np.clip(p[np.arange(B), tk], 1e-9, 1.0)).mean()
            total_loss += lw * loss_k

            # Gradient of cross-entropy w.r.t. logits:
            # d_loss/d_logit[b,j] = (p[b,j] - 1{j==t_b}) / B
            d_p = p.copy()
            d_p[np.arange(B), tk] -= 1.0   # subtract 1 at the true class
            d_p /= B                         # normalise by batch size
            d_p *= lw                        # scale by head loss weight

            # Place into the correct slice of the full gradient
            d_logits_all[:, sl] = d_p

        # --- Backprop through output layer (Wh, bh) ---
        h2 = cache["h2"]                    # (B, H2)

        # dL/dWh = h2.T @ d_logits_all  shape: (H2, sum_C)
        dWh = h2.T @ d_logits_all

        # dL/dbh = sum over batch  shape: (sum_C,)
        dbh = d_logits_all.sum(axis=0)

        # dL/dh2 = d_logits_all @ Wh.T  shape: (B, H2)
        d_h2 = d_logits_all @ self.Wh.T

        # --- Backprop through ReLU at layer 2 ---
        # ReLU gradient: 1 where z2 > 0, else 0
        d_z2 = d_h2 * (cache["z2"] > 0).astype(np.float32)   # (B, H2)

        # --- Backprop through hidden layer (W2, b2) ---
        h1_drop = cache["h1_drop"]          # (B, H1)

        # dL/dW2 = h1_drop.T @ d_z2  shape: (H1, H2)
        dW2 = h1_drop.T @ d_z2

        # dL/db2 = sum over batch  shape: (H2,)
        db2 = d_z2.sum(axis=0)

        # dL/d_h1_drop = d_z2 @ W2.T  shape: (B, H1)
        d_h1_drop = d_z2 @ self.W2.T

        # --- Backprop through dropout on h1 ---
        # Inverted dropout: gradient is scaled the same way as the forward pass.
        if cache["mask_h1"] is not None:
            d_h1 = d_h1_drop * cache["mask_h1"] / (1.0 - self.dropout)
        else:
            d_h1 = d_h1_drop

        # --- Backprop through ReLU at layer 1 ---
        d_z1 = d_h1 * (cache["z1"] > 0).astype(np.float32)   # (B, H1)

        # --- Backprop through embedding/projection layer (W1, b1) ---
        X_drop = cache["X_drop"]            # (B, V)

        # dL/dW1 = X_drop.T @ d_z1  shape: (V, H1)
        dW1 = X_drop.T @ d_z1

        # dL/db1 = sum over batch  shape: (H1,)
        db1 = d_z1.sum(axis=0)

        # Add L2 weight-decay gradient: d(lambda * ||W||^2/2)/dW = lambda * W
        dW1 += weight_decay * self.W1
        dW2 += weight_decay * self.W2
        dWh += weight_decay * self.Wh

        grads = dict(W1=dW1, b1=db1, W2=dW2, b2=db2, Wh=dWh, bh=dbh)
        return total_loss, grads

    # ------------------------------------------------------------------
    # Adam update
    # ------------------------------------------------------------------

    def adam_step(self, grads: dict, lr: float, beta1: float = 0.9,
                  beta2: float = 0.999, eps: float = 1e-8):
        """
        Adam optimiser update.
        m_t = beta1 * m_{t-1} + (1 - beta1) * g           (biased 1st moment)
        v_t = beta2 * v_{t-1} + (1 - beta2) * g^2         (biased 2nd moment)
        m_hat = m_t / (1 - beta1^t)                        (bias-corrected)
        v_hat = v_t / (1 - beta2^t)                        (bias-corrected)
        theta -= lr * m_hat / (sqrt(v_hat) + eps)
        """
        self.t += 1   # increment step counter
        t = self.t
        bc1 = 1.0 - beta1 ** t    # bias correction denominator (1st moment)
        bc2 = 1.0 - beta2 ** t    # bias correction denominator (2nd moment)

        def _update(param, m, v, g):
            m[:] = beta1 * m + (1.0 - beta1) * g           # update 1st moment
            v[:] = beta2 * v + (1.0 - beta2) * (g * g)     # update 2nd moment
            m_hat = m / bc1                                  # correct bias
            v_hat = v / bc2                                  # correct bias
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)    # parameter update

        _update(self.W1, self.mW1, self.vW1, grads["W1"])
        _update(self.b1, self.mb1, self.vb1, grads["b1"])
        _update(self.W2, self.mW2, self.vW2, grads["W2"])
        _update(self.b2, self.mb2, self.vb2, grads["b2"])
        _update(self.Wh, self.mWh, self.vWh, grads["Wh"])
        _update(self.bh, self.mbh, self.vbh, grads["bh"])

    # ------------------------------------------------------------------
    # Inference (sparse embedding-bag, no big matmul)
    # ------------------------------------------------------------------

    def forward_inference(self, ids: list[int]) -> np.ndarray:
        """
        Sparse forward pass for a single example.
        ids: sorted list of active vocabulary indices.

        Key speedup: instead of X @ W1 (size V x H1 matmul),
        we sum only the rows of W1 that are active:
          h1 = ReLU(W1[ids].sum(0) + b1)
        For ~8 active features out of ~2500 this is ~312x fewer FLOPs.

        Returns logits_all: (sum_C,) float32 array.
        """
        # Embedding-bag sum: gather active rows and sum
        if ids:
            z1 = self.W1[ids].sum(axis=0) + self.b1   # (H1,)
        else:
            z1 = self.b1.copy()                         # no active features

        h1 = _relu(z1)                                  # (H1,)

        # No dropout at inference (deterministic)
        z2 = h1 @ self.W2 + self.b2                     # (H2,)
        h2 = _relu(z2)                                  # (H2,)

        logits_all = h2 @ self.Wh + self.bh             # (sum_C,)
        return logits_all

    def predict_logits_batch(self, id_lists: list[list[int]]) -> np.ndarray:
        """
        Run sparse inference on a batch (list of id-lists).
        Returns (B, sum_C) logit array. Useful for benchmarking.
        """
        results = [self.forward_inference(ids) for ids in id_lists]
        return np.stack(results, axis=0)

    # ------------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------------

    @property
    def n_params(self) -> int:
        """Total number of trainable scalar parameters."""
        return (
            self.W1.size + self.b1.size +
            self.W2.size + self.b2.size +
            self.Wh.size + self.bh.size
        )

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save weights to .npz (fast, portable, no code execution on load)."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            Wh=self.Wh, bh=self.bh,
        )

    @classmethod
    def load(cls, path: str, vocab_size: int, hidden_size: int, h2: int,
             n_classes: list[int], dropout: float = 0.0, seed: int = 42) -> "OrvisModel":
        """Load weights from .npz. Dropout=0 for inference."""
        data = np.load(path)
        m = cls(vocab_size, hidden_size, h2, n_classes, dropout=dropout, seed=seed)
        m.W1 = data["W1"]
        m.b1 = data["b1"]
        m.W2 = data["W2"]
        m.b2 = data["b2"]
        m.Wh = data["Wh"]
        m.bh = data["bh"]
        return m

    # ------------------------------------------------------------------
    # Input dropout setter (called by trainer)
    # ------------------------------------------------------------------

    def set_input_dropout(self, p: float):
        self._input_dropout = p

    def __repr__(self) -> str:
        return (f"OrvisModel(V={self.V}, H1={self.H1}, H2={self.H2}, "
                f"sum_C={self.sum_C}, params={self.n_params:,})")
