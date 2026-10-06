"""
predictor.py  --  End-to-end inference: text string -> decision dict.

Steps:
  1. Tokenize + encode to vocabulary ids.
  2. Sparse embedding-bag forward pass (no big matmul).
  3. Temperature scaling per head (pre-stored as float array).
  4. Softmax per head.
  5. Constrained joint decoding:
       - Pre-built (n_tuples, 5) index array from valid training tuples.
       - One vectorised gather + sum of per-head log-probs to pick best tuple.
  6. Route gating: check confidence thresholds; fall back to UNKNOWN if needed.
  7. Return JSON-serialisable decision dict.

Latency design notes:
  - `predict()` is the hot path. The per-head "probabilities" dict (argsort + loop)
    is expensive and is SKIPPED in predict(); use predict_proba() or :debug for that.
  - Temperature arrays cached as numpy float arrays (not dict lookups per call).
  - `unk_ratio` is computed in one pass over the feature set.
"""

from __future__ import annotations
import time
import numpy as np

from model import OrvisModel
from vocabulary import Vocabulary
from labels import LabelSet
from confidence import apply_temperature, _softmax, gate_route, aggregate_confidence

HEADS = LabelSet.HEADS


def _fast_confidence_info(probs: np.ndarray, enc, top_n: int = 3) -> dict:
    """
    Lightweight confidence info for the hot path.
    Computes top-1 label, confidence, margin (top1-top2), entropy.
    Only builds a top-N dict (not full class list) to save time.
    """
    # argpartition is faster than full argsort for large arrays
    if len(probs) > 5:
        top_idx = np.argpartition(probs, -min(top_n, len(probs)))[-top_n:]
        top_idx = top_idx[np.argsort(probs[top_idx])[::-1]]  # sort top_n
    else:
        top_idx = np.argsort(probs)[::-1]

    top1_idx = int(top_idx[0])
    top2_idx = int(top_idx[1]) if len(top_idx) > 1 else top1_idx

    conf = float(probs[top1_idx])
    margin = conf - float(probs[top2_idx])

    # Shannon entropy in nats (fast: only compute log where prob > 0)
    safe = np.clip(probs, 1e-12, 1.0)
    ent = float(-np.dot(safe, np.log(safe)))

    # Minimal probabilities dict: only top-N
    top_probs = {
        enc.classes[int(i)]: round(float(probs[int(i)]), 4)
        for i in top_idx
    }

    return {
        "label": enc.classes[top1_idx],
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "entropy": round(ent, 4),
        "probabilities": top_probs,
    }


class Predictor:
    """Wraps a trained OrvisModel for fast single-sentence inference."""

    def __init__(
        self,
        model: OrvisModel,
        vocab: Vocabulary,
        label_set: LabelSet,
        temperatures: dict[str, float],
        valid_tuples: list[tuple],     # list of (route, ks, op, time, tool) int-index tuples
        thresholds: dict,
        confidence_agg: str = "geometric_mean",
    ):
        self.model = model
        self.vocab = vocab
        self.label_set = label_set
        self.thresholds = thresholds
        self.confidence_agg = confidence_agg

        # Pre-build a (n_tuples, 5) index array for vectorised constrained decoding
        self.tuple_array = np.array(valid_tuples, dtype=np.int32)   # (T, 5)
        self.n_tuples = len(valid_tuples)

        # UNKNOWN index for the route head
        self.unknown_route_idx = label_set["route"].class2idx.get("UNKNOWN", -1)

        # Cache temperatures as a list of floats (indexed by head order, avoids dict lookup)
        self._temps = [float(temperatures.get(h, 1.0)) for h in HEADS]

        # Pre-cache slices (list of slice objects)
        self._slices = model._slices

        # Pre-cache route label encoder
        self._route_enc = label_set["route"]

    # ------------------------------------------------------------------
    # Main inference (hot path — minimal Python overhead)
    # ------------------------------------------------------------------

    def predict(self, text: str) -> dict:
        """
        Main inference entry point. Returns a decision dict with:
          route, knowledge_source, operation, time_dependency, tool_required,
          confidence, per_head, fallback, repaired, latency_ms.
        """
        t0 = time.perf_counter()

        # --- Step 1: encode to sorted vocabulary ids ---
        ids = self.vocab.encode(text)

        # Compute unk_ratio in one pass (avoids second tokenization)
        unk_ratio = float(ids.count(0)) / max(len(ids), 1)

        # --- Step 2: sparse forward pass (embedding-bag; no big matmul) ---
        logits_all = self.model.forward_inference(ids)   # (sum_C,) float32

        # --- Step 3 & 4: temperature scaling + softmax per head ---
        # probs_per_head[k] is a (C_k,) float32 probability array
        probs_per_head = []
        for k in range(5):
            sl = self._slices[k]
            T = self._temps[k]
            # Scale by temperature (in-place to avoid allocating a copy)
            raw = logits_all[sl]
            if T != 1.0:
                raw = raw / T
            # Numerically stable softmax
            raw = raw - raw.max()
            e = np.exp(raw)
            probs = e / e.sum()
            probs_per_head.append(probs)

        # --- Step 5: constrained joint decoding ---
        # For each valid training tuple, compute sum of per-head log-probabilities.
        # We do this with a vectorised gather over the pre-built tuple_array (T, 5).
        log_probs = np.zeros(self.n_tuples, dtype=np.float32)
        for k in range(5):
            # Gather log(p_k) at the class index of each tuple
            log_p = np.log(np.clip(probs_per_head[k], 1e-12, 1.0))
            log_probs += log_p[self.tuple_array[:, k]]   # (T,) gather

        # --- Step 6: route gating ---
        route_probs = probs_per_head[0]   # (C_route,) float32
        unconstrained_route_idx = int(np.argmax(route_probs))
        unconstrained_route = self._route_enc.classes[unconstrained_route_idx]

        is_fallback, fallback_reason = gate_route(
            unconstrained_route, route_probs, unk_ratio, self.thresholds
        )

        if is_fallback:
            final_route_idx = self.unknown_route_idx
        else:
            final_route_idx = unconstrained_route_idx

        # Among tuples matching the (gated) route, pick highest-log-prob tuple
        # np.where with -inf for non-matching routes, then argmax
        route_matches = self.tuple_array[:, 0] == final_route_idx
        if route_matches.any():
            # Mask: set non-matching to -inf, find argmax
            lp = np.where(route_matches, log_probs, np.float32(-1e30))
            best_idx = int(np.argmax(lp))
        else:
            best_idx = int(np.argmax(log_probs))   # fallback: global best

        best_tuple = self.tuple_array[best_idx]   # (5,) int32

        # --- Decode chosen tuple and check for repairs ---
        decision = {}
        repaired = []
        for k, head in enumerate(HEADS):
            enc = self.label_set[head]
            chosen_idx = int(best_tuple[k])
            unconstrained_idx = int(np.argmax(probs_per_head[k]))
            decision[head] = enc.classes[chosen_idx]
            if chosen_idx != unconstrained_idx:
                repaired.append(head)

        # --- Build lightweight per-head confidence info ---
        per_head = {}
        head_confs = {}
        for k, head in enumerate(HEADS):
            enc = self.label_set[head]
            info = _fast_confidence_info(probs_per_head[k], enc, top_n=3)
            per_head[head] = info
            head_confs[head] = info["confidence"]

        # Overall confidence: geometric mean or min of per-head top-1 confidences
        vals = list(head_confs.values())
        if self.confidence_agg == "min":
            overall_conf = min(vals)
        else:  # geometric_mean (default)
            overall_conf = float(np.exp(np.mean(np.log(np.clip(vals, 1e-9, 1.0)))))

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "route": decision["route"],
            "knowledge_source": decision["knowledge_source"],
            "operation": decision["operation"],
            "time_dependency": decision["time_dependency"],
            "tool_required": decision["tool_required"],
            "confidence": round(overall_conf, 4),
            "per_head": per_head,
            "fallback": is_fallback,
            "fallback_reason": fallback_reason if is_fallback else "",
            "repaired": repaired,
            "latency_ms": round(latency_ms, 4),
        }

    # ------------------------------------------------------------------
    # Full probability distributions (no gating; for debugging)
    # ------------------------------------------------------------------

    def predict_proba(self, text: str) -> dict:
        """
        Return full probability distributions for all heads, without gating.
        Includes ALL class labels and their probabilities.
        """
        ids = self.vocab.encode(text)
        logits_all = self.model.forward_inference(ids)
        result = {}
        for k, head in enumerate(HEADS):
            sl = self._slices[k]
            raw = logits_all[sl]
            T = self._temps[k]
            if T != 1.0:
                raw = raw / T
            raw = raw - raw.max()
            e = np.exp(raw)
            probs = e / e.sum()
            enc = self.label_set[head]
            result[head] = {enc.classes[i]: float(probs[i]) for i in range(len(enc.classes))}
        return result
