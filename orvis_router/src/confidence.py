"""
confidence.py  --  Confidence scoring, temperature application, and route gating.

The gating logic decides whether to trust the model's top-1 route or fall back
to UNKNOWN.  Four independent gates (any failure -> fallback):
  1. p_top1 < min_conf[route]          -- model not confident enough
  2. p_top1 - p_top2 < min_margin      -- too similar to second-best
  3. entropy(p) > max_entropy          -- distribution too flat
  4. unk_ratio > max_unk_ratio         -- too many OOV features (gibberish)

Stricter thresholds for destructive routes (FILE_DELETE, SYSTEM_COMMAND).
"""

from __future__ import annotations
import numpy as np
from labels import LabelSet

HEADS = LabelSet.HEADS
_LOG2 = np.log(2.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by 1/T before softmax (temperature calibration)."""
    return logits / max(temperature, 1e-6)


def entropy_nats(probs: np.ndarray) -> float:
    """Shannon entropy in nats: -sum(p * log(p))."""
    safe = np.clip(probs, 1e-12, 1.0)
    return float(-np.dot(safe, np.log(safe)))


def confidence_info(probs: np.ndarray, label_enc) -> dict:
    """
    Build the per-head confidence dict included in the output JSON.
    Returns top-1 label, confidence, margin (top1 - top2), entropy, and
    top-5 probability dict.
    """
    top_idx = np.argsort(probs)[::-1]   # descending by probability
    top1_idx = int(top_idx[0])
    top2_idx = int(top_idx[1]) if len(top_idx) > 1 else top1_idx

    conf = float(probs[top1_idx])
    margin = conf - float(probs[top2_idx])
    ent = entropy_nats(probs)

    # Top-5 probabilities for the output dict
    top_probs = {
        label_enc.classes[int(i)]: round(float(probs[int(i)]), 4)
        for i in top_idx[:5]
    }

    return {
        "label": label_enc.classes[top1_idx],
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "entropy": round(ent, 4),
        "probabilities": top_probs,
    }


def gate_route(
    route_label: str,
    probs: np.ndarray,
    unk_ratio: float,
    thresholds: dict,
) -> tuple[bool, str]:
    """
    Decide whether to trust the predicted route or fall back to UNKNOWN.

    Returns (is_fallback: bool, reason: str).
    reason is empty string if not a fallback.
    """
    # Get per-route thresholds (fall back to default if not in strict_routes)
    strict = thresholds.get("strict_routes", {}).get(route_label, {})
    min_conf = strict.get("min_conf", thresholds["default_min_conf"])
    min_margin = strict.get("min_margin", thresholds["default_min_margin"])
    max_entropy = thresholds.get("default_max_entropy", 2.0)
    max_unk_ratio = thresholds.get("default_max_unk_ratio", 0.6)

    top2 = np.argsort(probs)[::-1][:2]
    top1_conf = float(probs[top2[0]])
    top2_conf = float(probs[top2[1]]) if len(top2) > 1 else 0.0
    margin = top1_conf - top2_conf
    ent = entropy_nats(probs)

    if top1_conf < min_conf:
        return True, f"confidence {top1_conf:.3f} < {min_conf}"
    if margin < min_margin:
        return True, f"margin {margin:.3f} < {min_margin}"
    if ent > max_entropy:
        return True, f"entropy {ent:.3f} > {max_entropy}"
    if unk_ratio > max_unk_ratio:
        return True, f"unk_ratio {unk_ratio:.3f} > {max_unk_ratio}"

    return False, ""


def aggregate_confidence(per_head_confs: dict[str, float], method: str = "geometric_mean") -> float:
    """
    Combine per-head top-1 confidences into a single scalar.
    method: "geometric_mean" (spec default) or "min".
    """
    values = list(per_head_confs.values())
    if method == "min":
        return min(values)
    # Geometric mean: exp(mean(log(values)))
    log_vals = [np.log(max(v, 1e-9)) for v in values]
    return float(np.exp(np.mean(log_vals)))
