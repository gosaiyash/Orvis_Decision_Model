"""
vocabulary.py  --  Build and persist a sorted unigram+bigram vocabulary.

Rules:
  - Built from TRAINING data only (never validation/test).
  - min_freq=2: tokens appearing < 2 times are not added.
  - Sorted alphabetically so the mapping is deterministic across Python runs
    (set() order varies per process).
  - Index 0 is always <UNK> (unknown / OOV token).
  - <num> and NOT_* tokens are treated like any other feature.

Interface:
  Vocabulary.build(texts, min_freq) -> Vocabulary
  Vocabulary.encode(text)           -> list[int]
  Vocabulary.save(path)
  Vocabulary.load(path)
"""

from __future__ import annotations
import json
import os
from collections import Counter
from tokenizer import features


class Vocabulary:
    """Maps feature strings to integer indices, with <UNK>=0."""

    UNK = "<UNK>"
    UNK_IDX = 0

    def __init__(self, token2idx: dict):
        self.token2idx: dict[str, int] = token2idx
        # Reverse map for debugging
        self.idx2token: dict[int, str] = {v: k for k, v in token2idx.items()}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 2) -> "Vocabulary":
        """
        Count all features across `texts`, keep those with count >= min_freq,
        sort them, assign consecutive indices starting at 1 (<UNK> = 0).

        Sorting is the key determinism guarantee: Python's Counter keeps
        insertion order but set() does not, so we sort explicitly.
        """
        counter: Counter = Counter()
        for text in texts:
            counter.update(features(text))

        # Keep features that appear at least min_freq times
        kept = sorted(feat for feat, cnt in counter.items() if cnt >= min_freq)

        # 0 is reserved for <UNK>; real features start at 1
        token2idx = {cls.UNK: cls.UNK_IDX}
        for i, feat in enumerate(kept, start=1):
            token2idx[feat] = i

        return cls(token2idx)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """
        Convert raw text to a sorted, deduplicated list of vocabulary indices.
        Unknown features map to 0 (<UNK>).

        Sorted + deduplicated so the embedding-bag sum is the same regardless
        of token order or repetition (bag-of-features semantics).
        """
        feat_ids = {self.token2idx.get(f, self.UNK_IDX) for f in features(text)}
        return sorted(feat_ids)

    def unk_ratio(self, text: str) -> float:
        """
        Fraction of features in `text` that are OOV (<UNK>).
        Used by the confidence gating logic.
        """
        feats = features(text)
        if not feats:
            return 1.0
        n_unk = sum(1 for f in feats if f not in self.token2idx)
        return n_unk / len(feats)

    @property
    def size(self) -> int:
        return len(self.token2idx)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with open(path, encoding="utf-8") as f:
            token2idx = json.load(f)
        # JSON keys are always strings; values are ints
        return cls({k: int(v) for k, v in token2idx.items()})
