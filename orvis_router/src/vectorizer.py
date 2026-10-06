"""
vectorizer.py  --  Convert encoded text to a dense binary (or TF-IDF) vector.

Two modes (controlled by config["model"]["use_tfidf"]):
  - BoW (default): x[i] = 1 if feature i is active, 0 otherwise.
  - TF-IDF: x[i] = idf[i] if active, 0 otherwise.
    IDF is fit on the training set. Swapping later does not touch trainer/predictor.

The dense vector is only used for batch training (X @ W1).
At inference we use the sparse embedding-bag shortcut (see model.py).
"""

from __future__ import annotations
import numpy as np
from vocabulary import Vocabulary
from tokenizer import features


class Vectorizer:
    """Turns a list of encoded-id lists into dense float32 matrices."""

    def __init__(self, vocab: Vocabulary, idf: np.ndarray | None = None):
        """
        vocab  : fitted Vocabulary object.
        idf    : optional IDF vector, shape (V,). None -> BoW mode.
        """
        self.vocab = vocab
        self.idf = idf          # None means BoW; non-None means TF-IDF
        self.V = vocab.size     # vocabulary size including <UNK> at index 0

    # ------------------------------------------------------------------
    # Fitting IDF (call on training texts only if use_tfidf=True)
    # ------------------------------------------------------------------

    @classmethod
    def fit_tfidf(cls, vocab: Vocabulary, texts: list[str]) -> "Vectorizer":
        """
        Compute IDF weights from training texts.
        idf[i] = log((N + 1) / (df[i] + 1)) + 1  (sklearn-style smooth IDF)
        where df[i] = number of documents containing feature i.
        """
        N = len(texts)
        df = np.zeros(vocab.size, dtype=np.float32)

        for text in texts:
            # Unique feature IDs in this document
            for idx in set(vocab.encode(text)):
                df[idx] += 1.0

        idf = np.log((N + 1.0) / (df + 1.0)) + 1.0
        return cls(vocab, idf)

    # ------------------------------------------------------------------
    # Vectorisation
    # ------------------------------------------------------------------

    def transform(self, id_lists: list[list[int]]) -> np.ndarray:
        """
        Convert a batch of id-lists to a dense float32 matrix of shape (B, V).

        BoW:    x[b, i] = 1.0 if i in id_lists[b]
        TF-IDF: x[b, i] = idf[i] if i in id_lists[b]

        Note: <UNK> (index 0) is kept so the network learns the UNK signal.
        """
        B = len(id_lists)
        X = np.zeros((B, self.V), dtype=np.float32)
        for b, ids in enumerate(id_lists):
            X[b, ids] = 1.0             # set active features
        if self.idf is not None:
            X *= self.idf[np.newaxis, :]  # scale each column by its IDF weight
        return X

    def encode_one(self, text: str) -> list[int]:
        """Convenience: encode a single text to a sorted id list."""
        return self.vocab.encode(text)
