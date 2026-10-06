"""
labels.py  --  Label encoding / decoding for all 5 heads.

Reads class lists from config.json so nothing is hard-coded here.
Provides: LabelEncoder  (fit + transform + inverse_transform)
"""

from __future__ import annotations
import json
import os


class LabelEncoder:
    """Maps string class names to integer indices and back, for one head."""

    def __init__(self, classes: list[str]):
        # classes is already ordered from config.json; keep that order.
        self.classes = list(classes)
        self.class2idx = {c: i for i, c in enumerate(self.classes)}
        self.n_classes = len(self.classes)

    def transform(self, labels: list[str]) -> list[int]:
        """Encode a list of string labels to integer indices."""
        return [self.class2idx[lbl] for lbl in labels]

    def inverse_transform(self, indices: list[int]) -> list[str]:
        """Decode integer indices back to string labels."""
        return [self.classes[i] for i in indices]

    def __len__(self) -> int:
        return self.n_classes


class LabelSet:
    """
    Container for all 5 head LabelEncoders.
    Reads class lists from config.json.
    """

    HEADS = ["route", "knowledge_source", "operation", "time_dependency", "tool_required"]

    def __init__(self, encoders: dict[str, LabelEncoder]):
        self.encoders = encoders  # head_name -> LabelEncoder

    @classmethod
    def from_config(cls, config_path: str = "config.json") -> "LabelSet":
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        encoders = {
            head: LabelEncoder(cfg["classes"][head])
            for head in cls.HEADS
        }
        return cls(encoders)

    def encode_row(self, row: dict[str, str]) -> dict[str, int]:
        """Encode one data row (head -> class string) to (head -> int index)."""
        return {head: self.encoders[head].class2idx[row[head]] for head in self.HEADS}

    def save(self, path: str) -> None:
        """Save class lists to JSON for artifact portability."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {head: enc.classes for head, enc in self.encoders.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "LabelSet":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        encoders = {head: LabelEncoder(classes) for head, classes in data.items()}
        return cls(encoders)

    def __getitem__(self, head: str) -> LabelEncoder:
        return self.encoders[head]
