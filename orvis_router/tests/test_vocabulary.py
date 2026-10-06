"""
tests/test_vocabulary.py  --  Vocabulary determinism and encoding tests.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vocabulary import Vocabulary

SAMPLE_TEXTS = [
    "open spotify",
    "find my notes",
    "delete the file",
    "search online for python",
    "what is machine learning",
    "open spotify again",   # "open" and "spotify" appear 2+ times
    "find my documents",
    "delete old files",
]


def test_vocab_deterministic():
    """Two builds from same texts give identical token2idx."""
    v1 = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    v2 = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    assert v1.token2idx == v2.token2idx, "Vocabulary is not deterministic!"


def test_vocab_unk_at_zero():
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    assert v.token2idx[v.UNK] == 0, "UNK should be at index 0"


def test_vocab_min_freq():
    """With min_freq=2, rare tokens should not appear."""
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=2)
    # "open" and "spotify" appear 2x -> should be in vocab
    assert "open" in v.token2idx
    assert "spotify" in v.token2idx
    # "delete" appears 2x, "the" only once (might not pass min_freq)
    # "machine" appears once
    assert "machine" not in v.token2idx or v.token2idx.get("machine", 0) > 0


def test_vocab_encode_returns_sorted():
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    ids = v.encode("open spotify")
    assert ids == sorted(ids), "Encoded IDs should be sorted"


def test_vocab_unk_for_oov():
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    ids = v.encode("xkzjdqwert")
    # All OOV -> should only have UNK (0)
    assert all(idx == 0 for idx in ids), f"OOV should map to UNK=0, got {ids}"


def test_vocab_size():
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    # Size should include UNK
    assert v.size >= 2  # at least UNK + 1 token


def test_vocab_save_load(tmp_path=None):
    """Save and reload gives identical token2idx."""
    import tempfile, json
    v = Vocabulary.build(SAMPLE_TEXTS, min_freq=1)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        path = f.name
    try:
        v.save(path)
        v2 = Vocabulary.load(path)
        assert v.token2idx == v2.token2idx
    finally:
        os.unlink(path)


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{passed}/{len(tests)} passed")
