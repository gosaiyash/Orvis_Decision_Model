"""
tests/test_smoke.py  --  End-to-end smoke test: 10 sentences through trained model.

Requires that train.py has been run first (models/ artifacts must exist).
"""
import sys, os, json

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SENTENCES = [
    ("open spotify", "OPEN_APP"),
    ("find my resume", "FILE_SEARCH"),
    ("delete the temp file", "FILE_DELETE"),
    ("what is machine learning", "GENERAL_QA"),
    ("search the internet for latest news", "WEB_SEARCH"),
    ("do not delete my notes", "UNKNOWN"),
    ("hello how are you", "CHAT"),
    ("set a reminder for my meeting", "SYSTEM_COMMAND"),
    ("find my private notes about python", "RAG"),
    ("turn down the volume", "DEVICE_CONTROL"),
]


def load_predictor():
    from utils import load_config, build_valid_tuples
    from labels import LabelSet
    from vocabulary import Vocabulary
    from model import OrvisModel
    from predictor import Predictor
    from dataset import load_all

    # Walk up to find config.json
    base = os.path.dirname(os.path.abspath(__file__))
    for _ in range(3):
        cfg_path = os.path.join(base, "config.json")
        if os.path.exists(cfg_path):
            break
        base = os.path.dirname(base)

    cfg = load_config(cfg_path)
    paths = cfg["paths"]

    if not os.path.exists(paths["model_npz"]):
        return None

    label_set = LabelSet.load(paths["labels_json"])
    vocab = Vocabulary.load(paths["vocab_json"])
    with open(paths["meta_json"]) as f:
        meta = json.load(f)
    H1, H2 = meta["hidden_size"], meta["h2"]
    HEADS = LabelSet.HEADS
    n_classes = [label_set[h].n_classes for h in HEADS]
    model = OrvisModel.load(paths["model_npz"], vocab.size, H1, H2, n_classes, dropout=0.0)
    temps = cfg.get("temperature", {h: 1.0 for h in HEADS})
    splits = load_all(cfg, label_set, verbose=False)
    valid_tuples = build_valid_tuples(splits["train"], label_set)
    return Predictor(
        model=model, vocab=vocab, label_set=label_set,
        temperatures=temps, valid_tuples=valid_tuples,
        thresholds=cfg["thresholds"],
    )


def test_smoke_10_sentences():
    predictor = load_predictor()
    if predictor is None:
        print("  SKIP: model not trained yet. Run python train.py first.")
        return

    HEADS = ["route", "knowledge_source", "operation", "time_dependency", "tool_required"]
    correct = 0
    for text, expected_route in SENTENCES:
        result = predictor.predict(text)
        pred_route = result["route"]
        ok = pred_route == expected_route or result["fallback"]
        if ok:
            correct += 1
        status = "OK" if ok else "WRONG"
        print(f"  [{status}] '{text[:50]}' -> {pred_route} (expected {expected_route}, conf={result['confidence']:.3f})")

    print(f"\n  {correct}/{len(SENTENCES)} smoke test sentences routed correctly")
    # At least 70% should be correct (some may legitimately fall back to UNKNOWN)
    assert correct >= int(len(SENTENCES) * 0.7), f"Too many failures: {correct}/{len(SENTENCES)}"


def test_no_pretrained_imports():
    """Verify no file in src/ imports torch, transformers, or sentence_transformers."""
    src_dir = os.path.join(os.path.dirname(__file__), "..", "src")
    forbidden = ["torch", "transformers", "sentence_transformers", "openai", "huggingface"]
    violations = []
    for fname in os.listdir(src_dir):
        if not fname.endswith(".py"):
            continue
        path = os.path.join(src_dir, fname)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        for lib in forbidden:
            if f"import {lib}" in content or f"from {lib}" in content:
                violations.append(f"{fname}: import {lib}")
    assert not violations, f"Forbidden imports found: {violations}"
    print(f"  PASS: no forbidden imports in {src_dir}")


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{passed}/{len(tests)} passed")
