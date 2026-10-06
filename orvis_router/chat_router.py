"""
chat_router.py  --  Interactive REPL for Orvis Router.

Format:
  > your query here
  {route: FILE_SEARCH, confidence: 0.94, ...}
  
  > :debug          -- show top-3 probs per head + latency
  > :quit / :exit   -- exit
"""

import os
import sys
import json

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "src"))

from utils import load_config, build_valid_tuples
from labels import LabelSet
from vocabulary import Vocabulary
from model import OrvisModel
from predictor import Predictor
from dataset import load_all

HEADS = LabelSet.HEADS

BANNER = """
╔══════════════════════════════════════════════════════╗
║         ORVIS ROUTER  (type :quit to exit)           ║
║  :debug  -> top-3 probs per head + latency           ║
║  :reload -> reload model from disk                   ║
╚══════════════════════════════════════════════════════╝
"""

CLARIFY_MESSAGES = {
    "UNKNOWN": "I'm not sure what you'd like me to do. Could you rephrase that?",
}


def load_predictor(cfg):
    paths = cfg["paths"]
    label_set = LabelSet.load(paths["labels_json"])
    vocab = Vocabulary.load(paths["vocab_json"])
    with open(paths["meta_json"], encoding="utf-8") as f:
        meta = json.load(f)
    H1, H2 = meta["hidden_size"], meta["h2"]
    n_classes = [label_set[h].n_classes for h in HEADS]
    model = OrvisModel.load(paths["model_npz"], vocab.size, H1, H2, n_classes, dropout=0.0)
    temps = cfg.get("temperature", {h: 1.0 for h in HEADS})
    splits = load_all(cfg, label_set, verbose=False)
    valid_tuples = build_valid_tuples(splits["train"], label_set)
    return Predictor(
        model=model, vocab=vocab, label_set=label_set,
        temperatures=temps, valid_tuples=valid_tuples,
        thresholds=cfg["thresholds"],
        confidence_agg=cfg["model"].get("confidence_agg", "geometric_mean"),
    )


def format_result(result: dict, debug: bool = False) -> str:
    lines = []
    route = result["route"]
    conf = result["confidence"]
    fallback = result["fallback"]
    latency = result["latency_ms"]

    fb_tag = " (fallback)" if fallback else ""
    lines.append(f"  route          : {route}{fb_tag}")
    lines.append(f"  knowledge_src  : {result['knowledge_source']}")
    lines.append(f"  operation      : {result['operation']}")
    lines.append(f"  time_dependency: {result['time_dependency']}")
    lines.append(f"  tool_required  : {result['tool_required']}")
    lines.append(f"  confidence     : {conf:.4f}")
    lines.append(f"  latency        : {latency:.3f} ms")

    if result.get("repaired"):
        lines.append(f"  repaired heads : {result['repaired']}")

    if fallback:
        reason = result.get("fallback_reason", "")
        lines.append(f"  fallback reason: {reason}")
        clarify = CLARIFY_MESSAGES.get("UNKNOWN", "Could you rephrase that?")
        lines.append(f"  >> {clarify}")

    if debug:
        lines.append("\n  --- Debug: top-3 probs per head ---")
        for head, info in result["per_head"].items():
            top3 = sorted(info["probabilities"].items(), key=lambda x: -x[1])[:3]
            t3_str = "  ".join(f"{k}={v:.3f}" for k, v in top3)
            lines.append(f"  [{head:20s}] {t3_str}  margin={info['margin']:.3f}  ent={info['entropy']:.3f}")

    return "\n".join(lines)


def main():
    cfg = load_config("config.json")
    print(BANNER)

    try:
        predictor = load_predictor(cfg)
        print("  Model loaded. Ready.\n")
    except FileNotFoundError as e:
        print(f"  [ERROR] Could not load model: {e}")
        print("  Run: python train.py  to train the model first.")
        sys.exit(1)

    debug_mode = False

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not text:
            continue

        if text == ":quit" or text == ":exit":
            print("Goodbye.")
            break

        if text == ":debug":
            debug_mode = not debug_mode
            print(f"  Debug mode: {'ON' if debug_mode else 'OFF'}")
            continue

        if text == ":reload":
            try:
                predictor = load_predictor(cfg)
                print("  Model reloaded.")
            except Exception as e:
                print(f"  Reload failed: {e}")
            continue

        result = predictor.predict(text)
        print(format_result(result, debug=debug_mode))
        print()


if __name__ == "__main__":
    main()
