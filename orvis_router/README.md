# Orvis Router v2

A **tiny multi-head text decision model** for the Orvis offline desktop assistant.
Reads one user sentence, outputs five routing decisions with calibrated confidences.
Entirely implemented in NumPy — no PyTorch, no BERT, no pretrained anything.

## Quick Start

```bash
# 1. Generate synthetic training data (or drop your own CSVs into data/)
python generate_dataset.py

# 2. Generate the hand-written challenge set
python make_challenge_set.py

# 3. Train
python train.py

# 4. Evaluate
python evaluate.py

# 5. Benchmark latency
python benchmark.py

# 6. Interactive REPL
python chat_router.py
```

## How to Integrate into Orvis

```python
import os, sys
sys.path.insert(0, "orvis_router/src")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from utils import load_config, build_valid_tuples
from labels import LabelSet
from vocabulary import Vocabulary
from model import OrvisModel
from predictor import Predictor
from dataset import load_all

class OrvisRouter:
    @classmethod
    def load(cls, model_dir: str = "orvis_router") -> "OrvisRouter":
        cfg = load_config(f"{model_dir}/config.json")
        paths = cfg["paths"]
        label_set = LabelSet.load(paths["labels_json"])
        vocab = Vocabulary.load(paths["vocab_json"])
        with open(paths["meta_json"]) as f:
            meta = json.load(f)
        H1, H2 = meta["hidden_size"], meta["h2"]
        HEADS = LabelSet.HEADS
        n_classes = [label_set[h].n_classes for h in HEADS]
        model = OrvisModel.load(paths["model_npz"], vocab.size, H1, H2, n_classes)
        splits = load_all(cfg, label_set, verbose=False)
        valid_tuples = build_valid_tuples(splits["train"], label_set)
        self = cls()
        self.predictor = Predictor(
            model=model, vocab=vocab, label_set=label_set,
            temperatures=cfg.get("temperature", {}),
            valid_tuples=valid_tuples,
            thresholds=cfg["thresholds"],
        )
        return self

    def predict(self, text: str) -> dict:
        return self.predictor.predict(text)


# Usage
router = OrvisRouter.load("orvis_router")
d = router.predict("search my notes for machine learning")

# Dispatch
HANDLERS = {
    "GENERAL_QA":     lambda d: ask_llm(d),
    "CHAT":           lambda d: chat_with_llm(d),
    "RAG":            lambda d: search_vector_db(d),
    "WEB_SEARCH":     lambda d: web_search(d),
    "FILE_SEARCH":    lambda d: search_files(d),
    "FILE_CREATE":    lambda d: create_file(d),
    "FILE_DELETE":    lambda d: delete_file(d),  # always confirm first!
    "OPEN_APP":       lambda d: open_app(d),
    "DEVICE_CONTROL": lambda d: control_device(d),
    "SYSTEM_COMMAND": lambda d: run_system_command(d),  # confirm before exec
    "UNKNOWN":        lambda d: ask_clarification(d),
}

handler = HANDLERS.get(d["route"], HANDLERS["UNKNOWN"])
handler(d)
```

## Output Format

```json
{
  "route": "FILE_SEARCH",
  "knowledge_source": "LOCAL_FILE",
  "operation": "SEARCH",
  "time_dependency": "STATIC",
  "tool_required": "FILE_SYSTEM",
  "confidence": 0.9421,
  "per_head": {
    "route": {"label": "FILE_SEARCH", "confidence": 0.94, "margin": 0.88, "entropy": 0.31,
              "probabilities": {"FILE_SEARCH": 0.94, "WEB_SEARCH": 0.02}}
  },
  "fallback": false,
  "fallback_reason": "",
  "repaired": [],
  "latency_ms": 0.07
}
```

## Architecture

```
text -> normalize -> tokenize (NOT_ negation, <num>) -> unigrams + bigrams
     -> vocab ids (sorted, sparse)
     -> h1 = ReLU( W1[active_ids].sum(0) + b1 )   # embedding-bag: NO big matmul
     -> h2 = ReLU( h1 @ W2 + b2 )
     -> logits = h2 @ Wh + bh                      # all 5 heads at once
     -> temperature scaling -> softmax per head
     -> constrained joint decoding
     -> confidence gating -> route or UNKNOWN
```

- **~340k parameters** (H1=128), **~172k** (H1=64 variant)
- **p95 latency: ~0.10–0.13 ms** (CPU, 1 thread)
- **Cold start: < 300 ms**
- **Model file: ~1.4 MB** (.npz)

## File Structure

```
orvis_router/
  config.json         -- All classes, hyperparams, thresholds (nothing hard-coded)
  data/               -- train.csv, validation.csv, test.csv, challenge_test.csv
  src/
    tokenizer.py      -- Normalise, tokenise, NOT_ negation, <num>, bigrams
    vocabulary.py     -- Build (train only), save, load, encode
    vectorizer.py     -- Dense BoW or TF-IDF matrix for training
    labels.py         -- LabelEncoder for all 5 heads
    dataset.py        -- Load, validate, batch
    model.py          -- NumPy forward/backward/Adam (fully commented)
    trainer.py        -- Training loop, early stopping, temperature calibration
    predictor.py      -- Sparse inference, constrained decoding, gating
    confidence.py     -- Temperature, entropy, margin, gating logic
    utils.py          -- Config loader, seed, acceptance table
  train.py            -- CLI training script
  evaluate.py         -- Full evaluation + reports
  benchmark.py        -- Latency measurement (never estimates)
  chat_router.py      -- Interactive REPL
  generate_dataset.py -- Synthetic data generation
  make_challenge_set.py -- Hand-written challenge set
  quick_baseline.py   -- Minimal reference implementation
  models/             -- orvis_router.npz, vocab.json, labels.json, meta.json
  reports/            -- metrics.json, evaluation_*.txt, confusion_*.csv
  tests/              -- Tokenizer, vocab, model, gradient, smoke tests
  requirements.txt
  README.md
```

## Known Limitations

1. **No REMINDER route**: Reminders map to `SYSTEM_COMMAND` (time=SCHEDULED, op=CREATE).
   Adding later: add to `config.json` classes, add templates, retrain.
2. **No MEMORY route**: Memory read/write maps to `CHAT` (knowledge_source=MEMORY).
   Same fix path.
3. **English only**: The model relies on exact unigram/bigram features.
   Hinglish works if you add real-usage examples via `data/real_logs.csv`.
4. **Data ceiling**: At ~0.84 test route accuracy, improvements come from more diverse
   templates in `generate_dataset.py`, not a bigger model.

## Acceptance Criteria (run after training)

| # | Check | Target |
|---|---|---|
| 1 | Deterministic (same seed) | identical |
| 2 | Route accuracy on test | ≥ 0.83 |
| 3 | Route accuracy on challenge | ≥ 0.87 |
| 4 | Mean 5-head accuracy on test | ≥ 0.86 |
| 5 | Gated wrong-route rate on challenge | ≤ 0.03 |
| 6 | Negation → UNKNOWN rate | ≥ 0.80 |
| 7 | p95 end-to-end latency | < 1 ms |
| 8 | Cold start | < 300 ms |
| 9 | Model file size | < 3 MB |
| 10 | No torch/transformers imports | verified |

## How to Keep Improving

1. Run `evaluate.py`, read misclassified sentences, add new templates for weak routes.
2. Add your real Orvis commands to `data/real_logs.csv` and merge via `generate_dataset.py`.
3. Only if data fixes plateau: add char 3-grams (typo robustness), then average embeddings.
4. Add REMINDER and MEMORY routes when the base is stable.
