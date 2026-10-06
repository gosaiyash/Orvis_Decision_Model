# ORVIS ROUTER: BUILD PROMPT (v2, latency-first, dataset included)

Paste everything below the line into your coding agent (Antigravity / Claude Code / etc.).
Attach `data/` (train.csv, validation.csv, test.csv, challenge_test.csv), `generate_dataset.py`,
`make_challenge_set.py` and `quick_baseline.py` as reference. The reference baseline was
actually run; the numbers in section 12 are **measured**, not estimates.

---

## 0. ROLE AND GOAL

You are an expert ML engineer. Build a **tiny multi-head text decision model from scratch** for
**Orvis**, an offline desktop assistant that runs on a CPU-only laptop (Intel i5 8th gen, no GPU).

The model never generates text. It reads one user sentence and outputs five decisions plus
confidences:

| Head | Classes |
|---|---|
| `route` | GENERAL_QA, CHAT, RAG, WEB_SEARCH, FILE_SEARCH, FILE_CREATE, FILE_DELETE, OPEN_APP, DEVICE_CONTROL, SYSTEM_COMMAND, UNKNOWN |
| `knowledge_source` | NONE, PRIVATE_DOCUMENT, LOCAL_FILE, VECTOR_DB, WEB, MEMORY, SYSTEM |
| `operation` | **NONE**, ANSWER, RETRIEVE, SEARCH, CREATE, DELETE, OPEN, UPDATE, EXECUTE, CONTROL, CHAT |
| `time_dependency` | STATIC, CURRENT, HISTORICAL, SCHEDULED, UNKNOWN |
| `tool_required` | NONE, LLM, VECTOR_DB, WEB_SEARCH, FILE_SYSTEM, APP_MANAGER, DEVICE_CONTROL, BROWSER, MEMORY, OS_COMMAND |

(`NONE` was added to `operation` so that UNKNOWN inputs have a truthful label.)
All class lists live in `config.json`, never hard-coded.

**Hard rules.** No pretrained anything: no BERT/GPT/transformers/sentence-transformers, no
pretrained tokenizer or embeddings, no embedding API. Tokenizer, vocabulary, weights, training,
evaluation and inference are all written by us, weights randomly initialised.
Allowed: Python 3.11+, NumPy. scikit-learn only for metrics (precision/recall/F1/confusion matrix).

---

## 1. PRIORITIES (in this order)

1. **Latency**: p95 end-to-end (raw string in, decision dict out) **< 1 ms** on one CPU thread;
   cold start (import + load) **< 300 ms**.
2. **Never execute the wrong thing**: wrong-route-with-high-confidence must be rarer than a
   safe fallback to UNKNOWN. Destructive routes (FILE_DELETE, SYSTEM_COMMAND) get stricter thresholds.
3. **Accuracy on unseen wording** (see the evaluation protocol), not on memorised sentences.
4. **Readability**: I want to understand every line (comment shapes, forward pass, loss, backprop, Adam).

---

## 2. WHY THESE DESIGN CHOICES (decisions already made, with reasons)

| Decision | Reason |
|---|---|
| **NumPy as the primary implementation**, PyTorch not required | `import torch` alone costs 1 to 2 s of cold start. For a model this small NumPy trains in seconds and is easier to read. Optional PyTorch port only if I ask. |
| **Sparse "embedding-bag" first layer** | Input is binary and has about 8 active features out of about 2,500. `x @ W1` equals `W1[active_ids].sum(0)`, so inference never does a V x 128 matmul. This is the main latency win. |
| **Unigrams + bigrams + negation tags** | Plain BoW cannot separate "delete my folder" from "do not delete my folder". After `not/no/never/dont/cant/wont/without`, the next 3 tokens get a `NOT_` prefix (reset at punctuation). Bigrams capture "shut down" vs "shut chrome". |
| **Numbers become `<num>`** | "set a timer for 45 minutes" and "...5 minutes" are the same pattern. |
| **`min_freq=2` vocabulary, built from TRAIN only** | Rare/unseen tokens collapse to `<UNK>`, which is exactly the signal that lets gibberish map to UNKNOWN. |
| **Sorted vocabulary** | Python set order changes per process; without sorting, results differ run to run even with a fixed seed. |
| **Feature dropout (30%) on the input during training** | Measured: raised route accuracy on held-out templates from 0.81 to 0.88 (validation). Stops the net relying on one keyword. |
| **Early stopping on validation mean accuracy**, not "1000 epochs" | With 0.01 lr and 1000 epochs this tiny net memorises in about 10 epochs. Best epoch was about 40 with lr 1e-3. |
| **Constrained joint decoding** (see section 7) | The 5 heads are not independent; only about 24 label combinations are valid. Measured: all-5-correct rose from 0.767 to 0.796 (test) and 0.795 to 0.808 (challenge), at about +0.04 ms (naive Python loop; vectorise it). |
| **Save as `.npz` + `vocab.json` + `labels.json`**, not pickle | Faster, portable, no code execution on load. (`orvis_router.pkl` may stay as an optional alias.) |
| **Set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` before importing NumPy** | BLAS thread spin-up dominates for tiny matrices. |

---

## 3. ARCHITECTURE

```
text -> normalize -> tokenize (+ NOT_ tags, <num>) -> unigrams + bigrams
     -> ids (vocab lookup, <UNK>=0, sorted unique)
     -> h1 = ReLU( sum_i W1[id_i] + b1 )         # (H1=128)   embedding-bag
     -> h2 = ReLU( h1 @ W2 + b2 )                # (H2=64)    shared representation
     -> logits = h2 @ Wh + bh                    # (sum C_k)  one matrix, 5 slices
     -> softmax per head slice  -> p_route, p_ks, p_op, p_time, p_tool
```

Training uses the same net with a dense binary `X (B,V)`: `h1 = ReLU(X@W1+b1)`.
Parameters: about 340k at H1=128. A tested **H1=64 variant (172k params)** was within about 1 point; make
`hidden_size` configurable and report both.

Loss = sum of per-head cross-entropy with configurable weights (default all 1.0; allow route weight 1.5).
Gradient of CE w.r.t. logits is `(p - onehot) / B`. Backprop through `Wh -> ReLU -> W2 -> ReLU -> W1`
by hand, and **explain each line in comments**. Optimizer: Adam (b1=0.9, b2=0.999), lr=1e-3,
L2 weight decay 1e-4 on weights, dropout 0.2 on h1, input feature dropout 0.3.
Init: He for ReLU layers, `sqrt(1/H2)` scale for the heads. Seeded (`config.seed=42`).

Keep the vectorizer behind an interface (`encode(text) -> ids`) so it can later be swapped for
learned/average embeddings, char n-grams, a GRU or a tiny transformer without touching the trainer.
Also implement TF-IDF weights as an option (`x_i = idf_i` instead of 1), BoW first.

---

## 4. DATASET CONTRACT (use the files I attached; do not invent a different schema)

CSV columns: `text,route,knowledge_source,operation,time_dependency,tool_required`.
Provided: `train.csv` (about 2,290), `validation.csv` (about 495), `test.csv` (about 485),
`challenge_test.csv` (73 hand-written sentences, **never train or tune on it**).

Important properties the loader/validator must check and print:
- no missing labels, no label outside `config.json`, no empty text, no duplicate text across splits;
- class counts per head and per split; warn if any class has < 20 training rows;
- **the split is template-grouped**: all sentences from one template are in one split, so the test
  set contains sentence patterns never seen in training (this is what measures paraphrase
  generalisation). Do not re-split randomly. If you must regenerate, run `generate_dataset.py --seed N`.

Label contract (route -> other heads) that the dataset follows, and constrained decoding enforces:

| Route | knowledge_source | operation | time_dependency | tool |
|---|---|---|---|---|
| GENERAL_QA | NONE | ANSWER | STATIC or HISTORICAL | LLM |
| CHAT | NONE / MEMORY | CHAT / RETRIEVE / UPDATE | STATIC / HISTORICAL | LLM / MEMORY |
| RAG | PRIVATE_DOCUMENT or VECTOR_DB | RETRIEVE | STATIC | VECTOR_DB |
| WEB_SEARCH | WEB | SEARCH | CURRENT / STATIC / HISTORICAL | WEB_SEARCH |
| FILE_SEARCH | LOCAL_FILE | SEARCH | STATIC / HISTORICAL | FILE_SYSTEM |
| FILE_CREATE | LOCAL_FILE | CREATE / UPDATE | STATIC | FILE_SYSTEM |
| FILE_DELETE | LOCAL_FILE | DELETE | STATIC | FILE_SYSTEM |
| OPEN_APP | SYSTEM or WEB | OPEN / CONTROL | STATIC | APP_MANAGER / BROWSER |
| DEVICE_CONTROL | SYSTEM | CONTROL | STATIC | DEVICE_CONTROL |
| SYSTEM_COMMAND | SYSTEM | EXECUTE / CREATE | STATIC / CURRENT / SCHEDULED | OS_COMMAND |
| UNKNOWN | NONE | NONE | UNKNOWN | NONE |

Deliberately hard pairs the data contains (the model must separate them):
`search my files` (FILE_SEARCH) / `search the internet` (WEB_SEARCH) / `search my private knowledge base` (RAG) /
`search for the latest news` (WEB_SEARCH, CURRENT) / `find my machine learning notes` (FILE_SEARCH) vs
`find my private notes about machine learning` (RAG) / `what time is it` (SYSTEM_COMMAND, CURRENT) vs
`current time in new york` (WEB_SEARCH, CURRENT) / **negations** (`do not delete my folder` -> UNKNOWN: never execute) /
unsupported actions (`book a flight`, `order pizza`) -> UNKNOWN / fragments and gibberish -> UNKNOWN.

Known limitation to document in README (not to hide): reminders/alarms live under SYSTEM_COMMAND
(time=SCHEDULED, op=CREATE) and memory read/write lives under CHAT (knowledge_source=MEMORY) because the route
list has no REMINDER or MEMORY route. Adding them later = add to `config.json`, add templates, retrain.

---

## 5. TOKENIZER SPEC

lowercase; normalise curly quotes; expand `don't/can't/won't/n't` to `... not`; regex
`[a-z0-9]+(?:\.[a-z0-9]+)*|[,.;!?]` (keeps `notes.txt`, `google.com`); digits -> `<num>`; punctuation only resets
negation scope and is dropped; **no stopword removal** (keep open/close/create/delete/search/find/current/latest/
today/yesterday/file/folder/not/no/never). Features = tokens + adjacent-pair bigrams (bigrams built from
tag-free tokens). Reference implementation: `tokenize()` and `features()` in `quick_baseline.py`.

---

## 6. FILES TO BUILD (same structure I asked for originally)

```
orvis_router/
  config.json            # classes, model hyper-params, thresholds, seed, paths
  data/                  # provided CSVs
  src/ tokenizer.py vocabulary.py vectorizer.py labels.py model.py dataset.py
       trainer.py predictor.py confidence.py utils.py
  train.py  evaluate.py  benchmark.py  chat_router.py  generate_dataset.py
  models/  (orvis_router.npz, vocab.json, labels.json, meta.json)
  reports/ (metrics.json, evaluation_report.txt, confusion_<head>.csv)
  requirements.txt  README.md
```

`config.json` must hold: class lists per head, `hidden_size`, `h2`, `lr`, `epochs` (max 80), `batch_size` (64),
`patience` (15), `dropout`, `input_dropout`, `weight_decay`, `min_freq`, `loss_weights`, `seed`, and the thresholds
in section 7. Nothing is hard-coded elsewhere.

`train.py`: load -> validate -> build vocab from train only -> encode -> init -> train with early stopping on
validation mean-head-accuracy -> keep best weights -> evaluate val/test/challenge -> **fit temperature (section 7)
on validation** -> save artifacts -> print summary (vocab size, params, best epoch, train time, per-head accuracy).
CLI overrides for epochs, lr, batch size, hidden size, seed, model path.

`evaluate.py`: overall + per-head accuracy, per-class precision/recall/F1, confusion matrix per head, "all 5 heads
correct" rate, gated metrics (section 7), top confused pairs, and **per-route error listing** (print the misclassified
sentences, since this is how I improve the dataset). Writes the reports folder.

`chat_router.py`: REPL in the format from my original prompt; show confidence, mark `(fallback)` when UNKNOWN was
caused by thresholds, `:debug` command prints top-3 probabilities per head and latency in ms.

`benchmark.py`: **measure, never invent.** 100 / 1000 / 5000 sentences (sample from test + challenge, repeat as
needed); time separately tokenize, vectorize (ids), network inference, decode+gating, and total; report avg, min,
max, p50, p95, p99, throughput, load time, parameter count, model file size, RSS memory (`resource`/`psutil` if
available). Warm up 200 calls first. Use `time.perf_counter()`. Single thread.

---

## 7. CONFIDENCE, UNKNOWN HANDLING, AND JOINT DECODING

1. **Temperature scaling** (post-training, validation set, one scalar T per head, grid-search T in [0.5, 3.0] to
   minimise validation NLL). Softmax on raw logits is over-confident for a net trained to near-zero loss.
2. **Route gating** to UNKNOWN if any of: `p_top1 < min_conf[route]`, `p_top1 - p_top2 < min_margin`, entropy above
   `max_entropy`, or the fraction of `<UNK>`/total features is above `max_unk_ratio` (default 0.6).
   Start from: route 0.70, margin 0.15; **stricter 0.85 for FILE_DELETE and SYSTEM_COMMAND**. Tune on validation only,
   targeting "wrong-route rate" as low as possible while "safe fallback rate" stays reasonable.
3. **Constrained joint decoding**: collect the set of label tuples seen in `train.csv` (about 24). At inference, among
   tuples whose route equals the gated route, return the one with the highest sum of per-head log-probabilities
   (precompute a `(n_tuples, 5)` index array and do it in one vectorised gather; about 0.01 ms). If a head's
   unconstrained argmax disagrees, expose it as `"repaired": ["operation"]` for debugging.
4. Output (also keep `predict_proba()` with full distributions):

```json
{"route":"FILE_SEARCH","knowledge_source":"LOCAL_FILE","operation":"SEARCH","time_dependency":"STATIC",
 "tool_required":"FILE_SYSTEM","confidence":0.94,
 "per_head":{"route":{"label":"FILE_SEARCH","confidence":0.94,"margin":0.88,"entropy":0.31,
             "probabilities":{"FILE_SEARCH":0.94,"WEB_SEARCH":0.02}}},
 "fallback":false,"latency_ms":0.07}
```
`confidence` = geometric mean of the five head confidences (or min; make it configurable and say which).

---

## 8. EVALUATION PROTOCOL (so the numbers mean something)

- Report three numbers always: **validation**, **test (unseen templates)**, **challenge (hand-written)**.
- Tune hyper-parameters and thresholds on **validation only**. Test and challenge are read-only.
- Report **gated** results: correct / safe-fallback-to-UNKNOWN / WRONG-route (the dangerous bucket).
- After training, print the 15 most frequent confusions with example sentences.
- If accuracy is low for a route, the fix is almost always **more distinct paraphrase templates** in
  `generate_dataset.py` (each key verb/phrase in at least 3 different templates), not a bigger network.

---

## 9. OPTIONAL PHASE 2: PURE NUMPY IS ALREADY PURE

The main build is already NumPy-only, so there is no second "pure" version to write. Instead, if I ask for it,
provide a PyTorch port of `model.py` + `trainer.py` that produces the same `.npz` (export weights) so inference
code does not change.

---

## 10. ACCEPTANCE CRITERIA (do not call it done until all pass, and print each as PASS/FAIL)

| # | Check | Target |
|---|---|---|
| 1 | Deterministic: two runs with the same seed give identical metrics | identical |
| 2 | Route accuracy on **test** (unseen templates) | >= 0.83 |
| 3 | Route accuracy on **challenge** | >= 0.87 |
| 4 | Mean of 5 heads on test | >= 0.86 |
| 5 | Gated wrong-route rate on challenge (and report test) | <= 0.03 (test is higher, see section 12) |
| 6 | All negation sentences (`do not ...`) in test+challenge map to UNKNOWN or low confidence | >= 0.80 |
| 7 | p95 end-to-end latency, 1 thread | < 1 ms (reference run here: about 0.10 to 0.13 ms) |
| 8 | Cold start (import + load artifacts) | < 300 ms |
| 9 | Model file size | < 3 MB (reference `.npz`: 1.36 MB) |
| 10 | No file imports torch, transformers, or any pretrained resource | verified by grep in a test |

Add `tests/` with: tokenizer cases (negation tags, `<num>`, `notes.txt`), vocab determinism, forward-pass shape
asserts, a numerical gradient check on a tiny batch (finite differences vs backprop, relative error < 1e-4), and an
end-to-end smoke test of 10 sentences.

---

## 11. WHAT I WANT IN YOUR REPLY

1. The file tree, then every file in full (no "...", no placeholders).
2. A short "how to run" (`python generate_dataset.py` -> `python train.py` -> `python evaluate.py` ->
   `python benchmark.py` -> `python chat_router.py`).
3. The measured acceptance table. If a target fails, say so plainly and propose the fix (usually data, not model).
4. A "how to integrate in Orvis" snippet: `router = OrvisRouter.load("models/"); d = router.predict(text)` then a
   dispatch dict `{route: handler}`, with UNKNOWN -> ask-a-clarifying-question (or send to the local LLM as plain chat).

---

## 12. REFERENCE BASELINE (measured on this exact dataset with `quick_baseline.py`, CPU, 1 process)

Trained in about 13 s. Vocabulary 2,572. Parameters 340,460 (H1=128). Best epoch 35.
Results are identical across repeated runs (dataset generation and vocab are deterministic).

| Split | route | knowledge_source | operation | time_dependency | tool_required | mean |
|---|---|---|---|---|---|---|
| validation | 0.873 | 0.913 | 0.796 | 0.921 | 0.905 | 0.882 |
| **test** (unseen templates) | **0.839** | 0.901 | 0.823 | 0.915 | 0.868 | 0.869 |
| **challenge** (hand-written) | **0.877** | 0.932 | 0.877 | 0.877 | 0.904 | 0.893 |

- Gated (route confidence < 0.70 or margin < 0.15 -> UNKNOWN), reported as correct / safe fallback / WRONG route:
  challenge = 89.0% / 9.6% / 1.4%; test = 82.5% / 7.4% / **10.1%**. The test set is intentionally harsh (whole sentence
  patterns are unseen) and its 10% wrong-route rate is **too high for destructive routes**: that is why section 7
  asks for temperature scaling and stricter per-route thresholds, and why the build must tune them on validation and
  report the result. The baseline here uses simple fixed thresholds only.
- Negation sentences (`do not ...`, `never ...`, `don't ...`) in test + challenge (20 of them): 16 mapped to UNKNOWN (80%).
- Latency, tokenize + features + inference + gating, one sentence at a time: **avg about 0.07 to 0.08 ms,
  p95 about 0.10 to 0.13 ms, about 12,000 to 14,000 sentences/s** (varies a little per run).
- Same data with TF-IDF + 5 separate LinearSVC models: route 0.827 (test) / 0.877 (challenge), about 0.69 ms per sentence.
  So accuracy is about the same (the net is 1 point better on test route), but the multi-head net is about 9x faster and is one model.
  This also tells you the ceiling right now is the **data**, not the model.
- Constrained joint decoding: all-5-heads-correct 0.767 -> 0.796 (test), 0.795 -> 0.808 (challenge).
- Weak spots seen in the errors: FILE_SEARCH vs RAG for "find my X notes", short timer phrases vs OPEN_APP,
  chat greetings vs UNKNOWN, and `operation` (0.80 to 0.88) because several routes share similar verbs.

Your build should match or beat these. Anything clearly below them means a bug (check: vocab built from train only,
NOT_ tagging, feature dropout, early stopping, sorted vocab).

---

## 13. HOW TO KEEP IMPROVING (after v1 works)

1. Run `evaluate.py`, read the misclassified sentences, add **new templates** for the weak routes (not just new slot
   values), regenerate, retrain.
2. Add your own real commands (what you actually say to Orvis, including Hinglish) to a `data/real_logs.csv` and merge it
   into train via `generate_dataset.py`; real phrasing beats synthetic phrasing.
3. Only if data fixes plateau: add char 3-grams (typo robustness), then average-embedding input. Keep the p95 < 1 ms budget.
4. Add routes REMINDER and MEMORY once the base is stable.
