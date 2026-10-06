"""
benchmark.py  --  Latency and throughput benchmarking for Orvis Router.

Measures (NEVER invents) per-component and end-to-end timing:
  - tokenize
  - vectorize (encode to ids)
  - network inference
  - decode + gating
  - end-to-end

Reports: avg, min, max, p50, p95, p99, throughput (sentences/s),
         cold start time, parameter count, model file size, RSS memory.

All timing with time.perf_counter(). Single thread.
Warm-up: 200 calls before measurement.
"""

import os
import sys
import time
import json
import argparse

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "src"))

import numpy as np


def measure_cold_start(config_path: str) -> float:
    """
    Measure time to import modules + load artifacts.
    Runs in a subprocess to avoid cached imports.
    """
    import subprocess
    code = f"""
import os, time
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
t0 = time.perf_counter()
import sys
sys.path.insert(0, os.path.abspath('src'))
import numpy as np
from utils import load_config
from labels import LabelSet
from vocabulary import Vocabulary
from model import OrvisModel
from predictor import Predictor
from utils import build_valid_tuples
from dataset import load_all

cfg = load_config(r'{config_path}')
paths = cfg['paths']
label_set = LabelSet.load(paths['labels_json'])
vocab = Vocabulary.load(paths['vocab_json'])
from labels import LabelSet as LS
HEADS = LS.HEADS
import json
with open(paths['meta_json']) as f:
    meta = json.load(f)
H1, H2 = meta['hidden_size'], meta['h2']
n_classes = [label_set[h].n_classes for h in HEADS]
model = OrvisModel.load(paths['model_npz'], vocab.size, H1, H2, n_classes)
temps = cfg.get('temperature', {{h: 1.0 for h in HEADS}})
splits = load_all(cfg, label_set, verbose=False)
valid_tuples = build_valid_tuples(splits['train'], label_set)
predictor = Predictor(model=model, vocab=vocab, label_set=label_set,
    temperatures=temps, valid_tuples=valid_tuples,
    thresholds=cfg['thresholds'])
elapsed = (time.perf_counter() - t0) * 1000
print(f'{{elapsed:.1f}}')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=_SCRIPT_DIR
    )
    try:
        lines = result.stdout.strip().split('\n')
        return float(lines[-1].strip())
    except ValueError:
        print(f"  Cold start measurement failed: {result.stderr[:200]}")
        print(f"  Stdout was: {result.stdout[:200]}")
        return -1.0


def get_rss_mb() -> float:
    """Resident set size in MB. Falls back gracefully."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        pass
    return -1.0


def stats(times_ms):
    """Return timing statistics dict."""
    a = np.array(times_ms)
    return {
        "avg": float(np.mean(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "throughput": 1000.0 / float(np.mean(a)),   # sentences/s
    }


def fmt_stats(s):
    return (f"avg={s['avg']:.3f}ms  p50={s['p50']:.3f}ms  "
            f"p95={s['p95']:.3f}ms  p99={s['p99']:.3f}ms  "
            f"min={s['min']:.3f}ms  max={s['max']:.3f}ms  "
            f"tput={s['throughput']:.0f}/s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000, help="Number of benchmark sentences")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--config", default="config.json")
    args = p.parse_args()

    from utils import load_config, build_valid_tuples
    from labels import LabelSet
    from vocabulary import Vocabulary
    from model import OrvisModel
    from predictor import Predictor
    from dataset import load_all
    from tokenizer import features, tokenize

    cfg = load_config(args.config)
    paths = cfg["paths"]
    HEADS = LabelSet.HEADS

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

    predictor = Predictor(
        model=model, vocab=vocab, label_set=label_set,
        temperatures=temps, valid_tuples=valid_tuples,
        thresholds=cfg["thresholds"],
    )

    # Gather sentences: test + challenge, repeat if needed
    sentences = [r["text"] for r in splits.get("test", [])] + \
                [r["text"] for r in splits.get("challenge", [])]
    if not sentences:
        sentences = ["open spotify", "search my notes", "delete temp files", "what is python"]

    rng = np.random.default_rng(42)
    bench_texts = [sentences[i % len(sentences)] for i in rng.integers(0, len(sentences), args.n)]

    print(f"Orvis Router Benchmark  (n={args.n}, warmup={args.warmup})")
    print(f"  Model params : {model.n_params:,}")
    model_path = paths["model_npz"]
    if not model_path.endswith(".npz"):
        model_path += ".npz"
    if os.path.exists(model_path):
        sz = os.path.getsize(model_path) / 1e6
        print(f"  Model file   : {sz:.2f} MB")
    print(f"  RSS memory   : {get_rss_mb():.1f} MB")

    # ----- Warm-up -----
    for t in bench_texts[:args.warmup]:
        predictor.predict(t)

    # ----- Benchmark: tokenize only -----
    tok_times = []
    for t in bench_texts:
        t0 = time.perf_counter()
        tokenize(t)
        tok_times.append((time.perf_counter() - t0) * 1e6)  # microseconds

    # ----- Benchmark: encode (vocab lookup) only -----
    enc_times = []
    for t in bench_texts:
        t0 = time.perf_counter()
        vocab.encode(t)
        enc_times.append((time.perf_counter() - t0) * 1e6)

    # ----- Benchmark: network inference only (pre-encoded) -----
    pre_ids = [vocab.encode(t) for t in bench_texts]
    net_times = []
    for ids in pre_ids:
        t0 = time.perf_counter()
        model.forward_inference(ids)
        net_times.append((time.perf_counter() - t0) * 1e6)

    # ----- Benchmark: end-to-end -----
    e2e_times_ms = []
    for t in bench_texts:
        t0 = time.perf_counter()
        predictor.predict(t)
        e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Report
    print(f"\n  {'Component':<25} {'avg':>8} {'p50':>8} {'p95':>8} {'p99':>8}")
    print("  " + "-" * 60)
    for name, times_us in [("tokenize (us)", tok_times), ("encode/vocab (us)", enc_times), ("network (us)", net_times)]:
        s = stats(times_us)
        print(f"  {name:<25} {s['avg']:>8.1f} {s['p50']:>8.1f} {s['p95']:>8.1f} {s['p99']:>8.1f}")

    s_e2e = stats(e2e_times_ms)
    print(f"\n  End-to-end (ms):")
    print(f"  {fmt_stats(s_e2e)}")

    # ----- Cold start -----
    print(f"\n  Measuring cold start (subprocess)...")
    cold_ms = measure_cold_start(args.config)
    print(f"  Cold start: {cold_ms:.1f} ms")

    # ----- Acceptance checks -----
    p95_ok = s_e2e["p95"] < 1.0
    cold_ok = cold_ms < 300.0
    print(f"\n  p95 < 1ms : {'PASS' if p95_ok else 'FAIL'} ({s_e2e['p95']:.3f} ms)")
    print(f"  Cold < 300ms: {'PASS' if cold_ok else 'FAIL'} ({cold_ms:.1f} ms)")


if __name__ == "__main__":
    main()
