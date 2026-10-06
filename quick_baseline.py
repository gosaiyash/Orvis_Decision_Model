"""
quick_baseline.py - NumPy-only multi-head router (sanity check for the dataset)
================================================================================
Pipeline : text -> tokenizer (+negation tags, <num>) -> unigram+bigram ids
           -> sparse "embedding-bag" first layer -> ReLU -> Linear(64) -> ReLU
           -> 5 softmax heads.   Trained with manual backprop + Adam.

Shapes (B = batch, V = vocab, H1 = 128, H2 = 64, C_k = classes of head k)
    X  : (B, V)  binary bag of features
    h1 = relu(X @ W1 + b1)          (B, H1)
    h2 = relu(h1 @ W2 + b2)         (B, H2)
    z_k = h2 @ Wk + bk              (B, C_k)  -> softmax -> p_k
    loss = sum_k CE(p_k, y_k)       gradient of CE wrt logits = (p - onehot)/B

Inference trick (why it is fast): X is binary and very sparse (~8 active
features), so  X @ W1  ==  W1[active_ids].sum(0)  -> no V x H1 matmul at all.
"""
import csv
import json
import re
import sys
import time
from collections import Counter

import numpy as np

HEADS = ["route", "knowledge_source", "operation", "time_dependency", "tool_required"]
NEG = {"not", "no", "never", "dont", "cant", "wont", "without"}
CONTR = [("don't", "do not"), ("can't", "can not"), ("won't", "will not"), ("n't", " not")]
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*|[,.;!?]")


def tokenize(text):
    t = text.lower().replace("\u2019", "'")
    for a, b in CONTR:
        t = t.replace(a, b)
    toks = TOKEN_RE.findall(t)
    out, neg_left = [], 0
    for tok in toks:
        if tok in ",.;!?":
            neg_left = 0
            continue
        if tok.isdigit():
            tok = "<num>"
        if tok in NEG:
            neg_left = 3
            out.append(tok)
            continue
        out.append(("NOT_" + tok) if neg_left > 0 else tok)
        neg_left = max(0, neg_left - 1)
    return out


def features(text):
    toks = tokenize(text)
    plain = [t[4:] if t.startswith("NOT_") else t for t in toks]
    bigrams = [plain[i] + "_" + plain[i + 1] for i in range(len(plain) - 1)]
    return toks + bigrams


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Router:
    def __init__(self, h1=128, h2=64, min_freq=2, seed=42):
        self.h1, self.h2, self.min_freq, self.seed = h1, h2, min_freq, seed

    # ---------- vocab / labels ----------
    def fit_vocab(self, rows):
        cnt = Counter()
        for r in rows:
            cnt.update(set(features(r["text"])))
        self.vocab = {"<UNK>": 0}
        for tok, c in sorted(cnt.items()):   # sorted -> same vocab ids every run (deterministic)
            if c >= self.min_freq:
                self.vocab[tok] = len(self.vocab)
        self.classes = {h: sorted({r[h] for r in rows}) for h in HEADS}
        self.c2i = {h: {c: i for i, c in enumerate(self.classes[h])} for h in HEADS}

    def ids(self, text):
        out = {self.vocab.get(f, 0) for f in features(text)}
        return sorted(out)

    def dense(self, rows):
        X = np.zeros((len(rows), len(self.vocab)), dtype=np.float32)
        for i, r in enumerate(rows):
            X[i, self.ids(r["text"])] = 1.0
        return X

    def labels(self, rows):
        return {h: np.array([self.c2i[h].get(r[h], -1) for r in rows]) for h in HEADS}

    # ---------- parameters ----------
    def init(self):
        rng = np.random.default_rng(self.seed)
        V = len(self.vocab)
        total_c = sum(len(self.classes[h]) for h in HEADS)
        self.p = {
            "W1": (rng.standard_normal((V, self.h1)) * np.sqrt(2.0 / V)).astype(np.float32),
            "b1": np.zeros(self.h1, np.float32),
            "W2": (rng.standard_normal((self.h1, self.h2)) * np.sqrt(2.0 / self.h1)).astype(np.float32),
            "b2": np.zeros(self.h2, np.float32),
            "Wh": (rng.standard_normal((self.h2, total_c)) * np.sqrt(1.0 / self.h2)).astype(np.float32),
            "bh": np.zeros(total_c, np.float32),
        }
        self.slices, s = {}, 0
        for h in HEADS:
            self.slices[h] = slice(s, s + len(self.classes[h]))
            s += len(self.classes[h])

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X, drop=0.0, rng=None):
        p = self.p
        z1 = X @ p["W1"] + p["b1"]
        h1 = np.maximum(z1, 0)
        mask = None
        if drop > 0:
            mask = (rng.random(h1.shape) > drop).astype(np.float32) / (1 - drop)
            h1 = h1 * mask
        z2 = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(z2, 0)
        logits = h2 @ p["Wh"] + p["bh"]
        probs = {h: self.softmax(logits[:, self.slices[h]]) for h in HEADS}
        return probs, (X, z1, h1, mask, z2, h2)

    def loss_and_grads(self, X, Y, weights, drop, rng):
        probs, (X, z1, h1, mask, z2, h2) = self.forward(X, drop, rng)
        B = X.shape[0]
        loss = 0.0
        dlogits = np.zeros((B, self.p["Wh"].shape[1]), np.float32)
        for h in HEADS:
            y = Y[h]
            pk = probs[h]
            loss += weights[h] * -np.log(pk[np.arange(B), y] + 1e-9).mean()
            g = pk.copy()
            g[np.arange(B), y] -= 1.0
            dlogits[:, self.slices[h]] = weights[h] * g / B
        p = self.p
        gr = {}
        gr["Wh"] = h2.T @ dlogits
        gr["bh"] = dlogits.sum(0)
        dh2 = dlogits @ p["Wh"].T
        dz2 = dh2 * (z2 > 0)
        gr["W2"] = h1.T @ dz2
        gr["b2"] = dz2.sum(0)
        dh1 = dz2 @ p["W2"].T
        if mask is not None:
            dh1 = dh1 * mask
        dz1 = dh1 * (z1 > 0)
        gr["W1"] = X.T @ dz1
        gr["b1"] = dz1.sum(0)
        return loss, gr

    # ---------- training ----------
    def train(self, tr, va, epochs=80, lr=3e-3, bs=64, drop=0.2, wd=1e-5, patience=12, log=True, in_drop=0.0):
        rng = np.random.default_rng(self.seed)
        Xtr, Ytr = self.dense(tr), self.labels(tr)
        Xva, Yva = self.dense(va), self.labels(va)
        weights = {h: 1.0 for h in HEADS}
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        t, best, best_p, bad = 0, -1, None, 0
        for ep in range(1, epochs + 1):
            idx = rng.permutation(len(tr))
            tot = 0.0
            for s in range(0, len(idx), bs):
                b = idx[s:s + bs]
                xb = Xtr[b]
                if in_drop > 0:  # feature dropout: forces the net to use several cues, not one keyword
                    xb = xb * (rng.random(xb.shape) > in_drop)
                loss, gr = self.loss_and_grads(xb, {h: Ytr[h][b] for h in HEADS}, weights, drop, rng)
                tot += loss * len(b)
                t += 1
                for k in self.p:
                    g = gr[k] + (wd * self.p[k] if k.startswith("W") else 0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v2[k] = 0.999 * v2[k] + 0.001 * g * g
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v2[k] / (1 - 0.999 ** t)
                    self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            probs, _ = self.forward(Xva)
            accs = [(probs[h].argmax(1) == Yva[h]).mean() for h in HEADS]
            vloss = sum(-np.log(probs[h][np.arange(len(va)), Yva[h]] + 1e-9).mean() for h in HEADS)
            score = float(np.mean(accs))
            if log and (ep % 5 == 0 or ep == 1):
                print(f"epoch {ep:>3}  train_loss {tot / len(tr):.4f}  val_loss {vloss:.4f}  val_mean_acc {score:.4f}")
            if score > best:
                best, bad = score, 0
                best_p = {k: v.copy() for k, v in self.p.items()}
                self.best_epoch = ep
            else:
                bad += 1
                if bad >= patience:
                    break
        self.p = best_p
        return best

    # ---------- inference ----------
    def predict_ids(self, ids):
        p = self.p
        h1 = np.maximum(p["W1"][ids].sum(0) + p["b1"], 0) if ids else np.maximum(p["W1"][0] + p["b1"], 0)
        h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
        logits = h2 @ p["Wh"] + p["bh"]
        out = {}
        for h in HEADS:
            z = logits[self.slices[h]]
            z = np.exp(z - z.max())
            out[h] = z / z.sum()
        return out

    def predict(self, text, min_route_conf=0.70, min_margin=0.15):
        pr = self.predict_ids(self.ids(text))
        res = {}
        for h in HEADS:
            order = np.argsort(-pr[h])
            res[h] = (self.classes[h][order[0]], float(pr[h][order[0]]),
                      float(pr[h][order[0]] - pr[h][order[1]]))
        route, conf, margin = res["route"]
        if conf < min_route_conf or margin < min_margin:
            res["route"] = ("UNKNOWN", conf, margin)
        return res

    def evaluate(self, rows):
        X, Y = self.dense(rows), self.labels(rows)
        probs, _ = self.forward(X)
        return {h: float((probs[h].argmax(1) == Y[h]).mean()) for h in HEADS}

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    tr, va, te = (load(f"{d}/{n}.csv") for n in ("train", "validation", "test"))
    ch = load(f"{d}/challenge_test.csv") if len(sys.argv) < 3 else []
    try:
        ch = load(f"{d}/challenge_test.csv")
    except FileNotFoundError:
        ch = []
    r = Router()
    r.fit_vocab(tr)
    r.init()
    t0 = time.time()
    r.train(tr, va, lr=1e-3, wd=1e-4, drop=0.2, in_drop=0.3, epochs=80, patience=15)
    print(f"\ntrain time {time.time() - t0:.1f}s  best epoch {r.best_epoch}  vocab {len(r.vocab)}  params {r.n_params():,}")
    for name, rows in (("validation", va), ("test", te), ("challenge", ch)):
        if rows:
            a = r.evaluate(rows)
            print(f"{name:<11}", {h: round(v, 3) for h, v in a.items()}, "mean", round(sum(a.values()) / 5, 3))
    # confidence gating: what happens with thresholds (route<0.70 conf or margin<0.15 -> UNKNOWN)
    for name, rows in (("test", te), ("challenge", ch)):
        if not rows:
            continue
        ok = wrong_exec = fallback = 0
        for x in rows:
            pred = r.predict(x["text"])["route"][0]
            if pred == x["route"]:
                ok += 1
            elif pred == "UNKNOWN":
                fallback += 1
            else:
                wrong_exec += 1
        n = len(rows)
        print(f"gated {name:<10} correct {ok / n:.3f}   safe-fallback(UNKNOWN) {fallback / n:.3f}   WRONG-route {wrong_exec / n:.3f}")
    # latency (tokenize + featurize + inference), single sentence at a time
    texts = [x["text"] for x in te] * 10
    lat = []
    for s in texts:
        t = time.perf_counter()
        r.predict(s)
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    print(f"latency  avg {lat.mean():.3f} ms   p95 {np.percentile(lat, 95):.3f} ms   max {lat.max():.3f} ms   "
          f"throughput {1000 / lat.mean():.0f}/s   n={len(lat)}")
