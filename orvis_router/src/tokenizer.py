"""
tokenizer.py  --  Text normalisation, tokenisation, and NOT_ negation tagging.

Design choices (all from the spec):
  - Lowercase everything.
  - Expand curly quotes to straight quotes.
  - Expand contractions: don't -> do not, can't -> cannot, won't -> will not, n't -> not.
  - Regex tokenise: [a-z0-9]+(?:\.[a-z0-9]+)*|[,.;!?]
    Keeps file-like tokens (notes.txt, google.com), keeps punctuation as separate tokens.
  - Digits (and tokens that are pure digits) -> <num>.
  - Negation scope: after not/no/never/dont/cant/wont/without, the next 3 tokens get
    a NOT_ prefix.  Scope resets at punctuation.
  - Punctuation tokens are dropped after negation-scope processing.

The `features()` function builds the final feature list:
  tokens (unigrams with NOT_ tags) + adjacent-pair bigrams built from tag-free tokens.

This module is the ONLY place that touches raw strings.
Swap it out later (e.g. for char n-grams) without touching trainer/predictor.
"""

import re

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Tokens that open a negation scope
_NEG_TRIGGERS = frozenset(["not", "no", "never", "dont", "cant", "wont", "without"])

# How many tokens following a trigger get the NOT_ prefix
_NEG_WINDOW = 3

# Regex for tokenisation: keeps file-like tokens, keeps punctuation separately
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*|[,.;!?]")

# Punctuation tokens (reset negation scope, then dropped)
_PUNCT = frozenset([",", ".", ";", "!", "?"])

# Contraction expansion map (post-lowercase)
_CONTRACTIONS = {
    "don't":  "do not",
    "doesn't": "does not",
    "didn't":  "did not",
    "can't":   "cannot",
    "cannot":   "can not",
    "won't":   "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "isn't":   "is not",
    "aren't":  "are not",
    "wasn't":  "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't":  "has not",
    "hadn't":  "had not",
    "i'm":     "i am",
    "i'll":    "i will",
    "i've":    "i have",
    "i'd":     "i would",
    "you're":  "you are",
    "you'll":  "you will",
    "you've":  "you have",
    "you'd":   "you would",
    "it's":    "it is",
    "that's":  "that is",
    "there's": "there is",
    "what's":  "what is",
    "where's": "where is",
    "who's":   "who is",
    "let's":   "let us",
}

# Pure-digit regex (after tokenisation, e.g. "45" or "2024")
_DIGITS_RE = re.compile(r"^[0-9]+$")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """
    Lowercase and expand curly/smart quotes and common contractions.
    Returns a plain ASCII-ish string ready for tokenisation.
    """
    # Lowercase first
    text = text.lower()

    # Normalise curly/smart apostrophes and quotes to straight versions
    text = text.replace("\u2019", "\'").replace("\u2018", "\'")
    text = text.replace("\u201c", '\"').replace("\u201d", '\"')
    text = text.replace("\u2014", " ").replace("\u2013", " ")

    # Expand contractions (longest first to avoid partial matches)
    for contraction, expansion in _CONTRACTIONS.items():
        text = text.replace(contraction, expansion)

    # Also handle n't suffix that wasn't caught above (e.g. "mustn't")
    text = re.sub(r"n't\b", " not", text)

    return text


def tokenize(text: str) -> list:
    """
    Full pipeline: normalize -> regex tokenise -> digits -> NOT_ tagging -> drop punct.

    Returns a list of string tokens, e.g.:
      "don't delete my notes.txt" ->
      ["do", "not", "NOT_delete", "NOT_my", "NOT_notes.txt"]

    Note: the trigger "not" is kept as-is; the next 3 tokens get NOT_ prefix.
    """
    # Step 1: normalise (lowercase, curly quotes, contractions)
    text = normalize(text)

    # Step 2: regex tokenise
    raw_tokens = _TOKEN_RE.findall(text)

    # Step 3: replace pure-digit tokens with the special <num> sentinel
    raw_tokens = ["<num>" if _DIGITS_RE.match(t) else t for t in raw_tokens]

    # Step 4: NOT_ negation tagging
    tokens = []
    neg_remaining = 0  # how many more tokens to prefix with NOT_

    for tok in raw_tokens:
        if tok in _PUNCT:
            # Punctuation: reset negation scope, discard the token itself
            neg_remaining = 0
            continue

        if tok in _NEG_TRIGGERS:
            # The trigger itself is kept as-is, then start tagging the next N tokens
            tokens.append(tok)
            neg_remaining = _NEG_WINDOW
            continue

        if neg_remaining > 0:
            tokens.append("NOT_" + tok)
            neg_remaining -= 1
        else:
            tokens.append(tok)

    return tokens


def features(text: str) -> list:
    """
    Build the full feature list used for vocabulary lookup and vectorisation:
      1. Unigram tokens (with NOT_ tags, <num>).
      2. Adjacent-pair bigrams built from the *tag-free* token sequence
         (so NOT_delete and delete share the same bigram context).

    Why tag-free bigrams?  The bigram "shut_down" should fire regardless of
    negation context on surrounding tokens.  NOT_ unigrams already carry the
    negation signal; duplicating it into bigrams adds noise, not signal.

    Returns a flat list: unigrams first, then bigrams.
    """
    toks = tokenize(text)

    # Tag-free version for bigram construction
    bare = [t[4:] if t.startswith("NOT_") else t for t in toks]

    # Bigrams: adjacent pairs joined with "_"
    bigrams = [bare[i] + "_" + bare[i + 1] for i in range(len(bare) - 1)]

    return toks + bigrams
