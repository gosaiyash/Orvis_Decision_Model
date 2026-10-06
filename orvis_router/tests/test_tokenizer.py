"""
tests/test_tokenizer.py  --  Unit tests for tokenizer.py

Tests: negation tags, <num>, notes.txt preservation, bigrams, etc.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tokenizer import normalize, tokenize, features


def assert_eq(got, expected, msg=""):
    assert got == expected, f"{msg}\n  got     : {got}\n  expected: {expected}"


# ---------------------------------------------------------------------------
# normalize()
# ---------------------------------------------------------------------------

def test_normalize_lowercase():
    assert normalize("Hello World") == "hello world"

def test_normalize_curly_quotes():
    # Curly right/left single quotes should be replaced with straight apostrophe
    result = normalize("\u2019hello\u2018")
    assert "\u2019" not in result, f"Right single curly quote still present: {repr(result)}"
    assert "\u2018" not in result, f"Left single curly quote still present: {repr(result)}"
    # The contraction "don\u2019t" (curly) should work like "don't"
    result2 = normalize("don\u2019t")
    assert "not" in result2, f"Curly-quote contraction not expanded: {repr(result2)}"

def test_normalize_contraction_dont():
    result = normalize("don't")
    assert "not" in result, f"Expected 'not' in normalize(\"don't\"), got: {result}"

def test_normalize_contraction_cant():
    result = normalize("can't")
    assert "not" in result or "can not" in result

def test_normalize_contraction_wont():
    result = normalize("won't")
    assert "not" in result

def test_normalize_nt_suffix():
    result = normalize("mustn't")
    assert "not" in result


# ---------------------------------------------------------------------------
# tokenize()
# ---------------------------------------------------------------------------

def test_tokenize_basic():
    toks = tokenize("open spotify")
    assert toks == ["open", "spotify"], f"got {toks}"

def test_tokenize_digits_become_num():
    toks = tokenize("set a timer for 45 minutes")
    assert "<num>" in toks, f"got {toks}"
    assert "45" not in toks

def test_tokenize_file_extension_kept():
    toks = tokenize("find notes.txt")
    assert "notes.txt" in toks, f"got {toks}"

def test_tokenize_negation_basic():
    """'do not delete' -> NOT_ on next 3 tokens"""
    toks = tokenize("do not delete my folder")
    assert "not" in toks
    assert "NOT_delete" in toks, f"got {toks}"
    assert "NOT_my" in toks
    assert "NOT_folder" in toks

def test_tokenize_negation_dont():
    toks = tokenize("don't delete my files")
    # After expansion: "do not delete my files"
    # "not" triggers scope, "delete", "my", "files" get NOT_
    assert "NOT_delete" in toks or "NOT_files" in toks, f"got {toks}"

def test_tokenize_negation_never():
    toks = tokenize("never search for anything")
    assert "never" in toks
    assert "NOT_search" in toks, f"got {toks}"

def test_tokenize_negation_reset_at_punct():
    """Punctuation resets negation scope."""
    toks = tokenize("not today. open spotify")
    # "open" should NOT have NOT_ prefix (comma resets scope)
    assert "open" in toks or "NOT_open" not in toks, f"got {toks}"

def test_tokenize_punct_dropped():
    """Punctuation tokens are removed from output."""
    toks = tokenize("hello, world! how are you?")
    for p in [",", "!", "?"]:
        assert p not in toks, f"Punctuation {p} should be dropped, got {toks}"

def test_tokenize_domain_kept():
    """google.com style tokens are kept."""
    toks = tokenize("go to google.com")
    assert "google.com" in toks, f"got {toks}"

def test_tokenize_empty():
    toks = tokenize("")
    assert toks == [], f"got {toks}"


# ---------------------------------------------------------------------------
# features()
# ---------------------------------------------------------------------------

def test_features_contains_bigrams():
    feats = features("open spotify")
    # Should have unigrams + bigram
    assert "open" in feats
    assert "spotify" in feats
    assert "open_spotify" in feats, f"got {feats}"

def test_features_bigrams_tag_free():
    """Bigrams are built from tag-free tokens."""
    feats = features("do not delete my folder")
    # tag-free: do, not, delete, my, folder
    # bigrams: do_not, not_delete, delete_my, my_folder
    assert "not_delete" in feats, f"got {feats}"
    # NOT_ unigrams should still be there
    assert "NOT_delete" in feats, f"got {feats}"

def test_features_num_in_bigrams():
    feats = features("45 minutes")
    # bigram should use <num>
    assert "<num>_minutes" in feats, f"got {feats}"


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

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
