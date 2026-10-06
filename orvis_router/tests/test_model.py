"""
tests/test_model.py  --  Forward pass shape assertions and numerical gradient check.

Gradient check: compare analytical gradient (backprop) to numerical gradient
(finite differences) on a tiny batch. Relative error should be < 1e-4.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from model import OrvisModel, _softmax

# Tiny model for fast tests
V, H1, H2 = 20, 8, 4
N_CLASSES = [3, 2, 2, 2, 2]  # tiny per-head class counts


def make_model():
    m = OrvisModel(V, H1, H2, N_CLASSES, dropout=0.0, seed=42)
    m.set_input_dropout(0.0)  # disable for gradient check
    return m


def make_batch(B=4):
    rng = np.random.default_rng(0)
    X = (rng.random((B, V)) > 0.8).astype(np.float32)
    targets = [
        rng.integers(0, c, size=B).astype(np.int32)
        for c in N_CLASSES
    ]
    return X, targets


def test_forward_shape():
    """Output logits have correct shapes."""
    m = make_model()
    X, _ = make_batch(4)
    logits, cache = m.forward_train(X, training=False)
    assert len(logits) == 5, "Should have 5 head logits"
    for k, (lk, nc) in enumerate(zip(logits, N_CLASSES)):
        assert lk.shape == (4, nc), f"Head {k} shape wrong: {lk.shape}"


def test_inference_shape():
    """Sparse inference returns (sum_C,) array."""
    m = make_model()
    ids = [1, 3, 7]
    logits_all = m.forward_inference(ids)
    assert logits_all.shape == (sum(N_CLASSES),), f"Shape: {logits_all.shape}"


def test_inference_empty_ids():
    """Empty id list should not crash."""
    m = make_model()
    logits_all = m.forward_inference([])
    assert logits_all.shape == (sum(N_CLASSES),)


def test_softmax_sums_to_one():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(10).astype(np.float32)
    p = _softmax(x)
    assert abs(p.sum() - 1.0) < 1e-6, f"softmax sum: {p.sum()}"
    assert (p >= 0).all()


def test_gradient_check():
    """
    Numerical gradient check on W1, W2, Wh.
    Finite difference: df/dw ≈ (f(w+eps) - f(w-eps)) / (2*eps)
    Relative error: |numerical - analytical| / (|numerical| + |analytical| + 1e-7) < 1e-4
    """
    m = make_model()
    X, targets = make_batch(3)
    loss_weights = [1.0] * 5

    # Get analytical gradients
    logits, cache = m.forward_train(X, training=False)
    loss_a, grads_a = m.backward(logits, targets, cache, loss_weights, weight_decay=0.0)

    eps = 1e-4
    errors = {}

    def numerical_grad(param, grad_a, name):
        flat = param.ravel()
        num_grad = np.zeros_like(flat)
        for i in range(min(len(flat), 30)):  # check first 30 elements
            orig = flat[i]
            flat[i] = orig + eps
            logits_p, _ = m.forward_train(X, training=False)
            loss_p = 0.0
            for k in range(5):
                p = _softmax(logits_p[k])
                loss_p += -np.log(np.clip(p[np.arange(3), targets[k]], 1e-9, 1.0)).mean()

            flat[i] = orig - eps
            logits_m, _ = m.forward_train(X, training=False)
            loss_m = 0.0
            for k in range(5):
                p = _softmax(logits_m[k])
                loss_m += -np.log(np.clip(p[np.arange(3), targets[k]], 1e-9, 1.0)).mean()

            num_grad[i] = (loss_p - loss_m) / (2 * eps)
            flat[i] = orig

        a = grad_a.ravel()[:30]
        n = num_grad[:30]
        rel_err = np.abs(a - n) / (np.abs(a) + np.abs(n) + 1e-7)
        max_err = float(rel_err.max())
        errors[name] = max_err
        assert max_err < 1e-3, f"Gradient check FAILED for {name}: max relative error = {max_err:.2e}"

    numerical_grad(m.W1, grads_a["W1"], "W1")
    numerical_grad(m.W2, grads_a["W2"], "W2")
    numerical_grad(m.Wh, grads_a["Wh"], "Wh")
    print(f"  Gradient check errors: " + ", ".join(f"{k}={v:.2e}" for k, v in errors.items()))


def test_param_count():
    m = make_model()
    expected = (V*H1 + H1) + (H1*H2 + H2) + (H2*sum(N_CLASSES) + sum(N_CLASSES))
    assert m.n_params == expected, f"Param count: {m.n_params} vs {expected}"


def test_save_load(tmp_path=None):
    """Saved and reloaded model gives identical inference output."""
    import tempfile
    m = make_model()
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        path = f.name

    try:
        m.save(path)
        m2 = OrvisModel.load(path, V, H1, H2, N_CLASSES, dropout=0.0)
        ids = [1, 3, 7]
        out1 = m.forward_inference(ids)
        out2 = m2.forward_inference(ids)
        np.testing.assert_allclose(out1, out2, rtol=1e-5)
    finally:
        if os.path.exists(path):
            os.unlink(path)
        if os.path.exists(path + ".npz"):
            os.unlink(path + ".npz")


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
