from __future__ import annotations

import numpy as np

from intentpulse.domain.calibration import (
    calibrated_softmax,
    compute_ece,
    fit_temperature,
    l2_normalize,
    max_class_cosine,
)


def test_l2_normalize_handles_1d_2d_and_zero_vectors() -> None:
    v1 = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(v1, np.array([0.6, 0.8], dtype=np.float32), atol=1e-5)

    v_zero = l2_normalize(np.array([0.0, 0.0], dtype=np.float32))
    assert np.all(np.isfinite(v_zero))

    m2 = l2_normalize(np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32))
    assert m2.shape == (2, 2)
    assert np.allclose(np.linalg.norm(m2, axis=1), 1.0, atol=1e-5)


def test_temperature_scaling_reduces_overconfident_ece() -> None:
    # Overconfident logits with 80% accuracy
    rng = np.random.default_rng(7)
    n = 100
    y = rng.integers(0, 4, size=n)
    logits = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        if i < 80:
            logits[i, y[i]] = 8.0
        else:
            logits[i, (y[i] + 1) % 4] = 8.0

    raw_probs = calibrated_softmax(logits, temperature=1.0)
    t_opt = fit_temperature(logits, y)
    cal_probs = calibrated_softmax(logits, temperature=t_opt)
    assert t_opt > 1.0
    assert compute_ece(cal_probs, y) < compute_ece(raw_probs, y)


def test_max_class_cosine() -> None:
    centroids = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    q = l2_normalize(np.array([0.9, 0.1], dtype=np.float32))
    assert max_class_cosine(q, centroids) > 0.99
