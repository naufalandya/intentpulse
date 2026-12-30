from __future__ import annotations

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization safe against zero vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = arr / np.maximum(norms, 1e-10)
    return out[0] if single else out


def calibrated_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax."""
    t = max(1e-3, float(temperature))
    scaled = np.asarray(logits, dtype=np.float32) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Deterministic grid + golden-section search minimizing validation NLL for probability calibration."""
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)

    def _nll(temp: float) -> float:
        scaled = logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y)), y]))

    best_t = 1.0
    best_loss = _nll(1.0)
    for t in np.linspace(0.25, 4.0, 76):
        loss = _nll(float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)

    # Fine local refinement around best_t
    lo = max(0.15, best_t - 0.1)
    hi = best_t + 0.1
    for t in np.linspace(lo, hi, 41):
        loss = _nll(float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)

    return round(best_t, 5)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) measuring alignment between predicted confidence and true accuracy."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)
    n = len(y)
    if n == 0:
        return 0.0

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            bin_acc = float(np.mean(correct[mask]))
            bin_conf = float(np.mean(confs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def max_class_cosine(embedding_norm: np.ndarray, centroids_norm: np.ndarray) -> float:
    """Highest cosine similarity between a normalized query embedding and in-domain class centroids."""
    sims = np.dot(centroids_norm, embedding_norm)
    return float(np.max(sims))
