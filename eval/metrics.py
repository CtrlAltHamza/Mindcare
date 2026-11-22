"""
eval/metrics.py — dependency-free (numpy only) evaluation metrics used by EVERY module (task D5).

WHY a shared file: all three modalities must be scored by identical code, so numbers in slides/report are comparable
and reproducible. Abstentions are handled explicitly: we report performance on ANSWERED items and a STRICT score in
which an abstention counts as a miss.
"""
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ABSTAIN = "abstain"


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    """(K, K+1) matrix: rows = true label, cols = predicted label + final 'abstain/other' column."""
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((k, k + 1), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t not in idx:
            continue
        cm[idx[t], idx.get(p, k)] += 1
    return cm


def per_class(cm: np.ndarray, labels: Sequence[str]) -> Dict[str, Dict[str, float]]:
    out = {}
    for i, l in enumerate(labels):
        tp = cm[i, i]
        support = cm[i].sum()
        pred_i = cm[:, i].sum()
        prec = tp / pred_i if pred_i else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[l] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4), "f1": round(float(f1), 4),
                  "support": int(support)}
    return out


def macro_f1_from_cm(cm: np.ndarray, labels: Sequence[str]) -> float:
    f1s = []
    for i in range(len(labels)):
        support, pred_i, tp = cm[i].sum(), cm[:, i].sum(), cm[i, i]
        if support == 0:
            continue                                                    # ignore classes absent from the test set
        p, r = (tp / pred_i if pred_i else 0.0), tp / support
        f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)           # unrounded: rounding only for display
    return float(np.mean(f1s)) if f1s else 0.0


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    n = len(y_true)
    return float(sum(t == p for t, p in zip(y_true, y_pred)) / n) if n else 0.0


def ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error: gap between confidence and accuracy, weighted over equal-width confidence bins."""
    if len(y_idx) == 0:
        return float("nan")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(probs: np.ndarray, y_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Sort by confidence (high->low). For each coverage level c, accuracy of the c most-confident predictions."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_idx).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / (np.arange(len(order)) + 1)
    coverage = (np.arange(len(order)) + 1) / max(len(order), 1)
    return {"coverage": coverage, "accuracy": cum_acc, "confidence": conf[order]}


def threshold_for_precision(probs: np.ndarray, y_idx: np.ndarray, target: float = 0.9) -> Dict[str, float]:
    """Smallest confidence threshold whose answered-set accuracy >= target (maximises coverage). Used for abstention."""
    rc = risk_coverage(probs, y_idx)
    ok = np.where(rc["accuracy"] >= target)[0]
    if len(ok) == 0:
        return {"threshold": 1.0, "coverage": 0.0, "accuracy": float("nan"), "target": target, "reachable": False}
    j = int(ok.max())
    return {"threshold": float(rc["confidence"][j]), "coverage": float(rc["coverage"][j]),
            "accuracy": float(rc["accuracy"][j]), "target": target, "reachable": True}


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Temperature scaling: T minimising NLL on a VALIDATION set (never the test set)."""
    def nll(T: float) -> float:
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y_idx)), y_idx].mean())
    grid = np.exp(np.linspace(math.log(0.05), math.log(10.0), 400))
    return float(grid[int(np.argmin([nll(t) for t in grid]))])


def bootstrap_ci(metric: Callable[[List[str], List[str]], float], y_true: Sequence[str], y_pred: Sequence[str],
                 n: int = 1000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    yt, yp = np.array(y_true, dtype=object), np.array(y_pred, dtype=object)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(yt), len(yt))
        vals.append(metric(list(yt[i]), list(yp[i])))
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def latency_stats(ms: Sequence[float]) -> Dict[str, float]:
    if not len(ms):
        return {}
    a = np.array(ms, dtype=float)
    return {"mean_ms": round(float(a.mean()), 1), "p50_ms": round(float(np.percentile(a, 50)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1)}
