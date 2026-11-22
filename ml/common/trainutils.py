"""ml/common/trainutils.py — torch-free helpers shared by every training script (so they are unit-tested without a GPU)."""
import csv
import math
import os
import random
from typing import Dict, List, Sequence

import numpy as np

from eval import metrics as M


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_manifest(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def class_weights(y_idx: Sequence[int], n_classes: int) -> np.ndarray:
    """Inverse-frequency weights normalised to mean 1 over PRESENT classes; absent classes get 0 (they cannot be learned)."""
    counts = np.bincount(np.asarray(y_idx, dtype=int), minlength=n_classes).astype(float)
    w = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    present = w > 0
    return w / w[present].mean() if present.any() else w


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def lr_multiplier(step: int, total: int, warmup_ratio: float = 0.1) -> float:
    """Linear warm-up then cosine decay to 0 — avoids destroying pretrained weights with a large first step."""
    warm = max(1, int(total * warmup_ratio))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def macro_f1_names(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    return M.macro_f1_from_cm(M.confusion_matrix(y_true, y_pred, labels), labels)


def write_preds(path: str, ids: Sequence, y_true: Sequence[str], logits: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """CSV with BOTH logits (z_*) and probabilities (p_*): logits are needed to fit temperature scaling later."""
    probs = softmax(logits)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "pred"] + [f"z_{l}" for l in labels] + [f"p_{l}" for l in labels])
        for i, t, z, p in zip(ids, y_true, logits, probs):
            w.writerow([i, t, labels[int(np.argmax(p))]] + [round(float(x), 5) for x in z] + [round(float(x), 6) for x in p])
    return probs


class EarlyStopper:
    def __init__(self, patience: int = 5):
        self.patience, self.best, self.bad = patience, -1.0, 0

    def step(self, score: float) -> bool:
        """Returns True if `score` is a new best."""
        if score > self.best + 1e-6:
            self.best, self.bad = score, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience
