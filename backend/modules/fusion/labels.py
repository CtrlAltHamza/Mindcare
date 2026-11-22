"""
backend/modules/fusion/labels.py — map every modality's labels into ONE shared 6-class space (task F1).

Why: text predicts 6 states, the face model 7 expressions, speech 4-8 classes. Fusion is only meaningful in a common space.
The mapping is an APPROXIMATION that must be reviewed by the psychiatrist (sessions S1/S2):
    disgust -> frustrated      fear/fearful -> anxious      calm/neutral -> normal
    surprise -> DROPPED (valence is ambiguous) and the remaining probability mass is renormalised.
"""
from typing import Dict, Optional

import numpy as np

COMMON = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
SYNONYMS: Dict[str, Optional[str]] = {
    "normal": "normal", "neutral": "normal", "calm": "normal",
    "happy": "happy", "joy": "happy", "happiness": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry",
    "frustrated": "frustrated", "frustration": "frustrated", "disgust": "frustrated", "disgusted": "frustrated",
    "anxious": "anxious", "anxiety": "anxious", "fear": "anxious", "fearful": "anxious", "afraid": "anxious",
    "surprise": None, "surprised": None,
}


def to_common(probs: Optional[Dict[str, float]]) -> Optional[np.ndarray]:
    """dict of any-modality label->prob  ->  length-6 vector in COMMON order (sums to 1), or None if nothing usable."""
    if not probs:
        return None
    v = np.zeros(len(COMMON))
    for k, p in probs.items():
        tgt = SYNONYMS.get(str(k).strip().lower(), "__unknown__")
        if tgt in (None, "__unknown__"):
            continue
        v[COMMON.index(tgt)] += float(p)
    s = v.sum()
    return v / s if s > 1e-9 else None
