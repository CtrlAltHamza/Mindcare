"""
modules/audio_emotion/semantic_fusion.py — MindCare 6-class speech-emotion label space + semantic-first fusion.

MindCare's six classes:  sad, anxious, angry, happy, neutral, surprise

WHAT LIVES HERE
  * canonical_six_label / to_six        any model's labels (4-class probe, 8-class English SER, 6-class MindCare model,
                                        text-emotion head) -> the ONE 6-class space.
  * resolve_mindcare_labels             STRICT validation of a checkpoint's id2label (reject rather than mis-map).
  * text_emotion_details / _six         the transcript's emotion distribution + the evidence behind it.
  * fuse_semantic_acoustic              SEMANTIC-FIRST fusion:
                                          normalized family entropy, top-two margin, and non-neutral salience gate text;
                                          high-uncertainty / neutral text cedes weight to confidence-gated acoustics;
                                          no transcript             -> acoustic only
                                        Prosody (z-scored vs the Urdu-PK baseline) only breaks near-ties.

v2 CHANGES (found on a real 68 s Urdu video that scored semantic_clarity 0.0 / neutral 0.57)
  1. The Urdu lexicon layer returns evidence STRENGTHS, not probabilities. Neutral used to be `1 - max(evidence)`, i.e.
     "no evidence" was counted as "evidence of neutral": evidence 0.3 left neutral at ~0.7 and clarity was forced to 0.
     Neutral is now a small RESIDUAL prior (0.35 * (1 - top evidence)).
  2. The lexicon normalises by transcript length, so a long lecture dilutes every signal. Evidence is now scored PER WINDOW
     (~8+ words) and aggregated (0.6*max + 0.4*mean), so a few clear warning sentences are not drowned by 150 neutral words.
  3. Clarity is graded and reachable (strength x separation, neutral competing at half strength).
  4. Cautionary / danger wording (خطرناک، نقصان، احتیاط، ...) counts as CONCERN (anxious) evidence and as a "serious speech"
     signal; when speech is serious, `happy` (from generic words such as اچھا / بہتر, or acoustic leakage) is damped.
The lexicons are heuristic and uncalibrated: they are screening support, not a diagnosis, and should be reviewed by a fluent
Urdu speaker before being trusted on new content types.
"""
import json
import logging
import math
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("mindcare.audio_emotion.semantic_fusion")

SIX: Tuple[str, ...] = ("sad", "anxious", "angry", "happy", "neutral", "surprise")

_ALIASES: Dict[str, str] = {
    "sad": "sad", "sadness": "sad", "sorrow": "sad", "depressed": "sad",
    "anxious": "anxious", "anxiety": "anxious", "fear": "anxious", "fearful": "anxious", "afraid": "anxious",
    "scared": "anxious", "nervous": "anxious", "worried": "anxious",
    "angry": "angry", "anger": "angry", "annoyed": "angry", "frustrated": "angry", "frustration": "angry",
    "disgust": "angry", "disgusted": "angry",
    "happy": "happy", "happiness": "happy", "joy": "happy", "joyful": "happy", "excited": "happy",
    "neutral": "neutral", "normal": "neutral", "calm": "neutral",
    "surprise": "surprise", "surprised": "surprise",
}

# Arousal direction of each class. It may break ties only between text-supported negative classes.
_AROUSAL: Dict[str, float] = {"angry": 1.0, "surprise": 0.8, "anxious": 0.6, "happy": 0.6, "neutral": -0.2, "sad": -1.0}

SEMANTIC_WEIGHT_CLEAR = 0.75        # text weight when its emotion is unambiguous
SEMANTIC_WEIGHT_AMBIGUOUS = 0.25    # text weight when it is neutral / unclear
_MAX_TIE_SHIFT = 0.05
_NEUTRAL_PRIOR = 0.35               # residual neutral mass = prior * (1 - top evidence)
_HAPPY_DAMP_MAX = 0.85              # max fraction of `happy` removed on fully serious speech


class MindCareLabelError(RuntimeError):
    """The checkpoint's labels cannot be mapped 1:1 onto MindCare's six classes."""


def canonical_six_label(name) -> Optional[str]:
    return _ALIASES.get(str(name).strip().lower())


def to_six(probs: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
    """Any label->probability dict -> normalised dict over all six classes (None if no usable mass)."""
    if not probs:
        return None
    out = {k: 0.0 for k in SIX}
    for label, p in probs.items():
        target = canonical_six_label(label)
        if target is None:
            continue
        try:
            value = float(p)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            out[target] += value
    total = sum(out.values())
    if total <= 1e-9:
        return None
    return {k: v / total for k, v in out.items()}


def _sidecar_labels(folder: Optional[str], n: int) -> Optional[List[str]]:
    """Training-order label names for checkpoints whose config only says LABEL_0..LABEL_n."""
    if not folder:
        return None
    for fname in ("labels.json", "label_mapping.json", "id2label.json", "label_map.json"):
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            logger.warning("Could not read %s: %s", path, exc)
            continue
        if isinstance(data, dict) and isinstance(data.get("id2label"), dict):
            data = data["id2label"]
        if isinstance(data, list):
            names = [str(x) for x in data]
        elif isinstance(data, dict) and all(str(k).isdigit() for k in data):
            names = [str(data[k] if k in data else data[str(k)]) for k in range(len(data))]
        elif isinstance(data, dict) and all(isinstance(v, int) for v in data.values()):
            names = [name for name, _ in sorted(data.items(), key=lambda kv: kv[1])]
        else:
            continue
        if len(names) == n:
            return names
    return None


def resolve_mindcare_labels(id2label: Dict, folder: Optional[str] = None) -> List[str]:
    """Return the checkpoint's output order as canonical MindCare labels, or raise MindCareLabelError.

    Strict on purpose: exactly the six classes, each once. Anything else means we cannot GUARANTEE class alignment, so the
    model is rejected and the caller falls back to the previous checkpoint."""
    n = len(id2label)
    raw = [str(id2label[i] if i in id2label else id2label[str(i)]) for i in range(n)]
    if any(re.fullmatch(r"label_\d+", x.strip().lower()) for x in raw):
        side = _sidecar_labels(folder, n)
        if side is None:
            raise MindCareLabelError(
                "Checkpoint labels are generic (LABEL_0...). Add labels.json (training-order list, e.g. "
                '["sad","anxious","angry","happy","neutral","surprise"]) next to the model.')
        raw = side
    canon = [canonical_six_label(x) for x in raw]
    unknown = [r for r, c in zip(raw, canon) if c is None]
    if unknown:
        raise MindCareLabelError(f"Labels not recognised as MindCare classes: {unknown} (expected {list(SIX)}).")
    if len(set(canon)) != len(canon):
        raise MindCareLabelError(f"Labels collapse onto duplicate MindCare classes: {raw} -> {canon}.")
    missing = [c for c in SIX if c not in canon]
    if missing:
        raise MindCareLabelError(f"Checkpoint lacks MindCare classes {missing}; it outputs {raw}.")
    return canon


# ══════════════════════════════════════════════════════════════════════════════
# Transcript -> 6-class emotion distribution (+ the evidence behind it)
# ══════════════════════════════════════════════════════════════════════════════
# Cautionary / danger wording. Heuristic; counts as CONCERN (anxious) evidence and as "serious speech".
_CAUTION_STEMS = ("خطر", "نقصان", "زہر", "بیمار", "حادثہ", "چوٹ", "خراب", "احتیاط", "خبردار", "ہوشیار", "محتاط",
                  "تکلیف", "ضرر", "مہلک", "جان لیوا")
_CAUTION_PHRASES = [r"نہ\s+دیں", r"مت\s+(?:دیں|خریدیں|کریں|کھائیں)", r"جان\s+کو\s+خطر", r"نقصان\s*د[ہ]"]


def _evidence_score(weighted_hits: float, n_tokens: int) -> float:
    """Same saturating shape as urdu_linguistic._score: 2 hits in a 10-word window ~0.63."""
    return float(1.0 - math.exp(-weighted_hits / max(2.0, 0.08 * n_tokens)))


def _caution_score(window: str, tokens: List[str]) -> float:
    hits = sum(1 for t in tokens if any(t.startswith(s) for s in _CAUTION_STEMS))
    hits += sum(len(re.findall(p, window)) for p in _CAUTION_PHRASES)
    return _evidence_score(float(hits), len(tokens))


def _windows(text: str, min_words: int = 8, max_windows: int = 40) -> List[str]:
    """Sentence-aligned windows of >= min_words words, so one clear warning is not diluted by the whole transcript."""
    sentences = [s.strip() for s in re.split(r"[۔؟!?.\n]+", text or "") if s.strip()]
    windows: List[str] = []
    current: List[str] = []
    for sentence in sentences:
        current.append(sentence)
        if len(re.findall(r"\w+", " ".join(current))) >= min_words:
            windows.append(" ".join(current))
            current = []
    if current:
        if windows and len(re.findall(r"\w+", " ".join(current))) < 4:
            windows[-1] += " " + " ".join(current)
        else:
            windows.append(" ".join(current))
    return windows[:max_windows]


def _aggregate(values: List[float]) -> float:
    return 0.6 * max(values) + 0.4 * (sum(values) / len(values)) if values else 0.0


def _urdu_evidence(text: str) -> Optional[Dict[str, float]]:
    """Per-window Urdu evidence aggregated over the transcript: {sad, anxious, angry, happy, caution, windows}."""
    try:
        from .urdu_linguistic import analyze_urdu_linguistic_state
    except Exception as exc:
        logger.info("Urdu linguistic layer unavailable: %s", exc)
        return None

    per: Dict[str, List[float]] = {"sad": [], "anxious": [], "angry": [], "happy": [], "caution": []}
    candidates = _windows(text)
    for window in candidates:
        tokens = re.findall(r"[\u0600-\u06FF]+", window)
        if len(tokens) < 3:
            continue
        try:
            scores = ((analyze_urdu_linguistic_state(window) or {}).get("mental_state") or {}).get("scores") or {}
        except Exception as exc:
            logger.info("Urdu linguistic window analysis failed: %s", exc)
            continue
        if not scores:
            continue
        per["sad"].append(float(scores.get("sad", 0.0)))
        per["anxious"].append(float(scores.get("anxious", 0.0)))
        per["angry"].append(max(float(scores.get("angry", 0.0)), 0.9 * float(scores.get("frustrated", 0.0))))
        per["happy"].append(float(scores.get("happy", 0.0)))
        per["caution"].append(_caution_score(window, tokens))
    if not per["sad"]:
        return None
    evidence = {k: _aggregate(v) for k, v in per.items()}
    evidence["windows"] = float(len(per["sad"]))
    return evidence


def _distribution_from_evidence(ev: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """(six-class distribution, per-emotion evidence actually used, serious-speech level 0..1)."""
    e_sad = ev["sad"]
    e_ang = ev["angry"]
    caution = ev["caution"]
    e_anx = max(ev["anxious"], 0.8 * caution)               # warnings about harm = concern
    e_hap = ev["happy"]
    negative_peak = max(e_sad, e_anx, e_ang)
    serious = float(np.clip(max(negative_peak, caution), 0.0, 1.0))
    if serious >= 0.20:
        e_hap *= 0.30                                        # generic evaluative words (اچھا / بہتر) on serious speech
    e_top = max(e_sad, e_anx, e_ang, e_hap)
    masses = {"sad": e_sad, "anxious": e_anx, "angry": e_ang, "happy": e_hap,
              "neutral": _NEUTRAL_PRIOR * (1.0 - e_top), "surprise": 0.0}
    total = sum(masses.values()) or 1.0
    used = {"sad": round(e_sad, 3), "anxious": round(e_anx, 3), "angry": round(e_ang, 3),
            "happy": round(e_hap, 3), "caution": round(caution, 3)}
    return {k: v / total for k, v in masses.items()}, used, serious


def text_emotion_details(text: str, text_trace: Optional[dict] = None) -> Optional[dict]:
    """{probabilities, source, evidence, serious, windows} or None. Needs >= 2 words; never raises."""
    if len(re.findall(r"\w+", text or "")) < 2:
        return None

    lexical = None
    if re.search(r"[\u0600-\u06FF]", text):
        ev = _urdu_evidence(text)
        if ev is not None:
            dist, used, serious = _distribution_from_evidence(ev)
            lexical = {"dist": dist, "evidence": used, "serious": serious, "windows": int(ev["windows"])}

    head = None
    if isinstance(text_trace, dict) and text_trace.get("language_supported", True):
        head = to_six(text_trace.get("emotion_probabilities"))

    lexical_has_emotion_evidence = bool(
        lexical
        and any(
            float(lexical["evidence"].get(label, 0.0)) >= 0.05
            for label in ("sad", "anxious", "angry", "happy", "caution")
        )
    )

    if lexical_has_emotion_evidence and head:
        # The lexicon layer is evidence-based and sees the ORIGINAL Urdu wording; the English head works on a machine
        # translation and tends to be neutral-heavy, so it must not wash out clear Urdu evidence (0.6 / 0.4).
        mixed = {k: 0.6 * lexical["dist"][k] + 0.4 * head[k] for k in SIX}
        total = sum(mixed.values()) or 1.0
        return {"probabilities": {k: v / total for k, v in mixed.items()}, "source": "urdu_linguistic+text_emotion_head",
                "evidence": lexical["evidence"], "serious": lexical["serious"], "windows": lexical["windows"]}
    if lexical_has_emotion_evidence:
        return {"probabilities": lexical["dist"], "source": "urdu_linguistic", "evidence": lexical["evidence"],
                "serious": lexical["serious"], "windows": lexical["windows"]}
    if head:
        negative_peak = max(head["sad"], head["anxious"], head["angry"])
        return {"probabilities": head, "source": "text_emotion_head", "evidence": None,
                "serious": float(np.clip(negative_peak, 0.0, 1.0)), "windows": 0}
    return None


def text_emotion_six(text: str, text_trace: Optional[dict] = None) -> Tuple[Optional[Dict[str, float]], str]:
    """(distribution over SIX | None, source). Kept for backward compatibility; see text_emotion_details."""
    details = text_emotion_details(text, text_trace)
    if details is None:
        return None, ("no_text" if len(re.findall(r"\w+", text or "")) < 2 else "no_text_model")
    return details["probabilities"], details["source"]


def semantic_clarity(text6: Dict[str, float]) -> float:
    """Estimate how clearly text expresses a non-neutral emotion family."""
    families = {
        "negative": text6.get("sad", 0.0) + text6.get("anxious", 0.0) + text6.get("angry", 0.0),
        "positive": text6.get("happy", 0.0),
        "surprise": text6.get("surprise", 0.0),
        "neutral": text6.get("neutral", 0.0),
    }
    entropy_confidence, margin = _distribution_confidence(families)
    salience = 1.0 - float(np.clip(families["neutral"], 0.0, 1.0))
    family_confidence = max(families[name] for name in ("negative", "positive", "surprise"))
    entropy_clarity = math.sqrt(entropy_confidence * margin)
    return float(np.clip(salience * max(entropy_clarity, family_confidence), 0.0, 1.0))


def semantic_weight(text6: Optional[Dict[str, float]]) -> float:
    """Text weight in [0.25, 0.75] (0.0 when there is no text distribution)."""
    if not text6:
        return 0.0
    return SEMANTIC_WEIGHT_AMBIGUOUS + (SEMANTIC_WEIGHT_CLEAR - SEMANTIC_WEIGHT_AMBIGUOUS) * semantic_clarity(text6)


def _distribution_confidence(probs: Dict[str, float]) -> Tuple[float, float]:
    """Return normalized-entropy confidence and top-two margin for a probability mapping."""
    values = np.asarray([probs.get(label, 0.0) for label in probs], dtype=np.float64)
    values = np.where(np.isfinite(values), np.maximum(values, 0.0), 0.0)
    total = float(values.sum())
    if not len(values) or total <= 1e-12:
        return 0.0, 0.0
    values /= total
    positive = values[values > 0]
    normalized_entropy = -float(np.sum(positive * np.log(positive))) / math.log(len(values))
    ranked = np.sort(values)
    margin = float(ranked[-1] - ranked[-2]) if len(ranked) > 1 else 1.0
    return float(np.clip(1.0 - normalized_entropy, 0.0, 1.0)), float(np.clip(margin, 0.0, 1.0))


def _entropy_confidence(probs: Optional[Dict[str, float]]) -> float:
    """Normalized certainty in [0, 1]; also require a separated top class."""
    p6 = to_six(probs)
    if p6 is None:
        return 0.0
    entropy_confidence, margin = _distribution_confidence(p6)
    return math.sqrt(entropy_confidence * margin)


# Arousal != valence: above this z-score, vocal energy / pitch range alone is not evidence of POSITIVE valence.
_AROUSAL_GUARD_Z = 1.5
_AROUSAL_DAMP_MAX = 0.60            # max fraction of ACOUSTIC happy removed by the arousal guard


def fuse_semantic_acoustic(
    acoustic: Optional[Dict[str, float]],
    text: str = "",
    text_trace: Optional[dict] = None,
    prosody: Optional[dict] = None,
    tie_margin: float = 0.08,
) -> Optional[dict]:
    """Semantic-first fusion in the MindCare 6-class space. Returns None when there is neither acoustic nor text evidence."""
    ac6 = to_six(acoustic) if acoustic else None
    details = text_emotion_details(text, text_trace)
    tx6 = details["probabilities"] if details else None
    source = details["source"] if details else ("no_text" if len(re.findall(r"\w+", text or "")) < 2 else "no_text_model")
    if ac6 is None and tx6 is None:
        return None

    # Arousal != valence. Loud, wide-pitch-range speech (arousal z > 1.5) is routinely scored 'happy' by acoustic models even
    # when the words are a warning or a complaint. Unless the TRANSCRIPT itself carries genuine positive evidence, part of the
    # acoustic 'happy' mass is removed BEFORE fusion. Strength grows with arousal (1.5 -> none, 3.0 -> maximum).
    arousal_guard = {"applied": False, "arousal_z": None, "acoustic_happy_before": None, "acoustic_happy_after": None}
    arousal_value = (prosody or {}).get("arousal_z") if isinstance(prosody, dict) else None
    try:
        arousal_value = float(arousal_value)
    except (TypeError, ValueError):
        arousal_value = None
    if ac6 is not None and arousal_value is not None and np.isfinite(arousal_value):
        arousal_guard["arousal_z"] = round(arousal_value, 3)
        if arousal_value > _AROUSAL_GUARD_Z and ac6.get("happy", 0.0) > 0.0:
            text_positive = (tx6 or {}).get("happy", 0.0)
            support = float(np.clip((text_positive - 0.15) / 0.35, 0.0, 1.0))          # genuinely positive wording
            strength = float(np.clip((arousal_value - _AROUSAL_GUARD_Z) / 1.5, 0.0, 1.0))
            keep = 1.0 - _AROUSAL_DAMP_MAX * strength * (1.0 - support)
            if keep < 1.0 - 1e-9:
                before = ac6["happy"]
                damped = dict(ac6)
                damped["happy"] = before * keep
                total_damped = sum(damped.values()) or 1.0
                ac6 = {k: v / total_damped for k, v in damped.items()}
                arousal_guard.update({"applied": True, "acoustic_happy_before": round(before, 4),
                                      "acoustic_happy_after": round(ac6["happy"], 4)})

    clarity = semantic_clarity(tx6) if tx6 else 0.0
    text_entropy, text_margin = _distribution_confidence(tx6) if tx6 else (0.0, 0.0)
    acoustic_entropy, acoustic_margin = _distribution_confidence(ac6) if ac6 else (0.0, 0.0)
    if tx6 is None:
        w_text = 0.0
    elif ac6 is None:
        w_text = 1.0
    else:
        # Salient, low-uncertainty text takes the lead; ambiguous text cedes weight to audio.
        text_reliability = clarity
        acoustic_reliability = (1.0 - clarity) * _entropy_confidence(ac6)
        reliability_sum = text_reliability + acoustic_reliability
        w_text = text_reliability / reliability_sum if reliability_sum > 1e-12 else 0.0

    fused = {k: w_text * (tx6 or {}).get(k, 0.0) + (1.0 - w_text) * (ac6 or {}).get(k, 0.0) for k in SIX}

    # Serious / cautionary speech must not be read as happy because of acoustic leakage or generic positive words.
    serious = float(details["serious"]) if details else 0.0
    happy_guard = {"applied": False, "serious": round(serious, 3), "happy_removed": 0.0}
    if serious >= 0.20 and fused["happy"] > 0.0:
        keep = 1.0 - _HAPPY_DAMP_MAX * float(np.clip((serious - 0.15) / 0.35, 0.0, 1.0))
        removed = fused["happy"] * (1.0 - keep)
        fused["happy"] *= keep
        happy_guard.update({"applied": True, "happy_removed": round(removed, 4)})

    tie = {"applied": False, "arousal_z": None, "pair": None, "shift": 0.0}
    arousal = (prosody or {}).get("arousal_z") if isinstance(prosody, dict) else None
    try:
        arousal = float(arousal)
    except (TypeError, ValueError):
        arousal = None
    if arousal is not None and np.isfinite(arousal):
        tie["arousal_z"] = round(arousal, 3)
        total_now = sum(fused.values()) or 1.0
        fused = {k: v / total_now for k, v in fused.items()}
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        (a, pa), (b, pb) = ranked[0], ranked[1]
        negative_pair = {a, b} <= {"sad", "anxious", "angry"}
        text_supports_pair = bool(
            tx6
            and any(tx6[label] >= 0.15 for label in (a, b))
            and serious >= 0.20
        )
        if pa - pb < tie_margin and negative_pair and text_supports_pair:
            shift = _MAX_TIE_SHIFT * float(np.tanh(arousal / 1.5))
            fused[a] = max(0.0, pa + shift * _AROUSAL[a])
            fused[b] = max(0.0, pb + shift * _AROUSAL[b])
            tie.update({"applied": True, "pair": [a, b], "shift": round(shift, 4)})

    total = sum(fused.values()) or 1.0
    fused = {k: v / total for k, v in fused.items()}
    dominant = max(fused, key=fused.get)
    return {
        "labels": list(SIX),
        "probabilities": {k: round(v, 4) for k, v in fused.items()},
        "dominant": dominant,
        "confidence": round(fused[dominant], 4),
        "weights": {"semantic": round(w_text, 2), "acoustic": round(1.0 - w_text, 2)},
        "semantic_clarity": round(clarity, 3),
        "semantic_normalized_entropy": round(1.0 - text_entropy, 3) if tx6 else None,
        "semantic_margin": round(text_margin, 3) if tx6 else None,
        "text_source": source,
        "semantic_probabilities": ({k: round(v, 4) for k, v in tx6.items()} if tx6 else None),
        "semantic_evidence": (details or {}).get("evidence"),
        "serious_speech": round(serious, 3),
        "happy_guard": happy_guard,
        "arousal_valence_guard": arousal_guard,
        "acoustic_probabilities": ({k: round(v, 4) for k, v in ac6.items()} if ac6 else None),
        "acoustic_normalized_entropy": round(1.0 - acoustic_entropy, 3) if ac6 else None,
        "acoustic_margin": round(acoustic_margin, 3) if ac6 else None,
        "prosody_tiebreak": tie,
    }
