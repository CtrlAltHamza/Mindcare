"""
modules/audio_emotion/language.py — Spoken-language detection and routing (Urdu vs English).

HOOK POINT: predictor.predict_bytes() / predict_waveform() call resolve_language(proc_waveform, requested) right after
pre-processing and BEFORE any SER model or Urdu ASR runs. The result decides which SER checkpoint is used
(model.classify_waveform(language=...)) and whether the Urdu layer (ASR + grammar analysis) runs.

METHOD (best first)
  1. explicit request (API field `language`) or env MINDCARE_AUDIO_LANGUAGE=urdu|english -> method "override".
  2. Whisper language identification on the first 30 s (needs the same Whisper model the Urdu ASR uses).
     Whisper often labels Pakistani Urdu as Hindi/Punjabi/Sindhi/Pashto, so the Urdu family is merged:
        p_urdu = p(ur)+p(hi)  (+ p(pa)+p(sd) when ur/hi are also present)
  3. Nothing available -> DEFAULT_LANGUAGE, flagged "default_assumed" (so the UI can say the language was assumed).
"""
import logging
from typing import Dict, Optional

import numpy as np

from .config import DEFAULT_LANGUAGE, LANGUAGE_MIN_CONFIDENCE, LANGUAGE_OVERRIDE

logger = logging.getLogger("mindcare.audio_emotion.language")

_ALIASES = {"ur": "urdu", "urdu": "urdu", "en": "english", "english": "english", "eng": "english"}


def resolve_language(wave16k: np.ndarray, requested: Optional[str] = None) -> Dict:
    forced = (requested or "").strip().lower() or (LANGUAGE_OVERRIDE if LANGUAGE_OVERRIDE != "auto" else "")
    if forced:
        lang = _ALIASES.get(forced, forced)
        return {"language": lang, "confidence": 1.0, "method": "override", "probabilities": {}}
    try:
        from .urdu_asr import get_urdu_asr
        probs = get_urdu_asr().detect_language(wave16k)
    except Exception as exc:
        logger.warning("Language detection unavailable: %s", exc)
        probs = None
    if probs:
        p = lambda c: float(probs.get(c, 0.0))
        urdu_core = p("ur") + p("hi")
        urdu_family = urdu_core + (p("pa") + p("sd") if urdu_core >= 0.05 else 0.0)
        english = p("en")
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:5]
        detail = {k: round(v, 3) for k, v in top}
        if english >= 0.5 and english > urdu_family:
            return {"language": "english", "confidence": round(english, 3), "method": "whisper", "probabilities": detail}
        if urdu_family >= LANGUAGE_MIN_CONFIDENCE:
            return {"language": "urdu", "confidence": round(min(1.0, urdu_family), 3), "method": "whisper_urdu_family",
                    "probabilities": detail}
        return {"language": DEFAULT_LANGUAGE, "confidence": round(max(urdu_family, english), 3),
                "method": "default_assumed(low_confidence)", "probabilities": detail}
    return {"language": DEFAULT_LANGUAGE, "confidence": 0.0, "method": "default_assumed(no_asr)", "probabilities": {}}
