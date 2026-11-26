"""
modules/audio_emotion/predictor.py — Public interface for MODULE C (Urdu-aware speech analysis).

PIPELINE
  bytes -> decode (soundfile | ffmpeg) -> mono 16 kHz -> prepare (DC, band-pass, denoise, loudness)   [preprocessing]
        -> language detection (Whisper)                                                               [language]
        -> local Urdu probe first, then language SER / acoustic fallback when unavailable             [model]
        -> Urdu layer: ASR (medium Whisper, multi-pass) -> Urdu text cleanup -> safety -> prosody
        -> Urdu GRAMMAR mental-state analysis                                                        [urdu_linguistic]
        -> fused `mental_state` (speech tone + wording + crisis)

Same public functions as before: predict, predict_bytes, predict_waveform, predict_windows(_from_waveform),
get_window_at_timestamp. Added: debug_predict_audio(). Failures are REPORTED (status skipped / language_not_supported /
failed) — a skipped clip is never turned into a fake "neutral success" as the old predict_bytes did.
"""
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .config import (AUDIO_MIN_WINDOW_SEC, AUDIO_WINDOW_SEC, AUDIO_WINDOW_STRIDE_SEC, DIAGNOSTIC_DISCLAIMER,
                     TARGET_SAMPLE_RATE)
from .language import resolve_language
from .model import _get_cached_model, classify_waveform, debug_neural, get_model, model_status
from .preprocessing import (AudioValidationError, decode_audio_bytes, describe_audio, load_audio_from_path,
                            prepare_waveform, slice_windows)
from .waveform_tone import classify_waveform_tone

logger = logging.getLogger("mindcare.audio_emotion.predictor")
_asr_installed = False
_urdu_probe_state = None
_urdu_probe_error = None
_urdu_probe_lock = threading.Lock()
_URDU_PROBE_PATH = Path(__file__).resolve().parents[3] / "models" / "audio" / "urdu_ser_probe.joblib"


def _install_urdu_asr() -> None:
    """Replace urdu.py's 'tiny' Whisper with the Urdu engine so urdu.enrich_audio_result() (safety, sentiment,
    prosody, fusion) keeps working unchanged but now hears Urdu properly."""
    global _asr_installed
    if _asr_installed:
        return
    try:
        from . import urdu as _u
        from .urdu_asr import get_urdu_asr
        _u._asr = get_urdu_asr()
        _asr_installed = True
    except Exception as exc:
        logger.warning("Could not install the Urdu ASR engine into urdu.py: %s", exc)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_audio_clinical_indicators() -> dict:
    return {
        "vocal_monotony": 0.0,
        "psychomotor_speech_retardation": 0.0,
        "vocal_strain_arousal": 0.0,
        "articulatory_rigidity": 0.0,
        "evidence": [],
    }


def compute_audio_clinical_indicators(result: dict) -> dict:
    """Derive descriptive, non-diagnostic behavioral indicators from extracted audio features."""
    indicators = _empty_audio_clinical_indicators()
    if not isinstance(result, dict):
        return indicators

    tone = result.get("waveform_tone_analysis")
    prosody = result.get("prosody_features")
    tone = tone if isinstance(tone, dict) else {}
    prosody = prosody if isinstance(prosody, dict) else {}

    def numeric(*values):
        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                return number
        return None

    def probability(*names):
        maps = (
            result.get("probabilities"),
            (result.get("mental_state") or {}).get("probabilities")
            if isinstance(result.get("mental_state"), dict) else None,
            (result.get("emotion_fusion") or {}).get("probabilities")
            if isinstance(result.get("emotion_fusion"), dict) else None,
        )
        values = []
        for probs in maps:
            if isinstance(probs, dict):
                for name in names:
                    value = numeric(probs.get(name))
                    if value is not None:
                        values.append(float(np.clip(value, 0.0, 1.0)))
        return max(values) if values else None

    def bounded(value):
        return float(np.clip(value, 0.0, 1.0))

    pitch_std = numeric(prosody.get("f0_std_hz"), tone.get("pitch_std_hz"))
    dynamic_range = numeric(prosody.get("rms_dyn_db"), tone.get("dynamic_range_db"))
    monotony_parts = []
    if pitch_std is not None:
        monotony_parts.append(bounded(1.0 - pitch_std / 50.0))
        indicators["evidence"].append(f"Pitch variability: {pitch_std:.2f} Hz standard deviation.")
    if dynamic_range is not None:
        monotony_parts.append(bounded(1.0 - dynamic_range / 30.0))
        indicators["evidence"].append(f"Amplitude dynamic range: {dynamic_range:.2f} dB.")
    tone_cue = probability("neutral", "sad")
    if tone_cue is not None:
        monotony_parts.append(tone_cue)
        indicators["evidence"].append(f"Neutral/sad tone probability: {tone_cue:.2f}.")
    if monotony_parts:
        indicators["vocal_monotony"] = round(max(monotony_parts), 4)

    speech_rate = numeric(prosody.get("speech_rate_wps"), result.get("speech_rate_wps"))
    pause_ratio = numeric(prosody.get("pause_ratio"), tone.get("pause_ratio"), result.get("pause_ratio"))
    pause_duration = numeric(prosody.get("pause_mean_sec"), result.get("pause_mean_sec"))
    retardation_parts = []
    if speech_rate is not None:
        retardation_parts.append(bounded(1.0 - speech_rate / 4.0))
        indicators["evidence"].append(f"Speech rate: {speech_rate:.2f} words per second.")
    if pause_ratio is not None:
        retardation_parts.append(bounded(pause_ratio))
        indicators["evidence"].append(f"Pause ratio: {pause_ratio:.2f}.")
    if pause_duration is not None:
        retardation_parts.append(bounded(pause_duration / 2.0))
        indicators["evidence"].append(f"Mean pause duration: {pause_duration:.2f} seconds.")
    if retardation_parts:
        indicators["psychomotor_speech_retardation"] = round(float(np.mean(retardation_parts)), 4)

    jitter = numeric(prosody.get("f0_jitter"), tone.get("f0_jitter"))
    pitch_slope = numeric(prosody.get("f0_slope_hz_s"), tone.get("f0_slope_hz_s"))
    jitter_score = None
    if jitter is not None:
        jitter_score = bounded(jitter / 0.1)
        indicators["evidence"].append(f"Pitch jitter: {jitter:.4f}.")
    pitch_slope_score = None
    if pitch_slope is not None:
        pitch_slope_score = bounded(abs(pitch_slope) / 350.0)
        indicators["evidence"].append(f"Pitch slope: {pitch_slope:.2f} Hz/s.")
    arousal_cue = probability("anxious", "angry")
    if arousal_cue is not None:
        indicators["evidence"].append(f"Anxious/angry tone probability: {arousal_cue:.2f}.")
    if any(value is not None for value in (jitter_score, pitch_slope_score, arousal_cue)):
        indicators["vocal_strain_arousal"] = round(
            0.50 * (arousal_cue or 0.0)
            + 0.30 * (jitter_score or 0.0)
            + 0.20 * (pitch_slope_score or 0.0),
            4,
        )

    mfcc_std = [numeric(prosody.get(f"mfcc{i}_std")) for i in range(13)]
    mfcc_std = np.asarray([value for value in mfcc_std if value is not None], dtype=np.float64)
    if mfcc_std.size == 13 and np.any(np.abs(mfcc_std) > 1e-12):
        variance = float(np.var(mfcc_std))
        indicators["articulatory_rigidity"] = round(bounded(1.0 / (1.0 + variance)), 4)
        indicators["evidence"].append(f"Variance across MFCC standard deviations: {variance:.4f}.")

    return indicators


def _error_payload(message: str) -> dict:
    return {
        "status": "failed",
        "error": message,
        "clinical_indicators": _empty_audio_clinical_indicators(),
    }


def _load_urdu_probe():
    global _urdu_probe_state, _urdu_probe_error
    if _urdu_probe_state is not None:
        return _urdu_probe_state
    if _urdu_probe_error is not None or not _URDU_PROBE_PATH.is_file():
        return None
    with _urdu_probe_lock:
        if _urdu_probe_state is not None:
            return _urdu_probe_state
        if _urdu_probe_error is not None or not _URDU_PROBE_PATH.is_file():
            return None
        try:
            import joblib
            from .train_urdu_ser import load_backbone

            payload = joblib.load(_URDU_PROBE_PATH)
            backbone_dir = Path(payload.get("backbone_dir", "./models/audio"))
            if not backbone_dir.is_absolute():
                backbone_dir = Path(__file__).resolve().parents[3] / backbone_dir
            backbone = load_backbone(backbone_dir, device="cpu")
            _urdu_probe_state = {**payload, "backbone": backbone}
            logger.info("Loaded local Urdu SER probe from %s", _URDU_PROBE_PATH)
        except Exception as exc:
            _urdu_probe_error = str(exc)
            logger.warning("Local Urdu SER probe failed to load: %s", exc)
    return _urdu_probe_state


def _map_urdu_probe_probabilities(labels, values, temperature: float) -> dict:
    if temperature <= 0:
        raise ValueError("Urdu SER probability temperature must be positive.")
    scaled = np.asarray(values, dtype=np.float64)
    if temperature != 1.0:
        log_probabilities = np.log(np.clip(scaled, 1e-12, 1.0)) / temperature
        log_probabilities -= np.max(log_probabilities)
        scaled = np.exp(log_probabilities)
    probabilities = {label: 0.0 for label in ("angry", "happy", "neutral", "sad")}
    for label, probability in zip(labels, scaled):
        if str(label) in probabilities:
            probabilities[str(label)] = float(probability)
    total = sum(probabilities.values())
    if total <= 0:
        raise ValueError("Urdu SER probe returned no probabilities for supported emotion labels.")
    return {label: round(value / total, 6) for label, value in probabilities.items()}


def _classify_with_urdu_probe(tone_waveform: np.ndarray):
    state = _load_urdu_probe()
    if state is None:
        return None
    try:
        from .train_urdu_ser import extract_features

        with _urdu_probe_lock:
            features = extract_features(tone_waveform, state["backbone"]).reshape(1, -1)
        scaled = state["scaler"].transform(features)
        predicted = np.asarray(state["classifier"].predict_proba(scaled)[0], dtype=np.float64)
        temperature = float(state.get("temperature", 1.0))
        probabilities = _map_urdu_probe_probabilities(
             state.get("labels", ("angry", "happy", "neutral", "sad")), predicted, temperature
        )
        dominant = max(probabilities, key=probabilities.get)
        dsp = classify_waveform_tone(tone_waveform, sr=TARGET_SAMPLE_RATE)
        return {
            "status": "ok",
            "dominant_emotion": dominant,
            "confidence": probabilities[dominant],
            "probabilities": probabilities,
            "neural_probabilities": probabilities,
            "backend_used": "wav2vec2_urdu_probe",
            "waveform_tone_analysis": dsp["waveform_tone_analysis"],
            "tone_explanation": dsp["tone_explanation"],
            "language": "urdu",
        }
    except Exception as exc:
        logger.warning("Local Urdu SER probe inference failed: %s", exc)
        return None


def _classify_with_cached_fallback(waveform: np.ndarray, language: str, tone_waveform: np.ndarray) -> dict:
    if language.strip().lower() in ("urdu", "ur"):
        probe_result = _classify_with_urdu_probe(tone_waveform)
        if probe_result is not None:
            return probe_result
    result = classify_waveform(waveform, language=language, tone_waveform=tone_waveform)
    if result["status"] != "language_not_supported" or language == "english":
        return result
    logger.info("No local SER checkpoint for %s; falling back to cached English SER or acoustic prosody.", language)
    _get_cached_model("english")
    return classify_waveform(waveform, language="english", tone_waveform=tone_waveform)


def _core(wave16k: np.ndarray, language: Optional[str], meta: Optional[dict] = None, debug: bool = False) -> dict:
    prep = prepare_waveform(wave16k)
    q = prep.quality
    base = {"duration_seconds": round(len(wave16k) / TARGET_SAMPLE_RATE, 3), "audio_quality": q.quality_label,
            "preprocessing": prep.steps, "input_meta": meta or {}, "disclaimer": DIAGNOSTIC_DISCLAIMER,
            "audio_disclaimer": DIAGNOSTIC_DISCLAIMER, "is_diagnosis": False, "timestamp": _utc()}
    if debug:
        describe_audio(wave16k, meta or {}, prep)
    if not q.is_acceptable:
        result = {**base, "status": "skipped", "reason": q.quality_label, "emotion": None,
                  "dominant_emotion": None, "confidence": 0.0, "probabilities": {},
                  "rms": round(q.rms, 5), "clipping_ratio": round(q.clipping_ratio, 4)}
        result["clinical_indicators"] = compute_audio_clinical_indicators(result)
        return result
    lang = resolve_language(prep.proc, language)
    if debug:
        print(f"language          : {lang}")
    cls = _classify_with_cached_fallback(prep.proc, lang["language"], prep.raw)
    if debug and get_model(lang["language"]):
        debug_neural(prep.proc, lang["language"])
    if cls["status"] != "ok":
        result = {**base, "status": cls["status"], "reason": cls.get("message"), "language_detection": lang,
                  "emotion": None, "dominant_emotion": None, "confidence": 0.0, "probabilities": {},
                  "waveform_tone_analysis": cls.get("waveform_tone_analysis", {}),
                  "tone_explanation": cls.get("tone_explanation", "")}
        result["clinical_indicators"] = (
            _empty_audio_clinical_indicators()
            if cls["status"] in ("error", "failed")
            else compute_audio_clinical_indicators(result)
        )
        return result
    dom = cls["dominant_emotion"]
    result = {**base, "status": "success", "language_detection": lang, "language": lang["language"],
              "primary_tone": dom.upper(), "dominant_emotion": dom, "emotion": dom, "confidence": cls["confidence"],
              "probabilities": cls["probabilities"], "emotion_distribution": cls["probabilities"],
              "backend_used": cls["backend_used"], "model": cls["backend_used"],
              "waveform_tone_analysis": cls["waveform_tone_analysis"], "tone_explanation": cls["tone_explanation"],
              "quality": q.quality_label, "_raw": prep.raw}
    result["clinical_indicators"] = compute_audio_clinical_indicators(result)
    return result


def predict_waveform(waveform: np.ndarray, sr: int = TARGET_SAMPLE_RATE, language: Optional[str] = None) -> dict:
    try:
        if sr != TARGET_SAMPLE_RATE:
            import librosa
            waveform = librosa.resample(waveform.astype(np.float32), orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
        res = _core(waveform, language)
        res.pop("_raw", None)
        return res
    except Exception as exc:
        logger.exception("predict_waveform failed")
        return _error_payload(f"Unexpected audio waveform processing error: {exc}")


def predict(audio_path: str, language: Optional[str] = None) -> dict:
    try:
        wave, sr, dur = load_audio_from_path(audio_path)
        res = predict_waveform(wave, sr, language)
        res["duration_seconds"] = round(dur, 3)
        return res
    except AudioValidationError as exc:
        return _error_payload(str(exc))
    except Exception as exc:
        logger.exception("predict failed")
        return _error_payload(f"Unexpected audio file processing error: {exc}")


# ── mental-state fusion ───────────────────────────────────────────────────────
_TONE_TO_STATE = {"happy": "happy", "neutral": "normal", "sad": "sad", "angry": "angry"}
_STATES = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]


def _fuse_mental_state(base: dict, ling: Optional[dict]) -> dict:
    """Combine vocal tone (4-class SER) with wording/grammar (6-state). Crisis always wins."""
    if ling and ling.get("crisis"):
        return {"state": "crisis", "confidence": 0.96, "urgent": True, "sources": {"language": "crisis phrase"},
                "explanation": ling.get("explanation", [])}
    tone_p = {s: 0.0 for s in _STATES}
    for k, v in (base.get("probabilities") or {}).items():
        tone_p[_TONE_TO_STATE.get(k, "normal")] += float(v)
    use_lang = bool(ling) and ling.get("reliability") in ("low", "moderate")
    lang_p = {s: 0.0 for s in _STATES}
    if use_lang:
        sc = ling["mental_state"]["scores"]
        for s in ("sad", "anxious", "angry", "frustrated", "happy"):
            lang_p[s] = float(sc.get(s, 0.0))
        lang_p["normal"] = max(0.0, 1.0 - max(sc.values(), default=0.0))
        z = sum(lang_p.values()) or 1.0
        lang_p = {k: v / z for k, v in lang_p.items()}
    has_tone = bool(base.get("probabilities"))
    w_l, w_t = (0.6, 0.4) if (use_lang and has_tone) else ((1.0, 0.0) if use_lang else (0.0, 1.0))
    comb = {s: w_l * lang_p[s] + w_t * tone_p[s] for s in _STATES}
    top = max(comb, key=comb.get)
    return {"state": top, "confidence": round(comb[top], 3), "urgent": False,
            "probabilities": {k: round(v, 3) for k, v in comb.items()},
            "sources": {"speech_tone": base.get("dominant_emotion") if has_tone else None,
                        "urdu_wording": ling["mental_state"]["label"] if use_lang else None,
                        "weights": {"wording": w_l, "tone": w_t}},
            "agreement": bool(has_tone and use_lang and _TONE_TO_STATE.get(base.get("dominant_emotion"), "normal") == ling["mental_state"]["label"]),
            "explanation": (ling or {}).get("explanation", [])}


def predict_bytes(raw_bytes: bytes, filename_hint: str = "audio.wav", language: Optional[str] = None, debug: bool = False) -> dict:
    """Full analysis of an uploaded / browser-recorded clip. See module docstring for the pipeline."""
    try:
        wave, meta = decode_audio_bytes(raw_bytes, filename_hint)
        res = _core(wave, language, meta, debug)
        raw = res.pop("_raw", None)
        lang = (res.get("language_detection") or {}).get("language")
        base = {**res, "duration": res.get("duration_seconds"), "waveform_analysis": res.get("waveform_tone_analysis", {})}
        if res["status"] == "skipped" or lang != "urdu":
            base["clinical_indicators"] = compute_audio_clinical_indicators(base)
            return base                                       # no Urdu layer for silent / other-language clips
        # ── Urdu layer ───────────────────────────────────────────────────────
        _install_urdu_asr()
        if raw is None:
            base["clinical_indicators"] = compute_audio_clinical_indicators(base)
            return base
        try:
            from .urdu import enrich_audio_result
            base.update(enrich_audio_result(raw, TARGET_SAMPLE_RATE, existing=base))
        except Exception as exc:
            logger.warning("Urdu enrichment failed: %s", exc)
            base["urdu_layer_error"] = str(exc)
            try:                                              # minimal fallback: transcribe directly
                from .urdu_asr import get_urdu_asr
                t = get_urdu_asr().transcribe(raw, TARGET_SAMPLE_RATE)
                base.update({"transcript": t, "captured_text": t.get("text", "")})
            except Exception as exc2:
                base["transcript"] = {"available": False, "text": "", "error": str(exc2)}
                base["captured_text"] = ""
        text = base.get("captured_text") or (base.get("transcript") or {}).get("text", "")
        from .urdu_linguistic import analyze_urdu_linguistic_state
        ling = analyze_urdu_linguistic_state(text) if text else None
        base["urdu_linguistic"] = ling
        ms = _fuse_mental_state(base, ling)
        base["mental_state"] = ms
        # crisis override (kept from the previous implementation): never hide self-harm language
        urgent = bool(ms.get("urgent") or base.get("safety_hit") or (base.get("urdu_sentiment") or {}).get("urgent"))
        if urgent:
            try:
                from .urdu import SAFETY_NOTICE
            except Exception:
                SAFETY_NOTICE = ("If you may harm yourself, contact a crisis line now (Pakistan: 0311-7786264) or "
                                 "your nearest emergency service.")
            base.update({"is_crisis": True, "urgent": True, "safety_hit": True, "emotion": "crisis",
                         "dominant_emotion": "crisis", "primary_tone": "CRISIS / DISTRESS",
                         "confidence": max(float(base.get("confidence", 0.0)), 0.96),
                         "safety_notice": base.get("safety_notice") or SAFETY_NOTICE,
                         "tone_explanation": "CRITICAL: the speech contains self-harm / suicidal wording."})
            base["mental_state"] = {**ms, "state": "crisis", "urgent": True}
        else:
            base["is_crisis"] = base["urgent"] = False
            if base["mental_state"]["state"] not in ("normal",) and base.get("dominant_emotion") == "neutral" \
                    and ling and ling.get("reliability") in ("low", "moderate"):
                base["vocal_tone"] = "neutral"                # flat voice, but the WORDS express emotion
                base["emotion_from_words"] = base["mental_state"]["state"]
        base["transcript_quality"] = {k: (base.get("transcript") or {}).get(k)
                                      for k in ("asr_confidence", "low_confidence", "winning_pass", "model", "backend")}
        base["clinical_indicators"] = compute_audio_clinical_indicators(base)
        return base
    except AudioValidationError as exc:
        return _error_payload(str(exc))
    except Exception as exc:
        logger.exception("predict_bytes failed")
        return _error_payload(f"Unexpected audio processing error: {exc}")


def predict_windows_from_waveform(waveform: np.ndarray, sr: int, window_sec: float = AUDIO_WINDOW_SEC,
                                  stride_sec: float = AUDIO_WINDOW_STRIDE_SEC,
                                  min_window_sec: float = AUDIO_MIN_WINDOW_SEC, language: Optional[str] = None) -> dict:
    try:
        if sr != TARGET_SAMPLE_RATE:
            import librosa
            waveform = librosa.resample(waveform.astype(np.float32), orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
            sr = TARGET_SAMPLE_RATE
        windows = slice_windows(waveform, sr, window_sec, stride_sec, min_window_sec)
        if not windows:
            return _error_payload("Audio too short to form any analysis window.")
        lang = language or resolve_language(prepare_waveform(waveform).proc)["language"]    # detect ONCE for the whole clip
        out = []
        for (s, e, sub) in windows:
            r = predict_waveform(sub, sr, language=lang)
            r.update({"start_sec": round(s, 2), "end_sec": round(e, 2)})
            out.append(r)
        return {"status": "success", "language": lang, "duration_seconds": round(len(waveform) / sr, 3),
                "windows": out}
    except Exception as exc:
        logger.exception("predict_windows_from_waveform failed")
        return _error_payload(f"Unexpected audio window processing error: {exc}")


def predict_windows(audio_path: str, window_sec: float = AUDIO_WINDOW_SEC, stride_sec: float = AUDIO_WINDOW_STRIDE_SEC,
                    min_window_sec: float = AUDIO_MIN_WINDOW_SEC, language: Optional[str] = None) -> dict:
    try:
        wave, sr, _ = load_audio_from_path(audio_path)
        return predict_windows_from_waveform(wave, sr, window_sec, stride_sec, min_window_sec, language)
    except AudioValidationError as exc:
        return _error_payload(str(exc))
    except Exception as exc:
        logger.exception("predict_windows failed")
        return _error_payload(f"Unexpected audio window processing error: {exc}")


def get_window_at_timestamp(waveform: np.ndarray, sr: int, center_sec: float, window_sec: float = AUDIO_WINDOW_SEC,
                            language: Optional[str] = None) -> dict:
    try:
        total = len(waveform) / sr
        s, e = max(0.0, center_sec - window_sec / 2), min(total, center_sec + window_sec / 2)
        sub = waveform[int(s * sr): int(e * sr)]
        if sub.size < int(AUDIO_MIN_WINDOW_SEC * sr):
            return {"status": "skipped", "reason": "window_too_short_at_clip_boundary",
                    "start_sec": round(s, 2), "end_sec": round(e, 2),
                    "clinical_indicators": compute_audio_clinical_indicators({})}
        r = predict_waveform(sub, sr, language)
        r.update({"start_sec": round(s, 2), "end_sec": round(e, 2)})
        return r
    except Exception as exc:
        logger.exception("get_window_at_timestamp failed")
        return _error_payload(f"Unexpected audio window processing error: {exc}")


def debug_predict_audio(source: Union[str, bytes], filename_hint: str = "audio.wav", language: Optional[str] = None) -> dict:
    """Prints duration, original sample rate/channels, MFCC shape, language, logits and softmax; returns the result."""
    raw = open(source, "rb").read() if isinstance(source, str) else source
    hint = source if isinstance(source, str) else filename_hint
    res = predict_bytes(raw, hint, language=language, debug=True)
    print("=" * 78 + "\nAUDIO DEBUG — result\n" + "=" * 78)
    for k in ("status", "reason", "language", "emotion", "confidence", "probabilities", "captured_text", "mental_state"):
        if k in res:
            print(f"{k:16s}: {res[k]}")
    print("models:", model_status())
    return res


__all__ = ["predict", "predict_bytes", "predict_waveform", "predict_windows", "predict_windows_from_waveform",
           "get_window_at_timestamp", "debug_predict_audio", "compute_audio_clinical_indicators", "AudioValidationError"]
