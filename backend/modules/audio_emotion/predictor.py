"""
This module reads a voice recording and reports speech and sound patterns.
It also keeps the existing prediction responses for the Flask routes.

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

from ..fusion.calibration import temperature_scale_probabilities
from .config import (ASR_MIN_CONFIDENCE, AUDIO_MIN_WINDOW_SEC, AUDIO_WINDOW_SEC, AUDIO_WINDOW_STRIDE_SEC,
                     DIAGNOSTIC_DISCLAIMER, ENGLISH_SER_LOCAL_DIR, TARGET_SAMPLE_RATE, URDU_SER_PROBE_PATH)
from .language import resolve_language
from .model import (_get_cached_model, classify_waveform, debug_neural, get_model, mindcare_ser_ready, model_status)
from .preprocessing import (AudioValidationError, decode_audio_bytes, describe_audio, load_audio_from_path,
                            prepare_waveform, slice_windows)
from .prosody import (extract_temporal_prosody, extract_utterance_prosody, get_baseline, z_scores_from_features,
                      zscore)
from .waveform_tone import classify_waveform_tone

logger = logging.getLogger("mindcare.audio_emotion.predictor")
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

_asr_installed = False
_urdu_probe_state = None
_urdu_probe_error = None
_urdu_probe_lock = threading.Lock()
_URDU_PROBE_PATH = URDU_SER_PROBE_PATH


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


_PITCH_FMIN_HZ, _PITCH_FMAX_HZ = 65.0, 500.0


def _speaker_relative_pitch(wave: np.ndarray, sr: int = TARGET_SAMPLE_RATE, max_sec: float = 30.0) -> Optional[dict]:
    """Pitch variability in speaker-relative semitones: 12*log2(f0 / median_f0).

    Absolute Hz spread scales with the speaker (a high female voice has a larger Hz std than a
    deep male voice for the SAME expressiveness); semitones relative to the speaker's own median
    do not. Independent of the saved probe scaler (no feature-dimension change). Returns None when
    there is too little voiced speech, in which case callers fall back to the legacy Hz logic.
    """
    try:
        import librosa
        y = np.nan_to_num(np.asarray(wave, dtype=np.float32))[: int(sr * max_sec)]
        if y.size < int(0.5 * sr):
            return None
        frame, hop = 2048, 256
        f0 = librosa.yin(y, fmin=_PITCH_FMIN_HZ, fmax=_PITCH_FMAX_HZ, sr=sr, frame_length=frame, hop_length=hop)
        rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        voiced = (
            np.isfinite(f0)
            & (rms > 0.5 * np.median(rms))                       # energy gate (YIN has no voicing flag)
            & (f0 > _PITCH_FMIN_HZ * 1.02) & (f0 < _PITCH_FMAX_HZ * 0.98)   # drop search-bound artefacts
        )
        v = f0[voiced]
        if v.size < 10:
            return None
        median_f0 = float(np.median(v))
        semitones = 12.0 * np.log2(v / median_f0)
        return {
            "median_f0_hz": round(median_f0, 2),
            "f0_std_semitones": round(float(np.std(semitones)), 4),
            "f0_range_semitones": round(float(np.percentile(semitones, 95) - np.percentile(semitones, 5)), 4),
            "voiced_frames": int(v.size),
        }
    except Exception as exc:
        logger.info("Speaker-relative pitch skipped: %s", exc)
        return None


def _flat_from_z(z: float) -> float:
    """Low z (flat / slow vs the Urdu-PK baseline) -> high score. z = -1 SD scores 0.5; the baseline mean scores ~0.17."""
    return float(1.0 / (1.0 + np.exp(1.6 * (z + 1.0))))


def _high_from_z(z: float) -> float:
    """High z (long / frequent vs the Urdu-PK baseline) -> high score. z = +1 SD scores 0.5; the baseline mean scores ~0.17."""
    return float(1.0 / (1.0 + np.exp(-1.6 * (z - 1.0))))


def _empty_audio_clinical_indicators() -> dict:
    return {
        "vocal_monotony": 0.0,
        "psychomotor_speech_retardation": 0.0,
        "vocal_strain_arousal": 0.0,
        "articulatory_rigidity": 0.0,
        "evidence": [],
    }


def compute_audio_clinical_indicators(result: dict) -> dict:
    """Describe voice patterns such as pitch changes, pauses, and speaking pace.
    These observations are not a medical diagnosis or a measure of personal risk.
    """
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

    pitch_var = result.get("pitch_variability")
    pitch_var = pitch_var if isinstance(pitch_var, dict) else {}
    pitch_std_st = numeric(pitch_var.get("f0_std_semitones"), prosody.get("f0_std_st"))
    pitch_std = numeric(prosody.get("f0_std_hz"), tone.get("pitch_std_hz"))
    dynamic_range = numeric(prosody.get("rms_dyn_db"), tone.get("dynamic_range_db"))

    # Pakistani-Urdu baseline: z-score the prosody so natural Urdu pitch variance / rhythm is not judged against
    # Western norms. Applied to every clip unless it is explicitly English.
    use_pk = str(result.get("language") or "").strip().lower() not in ("english", "en")
    z: dict = {}
    if use_pk:
        normalized = result.get("prosody_normalized") if isinstance(result.get("prosody_normalized"), dict) else {}
        z = {**z_scores_from_features(prosody), **(normalized.get("z") or {})}
        if "pitch_std_semitones" not in z and pitch_std_st is not None:
            z_pitch_value = zscore("pitch_std_semitones", pitch_std_st)
            if z_pitch_value is not None:
                z["pitch_std_semitones"] = z_pitch_value
        if z:
            indicators["evidence"].append(
                "Scored against an Urdu (Pakistan) speech baseline"
                + (" (provisional placeholder values)." if get_baseline().get("provisional") else "."))

    monotony_parts = []
    if "pitch_std_semitones" in z and pitch_std_st is not None:
        monotony_parts.append(_flat_from_z(z["pitch_std_semitones"]))
        indicators["evidence"].append(
            f"Pitch variability: {pitch_std_st:.2f} semitones (z = {z['pitch_std_semitones']:+.2f} vs Urdu baseline).")
    elif pitch_std_st is not None:
        # Speaker-relative: ~4 semitones of spread or more reads as fully expressive, 0 as flat.
        monotony_parts.append(bounded(1.0 - pitch_std_st / 4.0))
        indicators["evidence"].append(
            f"Pitch variability: {pitch_std_st:.2f} semitones standard deviation (speaker-relative).")
    elif pitch_std is not None:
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
        retardation_parts.append(
            _flat_from_z(z["speech_rate_wps"]) if "speech_rate_wps" in z else bounded(1.0 - speech_rate / 4.0))
        indicators["evidence"].append(f"Speech rate: {speech_rate:.2f} words per second.")
    if pause_ratio is not None:
        retardation_parts.append(
            _high_from_z(z["pause_ratio"]) if "pause_ratio" in z else bounded(pause_ratio))
        indicators["evidence"].append(f"Pause ratio: {pause_ratio:.2f}.")
    if pause_duration is not None:
        retardation_parts.append(
            _high_from_z(z["mean_pause_sec"]) if "mean_pause_sec" in z else bounded(pause_duration / 2.0))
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

    # Alias requested by the report layer (same value as psychomotor_speech_retardation).
    indicators["psychomotor_retardation"] = indicators["psychomotor_speech_retardation"]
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
    if _urdu_probe_error is not None or not is_nonempty_file(_URDU_PROBE_PATH):
        return None
    with _urdu_probe_lock:
        if _urdu_probe_state is not None:
            return _urdu_probe_state
        if _urdu_probe_error is not None or not is_nonempty_file(_URDU_PROBE_PATH):
            return None
        try:
            import joblib
            from .train_urdu_ser import load_backbone

            payload = joblib.load(_URDU_PROBE_PATH)
            backbone_dir = Path(ENGLISH_SER_LOCAL_DIR).expanduser().resolve()
            has_backbone = is_nonempty_file(backbone_dir / "config.json") and (
                is_nonempty_file(backbone_dir / "model.safetensors")
                or is_nonempty_file(backbone_dir / "pytorch_model.bin")
            )
            legacy_backbone = payload.get("backbone_dir")
            if not has_backbone and legacy_backbone:
                legacy_backbone = Path(legacy_backbone).expanduser()
                if not legacy_backbone.is_absolute():
                    legacy_backbone = ModelPaths().legacy_models.parent / legacy_backbone
                if is_nonempty_file(legacy_backbone / "config.json") and (
                    is_nonempty_file(legacy_backbone / "model.safetensors")
                    or is_nonempty_file(legacy_backbone / "pytorch_model.bin")
                ):
                    backbone_dir = legacy_backbone.resolve()
                    logger.warning("Using probe-recorded legacy audio backbone at %s", backbone_dir)
            backbone = load_backbone(backbone_dir, device="cpu")
            _urdu_probe_state = {**payload, "backbone": backbone}
            logger.info("Loaded local Urdu SER probe from %s", _URDU_PROBE_PATH)
        except Exception as exc:
            _urdu_probe_error = str(exc)
            logger.warning("Local Urdu SER probe failed to load: %s", exc)
    return _urdu_probe_state


def _map_urdu_probe_probabilities(labels, values, temperature: float) -> dict:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Urdu SER probability temperature must be positive.")
    supported = {label: 0.0 for label in ("angry", "happy", "neutral", "sad")}
    for label, probability in zip(labels, values):
        if str(label) in supported:
            supported[str(label)] += float(probability)
    calibrated = temperature_scale_probabilities(supported, temperature)
    if calibrated is None:
        raise ValueError("Urdu SER probe returned no probabilities for supported emotion labels.")
    return {label: round(calibrated[label], 6) for label in supported}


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
    result = None
    if language.strip().lower() in ("urdu", "ur"):
        if mindcare_ser_ready():                      # fine-tuned MindCare 6-class model first (only if it loaded cleanly)
            result = classify_waveform(waveform, language="urdu", tone_waveform=tone_waveform)
            if result.get("status") == "ok":
                return result
        probe_result = _classify_with_urdu_probe(tone_waveform)
        if probe_result is not None:
            return probe_result
    if result is None:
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
            "audio_disclaimer": DIAGNOSTIC_DISCLAIMER, "is_diagnosis": False, "timestamp": _utc(),
            "audio_quality_metrics": {
                "voiced_speech_sec": round(q.voiced_speech_sec, 3),
                "voiced_speech_ratio": round(q.voiced_speech_ratio, 4),
                "snr_db": round(q.snr_db, 2),
            }}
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
    result["pitch_variability"] = _speaker_relative_pitch(prep.raw)
    result["prosody_normalized"] = extract_utterance_prosody(prep.raw, TARGET_SAMPLE_RATE)
    result["prosody_temporal"] = extract_temporal_prosody(prep.raw, TARGET_SAMPLE_RATE)      # None for clips < 12 s
    result["clinical_indicators"] = compute_audio_clinical_indicators(result)
    return result


def predict_waveform(waveform: np.ndarray, sr: int = TARGET_SAMPLE_RATE, language: Optional[str] = None) -> dict:
    """Analyze audio samples already loaded into memory and report voice patterns.
    The response keeps the established keys used by the app.
    """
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
_TONE_TO_STATE = {"happy": "happy", "neutral": "normal", "sad": "sad", "angry": "angry",
                  "anxious": "anxious", "surprise": "normal"}      # MindCare 6-class model adds anxious / surprise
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
    """Analyze an uploaded or recorded voice clip and return its existing result structure.
    Unreadable or unsupported audio is reported as unavailable, not labeled neutral.
    """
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
                confidence = t.get("asr_confidence")
                try:
                    low_confidence = t.get("low_confidence") is True or (
                        confidence is not None and float(confidence) < ASR_MIN_CONFIDENCE
                    )
                except (TypeError, ValueError):
                    low_confidence = t.get("low_confidence") is True
                base.update({
                    "transcript": t,
                    "captured_text": t.get("text", ""),
                    "semantic_text": "" if low_confidence else t.get("text", ""),
                    "semantic_fusion_excluded": bool(t.get("text") and low_confidence),
                })
            except Exception as exc2:
                base["transcript"] = {"available": False, "text": "", "error": str(exc2)}
                base["captured_text"] = ""
        text = base.get("semantic_text")
        if text is None:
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


# ══════════════════════════════════════════════════════════════════════════════
# XAI overlay: mel-spectrogram heatmap + voiced F0 curve + pause markers
# ══════════════════════════════════════════════════════════════════════════════
_HEATMAP_RENDER_DPI = 150   # 100 = literal 560x200 px PNG; 150 = same layout at 1.5x density (840x300)
_HEATMAP_PALETTE_COLORS = 64  # palette-quantise to keep the data: URI small (~80 KB); 0 disables


def render_audio_heatmap(
    wave: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    max_sec: float = 30.0,
    min_pause_sec: float = 0.35,
) -> Optional[str]:
    """
    Compact 560x200 px PNG, returned as ``data:image/png;base64,...`` (None on any failure).

    Layers: log-mel spectrogram (heatmap) + voiced F0 contour (cyan line, drawn on the same
    mel-scaled axis) + pause markers (amber bands for internal silences >= `min_pause_sec`).
    Uses matplotlib's Agg canvas directly (no pyplot global state -> safe under Flask threads).
    Descriptive visualisation only; it is not a clinical measurement.
    """
    try:
        import base64
        import io

        import librosa
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        y = np.nan_to_num(np.asarray(wave, dtype=np.float32)).reshape(-1)
        if sr != TARGET_SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
            sr = TARGET_SAMPLE_RATE
        y = y[: int(sr * max_sec)]
        if y.size < int(0.5 * sr):
            return None

        n_fft, hop, n_mels, fmax = 1024, 256, 64, 8000.0
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmax=fmax)
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=70.0)
        n_frames = mel_db.shape[1]
        times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
        duration = float(y.size) / sr

        # Frame energy -> speech/pause mask
        rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0][:n_frames]
        if rms.size < n_frames:
            rms = np.pad(rms, (0, n_frames - rms.size))
        speech = rms > max(0.10 * float(np.percentile(rms, 95)), 1e-5)

        # Voiced F0 (YIN + energy gate; unvoiced frames -> NaN)
        fmin_hz, fmax_hz = _PITCH_FMIN_HZ, _PITCH_FMAX_HZ
        f0 = librosa.yin(y, fmin=fmin_hz, fmax=fmax_hz, sr=sr, frame_length=2048, hop_length=hop)[:n_frames]
        if f0.size < n_frames:
            f0 = np.pad(f0, (0, n_frames - f0.size), constant_values=np.nan)
        voiced = (
            np.isfinite(f0) & speech
            & (f0 > fmin_hz * 1.02) & (f0 < fmax_hz * 0.98)
        )
        f0 = np.where(voiced, f0, np.nan)

        # Map Hz onto the mel-bin axis so the contour overlays the heatmap faithfully.
        mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=fmax)
        f0_bin = np.interp(f0, mel_freqs, np.arange(n_mels))
        f0_bin = np.where(np.isfinite(f0), f0_bin, np.nan)

        # Internal pauses: non-speech runs >= min_pause_sec between first and last speech frame.
        pauses = []
        idx = np.flatnonzero(speech)
        if idx.size:
            first, last = int(idx[0]), int(idx[-1])
            min_frames = max(1, int(round(min_pause_sec * sr / hop)))
            run_start = None
            for i in range(first, last + 1):
                if not speech[i]:
                    run_start = i if run_start is None else run_start
                elif run_start is not None:
                    if i - run_start >= min_frames:
                        pauses.append((times[run_start], times[i]))
                    run_start = None

        fig = Figure(figsize=(5.6, 2.0), dpi=100, facecolor="#0b1220")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0.095, 0.21, 0.895, 0.70], facecolor="#0b1220")
        ax.imshow(mel_db, origin="lower", aspect="auto", cmap="magma",
                  extent=[0.0, duration, 0, n_mels - 1], interpolation="bilinear")
        for start, end in pauses:
            ax.axvspan(start, end, ymin=0.0, ymax=1.0, color="#f59e0b", alpha=0.18, lw=0)
            ax.plot([start, start], [0, n_mels - 1], color="#f59e0b", lw=0.7, alpha=0.9)
            ax.plot([end, end], [0, n_mels - 1], color="#f59e0b", lw=0.7, alpha=0.9)
        ax.plot(times, f0_bin, color="#22d3ee", lw=1.5, solid_capstyle="round")

        tick_hz = [250, 500, 1000, 2000, 4000]
        ax.set_yticks([float(np.interp(h, mel_freqs, np.arange(n_mels))) for h in tick_hz])
        ax.set_yticklabels(["250", "500", "1k", "2k", "4k"], fontsize=6.5, color="#cbd5e1")
        ax.tick_params(axis="x", labelsize=6.5, colors="#cbd5e1", length=2)
        ax.tick_params(axis="y", length=2, colors="#cbd5e1")
        ax.set_xlim(0.0, duration)
        ax.set_xlabel("time (s)", fontsize=6.5, color="#cbd5e1", labelpad=1)
        ax.set_ylabel("Hz (mel scale)", fontsize=6.5, color="#cbd5e1", labelpad=1)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        n_voiced = int(np.isfinite(f0).sum())
        ax.set_title(
            f"Mel spectrogram \u00b7 voiced F0 (cyan) \u00b7 {len(pauses)} pause{'s' if len(pauses) != 1 else ''} (amber)"
            + ("" if n_voiced >= 10 else " \u00b7 little voiced speech"),
            fontsize=7, color="#e2e8f0", loc="left", pad=3)

        buf = io.BytesIO()
        # Laid out at 560x200 CSS px (5.6x2.0 in @ 100 dpi); rasterised at 1.5x so it prints crisply.
        fig.savefig(buf, format="png", dpi=_HEATMAP_RENDER_DPI, facecolor=fig.get_facecolor())
        png_bytes = buf.getvalue()
        if _HEATMAP_PALETTE_COLORS:
            try:
                from PIL import Image
                quantised = Image.open(io.BytesIO(png_bytes)).convert("RGB").quantize(
                    colors=_HEATMAP_PALETTE_COLORS, method=Image.Quantize.MEDIANCUT,
                    dither=Image.Dither.NONE)
                small = io.BytesIO()
                quantised.save(small, format="PNG", optimize=True)
                png_bytes = small.getvalue()
            except Exception as exc:          # keep the unquantised PNG
                logger.debug("Heatmap palette quantisation skipped: %s", exc)
        return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    except Exception as exc:
        logger.info("Audio heatmap skipped: %s", exc)
        return None
