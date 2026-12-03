"""
modules/audio_emotion/prosody.py — utterance-normalised prosody + acoustic features with an Urdu (Pakistan) baseline.

Computed DIRECTLY on 16 kHz mono audio (no dependency on inference.py, no model downloads):

  f0_mean_hz            mean voiced F0 (informational: absolute pitch is speaker/sex dependent, so it gets no z-score)
  pitch_std_semitones   std of 12*log2(f0 / utterance-median f0)  -> speaker-relative, utterance-normalised
  pitch_slope_hz_s      linear F0 trend (Hz per second)
  jitter                mean |frame-to-frame F0 change| / mean F0 over consecutive voiced frames
  speech_rate_wps       words per second (needs a transcript word count; else None)
  pause_ratio           fraction of the utterance that is silence
  mean_pause_sec        mean length of internal pauses (> 0.15 s)
  dynamic_range_db      p95-p5 of frame loudness over non-silent frames (amplitude is first normalised per utterance)
  mfcc (20)             raw coefficient means AND per-utterance CMVN dynamics (channel / speaker offset removed)

Z-SCORES use a Pakistani-Urdu conversational-speech baseline, so natural Urdu pitch movement and rhythm are not judged
against Western norms. !! The shipped baseline numbers are PROVISIONAL PLACEHOLDERS, not measured Pakistani corpus
statistics. Replace them with values measured on your own Urdu recordings by placing a JSON file at
model_files/audio/prosody_baseline_urdu_pk.json (or point MINDCARE_PROSODY_BASELINE at one):
    {"name": "urdu_pk_measured", "stats": {"pitch_std_semitones": {"mean": 3.4, "sd": 1.1}, ...}}
Results carry `baseline_provisional` so the UI / reports can say so.

Descriptive features for screening support only — not a diagnosis.
"""
import json
import logging
import math
import os
import threading
from typing import Dict, Optional

import numpy as np

from .config import TARGET_SAMPLE_RATE
try:
    from backend.model_paths import ModelPaths
except ModuleNotFoundError:
    from model_paths import ModelPaths

logger = logging.getLogger("mindcare.audio_emotion.prosody")

N_MFCC = 20
_HOP, _N_FFT, _YIN_FRAME = 256, 1024, 2048
_F0_MIN, _F0_MAX = 65.0, 500.0

_DEFAULT_BASELINE = {
    "name": "urdu_pk_provisional",
    "provisional": True,
    "stats": {                                           # feature: (mean, sd) — PLACEHOLDERS, see module docstring
        "pitch_std_semitones": (3.3, 1.3),
        "pitch_slope_hz_s": (0.0, 20.0),
        "jitter": (0.030, 0.015),
        "speech_rate_wps": (2.4, 0.7),
        "pause_ratio": (0.30, 0.12),
        "mean_pause_sec": (0.45, 0.20),
        "dynamic_range_db": (16.0, 5.0),
    },
}
_BASELINE_FILE = os.fspath(ModelPaths().audio_prosody_baseline)

# Relative weight of each z-score in the arousal composite (used by the emotion tie-breaker). Sign: +z = more aroused.
_AROUSAL_WEIGHTS = {"pitch_std_semitones": 0.30, "speech_rate_wps": 0.25, "pause_ratio": -0.20,
                    "dynamic_range_db": 0.15, "jitter": 0.10}

# acoustic-feature-dict names (inference.ACOUSTIC_FEATURE_NAMES) -> names used here.
# NOTE: inference's `rms_dyn_db` is deliberately NOT aliased: it is measured over ALL frames (silence included), whereas
# `dynamic_range_db` here is measured over non-silent frames, so the two must not share one baseline.
_FEATURE_ALIASES = {
    "f0_std_st": "pitch_std_semitones", "f0_slope_hz_s": "pitch_slope_hz_s", "f0_jitter": "jitter",
    "speech_rate_wps": "speech_rate_wps", "pause_ratio": "pause_ratio", "pause_mean_sec": "mean_pause_sec",
}

_baseline_cache: Optional[dict] = None
_baseline_lock = threading.Lock()


def get_baseline() -> dict:
    """Urdu-PK baseline: JSON override if present, else the provisional defaults."""
    global _baseline_cache
    if _baseline_cache is not None:
        return _baseline_cache
    with _baseline_lock:
        if _baseline_cache is not None:
            return _baseline_cache
        path = os.environ.get("MINDCARE_PROSODY_BASELINE") or _BASELINE_FILE
        baseline = {"name": _DEFAULT_BASELINE["name"], "provisional": True,
                    "stats": dict(_DEFAULT_BASELINE["stats"])}
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                stats = {}
                for key, value in (data.get("stats") or {}).items():
                    if isinstance(value, dict):
                        mean, sd = float(value["mean"]), float(value["sd"])
                    else:
                        mean, sd = float(value[0]), float(value[1])
                    if sd > 0 and math.isfinite(mean) and math.isfinite(sd):
                        stats[key] = (mean, sd)
                if stats:
                    baseline = {"name": str(data.get("name", "urdu_pk_custom")), "provisional": False,
                                "stats": {**baseline["stats"], **stats}}
                    logger.info("Loaded Urdu prosody baseline '%s' from %s", baseline["name"], path)
            except Exception as exc:
                logger.warning("Prosody baseline file %s unusable (%s); using provisional defaults.", path, exc)
        _baseline_cache = baseline
        return baseline


def zscore(feature: str, value, baseline: Optional[dict] = None) -> Optional[float]:
    stats = (baseline or get_baseline())["stats"].get(feature)
    if stats is None or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return float(np.clip((v - stats[0]) / stats[1], -4.0, 4.0))


def z_scores_from_features(features: Optional[dict], baseline: Optional[dict] = None) -> Dict[str, float]:
    """z-scores from an acoustic feature dict (inference.extract_acoustic_features names, or this module's names)."""
    if not isinstance(features, dict):
        return {}
    out: Dict[str, float] = {}
    for src, dst in list(_FEATURE_ALIASES.items()) + [(k, k) for k in _DEFAULT_BASELINE["stats"]]:
        if src in features:
            z = zscore(dst, features.get(src), baseline)
            if z is not None:
                out[dst] = round(z, 3)
    return out


def arousal_from_z(z: Dict[str, float]) -> Optional[float]:
    """Weighted mean of the available arousal-related z-scores (None if fewer than two are available)."""
    num = den = 0.0
    n = 0
    for key, w in _AROUSAL_WEIGHTS.items():
        if key in z:
            num += w * z[key]
            den += abs(w)
            n += 1
    return round(num / den, 3) if n >= 2 and den > 0 else None


def _clean(value, digits=4):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def adaptive_pause_from_rms(frame_rms, hop: int, sr: int, min_pause_sec: float = 0.15) -> dict:
    """Noise-floor-adaptive pause statistics from a frame-RMS track (one shared definition for every audio path).

    A FIXED 'top_db below peak' rule cannot find silence when a steady background bed (room noise, music under a talking
    head) sits within ~20 dB of the speech, so pause_ratio collapses to ~0. Here the silence threshold is the larger of
    (peak - 35 dB) and (10th-percentile floor + 30 % of the floor->peak span). Pauses are runs >= `min_pause_sec`.
    Truly silent input (peak below -60 dBFS-ish) is reported as ratio 1.0.
    Returns {ratio, internal_sec (list), n_pauses, threshold_db}. Never raises."""
    try:
        rms = np.nan_to_num(np.asarray(frame_rms, dtype=np.float64)).reshape(-1)
        n = rms.size
        if n < 5:
            return {"ratio": 0.0, "internal_sec": [], "n_pauses": 0, "threshold_db": None}
        db = 20.0 * np.log10(rms + 1e-8)
        peak_db, floor_db = float(np.percentile(db, 95)), float(np.percentile(db, 10))
        if peak_db < -60.0:                                           # digital / near-digital silence
            return {"ratio": 1.0, "internal_sec": [], "n_pauses": 0, "threshold_db": round(peak_db, 1)}
        threshold_db = max(peak_db - 35.0, floor_db + 0.30 * (peak_db - floor_db))
        silent = db < threshold_db
        min_frames = max(1, int(round(min_pause_sec * sr / hop)))
        runs, start = [], None
        for i, flag in enumerate(silent):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, n))
        runs = [(a, b) for a, b in runs if b - a >= min_frames]
        return {
            "ratio": sum(b - a for a, b in runs) / n,
            "internal_sec": [(b - a) * hop / sr for a, b in runs if a > 0 and b < n],
            "n_pauses": len(runs),
            "threshold_db": round(threshold_db, 1),
        }
    except Exception as exc:
        logger.debug("adaptive pause estimation failed: %s", exc)
        return {"ratio": 0.0, "internal_sec": [], "n_pauses": 0, "threshold_db": None}


def extract_utterance_prosody(
    wave: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    word_count: Optional[float] = None,
    max_sec: float = 60.0,
) -> Optional[dict]:
    """Utterance-normalised prosody + z-scores vs the Urdu-PK baseline. Returns None if the audio is unusable. Never raises."""
    try:
        import librosa

        y = np.nan_to_num(np.asarray(wave, dtype=np.float32)).reshape(-1)
        if sr != TARGET_SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
            sr = TARGET_SAMPLE_RATE
        if y.size < int(0.5 * sr):
            return None
        y = y[: int(sr * max_sec)]
        y = y - float(np.mean(y))                                  # DC removal
        rms_all = float(np.sqrt(np.mean(y ** 2)))
        if rms_all < 1e-6:
            return None
        y = (y / rms_all * 0.1).astype(np.float32)                 # per-utterance amplitude normalisation
        total = y.size / sr

        # ── pitch (YIN + energy gate; speaker-relative semitones) ─────────────────────
        f0 = librosa.yin(y, fmin=_F0_MIN, fmax=_F0_MAX, sr=sr, frame_length=_YIN_FRAME, hop_length=_HOP)
        rms = librosa.feature.rms(y=y, frame_length=_YIN_FRAME, hop_length=_HOP)[0]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        voiced = (np.isfinite(f0) & (rms > 0.5 * np.median(rms))
                  & (f0 > _F0_MIN * 1.02) & (f0 < _F0_MAX * 0.98))
        idx = np.flatnonzero(voiced)
        v = f0[voiced]
        pitch = {"f0_mean_hz": None, "pitch_std_semitones": None, "pitch_slope_hz_s": None, "jitter": None}
        if v.size >= 10:
            median_f0 = float(np.median(v))
            pitch["f0_mean_hz"] = _clean(v.mean(), 2)
            pitch["pitch_std_semitones"] = _clean(np.std(12.0 * np.log2(v / median_f0)))
            pitch["pitch_slope_hz_s"] = _clean(np.polyfit(idx * _HOP / sr, v, 1)[0], 3)
            consecutive = np.diff(idx) == 1
            if consecutive.any():
                pitch["jitter"] = _clean(np.abs(np.diff(v))[consecutive].mean() / v.mean(), 5)

        # ── loudness dynamics + pauses ────────────────────────────────────────────────
        frame_rms = librosa.feature.rms(y=y, frame_length=_N_FFT, hop_length=_HOP)[0]
        active = frame_rms > max(0.05 * float(np.percentile(frame_rms, 95)), 1e-6)
        dyn_db = None
        if int(active.sum()) >= 10:
            db = 20.0 * np.log10(frame_rms[active] + 1e-8)
            dyn_db = _clean(np.percentile(db, 95) - np.percentile(db, 5), 2)

        # Pauses. A FIXED 'top_db below peak' rule cannot find silence when a steady background bed (room noise, music under
        # a talking head) sits within 30 dB of the speech, so pause_ratio collapses to ~0 (observed: 0.001 with voiced 0.97).
        # The primary measure below is therefore NOISE-FLOOR ADAPTIVE; the fixed-dB value is kept for comparison.
        intervals = librosa.effects.split(y, top_db=30, frame_length=_N_FFT, hop_length=_HOP)
        speech_sec = float(sum(e - s for s, e in intervals)) / sr
        fixed_pause_ratio = max(0.0, 1.0 - speech_sec / total)

        pauses = adaptive_pause_from_rms(frame_rms, _HOP, sr)
        pause_ratio = pauses["ratio"]
        internal = pauses["internal_sec"]

        features = {
            **pitch,
            "speech_rate_wps": _clean(word_count / total, 3) if word_count else None,
            "pause_ratio": _clean(pause_ratio, 4),
            "mean_pause_sec": _clean(np.mean(internal), 3) if internal else 0.0,
            "pause_ratio_fixed_db": _clean(fixed_pause_ratio, 4),
            "pause_method": "noise_floor_adaptive",
            "dynamic_range_db": dyn_db,
            "voiced_fraction": _clean(v.size / max(n, 1), 3),
        }

        # ── 20 MFCC: raw means + per-utterance CMVN dynamics ─────────────────────────
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=_N_FFT, hop_length=_HOP)
        mfcc_block = {"n": N_MFCC, "mean": [_clean(x, 3) for x in mfcc.mean(axis=1)], "cmvn_dynamics": None}
        if mfcc.shape[1] >= 5:
            cmvn = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)
            mfcc_block["cmvn_dynamics"] = [_clean(x, 4) for x in np.std(np.diff(cmvn, axis=1), axis=1)]

        baseline = get_baseline()
        z = z_scores_from_features(features, baseline)
        return {
            "sample_rate": sr,
            "duration_sec": round(total, 3),
            "baseline": baseline["name"],
            "baseline_provisional": bool(baseline["provisional"]),
            "features": features,
            "z": z,
            "arousal_z": arousal_from_z(z),
            "mfcc": mfcc_block,
        }
    except Exception as exc:
        logger.info("Utterance prosody extraction skipped: %s", exc)
        return None


def extract_temporal_prosody(
    wave: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    window_sec: Optional[float] = None,
    max_windows: int = 12,
    min_duration_sec: float = 12.0,
) -> Optional[dict]:
    """Windowed prosody for LONG clips: {"windows": [...], "summary": {...}} or None for short / unusable audio.

    A single whole-clip average hides the arc of a long monologue (calm opening -> forceful middle -> subdued ending).
    The clip is cut into ~5-10 s windows; each gets utterance-normalised prosody (adaptive pause ratio, pitch spread,
    loudness range, arousal z-score vs the Urdu-PK baseline). The summary reports pause spread, the peak-arousal window,
    the arousal slope and the first-half -> second-half shift. Descriptive only. Never raises."""
    try:
        import librosa

        y = np.nan_to_num(np.asarray(wave, dtype=np.float32)).reshape(-1)
        if sr != TARGET_SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
            sr = TARGET_SAMPLE_RATE
        duration = y.size / sr
        if duration < min_duration_sec:
            return None
        window = float(window_sec) if window_sec else float(np.clip(duration / 10.0, 5.0, 10.0))
        n_windows = int(duration // window)
        if n_windows < 2:
            return None
        n_windows = min(n_windows, max_windows)
        window = duration / n_windows if n_windows == max_windows else window

        windows = []
        for k in range(n_windows):
            a = int(round(k * window * sr))
            b = y.size if k == n_windows - 1 else int(round((k + 1) * window * sr))
            entry = {"index": k, "start_sec": round(a / sr, 2), "end_sec": round(b / sr, 2), "usable": False}
            result = extract_utterance_prosody(y[a:b], sr)
            if result is not None:
                f = result["features"]
                entry.update({
                    "usable": True,
                    "pause_ratio": f.get("pause_ratio"),
                    "mean_pause_sec": f.get("mean_pause_sec"),
                    "pitch_std_semitones": f.get("pitch_std_semitones"),
                    "dynamic_range_db": f.get("dynamic_range_db"),
                    "arousal_z": result.get("arousal_z"),
                })
            windows.append(entry)

        usable = [w for w in windows if w["usable"]]
        if len(usable) < 2:
            return {"windows": windows, "summary": None}

        pauses = [w["pause_ratio"] for w in usable if w["pause_ratio"] is not None]
        arousal = [(w["index"], w["arousal_z"]) for w in usable if w["arousal_z"] is not None]
        summary = {
            "n_windows": len(windows),
            "n_usable": len(usable),
            "window_sec": round(window, 2),
            "pause_ratio_mean": _clean(np.mean(pauses), 4) if pauses else None,
            "pause_ratio_min": _clean(np.min(pauses), 4) if pauses else None,
            "pause_ratio_max": _clean(np.max(pauses), 4) if pauses else None,
            "arousal_peak_window": None, "arousal_peak_z": None,
            "arousal_slope_per_window": None, "arousal_shift": None, "shift_detected": False,
        }
        if len(arousal) >= 2:
            idx = np.array([i for i, _ in arousal], dtype=np.float64)
            val = np.array([v for _, v in arousal], dtype=np.float64)
            peak = int(np.argmax(np.abs(val)))
            half = len(val) // 2
            shift = float(np.mean(val[half:]) - np.mean(val[:half])) if half >= 1 else 0.0
            summary.update({
                "arousal_peak_window": int(idx[peak]),
                "arousal_peak_z": _clean(val[peak], 3),
                "arousal_slope_per_window": _clean(np.polyfit(idx, val, 1)[0], 3),
                "arousal_shift": _clean(shift, 3),
                "shift_detected": bool(abs(shift) >= 1.0),
            })
        return {"windows": windows, "summary": summary}
    except Exception as exc:
        logger.info("Temporal prosody skipped: %s", exc)
        return None
