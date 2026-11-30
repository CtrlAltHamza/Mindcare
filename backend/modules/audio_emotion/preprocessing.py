"""
modules/audio_emotion/preprocessing.py — Decode -> mono -> 16 kHz -> clean -> normalise -> fixed-shape features.

WHAT WAS WRONG (why Urdu microphone clips "did not work")
----------------------------------------------------------
1. Browser recordings are webm/opus (MediaRecorder). '.webm' was not in SUPPORTED_AUDIO_FORMATS and neither
   soundfile nor librosa.load(BytesIO) can decode opus -> instant rejection. Now: soundfile first, then ffmpeg.
2. The former RMS-only gate rejected ordinary quiet laptop mics and let noise-only clips reach the model. The current
   gate checks voiced-speech duration/fraction and an SNR estimate on the raw signal; accepted quiet clips are still
   normalized, while silent/noisy clips are reported as skipped rather than fabricated neutral predictions.
3. No band-limiting / denoising: HVAC hum and handling noise dominate the low band of a phone/laptop mic.
4. The neural path consumes the RAW WAVEFORM (wav2vec2/XLS-R), not MFCCs. MFCC settings below are used for the
   fixed-shape feature check, debugging and any MFCC-based model, NOT by the wav2vec2 path.

TWO SIGNALS ARE KEPT ON PURPOSE
-------------------------------
  raw  : DC-removed, 16 kHz mono, NOT loudness-normalised  -> waveform_tone.py (its thresholds use absolute RMS)
  proc : band-passed + denoised + loudness-normalised      -> neural model (XLS-R was trained on normalised audio)
"""
import io
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

from .config import (
    BANDPASS_ENABLED, BANDPASS_HIGH_HZ, BANDPASS_LOW_HZ, DENOISE_ENABLED, FIXED_FEATURE_SECONDS, FMAX, FMIN,
    HOP_LENGTH, LOW_ENERGY_RMS_THRESHOLD, MAX_AUDIO_DURATION_SEC, MAX_AUDIO_SIZE_BYTES, MAX_CLIPPING_RATIO,
    MAX_NORMALIZE_GAIN_DB, MIN_AUDIO_DURATION_SEC, MIN_AUDIO_SNR_DB, MIN_VOICED_SPEECH_RATIO,
    MIN_VOICED_SPEECH_SEC, N_FFT, N_MFCC, NORMALIZE_ENABLED, SUPPORTED_AUDIO_FORMATS,
    TARGET_RMS_DBFS, TARGET_SAMPLE_RATE, WARN_CLIPPING_RATIO, WIN_LENGTH,
)

logger = logging.getLogger("mindcare.audio_emotion.preprocessing")


class AudioValidationError(ValueError):
    """Raised for invalid, corrupt, or unsupported audio input."""


@dataclass
class AudioQualityReport:
    rms: float
    clipping_ratio: float
    quality_label: str
    is_acceptable: bool
    voiced_speech_sec: float = 0.0
    voiced_speech_ratio: float = 0.0
    snr_db: float = 0.0


@dataclass
class PreparedAudio:
    raw: np.ndarray                      # tone analysis input
    proc: np.ndarray                     # neural input
    quality: AudioQualityReport
    steps: List[str] = field(default_factory=list)
    gain_db: float = 0.0


# ── decoding ──────────────────────────────────────────────────────────────────
def _ffmpeg_decode(raw: bytes, hint_ext: str) -> np.ndarray:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise AudioValidationError(
            "This audio container (webm/opus/m4a/mp4...) needs ffmpeg to decode. Install it "
            "(Windows: winget install Gyan.FFmpeg | macOS: brew install ffmpeg | Linux: apt install ffmpeg) "
            "or record/upload WAV.")
    cmd = [exe, "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
           "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "pipe:1"]
    p = subprocess.run(cmd, input=raw, capture_output=True, timeout=180)
    if p.returncode != 0 or not p.stdout:
        # mp4/m4a with the 'moov' atom at the end cannot be streamed through a pipe -> retry from a scratch file
        fd, tmp = tempfile.mkstemp(suffix=hint_ext or ".bin")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            cmd2 = cmd[:]
            cmd2[cmd2.index("pipe:0")] = tmp
            p = subprocess.run(cmd2, capture_output=True, timeout=180)
        finally:
            try:
                os.remove(tmp)                    # decode scratch only — never an uploaded asset
            except OSError:
                pass
        if p.returncode != 0 or not p.stdout:
            raise AudioValidationError(f"ffmpeg could not decode the audio: {p.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def decode_audio_bytes(raw: bytes, filename_hint: str = "audio.wav") -> Tuple[np.ndarray, dict]:
    """-> (mono float32 @16 kHz, meta). meta = {orig_sample_rate, orig_channels, decoder}."""
    if not raw:
        raise AudioValidationError("Empty audio data.")
    if len(raw) > MAX_AUDIO_SIZE_BYTES:
        raise AudioValidationError(f"Audio exceeds max size of {MAX_AUDIO_SIZE_BYTES} bytes.")
    ext = os.path.splitext(filename_hint)[1].lower()
    if ext and ext not in SUPPORTED_AUDIO_FORMATS:
        raise AudioValidationError(f"Unsupported audio format '{ext}'. Supported: {sorted(SUPPORTED_AUDIO_FORMATS)}")
    meta = {"orig_sample_rate": None, "orig_channels": None, "decoder": None}
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)    # (n, channels)
        meta.update(orig_sample_rate=int(sr), orig_channels=int(data.shape[1]), decoder="soundfile")
        mono = data.mean(axis=1)            # stereo -> mono by averaging (never take one channel: it may be silent)
        if sr != TARGET_SAMPLE_RATE:        # 44.1/48 kHz mic -> 16 kHz; wrong rate = pitch-shifted audio = garbage
            mono = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
    except Exception as sf_err:
        logger.info("soundfile could not decode (%s); trying ffmpeg.", sf_err)
        mono = _ffmpeg_decode(raw, ext)
        meta["decoder"] = "ffmpeg"
    if mono.size == 0:
        raise AudioValidationError("Decoded audio is empty.")
    dur = len(mono) / TARGET_SAMPLE_RATE
    if dur < MIN_AUDIO_DURATION_SEC:
        raise AudioValidationError(f"Audio too short ({dur:.2f}s); minimum is {MIN_AUDIO_DURATION_SEC}s.")
    if dur > MAX_AUDIO_DURATION_SEC:
        raise AudioValidationError(f"Audio too long ({dur:.1f}s); maximum is {MAX_AUDIO_DURATION_SEC}s.")
    return np.nan_to_num(mono.astype(np.float32)), meta


def load_audio_from_bytes(raw: bytes, filename_hint: str = "audio.wav") -> Tuple[np.ndarray, int, float]:
    wave, _ = decode_audio_bytes(raw, filename_hint)
    return wave, TARGET_SAMPLE_RATE, len(wave) / TARGET_SAMPLE_RATE


def load_audio_from_path(path: str) -> Tuple[np.ndarray, int, float]:
    if not os.path.exists(path):
        raise AudioValidationError(f"Audio file not found: {path}")
    with open(path, "rb") as fh:
        return load_audio_from_bytes(fh.read(), os.path.basename(path))


# ── quality / cleaning ────────────────────────────────────────────────────────
def assess_quality(waveform: np.ndarray) -> AudioQualityReport:
    """Reject clips without enough speech-like voiced frames or with an inadequate estimated SNR."""
    if waveform.size == 0:
        return AudioQualityReport(0.0, 0.0, "poor (empty)", False)
    y = np.nan_to_num(np.asarray(waveform, dtype=np.float32).reshape(-1))
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    clip = float(np.mean(np.abs(y) >= 0.99))
    if clip > MAX_CLIPPING_RATIO:
        return AudioQualityReport(rms, clip, "poor (severe clipping)", False)
    if rms < LOW_ENERGY_RMS_THRESHOLD:
        return AudioQualityReport(rms, clip, "poor (near silence)", False)

    frame_length = max(1, int(0.025 * TARGET_SAMPLE_RATE))
    hop_length = max(1, int(0.010 * TARGET_SAMPLE_RATE))
    if y.size < frame_length:
        frames = y.reshape(1, -1)
    else:
        frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length]
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    rms_threshold = max(LOW_ENERGY_RMS_THRESHOLD, float(np.percentile(frame_rms, 90)) * 0.10)
    if frames.shape[1] > 1:
        crossings = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    else:
        crossings = np.ones(len(frames), dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1]), n=512, axis=1)) ** 2
    flatness = np.exp(np.mean(np.log(spectrum + 1e-12), axis=1)) / (
        np.mean(spectrum, axis=1) + 1e-12
    )
    speech_like = (
        (frame_rms >= rms_threshold)
        & (crossings <= 0.35)
        & (flatness <= 0.70)
    )
    voiced_speech_sec = float(np.count_nonzero(speech_like) * hop_length / TARGET_SAMPLE_RATE)
    voiced_speech_ratio = float(np.mean(speech_like))
    noise_floor = max(float(np.percentile(frame_rms, 10)), 1e-8)
    signal_level = max(float(np.percentile(frame_rms, 90)), 1e-8)
    snr_db = float(20.0 * np.log10(signal_level / noise_floor))
    if voiced_speech_sec < MIN_VOICED_SPEECH_SEC or voiced_speech_ratio < MIN_VOICED_SPEECH_RATIO:
        return AudioQualityReport(
            rms, clip, "poor (insufficient voiced speech)", False,
            voiced_speech_sec, voiced_speech_ratio, snr_db,
        )
    if snr_db < MIN_AUDIO_SNR_DB:
        return AudioQualityReport(
            rms, clip, "poor (low signal-to-noise ratio)", False,
            voiced_speech_sec, voiced_speech_ratio, snr_db,
        )
    if clip > WARN_CLIPPING_RATIO:
        return AudioQualityReport(
            rms, clip, "fair (some clipping)", True, voiced_speech_sec, voiced_speech_ratio, snr_db
        )
    return AudioQualityReport(
        rms, clip, "fair (quiet mic — normalised)" if rms < 0.01 else "good",
        True, voiced_speech_sec, voiced_speech_ratio, snr_db,
    )


def _bandpass(y: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    if len(y) < 256:
        return y
    sos = butter(4, [BANDPASS_LOW_HZ, min(BANDPASS_HIGH_HZ, sr / 2 - 50)], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _denoise(y: np.ndarray, sr: int) -> Optional[np.ndarray]:
    try:
        import noisereduce as nr
    except ImportError:
        return None
    try:
        return nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.75).astype(np.float32)
    except Exception as exc:
        logger.warning("noisereduce failed (%s); continuing without it.", exc)
        return None


def _normalize_loudness(y: np.ndarray) -> Tuple[np.ndarray, float]:
    """RMS-normalise to TARGET_RMS_DBFS using only the ACTIVE frames (so pauses don't inflate the gain)."""
    fr = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    if fr.size == 0 or float(fr.max()) < 1e-6:
        return y, 0.0
    active = fr > max(0.1 * float(np.percentile(fr, 90)), 1e-5)
    rms_active = float(np.sqrt(np.mean(fr[active] ** 2))) if active.any() else float(fr.mean())
    gain = (10 ** (TARGET_RMS_DBFS / 20)) / max(rms_active, 1e-8)
    gain = min(gain, 10 ** (MAX_NORMALIZE_GAIN_DB / 20))
    peak = float(np.max(np.abs(y))) * gain
    if peak > 0.97:                                    # never push into clipping
        gain *= 0.97 / peak
    return np.clip(y * gain, -1.0, 1.0).astype(np.float32), float(20 * np.log10(max(gain, 1e-8)))


def prepare_waveform(wave16k: np.ndarray) -> PreparedAudio:
    y = np.nan_to_num(np.asarray(wave16k, dtype=np.float32))
    if y.ndim > 1:
        y = y.mean(axis=1)
    raw = np.clip(y - float(np.mean(y)), -1.0, 1.0)             # DC offset removal (cheap mics have one)
    steps = ["dc_removed"]
    q = assess_quality(raw)
    proc = raw.copy()
    if q.is_acceptable:
        if BANDPASS_ENABLED:
            proc = _bandpass(proc, TARGET_SAMPLE_RATE)
            steps.append(f"bandpass_{int(BANDPASS_LOW_HZ)}-{int(BANDPASS_HIGH_HZ)}Hz")
        if DENOISE_ENABLED:
            d = _denoise(proc, TARGET_SAMPLE_RATE)
            if d is not None:
                proc = d
                steps.append("noisereduce_stationary")
            else:
                steps.append("noisereduce_not_installed(skipped)")
        gain_db = 0.0
        if NORMALIZE_ENABLED:
            proc, gain_db = _normalize_loudness(proc)
            steps.append(f"rms_normalised_{TARGET_RMS_DBFS:.0f}dBFS(gain {gain_db:+.1f} dB)")
        return PreparedAudio(raw, proc, q, steps, gain_db)
    return PreparedAudio(raw, proc, q, steps, 0.0)


# ── MFCC with a fixed shape ───────────────────────────────────────────────────
def fixed_n_frames(seconds: float = FIXED_FEATURE_SECONDS) -> int:
    return 1 + int(seconds * TARGET_SAMPLE_RATE) // HOP_LENGTH


def extract_mfcc_fixed(wave16k: np.ndarray, seconds: float = FIXED_FEATURE_SECONDS) -> np.ndarray:
    """(N_MFCC, T) with T = fixed_n_frames(seconds). Pads with zeros / truncates so a model always sees one shape."""
    n = int(seconds * TARGET_SAMPLE_RATE)
    y = wave16k[:n] if len(wave16k) >= n else np.pad(wave16k, (0, n - len(wave16k)))
    m = librosa.feature.mfcc(y=y.astype(np.float32), sr=TARGET_SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT,
                             hop_length=HOP_LENGTH, win_length=WIN_LENGTH, fmin=FMIN, fmax=FMAX)
    T = fixed_n_frames(seconds)
    m = m[:, :T] if m.shape[1] >= T else np.pad(m, ((0, 0), (0, T - m.shape[1])))
    assert m.shape == (N_MFCC, T), f"MFCC shape {m.shape} != {(N_MFCC, T)}"      # fail loudly on a config drift
    return m


def extract_handcrafted_features(waveform: np.ndarray, sr: int) -> dict:
    if waveform.size < 512:
        return {"mfcc_mean": np.zeros(13), "mfcc_std": np.zeros(13), "rms_mean": 0.0, "rms_std": 0.0,
                "zcr_mean": 0.0, "pitch_mean": 0.0, "pitch_std": 0.0}
    mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=13)
    rms = librosa.feature.rms(y=waveform)[0]
    zcr = librosa.feature.zero_crossing_rate(waveform)[0]
    try:
        f0, vf, _ = librosa.pyin(waveform, fmin=65, fmax=500, sr=sr)
        v = f0[vf] if vf is not None else np.array([])
        pm, ps = (float(np.nanmean(v)), float(np.nanstd(v))) if v.size else (0.0, 0.0)
    except Exception:
        pm, ps = 0.0, 0.0
    return {"mfcc_mean": mfcc.mean(axis=1), "mfcc_std": mfcc.std(axis=1), "rms_mean": float(rms.mean()),
            "rms_std": float(rms.std()), "zcr_mean": float(zcr.mean()), "pitch_mean": pm, "pitch_std": ps}


def slice_windows(waveform: np.ndarray, sr: int, window_sec: float, stride_sec: float,
                  min_window_sec: float) -> List[Tuple[float, float, np.ndarray]]:
    total, win, stride, mn = len(waveform), int(window_sec * sr), max(1, int(stride_sec * sr)), int(min_window_sec * sr)
    out, start = [], 0
    while start < total:
        end = min(start + win, total)
        if end - start >= mn:
            out.append((start / sr, end / sr, waveform[start:end]))
        if end >= total:
            break
        start += stride
    return out


def describe_audio(wave16k: np.ndarray, meta: dict, prep: PreparedAudio) -> dict:
    """Prints the front half of the audio debug report (duration, rates, channels, MFCC shape, levels)."""
    db = lambda a: float(20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-9))
    mfcc = extract_mfcc_fixed(prep.proc)
    info = {"duration_sec": round(len(wave16k) / TARGET_SAMPLE_RATE, 3), "original_sample_rate": meta.get("orig_sample_rate"),
            "original_channels": meta.get("orig_channels"), "decoder": meta.get("decoder"),
            "model_sample_rate": TARGET_SAMPLE_RATE, "model_channels": 1,
            "raw_rms_dbfs": round(db(prep.raw), 1), "proc_rms_dbfs": round(db(prep.proc), 1),
            "quality": prep.quality.quality_label, "steps": prep.steps,
            "voiced_speech_sec": round(prep.quality.voiced_speech_sec, 3),
            "voiced_speech_ratio": round(prep.quality.voiced_speech_ratio, 4),
            "snr_db": round(prep.quality.snr_db, 2),
            "mfcc_shape": tuple(mfcc.shape), "mfcc_config": dict(n_mfcc=N_MFCC, n_fft=N_FFT, hop=HOP_LENGTH,
                                                                  win=WIN_LENGTH, fmin=FMIN, fmax=FMAX)}
    print("=" * 78 + "\nAUDIO DEBUG — input\n" + "=" * 78)
    for k, v in info.items():
        print(f"{k:22s}: {v}")
    return info
