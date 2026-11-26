"""
backend/modules/image_emotion/rppg.py — CPU-only remote photoplethysmography (rPPG)
heart-rate and HRV estimator.

ZERO NEW DEPENDENCIES: cv2 + numpy + scipy.signal only.

Pipeline (per sampled frame)
---------------------------
1. Detect the largest face with the existing FaceDetector (MediaPipe/Haar).
2. Crop the forehead skin ROI: top 20% of the face bbox height, middle 50% width.
3. Spatial mean of the green channel over the ROI -> one scalar per frame.
4. 3rd-order Butterworth bandpass, 0.75-3.0 Hz (45-180 BPM), zero-phase.
5. scipy.signal.find_peaks -> inter-peak intervals -> BPM + RMSSD (ms)
   + a 0..1 stress-autonomic index (descriptive proxy only).

Return
------
{"available": True, "bpm": float, "rmssd_ms": float,
 "stress_autonomic_index": float, ...}
or {"available": False, "reason": str} when the input is too short,
no face is found, or the bandpassed signal is too noisy.

All outputs are DESCRIPTIVE BEHAVIORAL INDICATORS for a clinician to
interpret; they are NOT a medical diagnosis or a clinical HRV measure.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from scipy import signal as _signal

from .detector import FaceDetector

logger = logging.getLogger("mindcare.image_emotion.rppg")

_MIN_FRAMES = 45
_MIN_VALID_FRAMES = 15
_BANDPASS_LOW_HZ = 0.75       # 45 BPM
_BANDPASS_HIGH_HZ = 3.0       # 180 BPM
_BUTTER_ORDER = 3
_FOREHEAD_TOP_FRAC = 0.20     # top 20% of face height
_FOREHEAD_MID_FRAC = 0.50     # middle 50% of face width
_RESIZE_MAX_WIDTH = 640       # speed cap; spatial mean is scale stable
_MIN_SIGNAL_STD = 1e-4

_detector: Optional[FaceDetector] = None


def _get_detector() -> FaceDetector:
    global _detector
    if _detector is None:
        _detector = FaceDetector()
    return _detector


def resize_bounded(frame_bgr: np.ndarray, max_width: int = _RESIZE_MAX_WIDTH) -> np.ndarray:
    """Downscale to `max_width` width (aspect preserved) for speed."""
    h, w = frame_bgr.shape[:2]
    if w > max_width and w > 0:
        scale = max_width / float(w)
        return cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return frame_bgr


def _forehead_green_mean(frame_bgr: np.ndarray, box) -> Optional[float]:
    """Mean green-channel intensity over the forehead ROI of one face box."""
    x, y, w, h = int(box.x), int(box.y), int(box.w), int(box.h)
    if w <= 0 or h <= 0:
        return None
    fx = x + int(round(w * (1.0 - _FOREHEAD_MID_FRAC) / 2.0))
    fw = max(1, int(round(w * _FOREHEAD_MID_FRAC)))
    fy = y
    fh = max(1, int(round(h * _FOREHEAD_TOP_FRAC)))
    H, W = frame_bgr.shape[:2]
    fx = max(0, min(fx, W - 1))
    fw = max(1, min(fw, W - fx))
    fy = max(0, min(fy, H - 1))
    fh = max(1, min(fh, H - fy))
    roi = frame_bgr[fy:fy + fh, fx:fx + fw]
    if roi.size == 0:
        return None
    return float(roi[:, :, 1].mean())


def estimate_rppg_hrv(frames_bgr: list[np.ndarray], fps: float = 15.0) -> dict:
    """Estimate heart rate and HRV from a list of BGR frames.

    Parameters
    ----------
    frames_bgr : list[np.ndarray]
        Sampled video frames in BGR order.
    fps : float
        Sampling rate of `frames_bgr` in Hz (frames per second).

    Returns
    -------
    dict
        {"available": True, "bpm", "rmssd_ms", "stress_autonomic_index", ...}
        or {"available": False, "reason": ...}.
    """
    if frames_bgr is None:
        return {"available": False, "reason": "no_frames_provided"}
    n_frames = len(frames_bgr)
    if n_frames < _MIN_FRAMES:
        return {
            "available": False,
            "reason": f"insufficient_frames ({n_frames} < {_MIN_FRAMES})",
        }
    try:
        fps_f = float(fps)
    except (TypeError, ValueError):
        return {"available": False, "reason": "invalid_fps"}
    if not np.isfinite(fps_f) or fps_f <= 0.0:
        return {"available": False, "reason": "invalid_fps"}

    detector = _get_detector()
    samples: list[float] = []
    last_box = None

    for frame in frames_bgr:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            samples.append(np.nan)
            continue
        try:
            small = resize_bounded(frame)
            faces = detector.detect(small)
        except Exception as exc:  # never let one frame kill the estimate
            logger.debug("rPPG frame processing failed: %s", exc)
            faces = []
        box = None
        if faces:
            box = max(faces, key=lambda f: f.w * f.h)
            last_box = box
        elif last_box is not None:
            box = last_box  # temporal fallback keeps sample timing aligned
        g = _forehead_green_mean(small, box) if box is not None else None
        samples.append(g if g is not None else np.nan)

    sig = np.asarray(samples, dtype=np.float64)
    n_valid = int(np.count_nonzero(~np.isnan(sig)))
    if n_valid < _MIN_VALID_FRAMES:
        return {
            "available": False,
            "reason": f"no_face_detected ({n_valid}/{n_frames} frames with a face)",
        }

    # Interpolate across occasional missing frames so timing stays aligned.
    nan_mask = np.isnan(sig)
    if nan_mask.any():
        idx = np.arange(sig.size)
        sig[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], sig[~nan_mask])

    sig = sig - float(np.mean(sig))

    # 3rd-order Butterworth bandpass, 0.75-3.0 Hz (45-180 BPM), zero-phase.
    nyq = 0.5 * fps_f
    low = min(_BANDPASS_LOW_HZ, nyq * 0.99)
    high = min(_BANDPASS_HIGH_HZ, nyq * 0.99)
    if high <= low:
        return {"available": False, "reason": f"fps_too_low_for_bandpass ({fps_f:.1f} Hz)"}
    sos = _signal.butter(
        _BUTTER_ORDER, [low, high], btype="band", fs=fps_f, output="sos"
    )
    padlen = min(3 * (2 * _BUTTER_ORDER), sig.size - 1)
    filtered = _signal.sosfiltfilt(sos, sig, padlen=max(1, padlen))

    frequencies, spectral_power = _signal.periodogram(sig, fs=fps_f)
    cardiac_band = (
        (frequencies >= _BANDPASS_LOW_HZ)
        & (frequencies <= _BANDPASS_HIGH_HZ)
    )
    total_power = float(np.sum(spectral_power))
    cardiac_power = float(np.sum(spectral_power[cardiac_band]))
    sqi = cardiac_power / total_power if total_power > 0.0 else 0.0
    waveform = filtered[::max(1, int(np.ceil(filtered.size / 120)))]
    waveform_peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if waveform_peak > 0.0:
        waveform = waveform / waveform_peak
    quality = {
        "sqi": round(float(sqi), 3),
        "waveform": [round(float(value), 5) for value in waveform],
    }

    if sqi < 0.25:
        return {
            "available": False,
            "reason": "Low signal quality (motion or lighting flicker)",
            **quality,
        }

    sig_std = float(np.std(filtered))
    if not np.isfinite(sig_std) or sig_std < _MIN_SIGNAL_STD:
        return {
            "available": False,
            "reason": "noisy_signal (bandpassed variance too low)",
            **quality,
        }

    # Peak detection: at least 0.33 s between peaks (<= 180 BPM).
    distance = max(1, int(round(fps_f / _BANDPASS_HIGH_HZ)))
    prominence = 0.3 * sig_std
    peaks, _ = _signal.find_peaks(filtered, distance=distance, prominence=prominence)

    if peaks.size < 2:
        return {"available": False, "reason": "insufficient_peaks", **quality}

    rr_s = np.diff(peaks.astype(np.float64)) / fps_f
    rr_s = rr_s[rr_s > 0]
    if rr_s.size == 0:
        return {"available": False, "reason": "invalid_rr_intervals", **quality}

    bpm = float(60.0 / float(np.mean(rr_s)))
    rr_ms = rr_s * 1000.0
    rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))

    # Stress-autonomic index (0..1 descriptive proxy): low HRV and a heart rate
    # far from a typical resting ~70 BPM both push the index upward.
    hrv_norm = float(np.clip(rmssd_ms / 100.0, 0.0, 1.0))
    hr_dev = float(np.clip(abs(bpm - 70.0) / 40.0, 0.0, 1.0))
    stress_index = float(np.clip(0.7 * (1.0 - hrv_norm) + 0.3 * hr_dev, 0.0, 1.0))

    return {
        "available": True,
        "bpm": round(bpm, 2),
        "rmssd_ms": round(rmssd_ms, 2),
        "stress_autonomic_index": round(stress_index, 3),
        "frames_used": n_frames,
        "valid_frames": n_valid,
        "peaks_detected": int(peaks.size),
        "fps": round(fps_f, 4),
        "method": "rppg_green_channel_mean_butterworth_bandpass_find_peaks",
        **quality,
    }


__all__ = ["estimate_rppg_hrv", "resize_bounded"]