"""
modules/image_emotion/enhance.py — Frame and crop enhancement.

Applied BEFORE the quality gate so borderline frames can pass.
Subtle by design — heavy processing pushes frames out of the
classifier's training distribution and drops accuracy.
"""
import cv2
import numpy as np

from .config import (
    ENHANCE_CLAHE,
    ENHANCE_DENOISE,
    ENHANCE_ENABLED,
    ENHANCE_SHARPEN,
    ENHANCE_TARGET_BRIGHTNESS,
)


def enhance_frame(
    bgr: np.ndarray,
    target_brightness: float = ENHANCE_TARGET_BRIGHTNESS,
    denoise: bool = ENHANCE_DENOISE,
    clahe_enabled: bool = ENHANCE_CLAHE,
    sharpen: bool = ENHANCE_SHARPEN,
) -> np.ndarray:
    """Full-frame pass for detection/quality: optional denoise, CLAHE, brightness lift, mild sharpen."""
    if bgr is None or bgr.size == 0:
        return bgr
    if not ENHANCE_ENABLED:
        return bgr.copy()
    out = bgr.copy()

    if denoise:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=35, sigmaSpace=35)

    if clahe_enabled:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    mean_b = float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean())
    if mean_b < target_brightness * 0.7:
        gain = min(1.4, target_brightness / max(mean_b, 1.0))
        out = cv2.convertScaleAbs(out, alpha=gain, beta=0)

    if sharpen:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        out = cv2.addWeighted(out, 1.2, blurred, -0.2, 0)

    return out


def enhance_face_crop(bgr: np.ndarray, target_size: int = 160) -> np.ndarray:
    """Compatibility helper that leaves facial details unchanged."""
    if bgr is None or bgr.size == 0:
        return bgr
    return bgr.copy()
