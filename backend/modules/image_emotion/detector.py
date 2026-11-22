"""
modules/image_emotion/detector.py — Multi-person face detection + PADDED CROPPING (v5).

P0 CHANGES
----------
* FACE_DETECTOR_MODEL_SELECTION default is now 1 (full-range) — BlazeFace short-range
  misses small faces in ordinary photos; full-range handles 5%–50% face-to-image ratios.
* Backend selection is now driven by FACE_DETECTOR_PREFER:
    - "mediapipe" (default): MediaPipe first, Haar fallback.
    - "haar": Haar first (useful for offline/legacy debugging).
* Backend state is now correctly updated on fallback (previously _load_haar_only()
  did not set self._backend, so every frame re-tried MediaPipe).
* Detector logs which backend actually served each frame ONCE, not per-frame.
* P0 FIX: MIN_FACE_SIZE_PX now defaults to 30 (was 40) — small faces in ordinary photos.

Everything from v4 is preserved:
- crop_face_padded() reproduces the +15% training crop exactly.
- IoU de-duplication, sort by confidence * area, cap at MAX_PERSONS_PER_FRAME.
"""
import logging
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from . import mp_compat
from .config import (
    FACE_CROP_PADDING,
    FACE_DETECTOR_CONFIDENCE_THRESHOLD,
    FACE_DETECTOR_MODEL_SELECTION,
    FACE_DETECTOR_PREFER,
    MAX_PERSONS_PER_FRAME,
    MIN_FACE_SIZE_PX,
)

logger = logging.getLogger("mindcare.image_emotion.detector")


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    confidence: float


def crop_face_padded(image_bgr: np.ndarray, box: FaceBox, padding: float = FACE_CROP_PADDING) -> Optional[np.ndarray]:
    """
    Crop `box` expanded by `padding` * (box width/height) on EACH side, clamped to the image.
    Identical to the +15% bbox padding used when the classifier was fine-tuned.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    H, W = image_bgr.shape[:2]
    px, py = int(round(box.w * padding)), int(round(box.h * padding))
    x1, y1 = max(0, box.x - px), max(0, box.y - py)
    x2, y2 = min(W, box.x + box.w + px), min(H, box.y + box.h + py)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


class FaceDetector:
    def __init__(self):
        self._backend: Optional[str] = None
        self._mp_backend = None
        self._haar = None
        self._haar_alt = None
        self._logged_backend_once = False

    # ── MediaPipe ──────────────────────────────────────────────────────────
    def _try_load_mediapipe(self) -> bool:
        try:
            # P0: model_selection=1 = full-range (handles small faces in ordinary photos).
            self._mp_backend = mp_compat.get_face_backend(
                FACE_DETECTOR_MODEL_SELECTION, FACE_DETECTOR_CONFIDENCE_THRESHOLD
            )
            self._backend = "mediapipe"
            return True
        except Exception as exc:
            logger.warning("MediaPipe face detector unavailable (%s).", exc)
            return False

    # ── Haar ───────────────────────────────────────────────────────────────
    def _load_haar(self):
        """P0 FIX: always sets self._backend so fallback state is consistent."""
        self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._haar_alt = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
        self._backend = "haar"

    def _ensure_loaded(self):
        if self._backend is not None:
            return
        if FACE_DETECTOR_PREFER == "haar":
            logger.info("Face detector: preferring Haar per MINDCARE_FACE_DETECTOR_PREFER=haar.")
            self._load_haar()
            return
        # Default: MediaPipe first, Haar fallback.
        if not self._try_load_mediapipe():
            logger.info("Falling back to Haar cascades.")
            self._load_haar()
        if not self._logged_backend_once:
            logger.info("Face detector backend: %s (model_selection=%d)",
                        self._backend, FACE_DETECTOR_MODEL_SELECTION)
            self._logged_backend_once = True

    # ── Detection ──────────────────────────────────────────────────────────
    def _detect_haar(self, image_bgr: np.ndarray) -> List[FaceBox]:
        gray = cv2.equalizeHist(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
        mn = (MIN_FACE_SIZE_PX, MIN_FACE_SIZE_PX)
        rects = self._haar.detectMultiScale(gray, 1.1, 5, minSize=mn)
        if len(rects) == 0:
            rects = self._haar_alt.detectMultiScale(gray, 1.1, 4, minSize=mn)
        return [FaceBox(int(x), int(y), int(w), int(h), 0.6) for (x, y, w, h) in rects]

    def detect(self, image_bgr: np.ndarray) -> List[FaceBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        self._ensure_loaded()
        H, W = image_bgr.shape[:2]
        faces: List[FaceBox] = []

        if self._backend == "mediapipe":
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            try:
                for rb in self._mp_backend.detect(rgb):
                    x1, y1 = max(0, int(rb.xmin * W)), max(0, int(rb.ymin * H))
                    fw, fh = max(0, min(int(rb.width * W), W - x1)), max(0, min(int(rb.height * H), H - y1))
                    if fw >= MIN_FACE_SIZE_PX and fh >= MIN_FACE_SIZE_PX:
                        faces.append(FaceBox(x1, y1, fw, fh, float(rb.score)))
            except Exception as exc:
                logger.warning("MediaPipe detect failed on a frame (%s); trying Haar for it.", exc)
            if not faces:
                # P0 FIX: use _load_haar() (not _load_haar_only) so _backend is consistent.
                if self._haar is None:
                    self._load_haar()
                    logger.info("MediaPipe found no faces; switched backend to Haar.")
                faces = self._detect_haar(image_bgr)
        else:
            faces = self._detect_haar(image_bgr)

        faces.sort(key=lambda f: f.confidence * f.w * f.h, reverse=True)
        kept: List[FaceBox] = []
        for f in faces:
            if all(_iou(f, k) < 0.4 for k in kept):
                kept.append(f)
        return kept[:MAX_PERSONS_PER_FRAME]

    def backend_name(self) -> str:
        self._ensure_loaded()
        return self._backend or "none"