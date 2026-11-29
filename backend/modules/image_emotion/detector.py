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
* MIN_FACE_SIZE_PX defaults to 64 to avoid noisy predictions from tiny upscaled faces.

Everything from v4 is preserved:
- crop_face_padded() includes 22% context on each face-box edge by default.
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
    Adds context around the face box so forehead, eyebrows, and chin are retained.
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
        self.unavailable_reason: Optional[str] = None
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
        """Load whichever OpenCV cascades are present without treating an empty classifier as usable."""
        errors = []
        try:
            cascade_dir = cv2.data.haarcascades
            for name in (
                "haarcascade_frontalface_default.xml",
                "haarcascade_frontalface_alt2.xml",
            ):
                try:
                    classifier = cv2.CascadeClassifier(cascade_dir + name)
                    if not classifier.empty():
                        if self._haar is None:
                            self._haar = classifier
                        else:
                            self._haar_alt = classifier
                    else:
                        errors.append(f"{name} could not be loaded")
                except (AttributeError, cv2.error, OSError) as exc:
                    errors.append(f"{name}: {exc}")
        except (AttributeError, cv2.error, OSError) as exc:
            errors.append(f"OpenCV Haar cascade data unavailable: {exc}")

        if self._haar is not None or self._haar_alt is not None:
            self._backend = "haar"
            self.unavailable_reason = None
        else:
            self._backend = "unavailable"
            detail = "; ".join(errors) or "No usable OpenCV Haar cascades were found."
            self.unavailable_reason = f"Face detection unavailable: {detail}"
            logger.warning("Face detection unavailable: %s", self.unavailable_reason)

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
        rects = ()
        for classifier, neighbors in ((self._haar, 5), (self._haar_alt, 4)):
            if classifier is None:
                continue
            try:
                rects = classifier.detectMultiScale(gray, 1.1, neighbors, minSize=mn)
            except (cv2.error, AttributeError) as exc:
                logger.warning("OpenCV Haar face detection failed: %s", exc)
                continue
            if len(rects):
                break
        return [FaceBox(int(x), int(y), int(w), int(h), 0.6) for (x, y, w, h) in rects]

    def detect(self, image_bgr: np.ndarray) -> List[FaceBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        self._ensure_loaded()
        if self._backend == "unavailable":
            return []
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
                if self._haar is None and self._haar_alt is None:
                    self._load_haar()
                    logger.info("MediaPipe found no faces; switched backend to Haar.")
                if self._backend == "haar":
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

# ══════════════════════════════════════════════════════════════════════════════
# XAI overlay: annotated facial landmark & region-boundary map
# ══════════════════════════════════════════════════════════════════════════════
# Canonical MediaPipe FaceMesh (468-point) index groups.
_MESH_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
                   400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
                   54, 103, 67, 109]
_MESH_LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37,
                    39, 40, 185]
_MESH_LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82,
                    81, 80, 191]
_MESH_EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_MESH_EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
_MESH_BROW_R_UP, _MESH_BROW_R_LOW = [70, 63, 105, 66, 107], [46, 53, 52, 65, 55]
_MESH_BROW_L_UP, _MESH_BROW_L_LOW = [300, 293, 334, 296, 336], [276, 283, 282, 295, 285]
_MESH_INNER_BROW_ZONE = [55, 107, 9, 336, 285, 168]

# BGR colours.
_C_CYAN, _C_EMERALD, _C_AMBER = (238, 211, 34), (129, 185, 16), (11, 158, 245)
_C_SKY, _C_ROSE, _C_WHITE = (248, 189, 56), (133, 113, 251), (245, 245, 245)

# Same corner-lift threshold the AU geometric proxies use (fraction of inter-ocular distance).
_MOUTH_LIFT_THRESHOLD = 0.015


def _overlay_font(size: int):
    from PIL import ImageFont
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)      # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _text_left_mid(draw, xy, text, font, fill):
    """Draw text vertically centred on xy; works with TrueType and Pillow's bitmap fallback font."""
    try:
        draw.text(xy, text, font=font, fill=fill, anchor="lm")
    except (ValueError, TypeError):
        h = getattr(font, "size", 12)
        draw.text((xy[0], xy[1] - h // 2), text, font=font, fill=fill)


def render_annotated_face(
    image_bgr: np.ndarray,
    emotion: Optional[str] = None,
    confidence: Optional[float] = None,
    face_box: Optional[tuple] = None,
    max_width: int = 640,
    jpeg_quality: int = 82,
) -> Optional[str]:
    """
    Render an in-memory annotated JPEG and return it as a ``data:image/jpeg;base64,...`` URI
    (or None if there is nothing to annotate / rendering fails). Never raises.

    Draws on the MediaPipe 468-landmark mesh: face bounding box with an ``emotion · NN%`` label
    pill, lip contours with corner markers (emerald = corners lifted, amber = downturned, cyan =
    neutral), eyebrow arches, a translucent inner-brow tension zone, eye contours, and a faint
    face-oval boundary.

    The mouth colour is a GEOMETRIC PROXY (corner height vs. lip centre, normalised by
    inter-ocular distance) - an explanation aid for clinicians, not a calibrated AU measurement.
    `face_box` is an optional (x, y, w, h) used when the landmark mesh is unavailable.
    """
    try:
        import base64
        from PIL import Image, ImageDraw

        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None

        points = bbox = None
        try:
            from .au_detector import _mesh_points
            found = _mesh_points(image_bgr)
            if found is not None:
                points, bbox = found
        except Exception as exc:
            logger.debug("Annotated face: landmark mesh unavailable (%s).", exc)

        if points is None and face_box is None:
            return None

        H, W = image_bgr.shape[:2]
        f = min(1.0, float(max_width) / float(W)) if W > 0 else 1.0
        canvas = (cv2.resize(image_bgr, (max(1, int(W * f)), max(1, int(H * f))),
                             interpolation=cv2.INTER_AREA) if f < 1.0 else image_bgr.copy())
        cH, cW = canvas.shape[:2]
        scale = max(0.6, min(cW, cH) / 640.0)
        thin, thick = max(1, int(round(1.2 * scale))), max(2, int(round(2.2 * scale)))

        def P(i):
            x, y = points[i]
            return int(round(x * f)), int(round(y * f))

        def poly(indices):
            return np.array([P(i) for i in indices if i in points], dtype=np.int32)

        mouth_state, mouth_color = "neutral", _C_CYAN
        fills = canvas.copy()

        if points is not None:
            # ── inner-brow tension zone (translucent fill, blended below) ────────────────
            zone = poly(_MESH_INNER_BROW_ZONE)
            if len(zone) >= 3:
                cv2.fillPoly(fills, [zone], _C_ROSE)
            canvas = cv2.addWeighted(fills, 0.30, canvas, 0.70, 0)
            if len(zone) >= 3:
                cv2.polylines(canvas, [zone], True, _C_ROSE, thin, cv2.LINE_AA)

            # ── face-oval boundary (subtle) ──────────────────────────────────────────────
            oval = poly(_MESH_FACE_OVAL)
            if len(oval) >= 3:
                faint = canvas.copy()
                cv2.polylines(faint, [oval], True, _C_WHITE, thin, cv2.LINE_AA)
                canvas = cv2.addWeighted(faint, 0.55, canvas, 0.45, 0)

            # ── eyes + eyebrows ──────────────────────────────────────────────────────────
            for eye in (_MESH_EYE_R, _MESH_EYE_L):
                cv2.polylines(canvas, [poly(eye)], True, _C_WHITE, thin, cv2.LINE_AA)
            for arch in (_MESH_BROW_R_UP, _MESH_BROW_L_UP):
                cv2.polylines(canvas, [poly(arch)], False, _C_SKY, thick, cv2.LINE_AA)
            for arch in (_MESH_BROW_R_LOW, _MESH_BROW_L_LOW):
                cv2.polylines(canvas, [poly(arch)], False, _C_SKY, thin, cv2.LINE_AA)
            for inner in (107, 336):
                cv2.circle(canvas, P(inner), max(3, int(round(3.5 * scale))), _C_ROSE, -1, cv2.LINE_AA)

            # ── mouth: lift / downturn classification (geometric proxy) ──────────────────
            try:
                interocular = float(np.hypot(points[33][0] - points[263][0],
                                             points[33][1] - points[263][1]))
                corner_y = (points[61][1] + points[291][1]) / 2.0
                lip_center_y = (points[13][1] + points[14][1]) / 2.0
                lift = (lip_center_y - corner_y) / max(interocular, 1e-6)
                if lift > _MOUTH_LIFT_THRESHOLD:
                    mouth_state, mouth_color = "corners lifted", _C_EMERALD
                elif lift < -_MOUTH_LIFT_THRESHOLD:
                    mouth_state, mouth_color = "corners downturned", _C_AMBER
            except (KeyError, ZeroDivisionError):
                pass
            cv2.polylines(canvas, [poly(_MESH_LIPS_OUTER)], True, mouth_color, thick, cv2.LINE_AA)
            cv2.polylines(canvas, [poly(_MESH_LIPS_INNER)], True, mouth_color, thin, cv2.LINE_AA)
            for corner in (61, 291):
                cv2.circle(canvas, P(corner), max(4, int(round(5 * scale))), _C_WHITE, -1, cv2.LINE_AA)
                cv2.circle(canvas, P(corner), max(3, int(round(3.5 * scale))), mouth_color, -1, cv2.LINE_AA)

        # ── bounding box (corner brackets + hairline) ────────────────────────────────────
        if face_box is not None:
            bx, by, bw, bh = [float(v) for v in face_box]
            x1, y1, x2, y2 = bx * f, by * f, (bx + bw) * f, (by + bh) * f
        else:
            x1, y1, x2, y2 = [float(v) * f for v in bbox]
            padx, pady = (x2 - x1) * 0.06, (y2 - y1) * 0.08
            x1, y1, x2, y2 = x1 - padx, y1 - pady * 1.6, x2 + padx, y2 + pady
        x1, y1 = int(max(1, x1)), int(max(1, y1))
        x2, y2 = int(min(cW - 2, x2)), int(min(cH - 2, y2))
        if x2 - x1 > 8 and y2 - y1 > 8:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), _C_WHITE, 1, cv2.LINE_AA)
            arm = max(10, int(0.18 * min(x2 - x1, y2 - y1)))
            for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(canvas, (cx, cy), (cx + dx * arm, cy), _C_WHITE, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy), (cx, cy + dy * arm), _C_WHITE, thick + 1, cv2.LINE_AA)

        # ── label pill + legend (PIL: proper text and the "·" separator) ─────────────────
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        font = _overlay_font(max(12, int(round(15 * scale))))
        small = _overlay_font(max(10, int(round(12 * scale))))

        if emotion:
            pct = ""
            try:
                pct = f" \u00b7 {float(confidence) * 100:.0f}%" if confidence is not None else ""
            except (TypeError, ValueError):
                pct = ""
            label = f"{str(emotion).strip().title()}{pct}"
            tw = int(draw.textlength(label, font=font))
            pad, ph = 8, int(font.size * 1.55) if hasattr(font, "size") else 24
            px1, py1 = x1, y1 - ph - 4
            if py1 < 2:
                py1 = y1 + 4
            draw.rounded_rectangle((px1, py1, px1 + tw + 2 * pad + 12, py1 + ph),
                                   radius=ph // 2, fill=(15, 23, 42))
            draw.ellipse((px1 + pad - 2, py1 + ph // 2 - 4, px1 + pad + 6, py1 + ph // 2 + 4),
                         fill=(34, 211, 238))
            _text_left_mid(draw, (px1 + pad + 12, py1 + ph // 2), label, font, (255, 255, 255))

        if points is not None:
            legend = [(mouth_color[::-1], f"mouth: {mouth_state}"), (_C_ROSE[::-1], "inner-brow zone")]
            lh = int(small.size * 1.7) if hasattr(small, "size") else 20
            lx, ly = 8, cH - lh - 8
            for rgb, text in legend:
                tw = int(draw.textlength(text, font=small))
                draw.rounded_rectangle((lx, ly, lx + tw + 26, ly + lh), radius=lh // 2, fill=(15, 23, 42))
                draw.ellipse((lx + 8, ly + lh // 2 - 4, lx + 16, ly + lh // 2 + 4), fill=rgb)
                _text_left_mid(draw, (lx + 21, ly + lh // 2), text, small, (226, 232, 240))
                lx += tw + 34

        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception as exc:
        logger.info("Annotated face overlay skipped: %s", exc)
        return None
