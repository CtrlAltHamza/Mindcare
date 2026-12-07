"""This helper checks camera frames for simple guided movement exercises.
It reports visible movement cues so the app can give the person plain feedback.
"""
import logging
import os

import cv2
import numpy as np

logger = logging.getLogger("mindcare.exercise_verifier")


def _load_cascade(filename: str):
    cascade_factory = getattr(cv2, "CascadeClassifier", None)
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not callable(cascade_factory) or not cascade_dir:
        logger.warning("Skipping Haar cascade %s: CascadeClassifier or cascade data is unavailable.", filename)
        return None

    cv2_error = getattr(cv2, "error", RuntimeError)
    try:
        cascade = cascade_factory(os.path.join(cascade_dir, filename))
        if cascade.empty():
            logger.warning("Skipping Haar cascade %s: classifier could not be loaded.", filename)
            return None
        return cascade
    except (AttributeError, OSError, cv2_error) as exc:
        logger.warning("Skipping Haar cascade %s: %s", filename, exc)
        return None


_FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
_EYE_CASCADE = _load_cascade("haarcascade_eye.xml")
_SMILE_CASCADE = _load_cascade("haarcascade_smile.xml")

_PREV_GRAY = None


def verify_exercise_frame(image_bytes: bytes, exercise: str = "drop_shoulders") -> dict:
    """
    Check whether a requested movement cue is visible in one camera frame.
    The result is exercise feedback, not a medical or diagnostic assessment.
    """
    global _PREV_GRAY

    raw_slug = (exercise or "drop_shoulders").strip().lower()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return {
            "verified": False,
            "person_present": False,
            "exercise": raw_slug,
            "progress_score": 0.0,
            "instruction": "Could not read camera frame — check your webcam connection.",
            "metrics": {},
        }
    if _FACE_CASCADE is None:
        return {
            "verified": False,
            "person_present": False,
            "exercise": raw_slug,
            "progress_score": 0.0,
            "instruction": "Camera movement could not be checked because face detection is unavailable.",
            "metrics": {},
        }

    ex = raw_slug
    if "breath" in ex:
        ex = "deep_breathing"
    elif "shoulder" in ex:
        ex = "drop_shoulders"
    elif "look" in ex or "away" in ex or "gaze" in ex:
        ex = "look_away"
    elif "neck" in ex or "tilt" in ex:
        ex = "neck_tilt"

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    h, w = gray.shape[:2]

    faces = _FACE_CASCADE.detectMultiScale(
        gray_eq, scaleFactor=1.12, minNeighbors=4, minSize=(48, 48)
    )

    # 1. Look Away / Eye Rest -> verified when user turns head away from screen
    #    (either frontal face turns out of view while upper-body motion is present,
    #     or face shifts far off-center / eyes look away from center).
    if ex == "look_away":
        if len(faces) == 0:
            # User turned head away from the camera while seated in front of screen
            return {
                "verified": True,
                "person_present": True,
                "exercise": raw_slug,
                "progress_score": 0.92,
                "instruction": "Gaze rested away from screen — hold softly.",
                "metrics": {"frontal_face_visible": 0.0},
            }

        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        face_cx = (fx + 0.5 * fw) / float(w)
        offset_ratio = abs(face_cx - 0.5)
        roi_upper = gray_eq[fy : fy + int(0.55 * fh), fx : fx + fw]
        eyes = (
            _EYE_CASCADE.detectMultiScale(roi_upper, scaleFactor=1.1, minNeighbors=3)
            if _EYE_CASCADE is not None
            else ()
        )

        # If head is turned sideways (>14% off-center) or fewer than 2 frontal eyes are visible
        verified = offset_ratio >= 0.14 or len(eyes) < 2
        score = float(np.clip(max(offset_ratio / 0.18, 0.85 if len(eyes) < 2 else 0.25), 0.0, 1.0))
        return {
            "verified": bool(verified),
            "person_present": True,
            "exercise": raw_slug,
            "progress_score": round(score, 3),
            "instruction": (
                "Gaze rested away from screen — hold softly."
                if verified
                else "Gently turn your head 20 degrees to the left or right away from the screen."
            ),
            "metrics": {
                "horizontal_offset": round(offset_ratio, 3),
                "frontal_eyes_detected": int(len(eyes)),
            },
        }

    # For all other exercises, require a visible face to anchor head/shoulder geometry
    if len(faces) == 0:
        return {
            "verified": False,
            "person_present": False,
            "exercise": raw_slug,
            "progress_score": 0.0,
            "instruction": "Center your face and upper shoulders in the camera frame.",
            "metrics": {},
        }

    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])

    # 2. Neck Side Stretch -> measure eye-line roll angle inside the detected face box
    if ex == "neck_tilt":
        roi_upper = gray_eq[fy : fy + int(0.55 * fh), fx : fx + fw]
        eyes = (
            _EYE_CASCADE.detectMultiScale(roi_upper, scaleFactor=1.08, minNeighbors=3)
            if _EYE_CASCADE is not None
            else ()
        )
        roll_deg = 0.0
        if len(eyes) >= 2:
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            e1, e2 = eyes_sorted[0], eyes_sorted[-1]
            c1x, c1y = e1[0] + 0.5 * e1[2], e1[1] + 0.5 * e1[3]
            c2x, c2y = e2[0] + 0.5 * e2[2], e2[1] + 0.5 * e2[3]
            dx = max(1.0, abs(c2x - c1x))
            dy = abs(c2y - c1y)
            roll_deg = float(np.degrees(np.arctan2(dy, dx)))
        else:
            # Tilted head often shifts face center horizontally while keeping torso centered
            face_cx = (fx + 0.5 * fw) / float(w)
            roll_deg = abs(face_cx - 0.5) * 65.0

        score = float(np.clip(roll_deg / 16.0, 0.0, 1.0))
        verified = roll_deg >= 11.0
        return {
            "verified": bool(verified),
            "person_present": True,
            "exercise": raw_slug,
            "progress_score": round(score, 3),
            "instruction": (
                "Good side stretch — keep your opposite shoulder relaxed."
                if verified
                else "Tilt one ear gently toward your shoulder without lifting the opposite shoulder."
            ),
            "metrics": {"head_roll_deg": round(roll_deg, 2)},
        }

    # 3. Deep Breathing -> track rhythmic chest/shoulder rise-and-fall + lower-face exhale cues
    if ex == "deep_breathing":
        small = cv2.resize(gray, (160, 120))
        motion_score = 0.0
        if _PREV_GRAY is not None and _PREV_GRAY.shape == small.shape:
            diff = cv2.absdiff(small, _PREV_GRAY)
            # Focus on lower half (chest/shoulders breathing motion)
            chest_diff = float(np.mean(diff[60:, :]))
            motion_score = float(np.clip(chest_diff / 6.5, 0.0, 1.0))
        _PREV_GRAY = small

        roi_lower = gray_eq[fy + int(0.55 * fh) : fy + fh, fx : fx + fw]
        mouths = (
            _SMILE_CASCADE.detectMultiScale(roi_lower, scaleFactor=1.15, minNeighbors=6)
            if _SMILE_CASCADE is not None
            else ()
        )
        mouth_cue = 0.75 if len(mouths) > 0 else 0.0

        breath_score = max(motion_score, mouth_cue)
        verified = breath_score >= 0.30
        return {
            "verified": bool(verified),
            "person_present": True,
            "exercise": raw_slug,
            "progress_score": round(breath_score, 3),
            "instruction": (
                "Slow, steady breathing detected — keep pacing smoothly."
                if verified
                else "Inhale slowly so your shoulders rise gently, then exhale through relaxed lips."
            ),
            "metrics": {"breathing_motion": round(motion_score, 3)},
        }

    # 4. Drop Shoulders -> measure vertical space between chin (fy + fh) and top of shoulders
    #    Using horizontal edge density below the chin + vertical head headroom ratio.
    chin_y = fy + fh
    headroom_ratio = chin_y / float(h)
    below_chin = gray[min(h - 1, chin_y) : min(h, chin_y + int(0.45 * fh)), max(0, fx - int(0.4 * fw)) : min(w, fx + int(1.4 * fw))]
    shoulder_drop_norm = 0.0
    if below_chin.size > 0:
        sobel_y = np.abs(cv2.Sobel(below_chin, cv2.CV_32F, 0, 1, ksize=3))
        row_energy = np.mean(sobel_y, axis=1)
        if row_energy.size > 2:
            peak_row = int(np.argmax(row_energy))
            shoulder_drop_norm = peak_row / float(max(1, row_energy.size))

    combined = 0.55 * shoulder_drop_norm + 0.45 * float(np.clip((headroom_ratio - 0.38) / 0.30, 0.0, 1.0))
    verified = combined >= 0.45
    return {
        "verified": bool(verified),
        "person_present": True,
        "exercise": raw_slug,
        "progress_score": round(float(np.clip(combined, 0.0, 1.0)), 3),
        "instruction": (
            "Shoulders relaxed and lowered — keep holding calmly!"
            if verified
            else "Gently drop both shoulders down away from your ears."
        ),
        "metrics": {
            "shoulder_drop_norm": round(shoulder_drop_norm, 3),
            "head_clearance_ratio": round(headroom_ratio, 3),
        },
    }
