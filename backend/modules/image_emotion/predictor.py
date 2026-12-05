"""
modules/image_emotion/predictor.py — Public interface (v6: Clinical Visual Indicators).

CHANGES IN v6
-------------
* Integrates clinical_metrics.compute_visual_clinical_indicators() across:
    1. Single static images (_predict_from_bgr)
    2. Live rolling webcam frames (predict_frame with PersonTracker history)
    3. Full video files (process_video per-track clinical summaries)
* Exposes top-level `clinical_indicators` dict in every prediction payload so
  backend/app.py and React dashboards consume fused ViT + AU + Pose metrics directly.
* Preserves 100% backward compatibility with all existing v5 keys and schemas.
"""
import datetime as _dt
import io
import logging
import os
import threading
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from .clinical_metrics import compute_visual_clinical_indicators
from .config import (
    AMBIGUITY_MARGIN_THRESHOLD, AU_ACTIVE_MIN_INTENSITY, DIAGNOSTIC_DISCLAIMER,
    EMOTION_LABELS, HAND_FACE_OCCLUSION_DISTANCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD, LOW_RESOLUTION_FACE_SIZE_PX, MAX_IMAGE_SIZE_BYTES,
    MIN_PREDICTION_CONFIDENCE,
    SUPPORTED_IMAGE_FORMATS, SUPPORTED_VIDEO_FORMATS, TRACK_HISTORY_WINDOW,
    TRACK_IOU_MATCH_THRESHOLD, TRACK_MAX_MISSED_FRAMES, VIDEO_SAMPLE_FPS,
)
from .detector import FaceBox, FaceDetector, crop_face_padded
from .rppg import estimate_rppg_hrv, resize_bounded
from .quality import assess_crop_quality
from ..fusion.calibration import bounded_temperature, temperature_scale_probabilities

logger = logging.getLogger("mindcare.image_emotion.predictor")

_detector: Optional[FaceDetector] = None
_detector_lock = threading.Lock()

_RPPG_MAX_FRAMES = 900  # cap sampled frames held in memory for the rPPG branch

AU_DESCRIPTIONS = {
    "AU01": ("eyebrows", "inner brow raise"),
    "AU02": ("eyebrows", "outer brow raise"),
    "AU04": ("eyebrows", "brow lowering"),
    "AU05": ("eyes", "upper eyelid raise"),
    "AU06": ("eyes", "cheek raise / crow's-feet"),
    "AU07": ("eyes", "eyelid tightening"),
    "AU09": ("nose", "nose wrinkling"),
    "AU12": ("mouth", "lip-corner pull"),
    "AU15": ("mouth", "lip-corner depression"),
    "AU17": ("mouth", "chin raise"),
    "AU20": ("mouth", "lip stretch"),
    "AU23": ("mouth", "lip tightening"),
    "AU26": ("mouth", "jaw drop"),
    "AU43": ("eyes", "eyelid closure / eyes closing"),
}

EXPECTED_AUS_BY_EMOTION = {
    "anger": {"AU04", "AU05", "AU07", "AU23"},
    "disgust": {"AU09"},
    "fear": {"AU01", "AU02", "AU04", "AU05", "AU07", "AU20", "AU26"},
    "happy": {"AU06", "AU12"},
    "neutral": set(),
    "sad": {"AU01", "AU04", "AU15", "AU17"},
    "surprise": {"AU01", "AU02", "AU05", "AU26"},
}

_LOWER_FACE_AUS = {"AU15", "AU17", "AU23", "AU26"}
_VISUAL_STERN_GUARD = os.environ.get("MINDCARE_VISUAL_STERN_GUARD", "1") != "0"
_VISUAL_STERN_MAX_SHIFT = float(os.environ.get("MINDCARE_STERN_MAX_SHIFT", "0.60"))
_VISUAL_STERN_NO_AU_SHIFT = float(os.environ.get("MINDCARE_STERN_NO_AU_SHIFT", "0.30"))
_VISUAL_STERN_MIN_ANGER = 0.35
_VISUAL_ANGER_SUPPORT_FULL = 0.30


class ImageValidationError(ValueError):
    pass


def _explain_prediction(
    emotion: str,
    probs: dict,
    au_data: dict,
    attn_regions: dict | None = None,
) -> dict:
    """Describe active AU and ViT attention evidence for the selected emotion."""
    clean_probs = []
    for value in (probs or {}).values():
        if value is None or isinstance(value, bool):
            continue
        try:
            fval = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            clean_probs.append(fval)

    ranked_probs = sorted(clean_probs, reverse=True)
    top1_prob = ranked_probs[0] if ranked_probs else 0.0
    top2_prob = ranked_probs[1] if len(ranked_probs) > 1 else 0.0
    confidence_margin = top1_prob - top2_prob

    expected_aus = EXPECTED_AUS_BY_EMOTION.get(str(emotion).lower(), set())
    supporting_features = []
    conflicting_features = []
    regions_order = ("eyebrows", "eyes", "nose", "mouth")
    region_evidence = {region: 0.0 for region in regions_order}

    au_payload = au_data if isinstance(au_data, dict) else {}
    aus = au_payload.get("aus") if isinstance(au_payload.get("aus"), dict) else {}
    low_confidence_aus = set(au_payload.get("low_confidence_aus") or [])

    for au, (region, feature) in AU_DESCRIPTIONS.items():
        if au in low_confidence_aus or region not in region_evidence:
            continue
        raw_intensity = aus.get(au)
        if raw_intensity is None or isinstance(raw_intensity, bool):
            continue
        try:
            intensity = float(raw_intensity)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(intensity) or intensity < AU_ACTIVE_MIN_INTENSITY:
            continue

        supports_predicted = au in expected_aus
        item = {
            "au": au,
            "region": region,
            "feature": feature,
            "intensity": round(intensity, 4),
            "supports_predicted": supports_predicted,
        }
        if supports_predicted:
            supporting_features.append(item)
            region_evidence[region] += intensity
        else:
            conflicting_features.append(item)
            region_evidence[region] += 0.35 * intensity

    attention_aliases = {
        "brows_forehead": "eyebrows",
        "mouth_jaw": "mouth",
    }
    if isinstance(attn_regions, dict):
        for key, value in attn_regions.items():
            region = attention_aliases.get(key, key)
            if region not in region_evidence or value is None or isinstance(value, bool):
                continue
            try:
                weight = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(weight) and weight > 0.0:
                region_evidence[region] += 0.5 * weight

    total_evidence = sum(region_evidence.values())
    if total_evidence > 0.0:
        normalized_regions = {
            region: score / total_evidence
            for region, score in region_evidence.items()
        }
    else:
        normalized_regions = {region: 0.0 for region in regions_order}

    primary_regions = [
        {"region": region, "score": round(min(1.0, max(0.0, score)), 4)}
        for region, score in sorted(
            normalized_regions.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    supporting_features.sort(key=lambda item: (-item["intensity"], item["au"]))
    conflicting_features.sort(key=lambda item: (-item["intensity"], item["au"]))

    def describe_features(features):
        return ", ".join(
            f"{item['feature']} ({item['au']}={item['intensity']:.2f})"
            for item in features[:2]
        )

    summary = f"Predicted '{emotion}'"
    if supporting_features:
        summary += f" driven by {describe_features(supporting_features)}"
    else:
        summary += " with no active expected AU cues"
    if conflicting_features:
        summary += f"; conflicting cues: {describe_features(conflicting_features)}"
    summary += "."

    tight_margin = confidence_margin < AMBIGUITY_MARGIN_THRESHOLD
    low_confidence = top1_prob < LOW_CONFIDENCE_THRESHOLD
    occluded_regions = au_payload.get("occluded_regions") or []
    lower_face_occluded = "lower_face" in occluded_regions
    low_resolution = bool(au_payload.get("low_resolution"))

    max_support = supporting_features[0]["intensity"] if supporting_features else 0.0
    max_conflict = conflicting_features[0]["intensity"] if conflicting_features else 0.0
    strong_conflict = (
        max_conflict >= 0.50
        and max_conflict > max_support + 0.15
        and not (top1_prob >= 0.70 and confidence_margin >= AMBIGUITY_MARGIN_THRESHOLD)
    )

    reliability_notes = []
    if lower_face_occluded:
        reliability_notes.append(
            "Possible lower-face/hand occlusion; mouth and jaw AU cues were suppressed."
        )
    if low_resolution:
        reliability_notes.append(
            f"Face resolution is below {LOW_RESOLUTION_FACE_SIZE_PX}px; AU reliability is reduced."
        )
    if tight_margin:
        reliability_notes.append(
            f"Top-two probability margin is tight ({confidence_margin:.2f}); class separation is uncertain."
        )
    if low_confidence:
        reliability_notes.append(
            f"Top class probability is below the {LOW_CONFIDENCE_THRESHOLD:.2f} confidence indicator threshold."
        )
    if conflicting_features:
        reliability_notes.append("Active AU cues conflict with the selected emotion.")
    if reliability_notes:
        summary += " Reliability caveats: " + " ".join(reliability_notes)

    is_ambiguous = bool(
        tight_margin
        or low_confidence
        or lower_face_occluded
        or low_resolution
        or strong_conflict
    )

    return {
        "summary": summary,
        "confidence_margin": round(confidence_margin, 4),
        "ambiguous": is_ambiguous,
        "occlusion_warning": (
            "Possible lower-face/hand occlusion; mouth and jaw AU cues were suppressed."
            if lower_face_occluded else None
        ),
        "reliability_notes": reliability_notes,
        "primary_regions": primary_regions,
        "supporting_features": supporting_features,
        "conflicting_features": conflicting_features,
    }


def _get_detector() -> FaceDetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = FaceDetector()
    return _detector


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _empty_clinical_indicators() -> dict:
    return {
        "affective_flatness": 0.0,
        "psychomotor_slumping": 0.0,
        "masked_affect": 0.0,
        "upper_face_tension": 0.0,
        "au_grounded": False,
        "pose_grounded": False,
        "evidence": [],
    }


def _empty_result(reason: str, num_faces: int = 0, faces: Optional[list] = None) -> Dict:
    return {
        "face_detected": False,
        "num_faces": num_faces,
        "emotion": None,
        "confidence": 0.0,
        "probabilities": {},
        "attention_regions": None,
        "explanation": None,
        "faces": faces or [],
        "reason": reason,
        "timestamp": _utc(),
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
        "is_diagnosis": False,
        "au": {"available": False, "reason": "no_face"},
        "clinical_indicators": _empty_clinical_indicators(),
        "observation_report": None,
        "visual_reliability": 0.0,
    }


def _load_image_bgr_from_path(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise ImageValidationError(f"Image file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_IMAGE_FORMATS:
        raise ImageValidationError(f"Unsupported image format '{ext}'.")
    if os.path.getsize(path) > MAX_IMAGE_SIZE_BYTES:
        raise ImageValidationError(f"Image exceeds max size of {MAX_IMAGE_SIZE_BYTES} bytes.")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError(f"Could not decode image: {path}")
    return img


def _load_image_bgr_from_bytes(raw: bytes) -> np.ndarray:
    if not raw:
        raise ImageValidationError("Empty image data.")
    if len(raw) > MAX_IMAGE_SIZE_BYTES:
        raise ImageValidationError(f"Image exceeds max size of {MAX_IMAGE_SIZE_BYTES} bytes.")
    try:
        pil = Image.open(io.BytesIO(raw))
        pil = Image.composite(pil.convert("RGBA"), Image.new("RGBA", pil.size, "white"),
                              pil.convert("RGBA")).convert("RGB") \
            if pil.mode in ("RGBA", "LA", "P") else pil.convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ImageValidationError(f"Could not decode image: {exc}") from exc


def _pose_for(image_bgr: np.ndarray, box: FaceBox) -> dict:
    try:
        from .pose import compute_static_pose_features, extract_pose_landmarks
        landmarks = extract_pose_landmarks(image_bgr, box)
        features = compute_static_pose_features(landmarks) or {}
        features["_lower_face_hand_occlusion"] = _has_hand_near_lower_face(landmarks, box)
        return features
    except Exception as exc:
        logger.debug("Pose unavailable: %s", exc)
        return {}


def _has_hand_near_lower_face(landmarks: Optional[dict], box: FaceBox) -> bool:
    if not isinstance(landmarks, dict):
        return False
    x_min, x_max = box.x - 0.15 * box.w, box.x + 1.15 * box.w
    y_min, y_max = box.y + 0.45 * box.h, box.y + 1.15 * box.h
    for wrist in (landmarks.get("left_wrist"), landmarks.get("right_wrist")):
        if wrist is None:
            continue
        try:
            x, y = float(wrist[0]), float(wrist[1])
        except (TypeError, ValueError, IndexError):
            continue
        if np.isfinite(x) and np.isfinite(y) and x_min <= x <= x_max and y_min <= y <= y_max:
            return True
    return False


def _apply_au_reliability(au_data: dict, box: FaceBox, pose_data: dict) -> dict:
    """Mask AUs that are unreliable at low resolution or during lower-face occlusion."""
    data = dict(au_data) if isinstance(au_data, dict) else {}
    aus = dict(data.get("aus") or {})
    proxies = dict(data.get("geometric_proxies") or {})
    width, height = max(0, int(box.w)), max(0, int(box.h))
    low_resolution = min(width, height) < LOW_RESOLUTION_FACE_SIZE_PX

    hand_near_lower_face = bool((pose_data or {}).get("_lower_face_hand_occlusion"))
    distance = (pose_data or {}).get("min_wrist_to_face_dist_norm")
    if not hand_near_lower_face and distance is not None:
        try:
            hand_near_lower_face = (
                np.isfinite(float(distance))
                and float(distance) < HAND_FACE_OCCLUSION_DISTANCE_THRESHOLD
            )
        except (TypeError, ValueError):
            pass

    occluded_regions = list(data.get("occluded_regions") or [])
    if hand_near_lower_face and "lower_face" not in occluded_regions:
        occluded_regions.append("lower_face")

    low_confidence_aus = set(data.get("low_confidence_aus") or [])
    if low_resolution:
        low_confidence_aus.update(
            name for name, value in {**aus, **proxies}.items() if value is not None
        )
        for name in aus:
            aus[name] = None
        for name in proxies:
            proxies[name] = None
    elif hand_near_lower_face:
        low_confidence_aus.update(
            name for name in _LOWER_FACE_AUS if name in aus or name in proxies
        )
        for name in _LOWER_FACE_AUS:
            if name in aus:
                aus[name] = None
            if name in proxies:
                proxies[name] = None

    try:
        reliability = float(data.get("landmark_reliability", 1.0))
    except (TypeError, ValueError):
        reliability = 1.0
    if not np.isfinite(reliability):
        reliability = 0.0
    if not data.get("available"):
        reliability = 0.0
    reliability = min(
        reliability,
        min(width, height) / float(LOW_RESOLUTION_FACE_SIZE_PX),
    )
    if hand_near_lower_face:
        reliability *= 0.7

    active = [
        item for item in data.get("active_aus", [])
        if isinstance(item, dict) and item.get("name") not in low_confidence_aus
    ]
    valid_values = [value for value in aus.values() if value is not None]
    if not valid_values:
        valid_values = [value for value in proxies.values() if value is not None]

    data.update({
        "aus": aus,
        "occluded_regions": occluded_regions,
        "low_confidence_aus": sorted(low_confidence_aus),
        "landmark_reliability": round(max(0.0, min(1.0, reliability)), 4),
        "low_resolution": low_resolution,
        "face_resolution_px": [width, height],
        "active_aus": active,
    })
    if "geometric_proxies" in data:
        data["geometric_proxies"] = proxies
    summary = dict(data.get("summary") or {})
    summary["n_active"] = len(active)
    summary["mean_intensity"] = (
        round(float(np.mean(valid_values)), 4) if valid_values else None
    )
    data["summary"] = summary
    return data


def _au_for(image_bgr: np.ndarray, box: FaceBox) -> dict:
    """AU branch — never raises; returns stub if py-feat unavailable."""
    try:
        from .au_detector import detect_au
        return detect_au(image_bgr, face_hint=(box.x, box.y, box.w, box.h))
    except Exception as exc:
        logger.debug("AU unavailable: %s", exc)
        return {"available": False, "reason": str(exc), "aus": {}, "active_aus": [],
                "summary": {"n_active": 0, "mean_intensity": None}}


def _public_face(e: dict, low_conf_floor: Optional[float] = None) -> dict:
    """Unified face schema. Applies low-confidence gate to emotion_raw."""
    b, q = e["box"], e["quality"]
    emo = e["emotion_raw"]
    low_conf = False
    if emo is not None and low_conf_floor is not None and emo["confidence"] < low_conf_floor:
        low_conf = True
        emo = {"emotion": None, "confidence": emo["confidence"],
               "probabilities": {k: 1.0 / len(EMOTION_LABELS) for k in EMOTION_LABELS},
               "top3": [], "gated": True}
    out = {
        "bbox": [b.x, b.y, b.w, b.h],
        "detector_confidence": round(b.confidence, 3),
        "quality": {"blur_variance": q.blur_variance if q else 0.0,
                    "brightness_mean": q.brightness_mean if q else 0.0,
                    "is_acceptable": bool(q and q.is_acceptable),
                    "reasons": q.reasons if q else ["empty_crop"]},
        "emotion_raw": emo,
        "low_confidence": low_conf,
    }
    if "track_id" in e:
        out["track_id"] = e["track_id"]
    return out

def _build_observation_report(
    primary_face: dict,
    au: dict,
    pose: dict,
    emotion: Optional[str],
    confidence: float,
    clinical_indicators: Optional[dict],
) -> dict:
    """
    Packages observable facial/body signals and fused behavioral indicators
    for a clinician to interpret, plus structured indicator descriptions and
    non-diagnostic screening correlations for audio/text cross-comparison.
    """
    indicators = clinical_indicators if isinstance(clinical_indicators, dict) else {}
    au_data = au if isinstance(au, dict) else {}
    pose_data = pose if isinstance(pose, dict) else {}

    def indicator_value(primary: str, alias: str) -> float:
        value = indicators.get(primary)
        if value is None:
            value = indicators.get(alias)
        try:
            value = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            return 0.0
        return value if np.isfinite(value) else 0.0

    flat = indicator_value("affective_flatness", "Flatness")
    slump = indicator_value("psychomotor_slumping", "Slumping")
    mask = indicator_value("masked_affect", "MaskedSmile")
    tension = indicator_value("facial_tension", "Tension")
    aus = au_data.get("aus") or {}

    descriptions: List[str] = []
    possible_conditions: List[Dict[str, str]] = []
    cross_modal_checks: List[str] = []

    emo_label = emotion or "uncertain"
    conf_tier = "high" if confidence >= 0.70 else ("moderate" if confidence >= 0.50 else "low/ambiguous")
    descriptions.append(
        f"Primary observed facial expression is '{emo_label}' with {conf_tier} confidence ({confidence:.2f})."
    )
    probabilities = (
        primary_face.get("emotion_raw", {}).get("probabilities", {})
        if isinstance(primary_face.get("emotion_raw"), dict) else {}
    )
    ranked_probabilities = sorted(
        (float(value) for value in probabilities.values()),
        reverse=True,
          )
    confidence_margin = (
        ranked_probabilities[0] - ranked_probabilities[1]
        if len(ranked_probabilities) > 1 else 0.0
    )
    reliability_notes = []
    if "lower_face" in (au_data.get("occluded_regions") or []):
        reliability_notes.append(
            "Possible lower-face/hand occlusion; mouth and jaw AU cues were suppressed."
        )
    if au_data.get("low_resolution"):
        reliability_notes.append(
            f"Face resolution is below {LOW_RESOLUTION_FACE_SIZE_PX}px; AU reliability is reduced."
        )
    if confidence_margin < AMBIGUITY_MARGIN_THRESHOLD:
        reliability_notes.append(
            f"Top-two probability margin is tight ({confidence_margin:.2f}); emotion class separation is uncertain."
        )
    if reliability_notes:
        descriptions.extend(reliability_notes)
    occlusion_warning = (
        "Possible lower-face/hand occlusion; mouth and jaw AU cues were suppressed."
        if "lower_face" in (au_data.get("occluded_regions") or []) else None
    )

    # 1. Affective Flatness
    if flat >= 0.50:
        descriptions.append(
            f"Elevated affective flatness ({flat:.2f}): reduced overall facial muscle expressivity."
        )
        possible_conditions.append({
            "pattern": "Blunted / Restricted Affect",
            "correlations": "Depressive mood states, emotional exhaustion, severe fatigue, or medication side effects.",
            "severity": "elevated" if flat >= 0.70 else "moderate",
        })
        cross_modal_checks.append("Compare with audio pitch monotony, slower speech rate, and low-energy text sentiment.")
    else:
        descriptions.append(f"Affective flatness is within typical range ({flat:.2f}).")

    # 2. Psychomotor Slumping
    if slump >= 0.35:
        descriptions.append(
            f"Notable psychomotor slumping ({slump:.2f}): downward mouth-corner/eyelid droop or head/torso flexion."
        )
        possible_conditions.append({
            "pattern": "Psychomotor Retardation / Low-Energy Posture",
            "correlations": "Low mood, burnout, sleep deprivation, or physical fatigue.",
            "severity": "elevated" if slump >= 0.50 else "moderate",
        })
        cross_modal_checks.append("Compare with audio pause duration, vocal energy drop, and fatigue/hopelessness cues in text.")
    else:
        descriptions.append(f"Psychomotor slumping is minimal ({slump:.2f}).")

    # 3. Masked Affect (Non-Duchenne Smile)
    if mask >= 0.35:
        au12 = aus.get("AU12")
        au06 = aus.get("AU06")
        au_note = f" (AU12={au12:.2f} vs AU06={au06:.2f})" if (au12 is not None and au06 is not None) else ""
        descriptions.append(
            f"Masked affect / non-Duchenne smile detected ({mask:.2f}){au_note}: lip-corner pull without eye-cheek engagement."
        )
        possible_conditions.append({
            "pattern": "Affective Masking / Incongruent Positive Expression",
            "correlations": "Social masking of underlying distress, concealed sadness, or polite compliance under stress.",
            "severity": "elevated" if mask >= 0.50 else "moderate",
        })
        cross_modal_checks.append("Priority cross-check: compare against sad/anxious vocal tone or negative text disclosures (incongruence marker).")
    else:
        descriptions.append(f"No significant masked affect observed ({mask:.2f}).")

    # 4. Facial / Somatic Tension
    if tension >= 0.45:
        descriptions.append(
            f"Elevated facial muscle tension ({tension:.2f}): brow lowering, lid tightening, or lip pressing."
        )
        possible_conditions.append({
            "pattern": "Somatic / Autonomic Facial Tension",
            "correlations": "Acute psychological stress, anxiety, agitation, frustration, or cognitive strain.",
            "severity": "elevated" if tension >= 0.65 else "moderate",
        })
        cross_modal_checks.append("Compare with elevated vocal pitch/jitter, rapid speech rate, and worry/agitation markers in text.")
    else:
        descriptions.append(f"Facial muscle tension is low-to-typical ({tension:.2f}).")

    if not possible_conditions:
        possible_conditions.append({
            "pattern": "No Elevated Visual Distress Indicators",
            "correlations": "Baseline or regulated affective state in this visual sample.",
            "severity": "low",
        })

    printable_lines = [
        "VISUAL BEHAVIORAL OBSERVATION REPORT",
        "-" * 42,
        *[f"• {d}" for d in descriptions],
        "",
        "POSSIBLE SCREENING CORRELATIONS (NON-DIAGNOSTIC):",
        *[
            f"• [{c['severity'].upper()}] {c['pattern']}: {c['correlations']}"
            for c in possible_conditions
        ],
    ]
    if cross_modal_checks:
        printable_lines.extend(["", "RECOMMENDED AUDIO / TEXT CROSS-CHECKS:", *[f"• {x}" for x in cross_modal_checks]])

    return {
        "observation_type": "facial_behavior_metrics",
        "not_a_diagnosis": True,
        "primary_emotion": emotion,
        "emotion_confidence": round(confidence, 3),
        "clinical_indicators": clinical_indicators,
        "indicator_descriptions": descriptions,
        "occlusion_warning": occlusion_warning,
        "reliability_notes": reliability_notes,
        "possible_conditions": possible_conditions,
        "cross_modal_checks": cross_modal_checks,
        "printable_report": "\n".join(printable_lines),
        "facial_action_units": {
            "available": au_data.get("available", False),
            "n_active": (au_data.get("summary") or {}).get("n_active", 0),
            "mean_intensity": (au_data.get("summary") or {}).get("mean_intensity"),
            "active": au_data.get("active_aus", []),
            "note": "Action Units are FACS-standard facial muscle measurements; "
                    "interpretation is for a qualified professional.",
        },
        "body_kinematics": {
            "torso_flexion_deg": pose_data.get("torso_flexion_deg"),
            "shoulder_symmetry_deg": pose_data.get("shoulder_symmetry_deg"),
            "min_wrist_to_face_dist_norm": pose_data.get("min_wrist_to_face_dist_norm"),
        },
        "quality_flags": (primary_face.get("quality") or {}).get("reasons", []),
        "clinician_note_template": (
            "Observed: emotion={emo} (conf={conf:.2f}); "
            "flatness={flat:.2f}; slumping={slump:.2f}; masked_affect={mask:.2f}; "
            "active AUs={n_au}; torso_flexion={tf}deg. "
            "Recommend professional evaluation if concern persists."
        ).format(
            emo=emo_label,
            conf=confidence,
            flat=flat,
            slump=slump,
            mask=mask,
            n_au=(au_data.get("summary") or {}).get("n_active", 0),
            tf=pose_data.get("torso_flexion_deg"),
        ),
    }


def _analyze_faces(image_bgr: np.ndarray) -> List[dict]:
    """Detect and classify padded crops from the original, unenhanced frame."""
    boxes = _get_detector().detect(image_bgr)
    entries, to_classify = [], []
    for box in boxes:
        crop = crop_face_padded(image_bgr, box)
        quality = assess_crop_quality(crop) if crop is not None else None
        entry = {"box": box, "crop": crop, "quality": quality, "emotion_raw": None}
        if crop is not None and quality is not None and quality.is_acceptable:
            to_classify.append(entry)
        entries.append(entry)
    if to_classify:
        from .model import classify_faces_batch
        results = classify_faces_batch([entry["crop"] for entry in to_classify])
        for entry, result in zip(to_classify, results):
            entry["emotion_raw"] = _calibrated_emotion_result(result)
    return entries


def _predict_from_bgr(image_bgr: np.ndarray, debug: bool = False) -> Dict:
    entries = _analyze_faces(image_bgr)
    if not entries:
        reason = _get_detector().unavailable_reason
        return _empty_result(reason or "No face detected in the provided image.")

    classified = [e for e in entries if e["emotion_raw"]]
    if not classified:
        why = sorted({r for e in entries if e["quality"] for r in e["quality"].reasons})
        return _empty_result(
            f"Face found but skipped by the quality gate ({', '.join(why) or 'unknown'}).",
            num_faces=len(entries),
            faces=[_public_face(e) for e in entries],
        ) | {"face_detected": True}

    prim = max(classified, key=lambda e: e["box"].confidence * e["box"].w * e["box"].h)
    raw = prim["emotion_raw"]
    below_floor = raw["confidence"] < MIN_PREDICTION_CONFIDENCE
    probs = (
        {k: 1.0 / len(EMOTION_LABELS) for k in EMOTION_LABELS}
        if below_floor
        else raw["probabilities"]
    )

    pose_data = _pose_for(image_bgr, prim["box"])
    au_data = _apply_au_reliability(
        _au_for(image_bgr, prim["box"]), prim["box"], pose_data
    )
    pose_data.pop("_lower_face_hand_occlusion", None)

    pre_guard_probs = dict(probs)                       # temperature-calibrated, BEFORE the stern-vs-anger guard
    stern_info = {"applied": False, "anger_support": None, "moved": 0.0}
    if not below_floor:
        probs, stern_info = _apply_visual_stern_guard(probs, au_data)
        probs = _refine_surprise_vs_sad(probs, au_data)
        probs = _resolve_au_ambiguity(probs, au_data)
        ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
        raw.update({
            "emotion": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 4),
            "probabilities": probs,
            "top3": [[label, round(value, 4)] for label, value in ranked[:3]],
        })

    faces_pub = [
        _public_face(e, low_conf_floor=MIN_PREDICTION_CONFIDENCE)
        for e in entries
    ]

    clinical = compute_visual_clinical_indicators(probs, au_data, pose_data)
    out = {
        "face_detected": True,
        "num_faces": len(entries),
        "faces": faces_pub,
        "attention_regions": raw.get("attention_regions"),
        "model_agreement": raw.get("model_agreement"),
        "ensemble_models": raw.get("ensemble_models"),
        "probabilities": probs,
        "emotion_distribution": probs,
        "dominant_emotion": None if below_floor else raw["emotion"],
        "top3": [] if below_floor else raw["top3"],
        "pose": pose_data,
        "au": au_data,
        "clinical_indicators": clinical,
        "timestamp": _utc(),
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
        "is_diagnosis": False,
        "note": (
            "Observed facial expression + AU + posture indicators, "
            "not a mental-health assessment."
        ),
    }

    if below_floor:
        out.update({
            "emotion": None,
            "confidence": raw["confidence"],
            "reason": (
                f"Top confidence {raw['confidence']:.2f} below floor "
                f"{MIN_PREDICTION_CONFIDENCE:.2f}."
            ),
        })
    else:
        out.update({
            "emotion": raw["emotion"],
            "confidence": raw["confidence"],
        })

    prim_pub_idx = entries.index(prim)
    out["observation_report"] = _build_observation_report(
        faces_pub[prim_pub_idx],
        out["au"],
        out["pose"],
        out.get("emotion"),
        out.get("confidence", 0.0),
        clinical,
    )
    out["explanation"] = _explain_prediction(
        emotion=out.get("emotion") or raw["emotion"],
        probs=out["probabilities"],
        au_data=out["au"],
        attn_regions=out.get("attention_regions"),
    )
    out["ambiguous"] = out["explanation"]["ambiguous"]
    out["visual_reliability"] = compute_visual_reliability(out)
    # Report that the stern guard ALREADY ran here, so video aggregation does not apply it a second time (it would compound).
    out["stern_guard"] = stern_info
    out["probabilities_pre_guard"] = pre_guard_probs

    if debug:
        from .model import debug_classify
        debug_data = debug_classify(prim["crop"], verbose=False)
        debug_data["explanation"] = out["explanation"]
        debug_data["observation_report"] = out["observation_report"]
        debug_data["ambiguous"] = out["ambiguous"]
        out["debug"] = debug_data

    return out


def predict(image_path: str, debug: bool = False) -> Dict:
    try:
        return _predict_from_bgr(
            _load_image_bgr_from_path(image_path),
            debug=debug,
        )
    except ImageValidationError as exc:
        return _empty_result(str(exc))


def predict_bytes(raw_bytes: bytes, debug: bool = False) -> Dict:
    try:
        return _predict_from_bgr(
            _load_image_bgr_from_bytes(raw_bytes),
            debug=debug,
        )
    except ImageValidationError as exc:
        return _empty_result(str(exc))


def predict_image_emotion(image_bgr: np.ndarray, debug: bool = False) -> Dict:
    """Predict visual emotion directly from an OpenCV BGR frame."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
        or image_bgr.dtype != np.uint8
    ):
        raise ImageValidationError("Expected a non-empty three-channel uint8 BGR image.")
    try:
        return _predict_from_bgr(image_bgr, debug=debug)
    except (ImportError, OSError, cv2.error) as exc:
        logger.warning("Visual emotion prediction unavailable: %s", exc)
        return _empty_result(f"Visual emotion prediction unavailable: {exc}")


def _au_strength(au_data: dict, name: str) -> Optional[float]:
    if name in set((au_data or {}).get("low_confidence_aus") or []):
        return None
    values = (au_data or {}).get("aus") or {}
    if values.get(name) is None:
        values = (au_data or {}).get("geometric_proxies") or {}
    try:
        value = float(values.get(name))
    except (TypeError, ValueError):
        return None
    return min(1.0, max(0.0, value)) if np.isfinite(value) else None


def _apply_visual_stern_guard(
    probabilities: dict,
    au_data: Optional[dict],
    enabled: bool = _VISUAL_STERN_GUARD,
    max_shift: float = _VISUAL_STERN_MAX_SHIFT,
    no_au_shift: float = _VISUAL_STERN_NO_AU_SHIFT,
    min_anger: float = _VISUAL_STERN_MIN_ANGER,
    support_full: float = _VISUAL_ANGER_SUPPORT_FULL,
) -> tuple[dict, dict]:
    """Move unsupported anger probability to neutral; ignore uncalibrated AU proxies."""
    info = {"applied": False, "anger_support": None, "moved": 0.0}
    normalized = _normalize_probabilities(probabilities) if isinstance(probabilities, dict) else {}
    if not normalized:
        return probabilities, info
    anger_label = "angry" if "angry" in normalized else "anger"
    if (
        not enabled
        or anger_label not in normalized
        or not np.isfinite(normalized[anger_label])
        or normalized[anger_label] < min_anger
        or "neutral" not in normalized
    ):
        return normalized, info

    support = None
    if isinstance(au_data, dict) and au_data.get("available") and au_data.get("calibrated") is not False:
        values = [_au_strength(au_data, name) for name in ("AU04", "AU05", "AU07", "AU23")]
        known = [value for value in values if value is not None]
        support = max(known) if known else None
    info["anger_support"] = None if support is None else round(support, 3)
    if support is None:
        shift_fraction = no_au_shift
    else:
        shift_fraction = max_shift * float(np.clip((support_full - support) / support_full, 0.0, 1.0))
    moved = normalized[anger_label] * float(np.clip(shift_fraction, 0.0, 1.0))
    if moved <= 1e-6:
        return normalized, info
    adjusted = dict(normalized)
    adjusted[anger_label] -= moved
    adjusted["neutral"] += moved
    info.update({"applied": True, "moved": round(moved, 4)})
    return adjusted, info


def _normalize_probabilities(probs: dict) -> dict:
    values = {}
    for label, value in probs.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            values[label] = max(0.0, numeric)
    total = sum(values.values())
    return {label: value / total for label, value in values.items()} if total > 0 else {}


def calibrate_probabilities(probs: Optional[dict], temperature: Optional[float] = None) -> Optional[dict]:
    """Normalize then soften a face distribution with a bounded post-hoc temperature."""
    if not isinstance(probs, dict) or not probs:
        return probs
    if temperature is None:
        temperature = os.environ.get("MINDCARE_FACE_TEMPERATURE", "1.8")
    bounded = bounded_temperature(temperature, default=1.8, minimum=1.0)
    return temperature_scale_probabilities(
        probs, bounded, default=1.8, minimum=1.0
    )


def _calibrated_emotion_result(result: dict) -> dict:
    if not isinstance(result, dict):
        return result
    probabilities = calibrate_probabilities(result.get("probabilities"))
    if not probabilities:
        return result
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    return {
        **result,
        "emotion": ranked[0][0],
        "confidence": round(float(ranked[0][1]), 4),
        "probabilities": probabilities,
        "top3": [[label, round(float(value), 4)] for label, value in ranked[:3]],
    }


def compute_visual_reliability(prediction: Optional[dict]) -> float:
    """0..1 trust in the visual INPUT of a prediction (not in its emotion label); 0 when there is no usable face.

    best verified detector confidence (face accepted by the quality gate)
      x crop-quality factor      (-10 % per soft quality warning, floor 0.6)
      x AU landmark reliability  (0.7 + 0.3 * reliability; 0.85 when AU evidence is unavailable)
      x 0.75 if the lower face is occluded   x 0.70 if the face is below the minimum resolution"""
    if not isinstance(prediction, dict) or not prediction.get("face_detected"):
        return 0.0
    best = 0.0
    for face in prediction.get("faces") or []:
        if not isinstance(face, dict):
            continue
        quality = face.get("quality") if isinstance(face.get("quality"), dict) else {}
        if quality.get("is_acceptable") is not True:
            continue
        try:
            confidence = float(face.get("detector_confidence"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(confidence) or confidence <= 0.0:
            continue
        quality_factor = max(0.6, 1.0 - 0.1 * len(quality.get("reasons") or []))
        best = max(best, float(np.clip(confidence, 0.0, 1.0)) * quality_factor)
    if best <= 0.0:
        return 0.0
    au = prediction.get("au") if isinstance(prediction.get("au"), dict) else {}
    try:
        landmark = float(au.get("landmark_reliability"))
        landmark_factor = 0.7 + 0.3 * float(np.clip(landmark, 0.0, 1.0)) if np.isfinite(landmark) else 0.85
    except (TypeError, ValueError):
        landmark_factor = 0.85
    if not au.get("available"):
        landmark_factor = 0.85
    reliability = best * landmark_factor
    if "lower_face" in (au.get("occluded_regions") or []):
        reliability *= 0.75
    if au.get("low_resolution"):
        reliability *= 0.70
    return round(float(np.clip(reliability, 0.0, 1.0)), 4)


def _refine_surprise_vs_sad(probs: dict, au_data: dict) -> dict:
    """Gently move unsupported surprise probability toward sad or neutral."""
    if not isinstance(probs, dict) or not au_data or not au_data.get("available"):
        return probs
    available_values = [
        _au_strength(au_data, name)
        for name in set((au_data.get("aus") or {})) | set((au_data.get("geometric_proxies") or {}))
    ]
    if not any(value is not None for value in available_values):
        return probs

    p_surprise = float(probs.get("surprise", 0.0))
    if p_surprise <= 0.20:
        return probs

    surprise_support = max(
        _au_strength(au_data, "AU05") or 0.0,
        _au_strength(au_data, "AU26") or 0.0,
    )
    sad_support = max(
        _au_strength(au_data, name) or 0.0
        for name in ("AU43", "AU04", "AU15", "AU17")
    )
    if surprise_support >= 0.35 and surprise_support >= sad_support:
        return probs

    target = "sad" if sad_support >= AU_ACTIVE_MIN_INTENSITY else "neutral"
    evidence = max(sad_support, 0.0)
    shift_fraction = min(
        0.40,
        0.12 + 0.35 * evidence + 0.18 * (1.0 - surprise_support),
    )
    shift = p_surprise * shift_fraction
    updated = dict(probs)
    updated["surprise"] = max(0.0, p_surprise - shift)
    updated[target] = float(updated.get(target, 0.0)) + shift
    return _normalize_probabilities(updated)


def _resolve_au_ambiguity(probs: dict, au_data: dict) -> dict:
    """Apply a small AU-consistency transfer only for closely ranked classes."""
    normalized = _normalize_probabilities(probs)
    ranked = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
    if (
        len(ranked) < 2
        or ranked[0][1] - ranked[1][1] >= AMBIGUITY_MARGIN_THRESHOLD
        or not au_data
        or not au_data.get("available")
    ):
        return normalized

    first, second = ranked[0][0], ranked[1][0]
    first_expected = EXPECTED_AUS_BY_EMOTION.get(first, set())
    second_expected = EXPECTED_AUS_BY_EMOTION.get(second, set())
    first_exclusive = first_expected - second_expected
    second_exclusive = second_expected - first_expected
    first_cue = max((_au_strength(au_data, au) or 0.0 for au in first_exclusive), default=0.0)
    second_cue = max((_au_strength(au_data, au) or 0.0 for au in second_exclusive), default=0.0)
    winner, loser = (first, second) if first_cue >= second_cue else (second, first)
    cue_gap = abs(first_cue - second_cue)
    if max(first_cue, second_cue) < 0.25 or cue_gap < 0.15:
        return normalized

    shift = min(0.03, 0.04 * cue_gap)
    updated = dict(normalized)
    shift = min(shift, updated.get(loser, 0.0))
    updated[winner] = updated.get(winner, 0.0) + shift
    updated[loser] = updated.get(loser, 0.0) - shift
    return _normalize_probabilities(updated)


def predict_frame(
    frame_bgr: np.ndarray,
    tracker=None,
    timestamp=None,
    debug: bool = False,
) -> Dict:
    """Analyze a webcam frame using rolling tracker history when available."""
    if (
        frame_bgr is None
        or not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.size == 0
    ):
        return _empty_result("Invalid/empty frame array.")

    if tracker is None:
        return _predict_from_bgr(frame_bgr, debug=debug)

    try:
        t = timestamp if timestamp is not None else 0.0
        boxes = _get_detector().detect(frame_bgr)
        tracked = (
            tracker.update(boxes, timestamp=t)
            if hasattr(tracker, "update")
            else {}
        )

        if not tracked:
            return _predict_from_bgr(frame_bgr, debug=debug)

        entries = []
        for tid, box in tracked.items():
            crop = crop_face_padded(frame_bgr, box)
            if crop is None:
                continue

            quality = assess_crop_quality(crop)
            entries.append({
                "track_id": tid,
                "box": box,
                "crop": crop,
                "quality": quality,
                "emotion_raw": None,
            })

        to_classify = [
            e for e in entries if e["quality"].is_acceptable
        ]
        if to_classify:
            from .model import classify_faces_batch

            results = classify_faces_batch([e["crop"] for e in to_classify])
            for entry, result in zip(to_classify, results):
                entry["emotion_raw"] = _calibrated_emotion_result(result)

        classified = [e for e in entries if e["emotion_raw"]]
        if not classified:
            return _predict_from_bgr(frame_bgr, debug=debug)

        prim = max(
            classified,
            key=lambda e: e["box"].confidence * e["box"].w * e["box"].h,
        )
        raw = prim["emotion_raw"]
        below_floor = raw["confidence"] < MIN_PREDICTION_CONFIDENCE
        probs = (
            {k: 1.0 / len(EMOTION_LABELS) for k in EMOTION_LABELS}
            if below_floor
            else raw["probabilities"]
        )

        # Get rolling temporal features and probability history from PersonTracker.
        temporal_data = {}
        prob_history = None
        tr_obj = (
            tracker.get_track(prim["track_id"])
            if hasattr(tracker, "get_track")
            else None
        )

        if tr_obj is not None:
            try:
                from .pose import compute_temporal_features
                temporal_data = compute_temporal_features(tr_obj)
            except Exception:
                pass

            if not hasattr(tr_obj, "_prob_history"):
                tr_obj._prob_history = []

            if not below_floor:
                tr_obj._prob_history.append(probs)

            if len(tr_obj._prob_history) > TRACK_HISTORY_WINDOW:
                tr_obj._prob_history.pop(0)

            prob_history = tr_obj._prob_history

        if not below_floor and prob_history and len(prob_history) > 1:
            from .config import EMOTION_EMA_ALPHA
            from .model import smooth_emotion_sequence

            probs = smooth_emotion_sequence(prob_history, alpha=EMOTION_EMA_ALPHA)
            ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
            output_emotion = ranked[0][0]
            output_confidence = probs[output_emotion]
            output_top3 = [[label, round(value, 4)] for label, value in ranked[:3]]

        pose_data = _pose_for(frame_bgr, prim["box"])
        au_data = _apply_au_reliability(
            _au_for(frame_bgr, prim["box"]), prim["box"], pose_data
        )
        pose_data.pop("_lower_face_hand_occlusion", None)
        if not below_floor:
            probs, _ = _apply_visual_stern_guard(probs, au_data)
            probs = _refine_surprise_vs_sad(probs, au_data)
            probs = _resolve_au_ambiguity(probs, au_data)
            ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
            output_emotion = ranked[0][0]
            output_confidence = ranked[0][1]
            output_top3 = [[label, round(value, 4)] for label, value in ranked[:3]]
            raw.update({
                "emotion": output_emotion,
                "confidence": output_confidence,
                "probabilities": probs,
                "top3": output_top3,
            })
        else:
            output_emotion = raw["emotion"]
            output_confidence = raw["confidence"]
            output_top3 = raw["top3"]

        faces_pub = [
            _public_face(e, low_conf_floor=MIN_PREDICTION_CONFIDENCE)
            for e in entries
        ]

        clinical = compute_visual_clinical_indicators(
            probs,
            au_data,
            pose_data,
            temporal_features=temporal_data,
            emotion_history=prob_history,
        )
        explanation = _explain_prediction(
            output_emotion,
            probs,
            au_data,
            raw.get("attention_regions"),
        )

        out = {
            "face_detected": True,
            "num_faces": len(entries),
            "track_id": prim.get("track_id"),
            "faces": faces_pub,
            "attention_regions": raw.get("attention_regions"),
            "explanation": explanation,
            "ambiguous": explanation["ambiguous"],
            "probabilities": probs,
            "emotion_distribution": probs,
            "dominant_emotion": None if below_floor else output_emotion,
            "top3": [] if below_floor else output_top3,
            "pose": pose_data,
            "temporal_kinematics": temporal_data,
            "au": au_data,
            "clinical_indicators": clinical,
            "timestamp": _utc(),
            "disclaimer": DIAGNOSTIC_DISCLAIMER,
            "is_diagnosis": False,
            "note": (
                "Observed facial expression + AU + posture indicators, "
                "not a mental-health assessment."
            ),
        }

        if below_floor:
            out.update({
                "emotion": None,
                "confidence": raw["confidence"],
                "reason": (
                    f"Top confidence {raw['confidence']:.2f} below floor "
                    f"{MIN_PREDICTION_CONFIDENCE:.2f}."
                ),
            })
        else:
            out.update({
                "emotion": output_emotion,
                "confidence": output_confidence,
            })

        prim_pub_idx = entries.index(prim)
        out["observation_report"] = _build_observation_report(
            faces_pub[prim_pub_idx],
            out["au"],
            out["pose"],
            out.get("emotion"),
            out.get("confidence", 0.0),
            clinical,
        )

        return out

    except Exception:
        logger.exception(
            "predict_frame with tracker failed; falling back to snapshot path"
        )
        return _predict_from_bgr(frame_bgr, debug=debug)


def debug_predict(image_path: str) -> Dict:
    from .model import debug_classify

    image = _load_image_bgr_from_path(image_path)
    print(f"[debug] image shape: {image.shape}")

    detector = _get_detector()
    boxes = detector.detect(image)
    print(f"[debug] backend={detector.backend_name()} faces={len(boxes)}")

    for i, box in enumerate(boxes):
        print(
            f"[debug]   face {i}: x={box.x} y={box.y} "
            f"w={box.w} h={box.h} conf={box.confidence:.2f}"
        )

    if not boxes:
        return {"face_detected": False, "explanation": None}

    crop = crop_face_padded(image, boxes[0])
    prediction = _predict_from_bgr(image)
    explanation = prediction.get("explanation")
    if explanation:
        print(f"[debug] explanation: {explanation['summary']}")
        print(f"[debug] primary_regions: {explanation['primary_regions']}")
        for note in explanation.get("reliability_notes", []):
            print(f"[debug] reliability: {note}")
    debug_data = debug_classify(crop, verbose=True)
    debug_data["explanation"] = explanation
    debug_data["observation_report"] = prediction.get("observation_report")
    debug_data["ambiguous"] = prediction.get("ambiguous", False)
    return debug_data


def process_video(
    video_path: str,
    sample_fps: float = VIDEO_SAMPLE_FPS,
) -> Dict:
    from .tracker import PersonTracker

    ext = os.path.splitext(video_path)[1].lower()
    if not os.path.exists(video_path) or ext not in SUPPORTED_VIDEO_FORMATS:
        return {
            "status": "failed",
            "error": f"Video not found or unsupported: {video_path}",
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"status": "failed", "error": "Could not open video."}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / max(sample_fps, 0.1))))

    tracker = PersonTracker(
        TRACK_IOU_MATCH_THRESHOLD,
        TRACK_MAX_MISSED_FRAMES,
        TRACK_HISTORY_WINDOW,
    )
    acc: Dict[int, dict] = {}
    rppg_frames: list = []
    idx = processed = 0

    try:
        while cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    timestamp = idx / fps
                    if len(rppg_frames) < _RPPG_MAX_FRAMES:
                        rppg_frames.append(resize_bounded(frame, 480))
                    boxes = _get_detector().detect(frame)
                    tracked = tracker.update(boxes, timestamp=timestamp)
                    items, crops = [], []

                    for tid, box in tracked.items():
                        crop = crop_face_padded(frame, box)
                        quality = (
                            assess_crop_quality(crop)
                            if crop is not None
                            else None
                        )
                        if crop is not None and quality.is_acceptable:
                            items.append(tid)
                            crops.append(crop)

                    if crops:
                        from .model import classify_faces_batch

                        results = classify_faces_batch(crops)
                        for tid, result in zip(items, results):
                            track = tracker.get_track(tid)
                            if track is None:
                                continue

                            track_acc = acc.setdefault(
                                tid,
                                {
                                    "n": 0,
                                    "speeds": [],
                                    "pacing": [],
                                    "prob_seq": [],
                                },
                            )
                            track_acc["n"] += 1
                            track_acc["prob_seq"].append(
                                dict(result["probabilities"])
                            )

                    for tid in tracked:
                        try:
                            from .pose import compute_temporal_features

                            features = compute_temporal_features(
                                tracker.get_track(tid)
                            )
                            track_acc = acc.setdefault(
                                tid,
                                {
                                    "n": 0,
                                    "speeds": [],
                                    "pacing": [],
                                    "prob_seq": [],
                                },
                            )

                            speed = features.get("movement_speed_px_per_sec")
                            if speed is not None:
                                track_acc["speeds"].append(speed)

                            pacing = features.get("pacing_index")
                            if pacing is not None:
                                track_acc["pacing"].append(pacing)

                        except Exception:
                            pass

                    processed += 1

            idx += 1

    finally:
        cap.release()

    video_duration = total_frames / fps if total_frames and fps else 0.0
    rppg_result: dict = {"available": False, "reason": "no_frames_sampled"}
    if video_duration < 6.0:
        rppg_result = {"available": False, "reason": "video_too_short (<6s)"}
    elif not acc:
        rppg_result = {"available": False, "reason": "no_face_detected"}
    elif rppg_frames:
        try:
            effective_fps = fps / step
            rppg_result = estimate_rppg_hrv(rppg_frames, fps=effective_fps)
        except Exception as exc:  # never fail the whole video for rPPG
            logger.exception("rPPG estimation failed: %s", exc)
            rppg_result = {"available": False, "reason": f"estimation_error: {exc}"}

    from .model import smooth_emotion_sequence

    tracks = {}
    for tid, track_acc in acc.items():
        count = track_acc["n"]
        distribution = (
            {
                key: round(value, 4)
                for key, value in smooth_emotion_sequence(
                    track_acc["prob_seq"]
                ).items()
            }
            if track_acc["prob_seq"]
            else {key: 0.0 for key in EMOTION_LABELS}
        )

        avg_speed = (
            round(float(np.mean(track_acc["speeds"])), 2)
            if track_acc["speeds"]
            else None
        )

        clinical = compute_visual_clinical_indicators(
            distribution,
            au_result={"available": False},
            pose_features={},
            temporal_features={
                "movement_speed_px_per_sec": avg_speed,
            },
            emotion_history=track_acc["prob_seq"],
        )

        tracks[str(tid)] = {
            "num_observations": count,
            "emotion_distribution": distribution,
            "dominant_emotion": (
                max(distribution, key=distribution.get) if count > 0 else None
            ),
            "avg_movement_speed_px_per_sec": avg_speed,
            "pacing_index_series": track_acc["pacing"],
            "clinical_indicators": clinical,
        }

    return {
        "status": "success",
        "duration_sec": round(total_frames / fps, 2) if total_frames else None,
        "frames_processed": processed,
        "rppg": rppg_result,
        "tracks": tracks,
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
    }


__all__ = [
    "predict",
    "predict_bytes",
    "predict_image_emotion",
    "predict_frame",
    "process_video",
    "debug_predict",
    "ImageValidationError",
]
