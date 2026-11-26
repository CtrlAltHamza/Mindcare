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
    DIAGNOSTIC_DISCLAIMER, EMOTION_LABELS, ENHANCE_ENABLED,
    ENHANCE_TARGET_BRIGHTNESS, MAX_IMAGE_SIZE_BYTES, MIN_PREDICTION_CONFIDENCE,
    SUPPORTED_IMAGE_FORMATS, SUPPORTED_VIDEO_FORMATS, TRACK_HISTORY_WINDOW,
    TRACK_IOU_MATCH_THRESHOLD, TRACK_MAX_MISSED_FRAMES, VIDEO_SAMPLE_FPS,
)
from .detector import FaceBox, FaceDetector, crop_face_padded
from .rppg import estimate_rppg_hrv, resize_bounded
from .quality import assess_crop_quality

logger = logging.getLogger("mindcare.image_emotion.predictor")

_detector: Optional[FaceDetector] = None
_detector_lock = threading.Lock()

_RPPG_MAX_FRAMES = 900  # cap sampled frames held in memory for the rPPG branch


class ImageValidationError(ValueError):
    pass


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
        "faces": faces or [],
        "reason": reason,
        "timestamp": _utc(),
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
        "is_diagnosis": False,
        "au": {"available": False, "reason": "no_face"},
        "clinical_indicators": _empty_clinical_indicators(),
        "observation_report": None,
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
        return compute_static_pose_features(extract_pose_landmarks(image_bgr, box)) or {}
    except Exception as exc:
        logger.debug("Pose unavailable: %s", exc)
        return {}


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
    clinical_indicators: dict,
) -> dict:
    """
    Packages observable facial/body signals and fused behavioral indicators
    for a clinician to interpret, plus structured indicator descriptions and
    non-diagnostic screening correlations for audio/text cross-comparison.
    """
    flat = float(clinical_indicators.get("affective_flatness", clinical_indicators.get("Flatness", 0.0)))
    slump = float(clinical_indicators.get("psychomotor_slumping", clinical_indicators.get("Slumping", 0.0)))
    mask = float(clinical_indicators.get("masked_affect", clinical_indicators.get("MaskedSmile", 0.0)))
    tension = float(clinical_indicators.get("facial_tension", clinical_indicators.get("Tension", 0.0)))
    aus = au.get("aus", {}) if au else {}

    descriptions: List[str] = []
    possible_conditions: List[Dict[str, str]] = []
    cross_modal_checks: List[str] = []

    emo_label = emotion or "uncertain"
    conf_tier = "high" if confidence >= 0.70 else ("moderate" if confidence >= 0.50 else "low/ambiguous")
    descriptions.append(
        f"Primary observed facial expression is '{emo_label}' with {conf_tier} confidence ({confidence:.2f})."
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
        "possible_conditions": possible_conditions,
        "cross_modal_checks": cross_modal_checks,
        "printable_report": "\n".join(printable_lines),
        "facial_action_units": {
            "available": au.get("available", False),
            "n_active": au.get("summary", {}).get("n_active", 0),
            "mean_intensity": au.get("summary", {}).get("mean_intensity"),
            "active": au.get("active_aus", []),
            "note": "Action Units are FACS-standard facial muscle measurements; "
                    "interpretation is for a qualified professional.",
        },
        "body_kinematics": {
            "torso_flexion_deg": pose.get("torso_flexion_deg"),
            "shoulder_symmetry_deg": pose.get("shoulder_symmetry_deg"),
            "min_wrist_to_face_dist_norm": pose.get("min_wrist_to_face_dist_norm"),
        },
        "quality_flags": primary_face.get("quality", {}).get("reasons", []),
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
            n_au=au.get("summary", {}).get("n_active", 0),
            tf=pose.get("torso_flexion_deg"),
        ),
    }



def _analyze_faces(image_bgr: np.ndarray) -> List[dict]:
    work = image_bgr
    if ENHANCE_ENABLED:
        from .enhance import enhance_frame
        work = enhance_frame(image_bgr, ENHANCE_TARGET_BRIGHTNESS)
    boxes = _get_detector().detect(work)
    entries, to_classify = [], []
    for b in boxes:
        crop = crop_face_padded(image_bgr, b)
        q = assess_crop_quality(crop) if crop is not None else None
        e = {"box": b, "crop": crop, "quality": q, "emotion_raw": None}
        if crop is not None and q.is_acceptable:
            to_classify.append(e)
        entries.append(e)
    if to_classify:
        from .model import classify_faces_batch
        for e, r in zip(to_classify, classify_faces_batch([x["crop"] for x in to_classify])):
            e["emotion_raw"] = r
    return entries


def _predict_from_bgr(image_bgr: np.ndarray, debug: bool = False) -> Dict:
    entries = _analyze_faces(image_bgr)
    if not entries:
        return _empty_result("No face detected in the provided image.")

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
    faces_pub = [
        _public_face(e, low_conf_floor=MIN_PREDICTION_CONFIDENCE)
        for e in entries
    ]

    below_floor = raw["confidence"] < MIN_PREDICTION_CONFIDENCE
    probs = (
        {k: 1.0 / len(EMOTION_LABELS) for k in EMOTION_LABELS}
        if below_floor
        else raw["probabilities"]
    )

    pose_data = _pose_for(image_bgr, prim["box"])
    au_data = _au_for(image_bgr, prim["box"])

    clinical = compute_visual_clinical_indicators(probs, au_data, pose_data)

    out = {
        "face_detected": True,
        "num_faces": len(entries),
        "faces": faces_pub,
        "attention_regions": raw.get("attention_regions"),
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

    if debug:
        from .model import debug_classify
        out["debug"] = debug_classify(prim["crop"], verbose=False)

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
                entry["emotion_raw"] = result

        classified = [e for e in entries if e["emotion_raw"]]
        if not classified:
            return _predict_from_bgr(frame_bgr, debug=debug)

        prim = max(
            classified,
            key=lambda e: e["box"].confidence * e["box"].w * e["box"].h,
        )
        raw = prim["emotion_raw"]
        faces_pub = [
            _public_face(e, low_conf_floor=MIN_PREDICTION_CONFIDENCE)
            for e in entries
        ]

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

        output_emotion = raw["emotion"]
        output_confidence = raw["confidence"]
        output_top3 = raw["top3"]
        if not below_floor and prob_history and len(prob_history) > 1:
            from .model import smooth_emotion_sequence

            probs = smooth_emotion_sequence(prob_history)
            ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
            output_emotion = ranked[0][0]
            output_confidence = probs[output_emotion]
            output_top3 = [[label, round(value, 4)] for label, value in ranked[:3]]

        pose_data = _pose_for(frame_bgr, prim["box"])
        au_data = _au_for(frame_bgr, prim["box"])

        clinical = compute_visual_clinical_indicators(
            probs,
            au_data,
            pose_data,
            temporal_features=temporal_data,
            emotion_history=prob_history,
        )

        out = {
            "face_detected": True,
            "num_faces": len(entries),
            "track_id": prim.get("track_id"),
            "faces": faces_pub,
            "attention_regions": raw.get("attention_regions"),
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
        return {"face_detected": False}

    crop = crop_face_padded(image, boxes[0])
    return debug_classify(crop, verbose=True)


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
    "predict_frame",
    "process_video",
    "debug_predict",
    "ImageValidationError",
]
