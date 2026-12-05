"""Video keyframe, Urdu SER, semantic fusion, and audio-visual similarity services."""
import logging
import os
import tempfile
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from modules.audio_emotion.semantic_fusion import SIX, fuse_semantic_acoustic, to_six
from modules.fusion.calibration import bounded_temperature

logger = logging.getLogger("mindcare.video_emotion")

# ── Visual stern-vs-anger guard ───────────────────────────────────────────────────────────────────
# Face-emotion classifiers trained on in-the-wild FER data routinely read a calm, serious, "lecturing" face as ANGRY
# (a 0.89 angry score on a stern talking head was observed). Genuine anger comes with muscle evidence (brow lowering
# AU04, upper-lid raise AU05, lid tightening AU07, lip tightening AU23). When a frame says angry but those cues are absent,
# part of the anger mass is moved to neutral and reported as such. If the AU cues DO support anger, nothing changes.
# Heuristic and unvalidated on labelled data: set MINDCARE_VISUAL_STERN_GUARD=0 to disable.
_STERN_GUARD = os.environ.get("MINDCARE_VISUAL_STERN_GUARD", "1") != "0"
_STERN_MAX_SHIFT = float(os.environ.get("MINDCARE_STERN_MAX_SHIFT", "0.60"))    # of the angry mass, when AUs refute anger
_STERN_NO_AU_SHIFT = float(os.environ.get("MINDCARE_STERN_NO_AU_SHIFT", "0.30"))  # when AU evidence is unavailable
_STERN_MIN_ANGRY = 0.35
_ANGER_AUS = ("AU04", "AU05", "AU07", "AU23")
_ANGER_SUPPORT_FULL = 0.30


def _anger_au_support(au_data: Optional[dict]) -> Optional[float]:
    """Strongest calibrated anger-related AU intensity, if available."""
    if not isinstance(au_data, dict) or au_data.get("calibrated") is False:
        return None
    try:
        from modules.image_emotion.predictor import _au_strength
    except (ImportError, OSError):
        return None
    values = [_au_strength(au_data, name) for name in _ANGER_AUS]
    known = [value for value in values if value is not None]
    return max(known) if known else None


def _apply_stern_guard(p6: Dict[str, float], au_data: Optional[dict]) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Move unsupported anger mass to neutral using the shared image/video guard."""
    try:
        from modules.image_emotion.predictor import _apply_visual_stern_guard
    except (ImportError, OSError):
        return p6, {"applied": False, "anger_support": None, "moved": 0.0}
    return _apply_visual_stern_guard(
        p6,
        au_data,
        enabled=_STERN_GUARD,
        max_shift=_STERN_MAX_SHIFT,
        no_au_shift=_STERN_NO_AU_SHIFT,
        min_anger=_STERN_MIN_ANGRY,
        support_full=_ANGER_SUPPORT_FULL,
    )


def compute_av_similarity(
    vision_probs: Dict[str, float],
    audio_probs: Dict[str, float],
) -> Dict[str, object]:
    """Compare valid visual and acoustic distributions in MindCare's six-class space."""
    vision = to_six(vision_probs)
    audio = to_six(audio_probs)
    if vision is None or audio is None:
        raise ValueError("Both modalities need valid emotion probabilities.")

    v = np.asarray([max(1e-8, vision[label]) for label in SIX], dtype=np.float64)
    a = np.asarray([max(1e-8, audio[label]) for label in SIX], dtype=np.float64)
    cosine = float(np.dot(v, a) / (np.linalg.norm(v) * np.linalg.norm(a)))
    midpoint = 0.5 * (v + a)
    js_divergence = 0.5 * float(
        np.sum(v * np.log(v / midpoint)) + np.sum(a * np.log(a / midpoint))
    )
    js_similarity = float(np.clip(1.0 - js_divergence / np.log(2.0), 0.0, 1.0))
    congruence = round(0.6 * cosine + 0.4 * js_similarity, 4)
    vocal_distress = audio["sad"] + audio["anxious"]
    masked_affect = bool(
        vision["happy"] >= 0.50 and vocal_distress >= 0.45 and congruence < 0.55
    )

    return {
        "cosine_similarity": round(cosine, 4),
        "js_similarity": round(js_similarity, 4),
        "cross_modal_congruence": congruence,
        "masked_affect": masked_affect,
        "interpretation": (
            "Positive facial expression contrasts with vocal distress"
            if masked_affect
            else "High audio-visual emotional alignment"
            if congruence >= 0.72
            else "Moderate cross-modal divergence"
        ),
    }


def compute_av_similarity_if_valid(
    vision: Dict[str, object],
    audio_probs: Optional[Dict[str, float]],
) -> Optional[Dict[str, object]]:
    """Do not infer alignment without verified visual and acoustic/semantic evidence."""
    if not isinstance(vision, dict):
        return None
    try:
        frames_checked = int(vision.get("frames_checked", 0))
    except (TypeError, ValueError):
        frames_checked = 0
    if frames_checked <= 0 or not isinstance(audio_probs, dict):
        return None
    try:
        visual_reliability = float(vision["visual_reliability"]) if "visual_reliability" in vision else None
    except (TypeError, ValueError):
        return None
    if visual_reliability is not None and (not np.isfinite(visual_reliability) or visual_reliability <= 0.0):
        return None
    vision_probs = vision.get("probabilities")
    try:
        if to_six(vision_probs) is None or to_six(audio_probs) is None:
            return None
        result = compute_av_similarity(vision_probs, audio_probs)
    except (AttributeError, TypeError, ValueError):
        return None
    reliability = vision.get("visual_reliability")
    if reliability is not None:
        result["visual_reliability"] = round(float(reliability), 4)
        result["low_visual_reliability"] = bool(float(reliability) < 0.5)   # congruence rests on weak visual evidence
    return result


def _verified_frame_confidence(prediction: dict) -> float:
    """Return the strongest detector score from a face with accepted frame quality."""
    faces = prediction.get("faces")
    if not isinstance(faces, list):
        return 0.0
    confidences = []
    for face in faces:
        if not isinstance(face, dict):
            continue
        quality = face.get("quality")
        if not isinstance(quality, dict) or quality.get("is_acceptable") is not True:
            continue
        try:
            confidence = float(face.get("detector_confidence"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(confidence) and confidence > 0.0:
            confidences.append(float(np.clip(confidence, 0.0, 1.0)))
    return max(confidences) if confidences else 0.0


def _extract_keyframes(video_path: str, num_keyframes: int) -> Tuple[list, float]:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("The uploaded video could not be opened.")
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        duration = round(total_frames / fps, 2) if total_frames > 0 and fps > 0 else 0.0
        indices = (
            np.linspace(0, total_frames - 1, num=min(num_keyframes, total_frames), dtype=int)
            if total_frames > 0
            else []
        )
        frames = []
        for index in sorted(set(np.asarray(indices, dtype=int).tolist())):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
        return frames, duration
    finally:
        capture.release()


_SHIFT_THRESHOLD = 0.10      # normalised Jensen-Shannon divergence between first-half and second-half expression


def _js_distance(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Jensen-Shannon divergence between two six-class distributions, normalised to 0..1 (0 = identical)."""
    a = np.asarray([max(float(p.get(label, 0.0)), 1e-8) for label in SIX], dtype=np.float64)
    b = np.asarray([max(float(q.get(label, 0.0)), 1e-8) for label in SIX], dtype=np.float64)
    a, b = a / a.sum(), b / b.sum()
    m = 0.5 * (a + b)
    js = 0.5 * float(np.sum(a * np.log(a / m)) + np.sum(b * np.log(b / m)))
    return float(np.clip(js / np.log(2.0), 0.0, 1.0))


def _temporal_summary(records: list) -> Optional[Dict[str, object]]:
    """Per-frame trajectory + peaks + stability + first-half->second-half shift + per-label trend.

    A plain average hides what actually happened in a long video (a calm opening followed by a stern ending averages to
    'somewhat serious'). Each record: {"t_sec", "weight", "probabilities" (six-class, calibrated/guarded)}.
    Timing is approximate: keyframes are evenly spaced samples, not detected events."""
    if not records:
        return None
    n = len(records)
    frames, dominants = [], []
    for r in records:
        p = r["probabilities"]
        dom = max(p, key=p.get)
        dominants.append(dom)
        frames.append({"t_sec": r.get("t_sec"), "dominant": dom, "confidence": round(p[dom], 4),
                       "weight": round(float(r["weight"]), 4), "probabilities": {k: round(v, 4) for k, v in p.items()}})
    peaks = {}
    for label in SIX:
        j = int(np.argmax([r["probabilities"][label] for r in records]))
        peaks[label] = {"value": round(records[j]["probabilities"][label], 4), "t_sec": records[j].get("t_sec"), "frame": j}
    steps = [_js_distance(records[i]["probabilities"], records[i + 1]["probabilities"]) for i in range(n - 1)]
    summary: Dict[str, object] = {
        "n_frames": n,
        "frames": frames,
        "dominant_sequence": dominants,
        "peaks": peaks,
        "stability": round(1.0 - float(np.mean(steps)), 4) if steps else None,
        "shift_score": None, "shift_detected": False, "shift_from": None, "shift_to": None, "trend": None,
        "timing": "approximate (evenly spaced keyframes)",
    }
    if n >= 4:
        half = n // 2

        def weighted_mean(rs):
            total_w = sum(float(r["weight"]) for r in rs) or 1.0
            return {l: sum(float(r["weight"]) * r["probabilities"][l] for r in rs) / total_w for l in SIX}

        first, second = weighted_mean(records[:half]), weighted_mean(records[half:])
        score = _js_distance(first, second)
        deltas = {l: second[l] - first[l] for l in SIX}
        summary.update({"shift_score": round(score, 4), "shift_detected": bool(score >= _SHIFT_THRESHOLD),
                        "shift_to": max(deltas, key=deltas.get), "shift_from": min(deltas, key=deltas.get)})
    if n >= 3:
        x = np.arange(n, dtype=np.float64)
        slopes = {l: float(np.polyfit(x, [r["probabilities"][l] for r in records], 1)[0]) for l in SIX}
        rising, falling = max(slopes, key=slopes.get), min(slopes, key=slopes.get)
        summary["trend"] = {
            "rising": rising if slopes[rising] > 0.01 else None,
            "falling": falling if slopes[falling] < -0.01 else None,
            "slope_per_frame": {l: round(v, 4) for l, v in slopes.items()},
        }
    return summary


def _face_temperature() -> float:
    return bounded_temperature(
        os.environ.get("MINDCARE_FACE_TEMPERATURE", "1.8"),
        default=1.8,
        minimum=1.0,
    )


def _evaluate_keyframes(keyframes: list, duration: Optional[float] = None) -> Dict[str, object]:
    totals = {label: 0.0 for label in SIX}
    raw_totals = {label: 0.0 for label in SIX}
    frames_checked = 0
    reliability_sum = 0.0
    detector_sum = 0.0
    records = []
    guard_log = []
    diagnostics = []
    try:
        from modules.image_emotion.predictor import predict_image_emotion
    except (ImportError, OSError) as exc:
        return {
            "dominant": None,
            "confidence": 0.0,
            "probabilities": {},
            "frames_checked": 0,
            "visual_reliability": 0.0,
            "diagnostics": [f"Visual predictor unavailable: {exc}"],
        }

    for frame_index, frame in enumerate(keyframes):
        try:
            prediction = predict_image_emotion(frame)
        except Exception as exc:
            logger.exception("Visual prediction failed for a video frame")
            diagnostics.append(f"Visual prediction failed: {exc}")
            continue
        if not prediction.get("face_detected") or not prediction.get("emotion"):
            reason = prediction.get("reason")
            if reason and "unavailable" in str(reason).lower():
                diagnostics.append(str(reason))
            continue
        frame_confidence = _verified_frame_confidence(prediction)
        if frame_confidence <= 0.0:
            diagnostics.append("A detected face lacked verified detector confidence or acceptable frame quality.")
            continue
        raw_probabilities_six = to_six(prediction.get("probabilities"))
        if raw_probabilities_six is None:
            continue
        # Image predictions are already temperature-calibrated. The stern-vs-anger guard normally ran INSIDE the predictor
        # (it reports `stern_guard` + `probabilities_pre_guard`); applying it again here would compound the correction
        # (angry 0.89 -> 0.44 -> 0.22). Predictors that do not report it (legacy / scripted) are guarded here instead.
        probabilities = raw_probabilities_six
        if isinstance(prediction.get("stern_guard"), dict):
            guarded, guard = probabilities, prediction["stern_guard"]
            raw_reference = to_six(prediction.get("probabilities_pre_guard")) or raw_probabilities_six
        else:
            guarded, guard = _apply_stern_guard(probabilities, prediction.get("au"))
            raw_reference = raw_probabilities_six
        guard_log.append(guard)
        # Only the predictor's quality-adjusted reliability is eligible for aggregation.
        try:
            weight = float(prediction.get("visual_reliability", frame_confidence))
        except (TypeError, ValueError):
            weight = 0.0
        if not np.isfinite(weight) or weight <= 0.0:
            diagnostics.append("A detected face had no positive visual-reliability score.")
            continue
        weight = float(np.clip(weight, 0.0, 1.0))
        for label in SIX:
            totals[label] += weight * guarded[label]
            raw_totals[label] += weight * raw_reference[label]
        reliability_sum += weight
        detector_sum += frame_confidence
        frames_checked += 1
        records.append({
            "t_sec": round(float(duration) * frame_index / (len(keyframes) - 1), 2)
            if duration and len(keyframes) > 1 else None,
            "weight": weight,
            "probabilities": guarded,
        })

    if not frames_checked:
        return {
            "dominant": None,
            "confidence": 0.0,
            "probabilities": {},
            "frames_checked": 0,
            "visual_reliability": 0.0,
            "diagnostics": diagnostics,
        }
    probabilities = {
        label: round(value / reliability_sum, 4)
        for label, value in totals.items()
    }
    raw_probabilities = {
        label: round(value / reliability_sum, 4)
        for label, value in raw_totals.items()
    }
    dominant = max(probabilities, key=probabilities.get)
    dominant_raw = max(raw_probabilities, key=raw_probabilities.get)
    adjusted = [g for g in guard_log if g.get("applied")]
    supports = [g["anger_support"] for g in guard_log if g.get("anger_support") is not None]
    calibration = {
        "stern_guard_enabled": _STERN_GUARD,
        "temperature": _face_temperature(),
        "frames_adjusted": len(adjusted),
        "mean_angry_mass_moved": round(float(np.mean([g["moved"] for g in adjusted])), 4) if adjusted else 0.0,
        "mean_anger_au_support": round(float(np.mean(supports)), 3) if supports else None,
        "au_evidence_frames": len(supports),
        "raw_dominant": dominant_raw,
    }
    out = {
        "dominant": dominant,
        "confidence": probabilities[dominant],
        "probabilities": probabilities,
        "raw_probabilities": raw_probabilities,
        "visual_reliability": round(reliability_sum / frames_checked, 4),
        "face_detection_confidence": round(detector_sum / frames_checked, 4),
        "calibration": calibration,
        "frames_checked": frames_checked,
        "diagnostics": diagnostics,
    }
    out["trajectory"] = _temporal_summary(records)
    if dominant_raw == "angry" and dominant != "angry":
        out["expression_note"] = (
            "Serious / stern expression: the classifier's 'angry' score was not supported by brow-lowering, lid-tightening "
            "or lip-tightening cues, so it is reported as neutral-leaning. This is an observation of facial expression, "
            "not an assessment of the speaker's feelings.")
    return out


def _load_audio(video_path: str, audio_path: Optional[str]) -> Tuple[Optional[np.ndarray], int, Optional[str]]:
    source_path = audio_path
    temporary_path = None
    diagnostics = None
    try:
        if source_path is None:
            fd, temporary_path = tempfile.mkstemp(suffix=".wav", prefix="mindcare_video_audio_")
            os.close(fd)
            from modules.smart_room import extract_audio_track

            if extract_audio_track(video_path, temporary_path, sample_rate=16000):
                source_path = temporary_path
            else:
                diagnostics = "No usable audio track was found in the video."
        if source_path is None:
            return None, 16000, diagnostics

        from inference import load_audio_any

        wave, sample_rate, _ = load_audio_any(source_path, sr=16000)
        return wave, sample_rate, diagnostics
    except Exception as exc:
        if audio_path is not None:
            raise
        logger.info("Embedded video audio unavailable: %s", exc)
        return None, 16000, f"Embedded audio could not be analyzed: {exc}"
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def analyze_video(
    video_path: str,
    audio_path: Optional[str] = None,
    *,
    asr: bool = True,
) -> Dict[str, object]:
    """Run cached visual/audio predictors and semantic-first fusion for one video."""
    keyframes, duration = _extract_keyframes(video_path, num_keyframes=8)
    vision = _evaluate_keyframes(keyframes, duration)
    wave, sample_rate, audio_note = _load_audio(video_path, audio_path)

    audio_result: Dict[str, object] = {
        "status": "unavailable",
        "probabilities": {},
        "clinical_indicators": {},
    }
    transcript = {"available": False, "text": "", "error": "No usable audio track."}
    translation = {"available": False, "text": "", "error": "No translated transcript available."}
    if wave is not None:
        from modules.audio_emotion.predictor import predict_waveform

        audio_result = predict_waveform(wave, sample_rate, language="urdu")
        if asr:
            try:
                from modules.audio_emotion.urdu_asr import get_urdu_asr

                asr_engine = get_urdu_asr()
                transcript = asr_engine.transcribe(wave, sample_rate)
                translation = asr_engine.translate_to_english(wave, sample_rate)
            except Exception as exc:
                logger.exception("Video ASR/translation failed")
                transcript = {"available": False, "text": "", "error": str(exc)}
                translation = {"available": False, "text": "", "error": str(exc)}

    acoustic_probs = audio_result.get("probabilities") or {}
    transcript_text = str(transcript.get("text") or "")
    translated_text = str(translation.get("text") or "")
    from modules.audio_emotion.config import ASR_MIN_CONFIDENCE

    transcript_confidence = transcript.get("asr_confidence")
    try:
        transcript_reliable = (
            transcript.get("low_confidence") is not True
            and (transcript_confidence is None or float(transcript_confidence) >= ASR_MIN_CONFIDENCE)
        )
    except (TypeError, ValueError):
        transcript_reliable = transcript.get("low_confidence") is not True
    semantic_text = (translated_text or transcript_text) if transcript_reliable else ""
    text_trace = None
    if semantic_text:
        try:
            import inference as _inference

            # Prefer `analyze_text` if inference defines it; otherwise use `analyze_text_safe` (the never-raising entry
            # point used elsewhere). The old bare `from inference import analyze_text` was swallowed by the except below
            # whenever that name was missing, which silently disabled the English text-emotion signal.
            _text_analyzer = getattr(_inference, "analyze_text", None) or _inference.analyze_text_safe
            text_trace = _text_analyzer(semantic_text)
        except Exception as exc:
            logger.info("Transcript text-emotion analysis unavailable: %s", exc)

    fusion = fuse_semantic_acoustic(
        acoustic_probs,
        text=semantic_text,
        text_trace=text_trace,
        prosody=audio_result.get("prosody_normalized"),
    )
    blended_probs = fusion.get("probabilities") if fusion else {}
    similarity = compute_av_similarity_if_valid(vision, blended_probs) if blended_probs else None
    diagnostics = list(vision.get("diagnostics") or [])
    if audio_note:
        diagnostics.append(audio_note)
    if audio_result.get("status") != "success":
        if audio_result.get("reason"):
            diagnostics.append(str(audio_result["reason"]))
        elif audio_result.get("status") != "unavailable":
            diagnostics.append(str(audio_result.get("status")))
    if asr and not transcript.get("available") and transcript.get("error"):
        diagnostics.append(f"Urdu ASR unavailable: {transcript['error']}")
    if asr and not translation.get("available") and translation.get("error"):
        diagnostics.append(f"English translation unavailable: {translation['error']}")
    if asr and transcript.get("available") and not transcript_reliable:
        diagnostics.append("Low-confidence ASR text was excluded from semantic fusion.")
    if semantic_text and text_trace is None:
        diagnostics.append("Transcript text-emotion model was unavailable; semantic fusion used available Urdu rules/audio.")
    from inference import DIAGNOSTIC_DISCLAIMER

    return {
        "video_duration_sec": duration,
        "transcript": transcript,
        "transcript_en_translation": translated_text,
        "vision": vision,
        "audio_raw": audio_result,
        "audio_temporal": audio_result.get("prosody_temporal"),
        "audio_semantic_fusion": fusion,
        "audio_semantic_blended": blended_probs,
        "audio_visual_similarity": similarity,
        "diagnostics": diagnostics,
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
        "is_diagnosis": False,
    }
