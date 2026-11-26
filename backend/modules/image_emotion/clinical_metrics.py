"""
modules/image_emotion/clinical_metrics.py — Multimodal Visual Clinical Indicator Engine.

Computes continuous behavioral proxies (0.0 to 1.0) from:
  1. ViT facial expression probabilities
  2. FACS Action Units (py-feat)
  3. Upper-body posture & temporal movement kinematics (MediaPipe Pose / PersonTracker)

All outputs are descriptive signal-processing metrics intended for clinical reporting,
not autonomous medical diagnoses.
"""
from typing import Dict, List, Optional
import numpy as np


def _safe_au(aus: Dict[str, Optional[float]], name: str) -> Optional[float]:
    val = aus.get(name)
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) else max(0.0, f)
    except (TypeError, ValueError):
        return None


def compute_visual_clinical_indicators(
    probabilities: Dict[str, float],
    au_result: dict,
    pose_features: dict,
    temporal_features: Optional[dict] = None,
    emotion_history: Optional[List[Dict[str, float]]] = None,
) -> dict:
    """
    Fuses ViT probabilities, FACS AUs, and Pose kinematics into clinical indicators:
      - affective_flatness: Blunted/restricted facial expressivity.
      - psychomotor_slumping: Forward torso flexion + brow/lip depression + low motion.
      - masked_affect: Non-Duchenne ("social mask") smile (AU12 active without AU06).
      - upper_face_tension: Brow furrow / lid tightening (AU04 + AU07) linked to anxiety/distress.
    """
    aus = (au_result or {}).get("aus") or {}
    au_avail = bool((au_result or {}).get("available"))

    neutral_p = float((probabilities or {}).get("neutral", 0.0))
    sad_p = float((probabilities or {}).get("sad", 0.0))
    anger_p = float((probabilities or {}).get("anger", 0.0))
    fear_p = float((probabilities or {}).get("fear", 0.0))

    # Extract key FACS Action Units (typically normalized 0..1 or 0..5 depending on py-feat head)
    au04 = _safe_au(aus, "AU04")  # Brow Lowerer (distress / concentration / sadness)
    au06 = _safe_au(aus, "AU06")  # Cheek Raiser (genuine Duchenne smile eye crinkle)
    au07 = _safe_au(aus, "AU07")  # Lid Tightener (tension / anxiety)
    au12 = _safe_au(aus, "AU12")  # Lip Corner Puller (smile)
    au15 = _safe_au(aus, "AU15")  # Lip Corner Depressor (sadness / frowning)

    # Normalize AU values softly to [0, 1] (py-feat xgb outputs probabilities in)
    def _norm(v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return min(1.0, v / 5.0) if v > 1.0 else min(1.0, v)

    n_au04, n_au06, n_au07, n_au12, n_au15 = (
        _norm(au04), _norm(au06), _norm(au07), _norm(au12), _norm(au15)
    )

    def _context_score(*names: str) -> float:
        values = []
        for name in names:
            try:
                values.append(max(0.0, min(1.0, float((probabilities or {}).get(name, 0.0)))))
            except (TypeError, ValueError):
                continue
        return max(values, default=0.0)

    evidence: List[str] = []

    # ── 1. Affective Flatness (Emotional Blunting) ───────────────────────────
    # Driven by high neutral stability, low overall AU activation, and low temporal variance
    flat_components = [neutral_p]
    if au_avail:
        mean_au = (au_result.get("summary") or {}).get("mean_intensity")
        if mean_au is not None:
            norm_mean = min(1.0, float(mean_au) / 5.0) if float(mean_au) > 1.0 else float(mean_au)
            flat_components.append(1.0 - norm_mean)
        if n_au12 is not None and n_au06 is not None:
            flat_components.append(1.0 - max(n_au12, n_au06))

    # If rolling video/webcam history is available, low variance across frames reinforces flatness
    if emotion_history and len(emotion_history) >= 3:
        mat = np.array([[float(h.get(k, 0.0)) for k in probabilities] for h in emotion_history])
        temporal_std = float(np.mean(np.std(mat, axis=0)))
        # Low std (<0.05) indicates rigid, unchanging facial expression
        rigidity = max(0.0, min(1.0, 1.0 - (temporal_std * 5.0)))
        flat_components.append(rigidity)
        if rigidity > 0.70:
            evidence.append(f"Low temporal expression variability across {len(emotion_history)} frames")

    affective_flatness = round(float(np.mean(flat_components)), 3)
    if affective_flatness >= 0.65:
        evidence.append(f"Elevated affective flatness ({affective_flatness:.2f})")

    # ── 2. Psychomotor Slumping / Retardation ────────────────────────────────
    # Driven by sad affect, AU04/AU15 downcast markers, forward torso slouch, and low movement speed
    slump_weights: List[tuple] = [(sad_p, 0.40)]

    if au_avail and (n_au04 is not None or n_au15 is not None):
        au_sad = np.mean([x for x in (n_au04, n_au15) if x is not None])
        slump_weights.append((float(au_sad), 0.30))
        if au_sad > 0.50:
            evidence.append("Elevated brow-lowerer / lip-depressor activity (AU04/AU15)")

    torso_deg = (pose_features or {}).get("torso_flexion_deg")
    if torso_deg is not None:
        # Upright is ~0-10 deg; >25 deg forward flexion indicates physical slumping
        posture_score = max(0.0, min(1.0, (float(torso_deg) - 10.0) / 25.0))
        slump_weights.append((posture_score, 0.20))
        if posture_score > 0.50:
            evidence.append(f"Forward torso flexion detected ({torso_deg} deg)")

    head_pitch = (pose_features or {}).get(
        "head_pitch_deg", (pose_features or {}).get("downward_pitch_deg")
    )
    if head_pitch is not None:
        pitch_score = max(0.0, min(1.0, (float(head_pitch) - 8.0) / 27.0))
        slump_weights.append((pitch_score, 0.20))
        if pitch_score > 0.35:
            evidence.append(f"Downward head pitch detected ({head_pitch} deg)")

    speed = (temporal_features or {}).get("movement_speed_px_per_sec")
    if speed is not None:
        # Very low movement speed (<15 px/s) maps to motor retardation
        immobility = max(0.0, min(1.0, 1.0 - (float(speed) / 60.0)))
        slump_weights.append((immobility, 0.10))

    total_w = sum(w for _, w in slump_weights)
    psychomotor_slumping = round(sum(v * w for v, w in slump_weights) / max(total_w, 1e-6), 3)

    # ── 3. Masked Affect (Non-Duchenne / Forced Smile) ───────────────────────
    # A mouth smile is more salient when it co-occurs with independent distress cues.
    masked_affect = 0.0
    if au_avail and n_au12 is not None and n_au06 is not None:
        asymmetry = max(0.0, (n_au12 - n_au06) * 1.4)
        distress = _context_score(
            "sad", "fear", "anger", "distress", "text_distress", "audio_distress"
        )
        if n_au12 > 0.45 and (asymmetry > 0.25 or distress > 0.35):
            masked_affect = round(min(1.0, max(asymmetry, min(n_au12, distress) * 0.8)), 3)
            if asymmetry > 0.25:
                evidence.append(
                    f"Non-Duchenne smile asymmetry (AU12={n_au12:.2f} vs AU06={n_au06:.2f})"
                )
            if distress > 0.35:
                evidence.append("Elevated smile activity concurrent with sad/distress indicators")

    # ── 4. Upper-Face Tension / Hyperarousal ─────────────────────────────────
    tension_parts = [(anger_p + fear_p), 0.50]
    tension_items = [(min(1.0, anger_p + fear_p), 0.50)]
    if au_avail and (n_au04 is not None or n_au07 is not None):
        au_tens = np.mean([x for x in (n_au04, n_au07) if x is not None])
        tension_items.append((float(au_tens), 0.50))
        if au_tens > 0.50:
            evidence.append("Upper-face muscle tension (AU04/AU07)")

    t_w = sum(w for _, w in tension_items)
    upper_face_tension = round(sum(v * w for v, w in tension_items) / max(t_w, 1e-6), 3)

    return {
        "affective_flatness": affective_flatness,
        "psychomotor_slumping": psychomotor_slumping,
        "masked_affect": masked_affect,
        "upper_face_tension": upper_face_tension,
        "au_grounded": au_avail,
        "pose_grounded": torso_deg is not None or head_pitch is not None,
        "evidence": evidence,
    }
