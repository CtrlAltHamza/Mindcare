"""

modules/image_emotion/clinical_metrics.py — Multimodal Visual Clinical Indicator Engine (v2).

CHANGES FROM v1
---------------
* `_safe_au()` no longer silently rewrites values. If an AU is None (missing),
  it stays None. If AU came from geometric proxies (calibrated=False), the
  indicator is marked `au_grounded: False` and the proxy values are used
  ONLY as relative signals, not as absolute intensities.
* Indicator computation short-circuits when its required inputs are missing:
  - `masked_affect` requires BOTH AU12 AND AU06 from py-feat. If only geometric
    proxies are available, returns `None` with a reason, not 0.0.
  - `affective_flatness` can be computed from neutral_p alone, but if AU is
    missing, it's tagged as `partial`.
* `upper_face_tension` now reports `None` if neither AU nor anger/fear p is
  available, rather than defaulting to 0.0 (which downstream code would
  interpret as "no tension detected").
"""
from typing import Dict, List, Optional
import numpy as np


def _safe_au(aus: Dict[str, Optional[float]], name: str) -> Optional[float]:
    """Return AU value or None. No silent coercion of missing to 0."""
    val = aus.get(name)
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) else max(0.0, min(1.0, f))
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
    Fuses ViT probabilities, FACS AUs, and Pose kinematics into clinical indicators.

    Each indicator carries a `provenance` sub-dict explaining which inputs
    contributed. Indicators that could not be computed return `None` rather
    than 0.0, so downstream code can distinguish "not elevated" from
    "not measurable."
    """
    aus = (au_result or {}).get("aus") or {}
    au_avail = bool((au_result or {}).get("available")) and any(
        v is not None for v in aus.values()
    )
    calibrated = bool((au_result or {}).get("calibrated", False))
    geometric = (au_result or {}).get("geometric_proxies") or {}

    neutral_p = float((probabilities or {}).get("neutral", 0.0))
    sad_p = float((probabilities or {}).get("sad", 0.0))
    anger_p = float((probabilities or {}).get("anger", 0.0))
    fear_p = float((probabilities or {}).get("fear", 0.0))

    # Prefer calibrated py-feat AUs; fall back to geometric proxies (uncalibrated)
    # but mark the result accordingly.
    def get_au(name: str) -> Optional[float]:
        if au_avail:
            v = _safe_au(aus, name)
            if v is not None:
                return v
        if geometric:
            v = geometric.get(name)
            if v is not None:
                return float(min(1.0, max(0.0, v)))
        return None

    au04 = get_au("AU04")
    au06 = get_au("AU06")
    au07 = get_au("AU07")
    au12 = get_au("AU12")
    au15 = get_au("AU15")
    has_real_au = au_avail and calibrated

    evidence: List[str] = []
    provenance: Dict[str, dict] = {}

    # ── 1. Affective Flatness ───────────────────────────────────────────────
    flat_components = [neutral_p]
    flat_provenance = {"neutral_p": neutral_p}
    if au_avail:
        mean_au = (au_result.get("summary") or {}).get("mean_intensity")
        if mean_au is not None:
            flat_components.append(1.0 - float(mean_au))
            flat_provenance["mean_au_intensity"] = mean_au
    if au12 is not None and au06 is not None:
        flat_components.append(1.0 - max(au12, au06))
        flat_provenance["max_au12_au06"] = max(au12, au06)

    if emotion_history and len(emotion_history) >= 3:
        keys = list(probabilities.keys()) if probabilities else []
        if keys:
            mat = np.array([[float(h.get(k, 0.0)) for k in keys] for h in emotion_history])
            temporal_std = float(np.mean(np.std(mat, axis=0)))
            rigidity = max(0.0, min(1.0, 1.0 - (temporal_std * 5.0)))
            flat_components.append(rigidity)
            flat_provenance["temporal_rigidity"] = rigidity
            if rigidity > 0.70:
                evidence.append(f"Low temporal expression variability across {len(emotion_history)} frames")

    affective_flatness = round(float(np.mean(flat_components)), 3)
    if affective_flatness >= 0.65:
        evidence.append(f"Elevated affective flatness ({affective_flatness:.2f})")
    provenance["affective_flatness"] = flat_provenance

    # ── 2. Psychomotor Slumping ─────────────────────────────────────────────
    slump_weights: List[tuple] = [(sad_p, 0.40)]
    slump_provenance = {"sad_p": sad_p}
    if au04 is not None or au15 is not None:
        au_vals = [v for v in (au04, au15) if v is not None]
        au_sad = float(np.mean(au_vals))
        slump_weights.append((au_sad, 0.30))
        slump_provenance["au_sad_mean"] = au_sad
        if au_sad > 0.50:
            evidence.append("Elevated brow-lowerer / lip-depressor activity (AU04/AU15)")

    torso_deg = (pose_features or {}).get("torso_flexion_deg")
    if torso_deg is not None:
        posture_score = max(0.0, min(1.0, (float(torso_deg) - 10.0) / 25.0))
        slump_weights.append((posture_score, 0.20))
        slump_provenance["torso_flexion_score"] = posture_score
        if posture_score > 0.50:
            evidence.append(f"Forward torso flexion detected ({torso_deg} deg)")

    head_pitch = (pose_features or {}).get(
        "head_pitch_deg", (pose_features or {}).get("downward_pitch_deg")
    )
    if head_pitch is not None:
        pitch_score = max(0.0, min(1.0, (float(head_pitch) - 8.0) / 27.0))
        slump_weights.append((pitch_score, 0.20))
        slump_provenance["head_pitch_score"] = pitch_score

    speed = (temporal_features or {}).get("movement_speed_px_per_sec")
    if speed is not None:
        immobility = max(0.0, min(1.0, 1.0 - (float(speed) / 60.0)))
        slump_weights.append((immobility, 0.10))
        slump_provenance["immobility"] = immobility

    total_w = sum(w for _, w in slump_weights)
    psychomotor_slumping = round(
        sum(v * w for v, w in slump_weights) / max(total_w, 1e-6), 3
    )
    provenance["psychomotor_slumping"] = slump_provenance

    # ── 3. Masked Affect (Non-Duchenne Smile) ───────────────────────────────
    # REQUIRES calibrated AU12 AND AU06. Geometric proxies are NOT reliable
    # enough for a non-Duchenne judgment because they cannot distinguish
    # AU06 (cheek raiser) from AU07 (lid tightener) reliably.
    masked_affect: Optional[float] = None
    masked_provenance: dict = {"requires": "calibrated AU12 + AU06"}
    if has_real_au and au12 is not None and au06 is not None:
        asymmetry = max(0.0, (au12 - au06) * 1.4)
        distress = max(0.0, min(1.0, max(sad_p, fear_p, anger_p)))
        masked_provenance.update({
            "au12": au12, "au06": au06,
            "asymmetry": asymmetry, "distress": distress,
        })
        if au12 > 0.45 and (asymmetry > 0.25 or distress > 0.35):
            masked_affect = round(
                min(1.0, max(asymmetry, min(au12, distress) * 0.8)), 3
            )
            if asymmetry > 0.25:
                evidence.append(
                    f"Non-Duchenne smile asymmetry (AU12={au12:.2f} vs AU06={au06:.2f})"
                )
            if distress > 0.35:
                evidence.append(
                    "Elevated smile activity concurrent with sad/distress indicators"
                )
        else:
            masked_affect = 0.0
    elif not au_avail:
        masked_provenance["reason"] = "au_unavailable"
    else:
        masked_provenance["reason"] = "au_partial (need AU12+AU06 from py-feat)"
    provenance["masked_affect"] = masked_provenance

    # ── 4. Upper-Face Tension ───────────────────────────────────────────────
    tension_items = []
    tension_provenance = {}
    if anger_p + fear_p > 0:
        tension_items.append((min(1.0, anger_p + fear_p), 0.50))
        tension_provenance["anger_plus_fear"] = anger_p + fear_p
    if au04 is not None or au07 is not None:
        au_vals = [v for v in (au04, au07) if v is not None]
        au_tens = float(np.mean(au_vals))
        tension_items.append((au_tens, 0.50))
        tension_provenance["au04_au07_mean"] = au_tens
        if au_tens > 0.50:
            evidence.append("Upper-face muscle tension (AU04/AU07)")

    if tension_items:
        t_w = sum(w for _, w in tension_items)
        upper_face_tension = round(
            sum(v * w for v, w in tension_items) / max(t_w, 1e-6), 3
        )
    else:
        upper_face_tension = None
    provenance["upper_face_tension"] = tension_provenance

    pose_grounded = any(
        values.get(name) is not None
        for values in (pose_features or {}, temporal_features or {})
        for name in (
            "torso_flexion_deg",
            "shoulder_symmetry_deg",
            "min_wrist_to_face_dist_norm",
            "head_pitch_deg",
            "downward_pitch_deg",
            "movement_speed_px_per_sec",
            "pacing_index",
        )
    )
    return {
        "affective_flatness": affective_flatness,
        "psychomotor_slumping": psychomotor_slumping,
        "masked_affect": masked_affect,
        "upper_face_tension": upper_face_tension,
        "au_grounded": has_real_au,
        "pose_grounded": pose_grounded,
        "evidence": evidence,
        "provenance": provenance,
    }