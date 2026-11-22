"""
modules/image_emotion/clinical_report.py — Structured visual observation &
behavioral pattern mapper for multimodal fusion and clinical reporting.
"""
from typing import Any, Dict, List
from .config import DIAGNOSTIC_DISCLAIMER


def generate_visual_observation_report(
    emotion_pred: str,
    emotion_conf: float,
    indicators: Dict[str, float],
    au_result: Dict[str, Any],
    evidence: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Convert raw facial emotion, clinical indicators, and Action Units into a
    structured descriptive report ready for multimodal (audio/text) comparison.
    """
    flatness = float(indicators.get("Flatness", 0.0))
    slumping = float(indicators.get("Slumping", 0.0))
    masked_smile = float(indicators.get("MaskedSmile", 0.0))
    tension = float(indicators.get("Tension", 0.0))
    aus = au_result.get("aus", {}) if au_result else {}
    active_aus = au_result.get("active_aus", []) if au_result else []

    descriptions: List[str] = []
    screening_hypotheses: List[Dict[str, str]] = []
    cross_modal_checks: List[str] = []

    # 1. Dominant Emotion Observation
    conf_label = "high" if emotion_conf >= 0.70 else ("moderate" if emotion_conf >= 0.50 else "low/ambiguous")
    descriptions.append(
        f"Primary observed facial expression is '{emotion_pred}' with {conf_label} confidence ({emotion_conf:.2f})."
    )

    # 2. Affective Flatness
    if flatness >= 0.50:
        descriptions.append(
            f"Elevated affective flatness ({flatness:.2f}): reduced overall facial muscle movement and expressivity."
        )
        screening_hypotheses.append({
            "pattern": "Blunted / Restricted Affect",
            "possible_correlations": "Depressive mood states, emotional exhaustion, severe fatigue, or medication side effects.",
            "severity": "elevated" if flatness >= 0.70 else "moderate",
        })
        cross_modal_checks.append("Compare with audio pitch monotony, slower speech rate, and low-energy text sentiment.")
    else:
        descriptions.append(f"Affective flatness is within typical range ({flatness:.2f}).")

    # 3. Psychomotor Slumping
    if slumping >= 0.35:
        descriptions.append(
            f"Notable facial/postural slumping ({slumping:.2f}): downward mouth-corner/eyelid droop or head tilt."
        )
        screening_hypotheses.append({
            "pattern": "Psychomotor Retardation / Low-Energy Posture",
            "possible_correlations": "Low mood, burnout, sleep deprivation, or physical fatigue.",
            "severity": "elevated" if slumping >= 0.50 else "moderate",
        })
        cross_modal_checks.append("Compare with audio pause duration, vocal energy drop, and fatigue/hopelessness cues in text.")
    else:
        descriptions.append(f"Postural/facial slumping is minimal ({slumping:.2f}).")

    # 4. Masked / Non-Duchenne Smile
    if masked_smile >= 0.35:
        au12 = aus.get("AU12")
        au06 = aus.get("AU06")
        au_detail = f" (AU12={au12:.2f} vs AU06={au06:.2f})" if (au12 is not None and au06 is not None) else ""
        descriptions.append(
            f"Non-Duchenne / masked smile detected ({masked_smile:.2f}){au_detail}: lip-corner pull without eye-cheek engagement."
        )
        screening_hypotheses.append({
            "pattern": "Affective Masking / Incongruent Positive Expression",
            "possible_correlations": "Social masking of underlying distress, concealed sadness, or polite compliance under stress.",
            "severity": "elevated" if masked_smile >= 0.50 else "moderate",
        })
        cross_modal_checks.append("High-priority check: compare against sad/anxious vocal tone or negative text disclosures (incongruence marker).")
    else:
        descriptions.append(f"No significant smile masking observed ({masked_smile:.2f}).")

    # 5. Upper-Face & Somatic Tension
    if tension >= 0.45:
        descriptions.append(
            f"Elevated facial muscle tension ({tension:.2f}): brow lowering, lid tightening, or lip pressing."
        )
        screening_hypotheses.append({
            "pattern": "Somatic / Autonomic Facial Tension",
            "possible_correlations": "Acute psychological stress, anxiety, agitation, frustration, or cognitive strain.",
            "severity": "elevated" if tension >= 0.65 else "moderate",
        })
        cross_modal_checks.append("Compare with elevated vocal pitch/jitter, rapid speech rate, and worry/agitation markers in text.")
    else:
        descriptions.append(f"Facial muscle tension is low-to-typical ({tension:.2f}).")

    # Default neutral summary if no elevated indicators fired
    if not screening_hypotheses:
        screening_hypotheses.append({
            "pattern": "No Elevated Visual Distress Indicators",
            "possible_correlations": "Baseline or regulated affective state in this visual sample.",
            "severity": "low",
        })

    # Format printable narrative block
    printable_lines = [
        "VISUAL BEHAVIORAL OBSERVATION SUMMARY",
        "-" * 42,
        *[f"• {d}" for d in descriptions],
        "",
        "POSSIBLE SCREENING CORRELATIONS (NON-DIAGNOSTIC):",
        *[
            f"• [{h['severity'].upper()}] {h['pattern']}: {h['possible_correlations']}"
            for h in screening_hypotheses
        ],
    ]
    if evidence:
        printable_lines.extend(["", "ACTION UNIT EVIDENCE:", *[f"• {e}" for e in evidence]])
    if cross_modal_checks:
        printable_lines.extend(["", "RECOMMENDED AUDIO / TEXT CROSS-CHECKS:", *[f"• {c}" for c in cross_modal_checks]])
    printable_lines.extend(["", f"NOTE: {DIAGNOSTIC_DISCLAIMER}"])

    return {
        "modality": "visual",
        "emotion": {"label": emotion_pred, "confidence": round(emotion_conf, 3)},
        "indicators": {
            "flatness": round(flatness, 3),
            "slumping": round(slumping, 3),
            "masked_smile": round(masked_smile, 3),
            "tension": round(tension, 3),
        },
        "active_aus": active_aus,
        "descriptions": descriptions,
        "screening_hypotheses": screening_hypotheses,
        "cross_modal_checks": cross_modal_checks,
        "printable_report": "\n".join(printable_lines),
    }
