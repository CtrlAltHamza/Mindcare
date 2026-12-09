"""Assemble lite modality outputs into the existing frontend adapter contract."""

from typing import Any, Dict, Optional


DISCLAIMER = (
    "MindCare Lite reports descriptive behavioral indicators only. It does not provide "
    "a medical diagnosis and does not replace professional support."
)


def build_clinical_summary(
    text: Optional[Dict[str, Any]] = None,
    vision: Optional[Dict[str, Any]] = None,
    audio: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    per_modality: Dict[str, Any] = {}
    active = []
    if text is not None:
        per_modality["text"] = text
        active.append("text")
    if vision is not None:
        per_modality["vision"] = vision
        active.append("vision")
    if audio is not None:
        per_modality["audio"] = audio
        active.append("audio")

    text_analysis = text or (audio or {}).get("text_analysis") or {}
    risk = text_analysis.get("risk", {})
    if not isinstance(risk, dict):
        risk = {}
    risk_level = risk.get("level", "none")
    crisis = risk_level == "urgent"
    elevated = bool(risk.get("flagged")) or risk_level == "elevated"
    tier = "CRISIS_IMMEDIATE" if crisis else ("MODERATE_SUPPORT" if elevated else "LOW_ROUTINE")
    probabilities = text_analysis.get("emotion_probabilities")
    if not isinstance(probabilities, dict) or not probabilities:
        probabilities = {"normal": 1.0}
    else:
        probabilities = {str(key): float(value) for key, value in probabilities.items()}
    dominant = text_analysis.get("selected_emotion") or max(
        probabilities, key=probabilities.get
    )
    indicators: Dict[str, Any] = {}
    for modality in (text, vision, audio):
        if not isinstance(modality, dict):
            continue
        values = modality.get("clinical_indicators")
        if isinstance(values, dict):
            indicators.update(values)
    screening_scores = text_analysis.get("screening_scores", {})
    clinical_report = {
        "clinician_summary_text": (
            "A lite-mode behavioral screening was completed for "
            + ", ".join(active)
            + ". "
            + ("A human review is recommended based on the submitted indicators." if elevated else
               "No direct high-risk text indicator was identified by the deterministic rules.")
        ),
        "stepped_care": {
            "step": 0 if crisis else (2 if elevated else 3),
            "tier": tier,
            "summary": (
                "Connect with local emergency or crisis support and a trusted person now."
                if crisis
                else (
                    "Consider timely review with a qualified support professional."
                    if elevated
                    else "Continue routine check-ins and seek support if concerns increase."
                )
            ),
            "not_a_diagnosis": True,
            "crisis_hit": crisis,
            "crisis_severity": risk_level,
        },
        "clinical_indicators": {
            "aggregate": indicators,
            "text": (text or {}).get("clinical_indicators", {}),
            "vision": (vision or {}).get("clinical_indicators", {}),
            "audio": (audio or {}).get("clinical_indicators", {}),
        },
        "screening_scores": screening_scores,
        "audio_transcript": (audio or {}).get("transcript", ""),
        "visual_description": (vision or {}).get("message", ""),
        "diagnostics": [
            "Text, image, and audio checks use lite rules only; no local model inference was performed."
        ],
        "agent_trace": [],
    }
    fusion = {
        "urgent": crisis,
        "fused_state": dominant,
        "state": dominant,
        "confidence": round(max(probabilities.values()), 4),
        "probabilities": probabilities,
        "prediction_set": [dominant],
        "clinical_triage_level": (
            "CRISIS_TREATMENT_REQUISITION"
            if crisis
            else ("MODERATE_SUPPORT" if elevated else "ROUTINE_MONITORING")
        ),
        "clinical_indicators": indicators,
        "risk_level": 8 if crisis else (4 if elevated else 1),
        "risk_label": (
            "Urgent Support Indicator" if crisis else
            ("Elevated Behavioral Distress Indicators" if elevated else "Routine Behavioral Indicators")
        ),
    }
    result = {
        "fusion": fusion,
        "per_modality": per_modality,
        "assets": [],
        "warnings": [],
        "diagnostics": clinical_report["diagnostics"],
        "agent_trace": [],
        "safety_notice": (
            "Direct self-harm language was detected. Contact local emergency services or a crisis support service if there is immediate danger."
            if crisis
            else None
        ),
        "clinical_report": clinical_report,
        "disclaimer": DISCLAIMER,
        "crisis": {
            "hit": bool(risk.get("flagged")),
            "level": risk_level,
            "immediate_concern": bool(risk.get("immediate_concern")),
        },
        "modalities": active,
    }
    return {"status": "success", "result": result}

