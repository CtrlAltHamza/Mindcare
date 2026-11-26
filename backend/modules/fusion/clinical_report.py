"""Non-diagnostic clinical observation report for multimodal behavioral indicators."""
import re
from typing import Optional
import numpy as np




_INDICATOR_KEYS = (
    "affective_flatness",
    "psychomotor_slumping",
    "psychomotor_retardation",
    "cognitive_distortion_rate",
    "anxiety_hyperarousal",
    "masked_affect",
    "upper_face_tension",
    "vocal_monotony",
    "psychomotor_speech_retardation",
    "vocal_strain_arousal",
    "articulatory_rigidity",
    "linguistic_worry_index",
    "anhedonia_language_score",
    "typing_agitation",
    "typing_retardation",
    "circadian_disruption",
)
_POSITIVE = {"happy", "happiness", "joy", "positive"}
_DISTRESS = {"sad", "sadness", "angry", "anger", "anxious", "anxiety", "fear", "frustrated", "frustration", "distress"}
_LABEL_ALIASES = {"fearful": "anxious", "calm": "normal"}


def _number(value) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return float(np.clip(result, 0.0, 1.0)) if np.isfinite(result) else None


def _indicators(modality: dict) -> dict:
    value = modality.get("clinical_indicators") if isinstance(modality, dict) else None
    return value if isinstance(value, dict) else {}


def _text_indicators(modality: dict) -> dict:
    source = _indicators(modality)
    probabilities = modality.get("emotion_probabilities")
    if not isinstance(probabilities, dict):
        probabilities = modality.get("probabilities")
    probabilities = probabilities if isinstance(probabilities, dict) else {}

    def score(key: str, *fallbacks: tuple[dict, str]) -> Optional[float]:
        value = _number(source.get(key))
        if value is not None:
            return value
        for values, name in fallbacks:
            value = _number(values.get(name))
            if value is not None:
                return value
        return None

    indicators = {}
    values = {
        "cognitive_distortion_rate": score(
            "cognitive_distortion_rate", (probabilities, "sad"), (probabilities, "sadness")
        ),
        "linguistic_worry_index": score(
            "linguistic_worry_index",
            (source, "anxiety_hyperarousal"),
            (probabilities, "anxious"),
            (probabilities, "anxiety"),
        ),
        "anhedonia_language_score": score(
            "anhedonia_language_score", (probabilities, "sad"), (probabilities, "sadness")
        ),
    }
    indicators.update({key: value for key, value in values.items() if value is not None})
    if isinstance(source.get("evidence"), list):
        indicators["evidence"] = source["evidence"]
    return indicators


def _modality_indicators(name: str, modality: dict) -> dict:
    return _text_indicators(modality) if name == "text" else _indicators(modality)


def _label(modality: dict, modality_name: str) -> str:
    keys = ("emotion", "label", "dominant_emotion") if modality_name != "text" else (
        "selected_emotion", "emotion", "label"
    )
    for key in keys:
        value = modality.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return ""


def _audio_transcript(modality: dict) -> str:
    for key in ("audio_transcript", "transcript", "transcription", "urdu_transcript"):
        value = modality.get(key)
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str) and value.strip():
            return value

    asr = modality.get("asr")
    if isinstance(asr, dict):
        for key in ("text", "transcript"):
            value = asr.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def generate_clinical_report(
    per_modality: dict,
    fused: dict,
    crisis: Optional[dict],
    rag_matches: list | None = None,
    rppg: Optional[dict] = None,
) -> dict:
    """Aggregate observed modality indicators and return stepped-care guidance, not a diagnosis.

    If ``rppg`` is available (camera-based remote photoplethysmography proxy),
    a ``physiological_rppg`` section is added to the report and a concise
    autonomic observation is appended to ``observations`` and the clinician
    summary. These are descriptive behavioural indicators only — NOT a medical
    ECG or clinical HRV measurement.
    """
    per_modality = per_modality if isinstance(per_modality, dict) else {}
    fused = fused if isinstance(fused, dict) else {}
    modalities = {
        name: _modality_indicators(name, per_modality.get(name, {}))
        for name in ("vision", "audio", "text", "behavioral_context")
        if isinstance(per_modality.get(name), dict)
    }

    aggregate = {}
    all_scores = []
    indicator_keys = set(_INDICATOR_KEYS)
    for indicators in modalities.values():
        indicator_keys.update(
            key for key, value in indicators.items()
            if key != "evidence" and not isinstance(value, bool) and _number(value) is not None
        )
    for key in sorted(indicator_keys):
        values = [
            score
            for indicators in modalities.values()
            if key in indicators and (score := _number(indicators[key])) is not None
        ]
        if values:
            aggregate[key] = round(float(np.mean(values)), 3)
            all_scores.extend(
                score
                for modality_name, indicators in modalities.items()
                if modality_name != "behavioral_context" and key in indicators
                if (score := _number(indicators[key])) is not None
            )

    severity_score = round(float(np.mean(all_scores)), 3) if all_scores else 0.0
    labels = {
        name: _label(per_modality.get(name, {}), name)
        for name in ("vision", "audio", "text")
        if isinstance(per_modality.get(name), dict)
    }
    labels = {
        name: _LABEL_ALIASES.get(label, label)
        for name, label in labels.items()
    }
    observations = []
    label_pairs = [(name, label) for name, label in labels.items() if label]
    comparable_pairs = 0
    mismatches = 0
    for i, (name_a, label_a) in enumerate(label_pairs):
        for name_b, label_b in label_pairs[i + 1:]:
            group_a = (
                "positive" if label_a in _POSITIVE
                else "distress" if label_a in _DISTRESS
                else "normal" if label_a == "normal"
                else None
            )
            group_b = (
                "positive" if label_b in _POSITIVE
                else "distress" if label_b in _DISTRESS
                else "normal" if label_b == "normal"
                else None
            )
            if group_a and group_b:
                comparable_pairs += 1
                if group_a != group_b:
                    mismatches += 1

    vision = per_modality.get("vision", {})
    audio = per_modality.get("audio", {})
    vision_indicators = _indicators(vision)
    audio_indicators = _indicators(audio)
    masked_affect = _number(vision_indicators.get("masked_affect")) or 0.0
    vocal_monotony = _number(audio_indicators.get("vocal_monotony")) or 0.0
    positive_vision = labels.get("vision") in _POSITIVE
    sad_text = labels.get("text") in {"sad", "sadness"}
    if (positive_vision or masked_affect > 0.5) and (vocal_monotony > 0.6 or sad_text):
        observations.append(
            "Cross-modal discrepancy: positive facial expression masks flat/distressed vocal or textual affect"
        )
        if not mismatches:
            mismatches += 1
    if fused.get("disagreement") and not observations:
        observations.append("Cross-modal disagreement detected; interpret individual modality signals cautiously.")
        mismatches += 1
    if not observations:
        observations.append("No marked cross-modal discrepancy was detected in the available observations.")
    context_indicators = modalities.get("behavioral_context", {})
    if context_indicators.get("typing_agitation", 0) >= 0.5:
        observations.append(
            "Typing cadence showed an elevated agitation-related behavioral indicator."
        )
    if context_indicators.get("typing_retardation", 0) >= 0.5:
        observations.append(
            "Typing cadence showed an elevated slowing-related behavioral indicator."
        )
    if context_indicators.get("circadian_disruption", 0) >= 0.5:
        observations.append(
            "The supplied local hour falls in the 00:00–05:00 late-night observation window."
        )

    denominator = max(comparable_pairs, 1)
    cross_modal_congruence = round(float(np.clip(1.0 - mismatches / denominator, 0.0, 1.0)), 3)
    crisis_hit = isinstance(crisis, dict) and bool(crisis.get("hit"))
    if crisis_hit:
        tier = "CRISIS_IMMEDIATE"
        guidance = (
            "Prioritize immediate safety: stay with a trusted person and contact local emergency services "
            "or go to the nearest hospital. In Pakistan, use the crisis support information provided with this response."
        )
    elif severity_score >= 0.65:
        tier = "HIGH_CLINICAL_REFERRAL"
        guidance = (
            "Offer prompt referral to a qualified mental-health professional or a nearby hospital/clinic. "
            "If the person feels unsafe, involve a trusted person and seek urgent local support."
        )
    elif severity_score >= 0.35:
        tier = "MODERATE_MONITOR"
        guidance = (
            "Encourage a supportive check-in with a trusted family member or friend and arrange follow-up "
            "with a qualified local health professional if these concerns persist or worsen."
        )
    else:
        tier = "LOW_ROUTINE"
        guidance = (
            "Offer routine supportive check-ins, encourage rest and connection with trusted people, "
            "and seek professional guidance if concerns persist."
        )

    state = fused.get("state") or "uncertain"
    observed = ", ".join(f"{name}={label}" for name, label in labels.items() if label) or "no classifiable modality"
    if context_indicators:
        observed += "; behavioral context metrics included"
    clinician_summary = (
        f"Observed modality signals: {observed}. Aggregated behavioral-indicator severity score: "
        f"{severity_score:.2f}; cross-modal congruence: {cross_modal_congruence:.2f}; "
        f"stepped-care summary: {tier}. These are limited, non-diagnostic observations and should be "
        f"interpreted with the person's context and self-report. {guidance}"
    )
    report = {
        "clinical_indicators": {
            "by_modality": modalities,
            "aggregate": aggregate,
            "severity_score": severity_score,
        },
        "cross_modal_congruence": cross_modal_congruence,
        "observations": observations,
        "visual_description": (
            vision.get("visual_description", "")
            if isinstance(vision, dict)
            and isinstance(vision.get("visual_description"), str)
            else ""
        ),
        "audio_transcript": _audio_transcript(audio) if isinstance(audio, dict) else "",
        "stepped_care": {
            "tier": tier,
            "summary": guidance,
        },
        "fused_state": state,
        "clinician_summary_text": clinician_summary,
        "not_a_diagnosis": True,
    }

    if rag_matches is not None:
        correlates = []
        for match in rag_matches:
            if not isinstance(match, dict):
                continue

            source = match.get("document_name")
            source_name = source if isinstance(source, str) else ""
            normalized_source = source_name.lower().replace("_", "").replace("-", "")
            if "phq9" in normalized_source:
                scale = "PHQ-9"
            elif "gad7" in normalized_source:
                scale = "GAD-7"
            elif "dsm5" in normalized_source:
                scale = "DSM-5"
            else:
                continue

            snippet = match.get("text")
            score = _number(match.get("score"))
            if not isinstance(snippet, str) or not snippet.strip() or score is None:
                continue

            correlates.append({
                "scale": scale,
                "source": source_name,
                "score": score,
                "snippet": _snippet_preview(snippet),
            })

        correlates.sort(key=lambda item: item["score"], reverse=True)
        correlates = correlates[:3]
        report["clinical_scale_correlates"] = correlates
        if correlates:
            top = correlates[0]
            report["clinician_summary_text"] += (
                f" Top retrieved reference correlate: {top['scale']} "
                f"(retrieval score {top['score']:.2f}; not a patient screening score or diagnosis)."
            )

    # ── rPPG physiological proxy (camera-based, not medical ECG) ──────────
    if isinstance(rppg, dict) and rppg.get("available"):
        bpm = rppg.get("bpm")
        rmssd_ms = rppg.get("rmssd_ms")
        stress_index = rppg.get("stress_autonomic_index")
        report["physiological_rppg"] = {
            "bpm": bpm,
            "rmssd_ms": rmssd_ms,
            "stress_autonomic_index": stress_index,
            "sqi": rppg.get("sqi"),
            "waveform": rppg.get("waveform"),
        }
        rppg_bits = []
        if isinstance(bpm, (int, float)):
            rppg_bits.append(f"camera-based pulse approx. {float(bpm):.0f} bpm")
        if isinstance(rmssd_ms, (int, float)):
            rppg_bits.append(f"HRV RMSSD approx. {float(rmssd_ms):.0f} ms")
        if isinstance(stress_index, (int, float)):
            rppg_bits.append(f"stress-autonomic index {float(stress_index):.2f}")
        if rppg_bits:
            observations.append(
                "rPPG physiological proxy (camera-based facial blood-flow estimate, "
                + "; ".join(rppg_bits)
                + ") — a descriptive behavioural indicator only, NOT a medical ECG or clinical HRV measure."
            )
            report["clinician_summary_text"] += (
                " rPPG proxy: " + "; ".join(rppg_bits) + ". Camera-based physiological estimate only; not a medical ECG or clinical HRV measurement."
            )

    return report


def _snippet_preview(snippet: str, max_chars: int = 500) -> str:
    normalized = " ".join(snippet.split())
    if len(normalized) <= max_chars:
        return normalized

    preview = normalized[:max_chars]
    sentence_ends = list(re.finditer(r"[.!?](?:\s|$)", preview))
    if sentence_ends:
        return preview[:sentence_ends[-1].start() + 1].rstrip()

    word_end = preview.rfind(" ")
    return preview[:word_end].rstrip() if word_end >= 0 else normalized


__all__ = ["generate_clinical_report"]
