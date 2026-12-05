"""
backend/modules/fusion/runtime.py — runtime late fusion (F1 runtime, F2 abstain + crisis override, F3 disagreement).

Order of decisions (do not reorder — safety first):
  1. CRISIS OVERRIDE: if the safety detector fired, state = "crisis" no matter what any model says. Fusion can never downgrade it.
  2. No usable modality -> abstain ("not enough input").
  3. Combine present modalities:  trained stacker (ml/fusion/stack.py output)  if available, else confidence-weighted average.
  4. ABSTAIN: if the top probability < threshold (from ml/common/calibrate.py or env MINDCARE_ABSTAIN_THRESHOLD) -> "uncertain".
  5. DISAGREEMENT: if >=2 modalities each confidently (>=0.5) disagree, say so instead of showing a false consensus.
  6. CLINICAL CROSS-MODAL SYNTHESIS: compare visual behavioral indicators against text/audio states for concordance or masking.
"""
import os
import logging
from typing import Dict, List, Optional

import numpy as np

from .labels import COMMON
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

logger = logging.getLogger(__name__)
MODS = ["text", "vision", "audio"]                      # must match ml/fusion/stack.py
PRIOR_WEIGHT = {"text": 1.0, "vision": 0.7, "audio": 0.9}   # fallback prior: facial expression is weaker evidence of inner state

# Cumulative probability mass covered by `prediction_set` (top-p set over the fused distribution).
PREDICTION_SET_MASS = float(os.environ.get("MINDCARE_PREDICTION_SET_MASS", "0.85"))

# States in COMMON that align with distress / low-mood / high-tension behavioral indicators
_DISTRESS_STATES = {"sad", "sadness", "fear", "anger", "angry", "anxious", "distress", "depressed"}
_POSITIVE_STATES = {"happy", "happiness", "joy"}


class LateFusion:
    def __init__(self, stacker_path: Optional[str] = None, abstain_threshold: float = 0.40):
        self.threshold = abstain_threshold
        self.stacker = None
        candidate = stacker_path or os.fspath(ModelPaths().fusion_stacker)
        if is_nonempty_file(candidate):
            try:
                import joblib
                d = joblib.load(candidate)
                if sorted(d["labels"]) == sorted(COMMON) and d.get("modalities") == MODS:
                    self.stacker = d
            except Exception as exc:
                logger.warning("Skipping unusable optional fusion stacker at %s: %s", candidate, exc)
                self.stacker = None

    def _features(self, modal: Dict[str, Optional[np.ndarray]]) -> np.ndarray:
        f: List[float] = []
        for m in MODS:
            p = modal.get(m)
            pres = 1.0 if p is not None else 0.0
            vec = p if p is not None else np.full(len(COMMON), 1.0 / len(COMMON))
            order = [COMMON.index(l) for l in self.stacker["labels"]] if self.stacker else range(len(COMMON))
            vec = np.array([vec[i] for i in order])
            f += list(np.log(np.clip(vec, 1e-6, 1.0)) * pres) + [pres]
        return np.array(f)[None]

    def _synthesize_multimodal_report(
        self,
        per: Dict[str, dict],
        visual_obs: Optional[dict],
        fused_state: Optional[str],
        disagreement: bool,
    ) -> dict:
        """Compare visual clinical indicators against text/audio states for concordance or masking."""
        verified_visual = visual_obs if "vision" in per else {}
        indicators = (verified_visual or {}).get("clinical_indicators", {})
        flat = float(indicators.get("affective_flatness", indicators.get("Flatness", 0.0)))
        slump = float(indicators.get("psychomotor_slumping", indicators.get("Slumping", 0.0)))
        mask = float(indicators.get("masked_affect", indicators.get("MaskedSmile", 0.0)))
        tension = float(indicators.get("facial_tension", indicators.get("Tension", 0.0)))

        text_label = (per.get("text", {}).get("label") or "").lower()
        audio_label = (per.get("audio", {}).get("label") or "").lower()
        vision_label = (per.get("vision", {}).get("label") or "").lower()

        cross_findings: List[str] = []
        concordance_status = "single_modality_or_baseline"
        cross_modal_metrics = {}
        modality_names = list(per)
        for index, left_name in enumerate(modality_names):
            for right_name in modality_names[index + 1:]:
                left = np.asarray(
                    [per[left_name]["probabilities"].get(label, 0.0) for label in COMMON],
                    dtype=np.float64,
                )
                right = np.asarray(
                    [per[right_name]["probabilities"].get(label, 0.0) for label in COMMON],
                    dtype=np.float64,
                )
                left_total, right_total = float(left.sum()), float(right.sum())
                if left_total <= 0.0 or right_total <= 0.0:
                    continue
                left, right = left / left_total, right / right_total
                cosine = float(
                    np.dot(left, right)
                    / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)
                )
                midpoint = 0.5 * (left + right)
                js_divergence = 0.5 * float(
                    np.sum(left[left > 0] * np.log(left[left > 0] / midpoint[left > 0]))
                    + np.sum(right[right > 0] * np.log(right[right > 0] / midpoint[right > 0]))
                )
                js_similarity = float(np.clip(1.0 - js_divergence / np.log(2.0), 0.0, 1.0))
                key = f"{left_name}_{right_name}"
                cross_modal_metrics[key] = {
                    "cosine_similarity": round(cosine, 4),
                    "js_divergence": round(js_divergence, 4),
                    "js_similarity": round(js_similarity, 4),
                    "cross_modal_congruence": round(0.6 * cosine + 0.4 * js_similarity, 4),
                }

        other_distress = (text_label in _DISTRESS_STATES) or (audio_label in _DISTRESS_STATES)
        masked_affect_signal = bool(
            "vision" in per
            and (
                mask >= 0.35
                or (vision_label in _POSITIVE_STATES and other_distress)
            )
        )

        # 1. Affective Masking / Incongruence Check
        if (mask >= 0.35 or vision_label in _POSITIVE_STATES) and other_distress:
            concordance_status = "incongruence_masking_detected"
            cross_findings.append(
                f"AFFECTIVE MASKING / INCONGRUENCE: Visual presentation appears positive/masked "
                f"(vision='{vision_label}', masked_affect={mask:.2f}), while verbal/vocal channels indicate distress "
                f"(text='{text_label or 'n/a'}', audio='{audio_label or 'n/a'}')."
            )
        elif mask >= 0.35:
            cross_findings.append(
                f"Non-Duchenne / masked smile observed visually (masked_affect={mask:.2f}); verify against user self-report."
            )

        # 2. Blunted Affect & Slumping Concordance Check
        if flat >= 0.50 or slump >= 0.35:
            if other_distress or text_label == "neutral" or audio_label == "neutral":
                concordance_status = "corroborated_low_affect"
                cross_findings.append(
                    f"CORROBORATED LOW AFFECT / FATIGUE: Visual flatness ({flat:.2f}) and slumping ({slump:.2f}) "
                    f"align with low-arousal text/audio signals (text='{text_label or 'n/a'}', audio='{audio_label or 'n/a'}')."
                )
            else:
                cross_findings.append(
                    f"Visual flatness ({flat:.2f}) / slumping ({slump:.2f}) noted without matching distress in text/audio."
                )

        # 3. Somatic / Autonomic Tension Concordance Check
        if tension >= 0.45:
            if other_distress:
                concordance_status = "corroborated_tension_distress"
                cross_findings.append(
                    f"CORROBORATED TENSION / DISTRESS: Elevated facial tension ({tension:.2f}) aligns with "
                    f"distress markers in text ('{text_label or 'n/a'}') or audio ('{audio_label or 'n/a'}')."
                )
            else:
                cross_findings.append(
                    f"Elevated facial tension ({tension:.2f}) observed; check for unstated stress or cognitive load."
                )

        # 4. General Disagreement Note
        if disagreement and not cross_findings:
            concordance_status = "cross_modal_disagreement"
            cross_findings.append(
                "Cross-modal disagreement detected between verbal/vocal expressions and facial appearance."
            )

        if not cross_findings:
            cross_findings.append("No elevated cross-modal distress or masking discrepancies detected.")

        # Build combined printable summary
        lines = [
            "MULTIMODAL CLINICAL OBSERVATION SYNTHESIS",
            "=" * 44,
            f"Fused State       : {fused_state or 'uncertain'}",
            f"Concordance Status: {concordance_status}",
            f"Per-Modality      : " + (", ".join(f"{m}={d['label']} ({d['confidence']:.2f})" for m, d in per.items()) or "none"),
            "",
            "CROSS-MODAL COMPARISON FINDINGS:",
            *[f"• {item}" for item in cross_findings],
        ]

        if verified_visual and verified_visual.get("possible_conditions"):
            lines.extend([
                "",
                "VISUAL SCREENING CORRELATIONS (NON-DIAGNOSTIC):",
                *[
                    f"• [{c['severity'].upper()}] {c['pattern']}: {c['correlations']}"
                    for c in verified_visual["possible_conditions"]
                ],
            ])

        return {
            "concordance_status": concordance_status,
            "cross_modal_findings": cross_findings,
            "cross_modal_metrics": cross_modal_metrics,
            "cross_modal_divergence": {
                key: round(1.0 - value["cross_modal_congruence"], 4)
                for key, value in cross_modal_metrics.items()
            },
            "masked_affect_signal": masked_affect_signal,
            "visual_possible_conditions": (verified_visual or {}).get("possible_conditions", []),
            "visual_descriptions": (verified_visual or {}).get("indicator_descriptions", []),
            "printable_multimodal_report": "\n".join(lines),
        }

    @staticmethod
    def _prediction_set(vec: np.ndarray, mass: float = PREDICTION_SET_MASS) -> List[str]:
        """Smallest set of labels whose fused probability mass reaches `mass` (default 0.85).
        Descriptive set output (top-p). NOT a calibrated split-conformal set: no coverage
        guarantee until a held-out calibration split is used to pick the threshold."""
        labels, cum = [], 0.0
        for i in np.argsort(-vec):
            labels.append(COMMON[int(i)])
            cum += float(vec[i])
            if cum >= mass:
                break
        return labels

    @staticmethod
    def _reliability(value) -> float:
        try:
            r = float(value)
        except (TypeError, ValueError):
            return 1.0
        return float(np.clip(r, 0.0, 1.0)) if np.isfinite(r) else 1.0

    @staticmethod
    def _distribution_entropy_margin(probabilities: np.ndarray) -> tuple[float, float]:
        """Return normalized Shannon entropy and top-two probability margin."""
        values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        if values.size != len(COMMON):
            return 1.0, 0.0
        values = np.where(np.isfinite(values), np.maximum(values, 0.0), 0.0)
        total = float(values.sum())
        if total <= 1e-12:
            return 1.0, 0.0
        values /= total
        positive = values[values > 0]
        entropy = -float(np.sum(positive * np.log(positive))) / np.log(len(COMMON))
        ordered = np.sort(values)
        margin = float(ordered[-1] - ordered[-2])
        return float(np.clip(entropy, 0.0, 1.0)), float(np.clip(margin, 0.0, 1.0))

    @staticmethod
    def _distribution_confidence(probabilities: np.ndarray) -> float:
        """Combine normalized-entropy certainty with top-two class separation."""
        entropy, margin = LateFusion._distribution_entropy_margin(probabilities)
        return float(np.sqrt(np.clip(1.0 - entropy, 0.0, 1.0) * margin))

    def fuse(
        self,
        modal: Dict[str, Optional[np.ndarray]],
        crisis: Optional[dict] = None,
        visual_obs: Optional[dict] = None,
        reliabilities: dict[str, float] | None = None,
    ) -> Dict:
        reliabilities = reliabilities or {}
        present = {}
        for modality, probabilities in modal.items():
            if probabilities is None:
                continue
            values = np.asarray(probabilities, dtype=np.float64)
            if values.size != len(COMMON):
                raise ValueError(
                    f"{modality} probability vector must have {len(COMMON)} classes."
                )
            present[modality] = np.where(
                np.isfinite(values), np.maximum(values, 0.0), 0.0
            )
        # A visual distribution without verified face/frame reliability is not evidence.
        if "vision" in present and self._reliability(reliabilities.get("vision", 1.0)) <= 0.0:
            present.pop("vision")
        per = {}
        for modality, probabilities in present.items():
            total = float(probabilities.sum())
            normalized = (
                probabilities / total
                if total > 1e-12
                else np.full(len(COMMON), 1.0 / len(COMMON))
            )
            normalized_entropy, margin = self._distribution_entropy_margin(normalized)
            per[modality] = {
                "label": COMMON[int(np.argmax(normalized))],
                "confidence": round(float(np.max(normalized)), 3),
                "normalized_entropy": round(normalized_entropy, 4),
                "margin": round(margin, 4),
                "reliability_confidence": round(
                    self._distribution_confidence(normalized), 4
                ),
                "probabilities": {
                    label: float(probability)
                    for label, probability in zip(COMMON, normalized)
                },
            }
        out = {"modalities_used": sorted(present), "per_modality": per, "disagreement": False, "notes": [],
               "method": None, "urgent": False, "abstain": False}
        if crisis and crisis.get("hit"):                                     # 1. safety first
            out.update({"state": "crisis", "confidence": 0.96, "urgent": True, "abstain": False, "method": "crisis_override",
                        "crisis": {"severity": crisis.get("severity"), "third_person": crisis.get("third_person"),
                                   "phrases": [m["phrase"] for m in crisis.get("matches", [])][:5]}})
            out.update({"selected_emotion": "crisis", "prediction_set": ["crisis"]})
            return out
        if not present:                                                      # 2. nothing to fuse
            out.update({"state": None, "confidence": 0.0, "abstain": True, "method": None,
                        "notes": ["No usable input from any modality (e.g. no face found, speech not recognised, text unsupported)."]})
            out.update({"selected_emotion": None, "prediction_set": []})
            return out
        stacker_reliability_compatible = all(
            self._reliability(reliabilities.get(modality, 1.0)) >= 1.0
            for modality in present
        )
        if self.stacker is not None and stacker_reliability_compatible:     # 3a. trained stacker
            clf = self.stacker["model"]
            P = clf.predict_proba(self._features(present))[0]
            vec = np.zeros(len(COMMON))
            for c, p in zip(clf.classes_, P):
                vec[COMMON.index(c)] = p
            out["method"] = "stacker"
        else:                                                                # 3b. confidence-weighted average
            # Entropy/margin confidence and input reliability gate each distribution. Semantic
            # salience shifts weight from acoustic fallback to text without rewarding neutral mass.
            text = present.get("text")
            text_salience = (
                float(np.clip(1.0 - text[COMMON.index("normal")], 0.0, 1.0))
                if text is not None and text.size == len(COMMON)
                else 0.0
            )
            text_input_reliability = self._reliability(reliabilities.get("text", 1.0))
            trusted_text_salience = text_salience * text_input_reliability
            w = {}
            for modality, probabilities in present.items():
                confidence = self._distribution_confidence(probabilities)
                reliability = self._reliability(reliabilities.get(modality, 1.0))
                if modality == "text":
                    semantic_gate = text_salience
                elif modality == "audio" and text is not None:
                    semantic_gate = 1.0 - trusted_text_salience
                else:
                    semantic_gate = 1.0
                w[modality] = (
                    PRIOR_WEIGHT.get(modality, 1.0)
                    * reliability
                    * confidence
                    * semantic_gate
                )
            if sum(w.values()) <= 1e-9:
                vec = np.full(len(COMMON), 1.0 / len(COMMON))        # no reliable evidence -> flat -> abstain
                out["notes"].append("Every supplied modality had zero reliability (e.g. no face found, no voiced speech).")
            else:
                log_pool = np.zeros(len(COMMON))
                for m in present:
                    log_pool += w[m] * np.log(np.clip(np.asarray(present[m], dtype=float), 1e-4, 1.0))
                log_pool -= log_pool.max()
                vec = np.exp(log_pool)
                vec /= vec.sum()
            out["method"] = "log_opinion_pool"
            out["modality_weights"] = {m: round(w[m], 3) for m in present}
            if self.stacker is not None:
                out["notes"].append(
                    "The trained stacker was bypassed because input reliability metadata requires gated fusion."
                )
        top = int(np.argmax(vec))
        out.update({"state": COMMON[top], "confidence": round(float(vec[top]), 3),
                    "probabilities": {c: round(float(v), 3) for c, v in zip(COMMON, vec)}})
        if out["confidence"] < self.threshold:                               # 4. abstain
            out.update({"abstain": True, "state": "uncertain"})
            out["notes"].append(f"Top confidence {out['confidence']:.2f} is below the abstain threshold {self.threshold:.2f}; please give more input.")
        out["selected_emotion"] = out["state"]
        out["prediction_set"] = self._prediction_set(vec)
        out["prediction_set_mass"] = PREDICTION_SET_MASS
        confident = [(m, per[m]["label"]) for m in per if per[m]["confidence"] >= 0.5]
        
        if len(confident) >= 2 and len({l for _, l in confident}) > 1:       # 5. honest disagreement
          out["disagreement"] = True
          out["notes"].append("Modalities disagree: " + ", ".join(f"{m}={l}" for m, l in confident) + ".")
        
        # 6. Clinical cross-modal synthesis (visual indicators vs text/audio)
        
        out["clinical_synthesis"] = self._synthesize_multimodal_report(
        per=per,
        visual_obs=visual_obs,
        fused_state=out["state"],
        disagreement=out["disagreement"],
        )
        return out 