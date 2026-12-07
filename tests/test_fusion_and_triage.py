from __future__ import annotations

from _api_v1_cases import (
    test_abstain_when_unsure_or_nothing_usable,
    test_analyze_queries_clinical_rag_and_degrades_gracefully,
    test_analyze_text_with_fake_model_and_crisis_override,
    test_analyze_uses_empty_journal_for_spoken_urdu_transcript,
    test_audio_transcript_extractor_supports_asr_response_shapes,
    test_clinical_report_adds_ranked_scale_correlates_when_provided,
    test_clinical_report_aggregates_indicators_and_flags_masking_discrepancy,
    test_clinical_report_includes_visual_description_and_recognized_transcript,
    test_clinical_report_uses_dedicated_text_indicators,
    test_common_label_mapping_drops_surprise_and_renormalises,
    test_crisis_always_overrides_fusion,
    test_disagreement_is_reported_not_hidden,
    test_semantic_salience_gates_neutral_text_and_confident_distress,
    test_trained_stacker_is_loaded_and_used,
    test_unverified_vision_is_excluded_and_divergence_is_reported_separately,
    test_vision_reliability_requires_accepted_quality_and_detector_score,
)
from _forecaster_cases import *
from modules.fusion.runtime import LateFusion


def test_crisis_signal_overrides_fused_modalities_with_safety_priority():
    fusion = LateFusion()

    result = fusion.fuse(
        modal={
            "text": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "audio": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        },
        crisis={"hit": True, "severity": "high", "matches": []},
    )

    assert result["selected_emotion"] == "crisis"
    assert result["urgent"] is True
