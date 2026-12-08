from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from _safety_cases import *
from modules.text import urdu_sentiment
from modules.text.urdu_sentiment import is_urdu_or_roman_urdu


def test_subword_merger_reconstructs_sentencepiece_and_wordpiece_words():
    from export_onnx_and_xai import merge_subword_tokens

    assert merge_subword_tokens(["▁Merey", "▁kar", "ney", "▁ko"]) == [
        "Merey",
        "karney",
        "ko",
    ]
    assert merge_subword_tokens(["muj", "##he", "kuch", "hai"]) == [
        "mujhe",
        "kuch",
        "hai",
    ]


def test_export_xai_uses_sigmoid_for_multilabel_and_reports_aggregate_aliases():
    from export_onnx_and_xai import probabilities

    logits = np.asarray([0.0, 1.0, -1.0])
    independent = probabilities(logits, multi_label=True)

    assert independent.tolist() == pytest.approx([0.5, 0.7310586, 0.2689414])
    assert sum(independent) != pytest.approx(1.0)


def test_urdu_language_router_recognizes_script_and_roman_urdu_text():
    assert is_urdu_or_roman_urdu("آج یونیورسٹی میں کلاس ہے")
    assert is_urdu_or_roman_urdu("aaj university mein class hai")
    assert not is_urdu_or_roman_urdu("The lecture starts this afternoon.")


@pytest.mark.parametrize(
    ("text", "expected_language"),
    [
        ("میرے پاس وقت نہیں ہے", "ur"),
        ("Merey pas karney ko kuch ni hai", "ur-Latn"),
        ("I feel calm and focused today", "en"),
        ("I am worried, lekin main koshish kar raha hun", "ur-Latn"),
        ("آج weather bohat acha hai", "code_switched_or_roman_urdu"),
    ],
)
def test_language_detector_cascades_and_keeps_ambiguous_language_explicit(
    text, expected_language
):
    result = urdu_sentiment.detect_text_language(text)

    assert result["language"] == expected_language


def test_word_attribution_reports_standalone_probabilities_and_signed_context(monkeypatch):
    labels = list(urdu_sentiment._MINDCARE_EMOTIONS)
    base = {
        "sad": 0.7,
        "anxious": 0.1,
        "frustrated": 0.05,
        "angry": 0.05,
        "happy": 0.05,
        "normal": 0.05,
    }

    def fake_logits(_xlmr, texts):
        rows = []
        for text in texts:
            if text == "and calm":
                probs = [0.02, 0.02, 0.02, 0.02, 0.82, 0.10]
            elif text == "sad and":
                probs = [0.65, 0.05, 0.05, 0.05, 0.05, 0.15]
            else:
                probs = [0.1] * 6
            rows.append(np.log(probs))
        return np.asarray(rows)

    monkeypatch.setattr(urdu_sentiment, "_XLMR_URDU_LOADED", True)
    monkeypatch.setattr(
        urdu_sentiment,
        "_XLMR_URDU",
        {
            "native_labels": labels,
            "label_map": {label: label for label in labels},
            "temperature": 1.0,
        },
    )
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", fake_logits)

    result = urdu_sentiment._compute_word_attributions("sad and calm", base, "sad")

    assert [item["word"] for item in result["word_probabilities"]] == [
        "sad",
        "and",
        "calm",
    ]
    assert all(
        set(item["probabilities"]) == set(labels)
        for item in result["word_probabilities"]
    )
    assert len(result["word_attributions"]) == 3
    summary = result["semantic_weight_summary"]
    assert summary["total_positive_support_weight"] >= 0
    assert summary["total_negative_dampening_weight"] <= 0
    assert summary["net_semantic_distress_weight"] == pytest.approx(
        summary["total_positive_support_weight"]
        + summary["total_negative_dampening_weight"]
    )


def test_inference_runs_multilingual_classifier_for_ambiguous_language(monkeypatch):
    import inference

    calls = []
    model_result = {
        "emotion_probabilities": {
            "sad": 0.1,
            "anxious": 0.1,
            "frustrated": 0.1,
            "angry": 0.1,
            "happy": 0.1,
            "normal": 0.5,
        },
        "language": "code_switched_or_roman_urdu",
        "language_name": "Ambiguous or code-switched",
        "selected_emotion": "normal",
        "urdu_model_used": "xlm-roberta-urdu",
    }

    def analyze(text):
        calls.append(text)
        return model_result

    monkeypatch.setattr(urdu_sentiment, "analyze_urdu_sentiment", analyze)

    result = inference.analyze_text("unfamiliar word sequence")

    assert calls == ["unfamiliar word sequence"]
    assert result["language"] == "code_switched_or_roman_urdu"
    assert result["emotion_probabilities"]["normal"] == pytest.approx(0.5)


def test_urdu_emotion_uses_model_probabilities_and_passes_full_context(monkeypatch):
    import torch

    logits = torch.tensor([[0.0, 0.1, 3.0, 0.2, 0.1, 0.0]])
    seen = {}

    def tokenize(text, **_kwargs):
        seen["text"] = text
        return {"input_ids": torch.ones((1, 8), dtype=torch.long)}

    monkeypatch.setattr(
        urdu_sentiment,
        "_get_xlmr_urdu",
        lambda: {
            "labels": ["sad", "anxious", "frustrated", "angry", "happy", "normal"],
            "native_labels": ["sad", "anxious", "frustrated", "angry", "happy", "normal"],
            "label_map": {
                "sad": "sad",
                "anxious": "anxious",
                "frustrated": "frustrated",
                "angry": "angry",
                "happy": "happy",
                "normal": "normal",
            },
            "model": lambda **_kwargs: SimpleNamespace(logits=logits),
            "temperature": 1.0,
            "tokenizer": tokenize,
            "torch": torch,
            "source": {"origin": "test", "ref": "in-memory"},
        },
    )
    monkeypatch.setattr(
        urdu_sentiment,
        "_compute_word_attributions",
        lambda *_args: {"attended_words": [], "discarded_words": []},
    )

    text = "context before xyloria phrase context after"
    result = urdu_sentiment.analyze_urdu_sentiment(text)
    expected = torch.softmax(logits, dim=-1)[0].numpy()

    assert seen["text"] == [text]
    assert result["urdu_model_used"] == "xlm-roberta-urdu"
    assert result["explainability"]["confidence_trace"]["fusion_branch"] == "xlm_roberta_model_only"
    probabilities = result["emotion_probabilities"]
    assert probabilities["normal"] == 0.0
    expected_without_normal = expected.copy()
    expected_without_normal[-1] = 0.0
    expected_without_normal /= expected_without_normal.sum()
    assert np.allclose(
        [probabilities[label] for label in urdu_sentiment._XLMR_URDU_LABELS],
        expected_without_normal,
        atol=5e-5,
    )


def test_seven_class_hub_probabilities_project_to_normalized_six_class_schema():
    native_labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "none"]
    _, label_map = urdu_sentiment._resolve_label_map(native_labels)
    probabilities = np.array([0.03, 0.07, 0.11, 0.19, 0.23, 0.15, 0.22])

    projected = urdu_sentiment._fold(probabilities, native_labels, label_map)

    assert list(projected) == ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
    assert np.allclose(
        [projected[label] for label in projected],
        [0.23, 0.11, 0.07, 0.03, 0.19, 0.37],
    )
    assert sum(projected.values()) == pytest.approx(1.0)


def test_direction_gate_checks_urdu_script_positive_probe(monkeypatch):
    labels = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
    label_map = {label: label for label in labels}
    rows = np.zeros((4, len(labels)), dtype=np.float64)
    rows[0, labels.index("sad")] = 5.0
    rows[1, labels.index("happy")] = 5.0
    rows[2, labels.index("sad")] = 5.0
    rows[3, labels.index("sad")] = 5.0
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: rows)

    with pytest.raises(ValueError, match="INVERTED"):
        urdu_sentiment._verify_label_direction(
            {"native_labels": labels, "label_map": label_map}
        )


def test_multilabel_probability_folding_preserves_independent_sigmoids():
    labels = list(urdu_sentiment._MINDCARE_EMOTIONS)
    logits = np.asarray([0.0, 0.8, -0.5, -1.0, 0.4, 1.2])
    folded = urdu_sentiment._fold_independent(
        1.0 / (1.0 + np.exp(-logits)),
        labels,
        {label: label for label in labels},
    )

    assert folded["sad"] == pytest.approx(0.5)
    assert folded["normal"] > 0.5
    assert sum(folded.values()) != pytest.approx(1.0)


def test_multilabel_direction_gate_accepts_aligned_and_rejects_inverted_heads(monkeypatch):
    labels = list(urdu_sentiment._MINDCARE_EMOTIONS)
    label_map = {label: label for label in labels}
    aligned_probabilities = [
        [0.80, 0.40, 0.10, 0.10, 0.05, 0.10],
        [0.05, 0.05, 0.05, 0.05, 0.90, 0.20],
    ] * 2
    aligned_logits = np.log(
        np.asarray(aligned_probabilities)
        / (1.0 - np.asarray(aligned_probabilities))
    )
    xlmr = {
        "native_labels": labels,
        "label_map": label_map,
        "multi_label": True,
    }
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: aligned_logits)
    result = urdu_sentiment._verify_label_direction(xlmr)
    assert result["inverted"] is False
    assert result["collapsed_head"] is False

    inverted = np.log(
        np.asarray(aligned_probabilities[::-1])
        / (1.0 - np.asarray(aligned_probabilities[::-1]))
    )
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: inverted)
    with pytest.raises(ValueError, match="INVERTED"):
        urdu_sentiment._verify_label_direction(xlmr)


def test_sentence_noisy_or_keeps_secondary_emotions_and_suppresses_normal():
    first = {
        "sad": 0.42, "anxious": 0.32, "frustrated": 0.04, "angry": 0.02,
        "happy": 0.03, "normal": 0.55,
    }
    second = {
        "sad": 0.40, "anxious": 0.31, "frustrated": 0.03, "angry": 0.02,
        "happy": 0.02, "normal": 0.56,
    }
    full = {
        "sad": 0.45, "anxious": 0.35, "frustrated": 0.05, "angry": 0.03,
        "happy": 0.02, "normal": 0.52,
    }

    aggregate, detected, confidence = urdu_sentiment._aggregate_sentence_evidence(
        [first, second], full, multi_label=True, sentence_lengths=[5, 6]
    )

    assert aggregate["sad"] > first["sad"]
    assert aggregate["anxious"] > 0.25
    assert {"sad", "anxious"}.issubset(detected)
    assert aggregate["normal"] == 0.0
    assert confidence > max(first.values())


def test_multisentence_analysis_emits_detected_emotions_and_explainability(monkeypatch):
    labels = list(urdu_sentiment._MINDCARE_EMOTIONS)
    label_map = {label: label for label in labels}
    full = np.asarray([0.0, 0.2, -2.0, -3.0, -2.5, 0.1])
    first = np.asarray([-0.2, 0.0, -2.0, -3.0, -2.5, 0.1])
    second = np.asarray([-0.3, -0.1, -2.0, -3.0, -2.5, 0.1])

    def fake_logits(_xlmr, texts):
        if texts == ["I feel low", "I feel worried"]:
            return np.stack((first, second))
        return full.reshape(1, -1)

    def fake_tokenizer(text, **_kwargs):
        size = len(text) if isinstance(text, list) else len(text.split())
        return {"input_ids": np.ones((1, max(size, 1)), dtype=np.int64)}

    monkeypatch.setattr(urdu_sentiment, "_predict_logits", fake_logits)
    monkeypatch.setattr(
        urdu_sentiment,
        "_get_xlmr_urdu",
        lambda: {
            "labels": labels,
            "native_labels": labels,
            "label_map": label_map,
            "temperature": 1.0,
            "tokenizer": fake_tokenizer,
            "multi_label": True,
            "max_length": 160,
            "source": {"origin": "test", "ref": "in-memory"},
        },
    )
    monkeypatch.setattr(
        urdu_sentiment,
        "_compute_word_attributions",
        lambda *_args: {
            "attended_words": [],
            "discarded_words": [],
            "word_probabilities": [],
            "word_attributions": [],
            "semantic_weight_summary": {
                "total_positive_support_weight": 0.0,
                "total_negative_dampening_weight": 0.0,
                "net_semantic_distress_weight": 0.0,
            },
        },
    )

    result = urdu_sentiment.analyze_urdu_sentiment("I feel low. I feel worried.")

    assert result["multi_label"] is True
    assert {"sad", "anxious"}.issubset(result["detected_emotions"])
    assert result["emotion_probabilities"]["normal"] == 0.0
    assert len(result["explainability"]["sentence_probabilities"]) == 2
    assert result["explainability"]["words"] == []

