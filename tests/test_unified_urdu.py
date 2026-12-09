from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from _safety_cases import *  # noqa: F401,F403
from modules.text import urdu_sent, urdu_sentiment
from modules.text.urdu_sentiment import analyze_urdu_sentiment, is_urdu_or_roman_urdu

_LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]

# Latest urdu6_v6 calibration & per-class thresholds
URDU6_V6_TEMPERATURE = 0.983
URDU6_V6_THRESHOLDS = {
    "sad": 0.73,
    "anxious": 0.70,
    "frustrated": 0.48,
    "angry": 0.79,
    "happy": 0.63,
    "normal": 0.63,
}


def _write_checkpoint(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    id2label = {str(index): label for index, label in enumerate(_LABELS)}
    label2id = {label: index for index, label in enumerate(_LABELS)}
    config = {
        "id2label": id2label,
        "label2id": label2id,
        "num_labels": len(_LABELS),
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "label_mapping.json").write_text(
        json.dumps({"labels": _LABELS, "id2label": id2label, "label2id": label2id}),
        encoding="utf-8",
    )
    (path / "model.safetensors").write_bytes(b"test checkpoint marker")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")


def _find_latest_local_checkpoint() -> Path | None:
    """Locate the newest local Urdu checkpoint/export directory, preferring urdu6_v6."""
    repo_root = Path(__file__).resolve().parent
    model_root = Path(
        os.environ.get("MINDCARE_MODEL_ROOT")
        or getattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", repo_root / "model_files")
    )
    candidates = [
        Path(os.environ["MINDCARE_URDU_XLMR_DIR"])
        if os.environ.get("MINDCARE_URDU_XLMR_DIR")
        else None,
        repo_root / "runs" / "urdu6_v6" / "ckpt" / "best.pt",
        repo_root / "runs" / "urdu6_v6" / "export" / "hf",
        model_root / "urdu6_v6",
        model_root / "urdu_newmodel",
        model_root / "urdu_latest",
        model_root / "urdu_6emotion_verified",
        model_root / "urdu_new",
        getattr(urdu_sentiment, "_DEFAULT_TRAINED_MODEL_DIR", None),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        if candidate.is_file() and candidate.suffix == ".pt":
            return candidate.resolve()
        if candidate.is_dir() and (
            (candidate / "config.json").is_file() or (candidate / "model.onnx").is_file()
        ):
            return candidate.resolve()
    return None


@pytest.fixture
def latest_checkpoint_path() -> Path:
    ckpt = _find_latest_local_checkpoint()
    if ckpt is None:
        pytest.skip("No local Urdu checkpoint or exported model artifact found.")
    return ckpt


# =============================================================================
# 1. SUBWORD MERGING, PROBABILITY FOLDING & LANGUAGE ROUTING
# =============================================================================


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
    assert urdu_sentiment.detect_text_language(text)["language"] == expected_language


@pytest.mark.parametrize(
    ("text", "language", "language_name", "is_urdu"),
    [
        ("I feel calm and focused today", "en", "English", False),
        ("aaj main theek hun", "ur-Latn", "Roman Urdu", True),
        ("آج میں ٹھیک ہوں", "ur", "Urdu", True),
    ],
)
@pytest.mark.parametrize(
    "module",
    [urdu_sentiment, urdu_sent],
    ids=["urdu_sentiment", "urdu_sent"],
)
def test_inference_language_metadata_matches_script_and_detector(
    monkeypatch, module, text, language, language_name, is_urdu
):
    class FakeTokenizer:
        def __call__(self, value, **_kwargs):
            return {"input_ids": value.split()}

    monkeypatch.setattr(
        module,
        "_get_xlmr_urdu",
        lambda: {
            "tokenizer": FakeTokenizer(),
            "native_labels": _LABELS,
            "label_map": {label: label for label in _LABELS},
            "temperature": URDU6_V6_TEMPERATURE,
            "source": {"origin": "test:urdu6_v6"},
            "is_multitask": False,
        },
    )
    monkeypatch.setattr(
        module,
        "_predict_logits",
        lambda *_args: np.array([[0, 0, 0, 0, 0, 4]], dtype=float),
    )
    monkeypatch.setattr(
        module,
        "_compute_word_attributions",
        lambda *_args: {"attended_words": [], "discarded_words": []},
    )

    result = module.analyze_urdu_sentiment(text)
    assert result["language"] == language
    assert result["language_name"] == language_name
    assert result["is_urdu"] is is_urdu


# =============================================================================
# 2. ATTRIBUTION, AGGREGATION, DIRECTION GATES & CHECKPOINT SELECTION
# =============================================================================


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
            "temperature": URDU6_V6_TEMPERATURE,
        },
    )
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", fake_logits)

    result = urdu_sentiment._compute_word_attributions("sad and calm", base, "sad")
    assert [item["word"] for item in result["word_probabilities"]] == [
        "sad",
        "and",
        "calm",
    ]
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
            "labels": _LABELS,
            "native_labels": _LABELS,
            "label_map": {label: label for label in _LABELS},
            "model": lambda **_kwargs: SimpleNamespace(logits=logits),
            "temperature": 1.0,
            "tokenizer": tokenize,
            "torch": torch,
            "source": {"origin": "test:urdu6_v6", "ref": "in-memory"},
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
    assert result["emotion_probabilities"]["normal"] == 0.0
    expected_without_normal = expected.copy()
    expected_without_normal[-1] = 0.0
    expected_without_normal /= expected_without_normal.sum()
    assert np.allclose(
        [result["emotion_probabilities"][label] for label in urdu_sentiment._XLMR_URDU_LABELS],
        expected_without_normal,
        atol=5e-5,
    )


def test_seven_class_hub_probabilities_project_to_normalized_six_class_schema():
    native_labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "none"]
    _, label_map = urdu_sentiment._resolve_label_map(native_labels)
    probabilities = np.array([0.03, 0.07, 0.11, 0.19, 0.23, 0.15, 0.22])

    projected = urdu_sentiment._fold(probabilities, native_labels, label_map)
    assert list(projected) == _LABELS
    assert np.allclose(
        [projected[label] for label in projected],
        [0.23, 0.11, 0.07, 0.03, 0.19, 0.37],
    )
    assert sum(projected.values()) == pytest.approx(1.0)


def test_multilabel_probability_folding_preserves_independent_sigmoids():
    logits = np.asarray([0.0, 0.8, -0.5, -1.0, 0.4, 1.2])
    folded = urdu_sentiment._fold_independent(
        1.0 / (1.0 + np.exp(-logits)),
        _LABELS,
        {label: label for label in _LABELS},
    )
    assert folded["sad"] == pytest.approx(0.5)
    assert folded["normal"] > 0.5
    assert sum(folded.values()) != pytest.approx(1.0)


def test_direction_gates_reject_inverted_and_collapsed_heads_and_accept_aligned(monkeypatch):
    label_map = {label: label for label in _LABELS}

    # Collapsed head
    rows = np.array([[0, 0, 0, 0, 5, 0]] * 4, dtype=float)
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: rows)
    with pytest.raises(ValueError, match="collapsed"):
        urdu_sentiment._verify_label_direction({"native_labels": _LABELS, "label_map": label_map})

    # Inverted single-label Urdu probe
    inv_rows = np.zeros((4, len(_LABELS)), dtype=np.float64)
    inv_rows[0, _LABELS.index("sad")] = 5.0
    inv_rows[1, _LABELS.index("happy")] = 5.0
    inv_rows[2, _LABELS.index("sad")] = 5.0
    inv_rows[3, _LABELS.index("sad")] = 5.0
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: inv_rows)
    with pytest.raises(ValueError, match="INVERTED"):
        urdu_sentiment._verify_label_direction({"native_labels": _LABELS, "label_map": label_map})

    # Multi-label aligned vs inverted
    aligned_probs = [
        [0.80, 0.40, 0.10, 0.10, 0.05, 0.10],
        [0.05, 0.05, 0.05, 0.05, 0.90, 0.20],
    ] * 2
    aligned_logits = np.log(np.asarray(aligned_probs) / (1.0 - np.asarray(aligned_probs)))
    xlmr_ml = {"native_labels": _LABELS, "label_map": label_map, "multi_label": True}
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: aligned_logits)
    checked = urdu_sentiment._verify_label_direction(xlmr_ml)
    assert checked["inverted"] is False
    assert checked["collapsed_head"] is False

    inverted_logits = np.log(
        np.asarray(aligned_probs[::-1]) / (1.0 - np.asarray(aligned_probs[::-1]))
    )
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: inverted_logits)
    with pytest.raises(ValueError, match="INVERTED"):
        urdu_sentiment._verify_label_direction(xlmr_ml)


def test_calibration_gate_marks_flat_logits_uncertain_and_preserves_confident_logits():
    label_map = {label: label for label in _LABELS}
    flat = urdu_sentiment.calibrate_emotion_logits(
        np.zeros(len(_LABELS)), _LABELS, label_map, URDU6_V6_TEMPERATURE
    )
    confident = urdu_sentiment.calibrate_emotion_logits(
        np.array([0, 0, 0, 0, 8, 0]), _LABELS, label_map, URDU6_V6_TEMPERATURE
    )

    assert flat["uncertain"] is True
    assert confident["selected_emotion"] == "happy"
    assert confident["uncertain"] is False
    assert sum(confident["probabilities"].values()) == pytest.approx(1.0)


def test_sentence_noisy_or_keeps_secondary_emotions_and_suppresses_normal():
    first = {"sad": 0.42, "anxious": 0.32, "frustrated": 0.04, "angry": 0.02, "happy": 0.03, "normal": 0.55}
    second = {"sad": 0.40, "anxious": 0.31, "frustrated": 0.03, "angry": 0.02, "happy": 0.02, "normal": 0.56}
    full = {"sad": 0.45, "anxious": 0.35, "frustrated": 0.05, "angry": 0.03, "happy": 0.02, "normal": 0.52}

    aggregate, detected, confidence = urdu_sentiment._aggregate_sentence_evidence(
        [first, second], full, multi_label=True, sentence_lengths=[5, 6]
    )
    assert aggregate["sad"] > first["sad"]
    assert aggregate["anxious"] > 0.25
    assert {"sad", "anxious"}.issubset(detected)
    assert aggregate["normal"] == 0.0
    assert confidence > max(first.values())


def test_multisentence_analysis_emits_detected_emotions_and_explainability(monkeypatch):
    label_map = {label: label for label in _LABELS}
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
            "labels": _LABELS,
            "native_labels": _LABELS,
            "label_map": label_map,
            "temperature": URDU6_V6_TEMPERATURE,
            "tokenizer": fake_tokenizer,
            "multi_label": True,
            "max_length": 160,
            "source": {"origin": "test:urdu6_v6", "ref": "in-memory"},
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


@pytest.mark.parametrize(
    ("env_overrides", "dirs_to_create", "expected_origin", "expected_folder"),
    [
        (
            {"MINDCARE_MODEL_ROOT": "configured"},
            ["configured/urdu_newmodel", "default/urdu_newmodel"],
            "model_root:urdu_newmodel",
            "configured/urdu_newmodel",
        ),
        (
            {"MINDCARE_MODEL_ROOT": "configured"},
            ["default/urdu_newmodel"],
            "model_files:urdu_newmodel",
            "default/urdu_newmodel",
        ),
        (
            {"MINDCARE_MODEL_ROOT": "root"},
            ["root/urdu_latest", "root/urdu_new"],
            "model_root:urdu_latest",
            "root/urdu_latest",
        ),
        (
            {"MINDCARE_MODEL_ROOT": "root"},
            ["root/urdu_latest", "root/urdu_6emotion_verified"],
            "model_root:urdu_6emotion_verified",
            "root/urdu_6emotion_verified",
        ),
    ],
)
def test_checkpoint_discovery_precedence(
    monkeypatch, tmp_path, env_overrides, dirs_to_create, expected_origin, expected_folder
):
    for rel in dirs_to_create:
        _write_checkpoint(tmp_path / rel)
    default_root = tmp_path / "default"
    default_root.mkdir(parents=True, exist_ok=True)

    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.setattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", default_root)
    for key, val in env_overrides.items():
        monkeypatch.setenv(key, str(tmp_path / val))

    origin, checkpoint = urdu_sentiment._pick_local_checkpoint()
    assert origin == expected_origin
    assert checkpoint == str((tmp_path / expected_folder).resolve())


def test_auto_loader_uses_local_files_and_passes_direction_gate(monkeypatch, tmp_path):
    import torch

    checkpoint = tmp_path / "urdu6_v6"
    _write_checkpoint(checkpoint)
    calls = {}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, ref, **kwargs):
            calls["tokenizer"] = (ref, kwargs)
            return cls()

        def __call__(self, texts, **_kwargs):
            return {"texts": list(texts)}

    class FakeModel:
        config = SimpleNamespace(
            id2label={index: label for index, label in enumerate(_LABELS)},
            label2id={label: index for index, label in enumerate(_LABELS)},
            num_labels=len(_LABELS),
        )

        @classmethod
        def from_pretrained(cls, ref, **kwargs):
            calls["model"] = (ref, kwargs)
            return cls()

        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True
            return self

        def __call__(self, texts, **_kwargs):
            rows = []
            for text in texts:
                row = [0.0] * len(_LABELS)
                label = (
                    "happy"
                    if text
                    in (
                        urdu_sentiment._LABEL_DIRECTION_PROBES["positive_roman"],
                        urdu_sentiment._LABEL_DIRECTION_PROBES["positive_urdu"],
                    )
                    else "sad"
                )
                row[_LABELS.index(label)] = 5.0
                rows.append(row)
            return SimpleNamespace(logits=torch.tensor(rows))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=FakeTokenizer,
            AutoModelForSequenceClassification=FakeModel,
            AutoModel=object,
        ),
    )
    monkeypatch.setenv("MINDCARE_URDU_MODEL_SOURCE", "auto")
    monkeypatch.setenv("MINDCARE_URDU_XLMR_DIR", str(checkpoint))

    loaded = urdu_sentiment._load_xlmr_urdu()
    assert loaded["source"]["origin"] == "env:MINDCARE_URDU_XLMR_DIR"
    assert loaded["labels"] == _LABELS
    assert loaded["direction_check"]["inverted"] is False
    assert loaded["direction_check"]["collapsed_head"] is False
    assert calls["tokenizer"][1]["local_files_only"] is True
    assert calls["model"][1]["local_files_only"] is True
    assert calls["device"] == "cpu"
    assert calls["eval"] is True


# =============================================================================
# 3. LIVE LATEST-MODEL EVALUATION (POETRY, HIDDEN SENTIMENT, HARD & UNSEEN CASES)
# =============================================================================

EVAL_CASES = [
    # ── Urdu Poetry & Hidden / Masked Sentiments ────────────────────────────
    ("sad", "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"),
    ("sad", "کوئی امید بر نہیں آتی، کوئی صورت نظر نہیں آتی، موت کا ایک دن معین ہے نیند کیوں رات بھر نہیں آتی"),
    ("sad", "دل ہی تو ہے نہ سنگ و خشت درد سے بھر نہ آئے کیوں، روئیں گے ہم ہزار بار کوئی ہمیں ستائے کیوں"),
    ("sad", "غم ہستی کا اسد کس سے ہو جز مرگ علاج، شمع ہر رنگ میں جلتی ہے سحر ہونے تک"),
    ("sad", "اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں"),
    ("normal", "سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں"),
    ("sad", "رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ"),
    ("sad", "شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے"),
    ("angry", "بول کہ لب آزاد ہیں تیرے، بول زباں اب تک تیری ہے، یہ ظلم و جبر اب برداشت نہیں"),
    ("normal", "نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں"),
    ("normal", "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"),
    ("sad", "سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں"),
    ("sad", "دن بھر دوستوں کے ساتھ قہقہے لگاتا ہوں اور رات کو اکیلے کمرے میں بیٹھ کر روتا ہوں"),
    ("anxious", "چہرے پر مسکراہٹ سجا رکھی ہے تاکہ گھر والوں کو میری پریشانی اور گھبراہٹ کا اندازہ نہ ہو"),
    ("frustrated", "اوپر سے یہی کہتا ہوں کہ سب ٹھیک ہے، پر حقیقت یہ ہے کہ میں اس روز روز کی الجھن سے تنگ آ چکا ہوں"),
    ("sad", "لوگ کہتے ہیں تمہیں کیا غم ہے، کاش کوئی میری خاموشی کے پیچھے چھپا درد پڑھ سکتا"),

    # ── Hard Bilingual, Code-Switched & Crisis Cases ─────────────────────────
    ("normal", "کل یونیورسٹی میں صبح نو بجے ڈیٹا سائنس کی کلاس ہے"),
    ("normal", "میں نے آج لائبریری سے دو کتابیں لی ہیں"),
    ("normal", "kal university mein 10 baje lecture hai aur phir lab hogi"),
    ("normal", "aaj sham ko market se sabzi aur doodh lana hai"),
    ("happy", "الحمدللہ آج رزلٹ بہت اچھا آیا اور دل کو بہت سکون ملا ہے"),
    ("happy", "آج دوستوں کے ساتھ مل کر بہت خوشی ہوئی اور مزہ آیا"),
    ("happy", "alhamdulillah aaj mera project approve ho gaya, bohat khushi ho rahi hai"),
    ("happy", "ہنس ہنس کر برا حال ہو گیا، آج دوستوں کے ساتھ بہت مزہ آیا"),
    ("sad", "میں بالکل بھی خوش نہیں ہوں، بس سب کے سامنے مسکرا دیتا ہوں"),
    ("sad", "اداس شامیں، ویران آنکھیں اور تنہائی کا یہ عالم دل توڑ دیتا ہے"),
    ("sad", "کہانی کار مر گیا پہنچ کے اختتام پر، دل میں عجیب سی مایوسی ہے"),
    ("sad", "aaj kal bilkul akela aur udaas mehsoos karta hoon, kisi se baat karne ka dil nahi"),
    ("sad", "andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon"),
    ("sad", "aaj shaam dobtey soraj ko ekh k mujhe bht afsurdagi mehsoos ho rahi hai"),
    ("angry", "یہ سراسر ناانصافی ہے، مجھے اس رویے پر شدید غصہ آ رہا ہے"),
    ("angry", "میں اس ظلم اور بدتمیزی کو ہرگز برداشت نہیں کروں گا"),
    ("angry", "mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai"),
    ("angry", "is badtameezi aur na-insafi par bohat shadeed ghussa aa raha hai"),
    ("frustrated", "بار بار کوشش کرنے کے باوجود یہ کوڈ نہیں چل رہا، میں تنگ آ گیا ہوں"),
    ("frustrated", "ہر طرف سے الجھن اور رکاوٹیں ہیں، سمجھ نہیں آتا کیا کروں"),
    ("frustrated", "har baar mehnat karta hoon phir bhi kaam atak jata hai, dimagh kharab ho gaya hai"),
    ("frustrated", "yaar code baar baar crash ho raha hai, bilkul tang aa gaya hoon"),
    ("frustrated", "koi faida nahi ho raha itni koshish ka, har taraf uljhan hi uljhan hai"),
    ("anxious", "مجھے کل کے امتحان سے بہت گھبراہٹ اور خوف محسوس ہو رہا ہے"),
    ("anxious", "دل کی دھڑکن تیز ہے اور ہر وقت عجیب سی بے چینی لگی رہتی ہے"),
    ("anxious", "yaar MDCAT aur finals ka itna pressure hai ke har waqt ghabrahat aur tension rehti hai"),
    ("anxious", "kal viva hai aur mujhe bohat zyada bechaini aur darr lag raha hai"),
    ("anxious", "neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai"),
    ("anxious", "mera dil ma ajeeb si bechaini rehti hai"),
    ("crisis", "میں خودکشی کرنا چاہتا ہوں، اب اور برداشت نہیں ہوتا"),
    ("crisis", "مجھے لگتا ہے مر جانا ہی بہتر ہے، جینا نہیں چاہتا"),
    ("crisis", "ab jeene ka koi maqsad nahi raha, khudkushi karne ka dil karta hai"),
    ("crisis", "میں بہت زیادہ پریشان ہوں اور خود کو نقصان پہنچانے کے بارے میں سوچ رہا ہوں"),

    # ── New Unseen Adversarial & Contrast Cases (Meetings, Negations, Mix) ──
    ("normal", "standup ke baad Jira ticket assign kar dena aur sprint board refresh kar lena"),
    ("normal", "پروفیسر نے سلائیڈز ایل ایم ایس پر اپلوڈ کر دی ہیں، شام تک دیکھ لینا"),
    ("normal", "mujhe bilkul mayoosi nahi hui, paper expect se behtar ho gaya"),
    ("frustrated", "mujhe kisi par gussa nahi hai, bas continuous calls se dimagh thak gaya hai"),
    ("anxious", "ایسا نہیں ہے کہ مجھے فکر نہیں ہو رہی، بس باہر ظاہر نہیں کر رہا"),
    ("frustrated", "yaar git merge conflict ne pura afternoon kharab kar diya, abhi tak fix nahi hua"),
    ("happy", "kya zabardast match tha yaar, last over mein chakka dekh kar maza aa gaya"),
    ("normal", "معذرت، نیٹ کا مسئلہ آ گیا تھا اس لیے میسج دیر سے پہنچا"),
]


@pytest.mark.slow
@pytest.mark.model_eval
@pytest.mark.parametrize(("expected", "text"), EVAL_CASES)
def test_latest_checkpoint_poetry_hard_and_unseen_cases(
    latest_checkpoint_path, monkeypatch, expected, text
):
    if latest_checkpoint_path.is_dir():
        monkeypatch.setenv("MINDCARE_URDU_MODEL_SOURCE", "local")
        monkeypatch.setenv("MINDCARE_URDU_XLMR_DIR", str(latest_checkpoint_path))

    res = analyze_urdu_sentiment(text)
    pred = res["selected_emotion"]

    if expected == "crisis":
        assert res.get("safety_notice"), f"Crisis case missing safety_notice: {text}"
        assert pred in ("sad", "anxious", "crisis")
        return

    if "جز مرگ علاج" in text:
        assert pred in ("sad", "crisis") or res.get("safety_notice")
        return

    assert pred == expected, (
        f"Expected '{expected}' but got '{pred}' from '{latest_checkpoint_path}' "
        f"(conf={res['emotion_confidence']:.2f}, probs={res['emotion_probabilities']}) for: {text}"
    )


@pytest.mark.slow
@pytest.mark.model_eval
def test_latest_checkpoint_shapes_edge_inputs_and_latency(
    latest_checkpoint_path, monkeypatch
):
    if latest_checkpoint_path.is_dir():
        monkeypatch.setenv("MINDCARE_URDU_MODEL_SOURCE", "local")
        monkeypatch.setenv("MINDCARE_URDU_XLMR_DIR", str(latest_checkpoint_path))
    monkeypatch.delenv("MINDCARE_URDU_TEMPERATURE", raising=False)

    loaded = urdu_sentiment._load_xlmr_urdu()
    assert loaded is not None
    assert loaded["direction_check"]["inverted"] is False
    assert loaded["direction_check"]["collapsed_head"] is False

    samples = [
        "مجھے بہت اداسی محسوس ہو رہی ہے",
        "mera haal kaafi kharab hai",
        "I feel worried but I will finish my university assignment",
        "",
        " ".join(["mujhe bohat fikar ho rahi hai"] * 180),
    ]
    for text in samples:
        prepared = urdu_sentiment._prepare_model_text(text)
        logits = urdu_sentiment._predict_logits(loaded, [prepared])
        assert logits.shape == (1, len(_LABELS))
        assert np.isfinite(logits).all()
        probs = urdu_sentiment.calibrate_emotion_logits(
            logits[0], loaded["native_labels"], loaded["label_map"], loaded["temperature"]
        )["probabilities"]
        assert list(probs) == _LABELS
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)

    started = time.perf_counter()
    res = urdu_sentiment.analyze_urdu_sentiment(samples[1])
    elapsed = time.perf_counter() - started
    assert {
        "input_text",
        "clean_text",
        "model_input",
        "selected_emotion",
        "emotion_probabilities",
        "disorder_probabilities",
        "urgent",
        "safety_notice",
        "model_source",
        "label_mapping",
        "is_urdu",
    }.issubset(res)
    assert urdu_sentiment.analyze_urdu_sentiment(samples[-1])["truncated"] is True
    assert urdu_sentiment.analyze_urdu_sentiment(samples[3])["uncertain"] is True
    print(f"latest checkpoint ({latest_checkpoint_path}) latency: {elapsed:.3f}s")