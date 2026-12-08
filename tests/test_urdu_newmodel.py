import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from modules.text import urdu_sent, urdu_sentiment


_LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]


def _write_checkpoint(path):
    path.mkdir(parents=True)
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


def test_model_root_local_checkpoint_is_selected_before_default(monkeypatch, tmp_path):
    configured = tmp_path / "configured"
    default = tmp_path / "model_files"
    configured.mkdir()
    default.mkdir()
    configured_checkpoint = configured / "urdu_newmodel"
    default_checkpoint = default / "urdu_newmodel"
    _write_checkpoint(configured_checkpoint)
    _write_checkpoint(default_checkpoint)

    monkeypatch.setenv("MINDCARE_MODEL_ROOT", str(configured))
    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.setattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", default)

    origin, checkpoint = urdu_sentiment._pick_local_checkpoint()

    assert origin == "model_root:urdu_newmodel"
    assert checkpoint == str(configured_checkpoint.resolve())


def test_default_urdu_newmodel_is_used_when_configured_root_has_no_checkpoint(
    monkeypatch, tmp_path
):
    configured = tmp_path / "configured"
    default = tmp_path / "model_files"
    configured.mkdir()
    default.mkdir()
    default_checkpoint = default / "urdu_newmodel"
    _write_checkpoint(default_checkpoint)

    monkeypatch.setenv("MINDCARE_MODEL_ROOT", str(configured))
    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.setattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", default)

    origin, checkpoint = urdu_sentiment._pick_local_checkpoint()

    assert origin == "model_files:urdu_newmodel"
    assert checkpoint == str(default_checkpoint.resolve())


def test_model_root_latest_is_selected_before_previous_fallback(monkeypatch, tmp_path):
    root = tmp_path / "model_files"
    latest = root / "urdu_latest"
    previous = root / "urdu_new"
    _write_checkpoint(latest)
    _write_checkpoint(previous)

    monkeypatch.setenv("MINDCARE_MODEL_ROOT", str(root))
    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.setattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", root)

    origin, checkpoint = urdu_sentiment._pick_local_checkpoint()

    assert origin == "model_root:urdu_latest"
    assert checkpoint == str(latest.resolve())


def test_trained_multilabel_checkpoint_is_preferred_when_present(monkeypatch, tmp_path):
    root = tmp_path / "model_files"
    latest = root / "urdu_latest"
    trained = root / "urdu_6emotion_verified"
    _write_checkpoint(latest)
    _write_checkpoint(trained)

    monkeypatch.setenv("MINDCARE_MODEL_ROOT", str(root))
    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.setattr(urdu_sentiment, "_DEFAULT_MODEL_ROOT", root)

    origin, checkpoint = urdu_sentiment._pick_local_checkpoint()

    assert origin == "model_root:urdu_6emotion_verified"
    assert checkpoint == str((root / "urdu_6emotion_verified").resolve())


def test_auto_loader_uses_local_files_and_passes_direction_gate(monkeypatch, tmp_path):
    import torch

    checkpoint = tmp_path / "urdu_newmodel"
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
                label = "happy" if text in (
                    urdu_sentiment._LABEL_DIRECTION_PROBES["positive_roman"],
                    urdu_sentiment._LABEL_DIRECTION_PROBES["positive_urdu"],
                ) else "sad"
                row[_LABELS.index(label)] = 5.0
                rows.append(row)
            return SimpleNamespace(logits=torch.tensor(rows))

    monkeypatch.setitem(
        __import__("sys").modules,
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
    assert calls["tokenizer"][0] == str(checkpoint)
    assert calls["model"][0] == str(checkpoint)
    assert calls["tokenizer"][1]["local_files_only"] is True
    assert calls["model"][1]["local_files_only"] is True
    assert calls["device"] == "cpu"
    assert calls["eval"] is True


def test_direction_gate_rejects_collapsed_probe_outputs(monkeypatch):
    labels = list(_LABELS)
    rows = np.array([[0, 0, 0, 0, 5, 0]] * 4, dtype=float)
    monkeypatch.setattr(urdu_sentiment, "_predict_logits", lambda *_args: rows)

    with pytest.raises(ValueError, match="collapsed"):
        urdu_sentiment._verify_label_direction(
            {
                "native_labels": labels,
                "label_map": {label: label for label in labels},
            }
        )


def test_direction_gate_rejects_inverted_probe_outputs(monkeypatch):
    labels = list(_LABELS)

    def inverted_logits(_model, texts):
        rows = []
        for text in texts:
            label = (
                "happy"
                if text in (
                    urdu_sentiment._LABEL_DIRECTION_PROBES["distress_roman"],
                    urdu_sentiment._LABEL_DIRECTION_PROBES["distress_urdu"],
                )
                else "sad"
            )
            row = np.zeros(len(labels), dtype=float)
            row[labels.index(label)] = 5.0
            rows.append(row)
        return np.asarray(rows)

    monkeypatch.setattr(urdu_sentiment, "_predict_logits", inverted_logits)

    with pytest.raises(ValueError, match="INVERTED"):
        urdu_sentiment._verify_label_direction(
            {
                "native_labels": labels,
                "label_map": {label: label for label in labels},
            }
        )


def test_calibration_gate_marks_flat_logits_uncertain_and_preserves_confident_logits():
    label_map = {label: label for label in _LABELS}
    flat = urdu_sentiment.calibrate_emotion_logits(
        np.zeros(len(_LABELS)), _LABELS, label_map, 1.0
    )
    confident = urdu_sentiment.calibrate_emotion_logits(
        np.array([0, 0, 0, 0, 8, 0]), _LABELS, label_map, 1.0
    )

    assert flat["uncertain"] is True
    assert confident["selected_emotion"] == "happy"
    assert confident["uncertain"] is False
    assert sum(confident["probabilities"].values()) == pytest.approx(1.0)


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
def test_inference_language_metadata_matches_script_and_existing_detector(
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
            "temperature": 1.0,
            "source": {"origin": "test"},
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


@pytest.mark.skipif(
    not (
        (urdu_sentiment._DEFAULT_MODEL_ROOT / "urdu_newmodel" / "config.json").is_file()
        or (urdu_sentiment._DEFAULT_MODEL_ROOT / "urdu_new" / "config.json").is_file()
        or (urdu_sentiment._DEFAULT_MODEL_ROOT / "urdu_latest" / "config.json").is_file()
        or (
            urdu_sentiment._DEFAULT_TRAINED_MODEL_DIR / "config.json"
        ).is_file()
    ),
    reason="Local Urdu checkpoint is not present.",
)
def test_real_local_checkpoint_probes_and_inference_shapes(monkeypatch):
    monkeypatch.setenv("MINDCARE_URDU_MODEL_SOURCE", "auto")
    monkeypatch.setenv("MINDCARE_MODEL_ROOT", str(urdu_sentiment._DEFAULT_MODEL_ROOT))
    monkeypatch.delenv("MINDCARE_URDU_XLMR_DIR", raising=False)
    monkeypatch.delenv("MINDCARE_URDU_TEMPERATURE", raising=False)

    loaded = urdu_sentiment._load_xlmr_urdu()
    assert loaded is not None
    assert loaded["source"]["origin"] in {
        "model_root:urdu_newmodel",
        "model_root:urdu_new",
        "model_root:urdu_latest",
        "model_root:urdu_6emotion_verified",
        "repo:urdu_6emotion_verified",
        "env:MINDCARE_URDU_XLMR_DIR",
    }
    assert loaded["model"].training is False
    assert loaded["direction_check"]["inverted"] is False
    assert loaded["direction_check"]["collapsed_head"] is False

    samples = [
        "مجھے بہت اداسی محسوس ہو رہی ہے",
        "mera haal kaafi kharab hai",
        "I feel worried but I will finish my university assignment",
        "",
        " ".join(["mujhe bohat fikar ho rahi hai"] * 180),
    ]
    output_keys = {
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
    }
    for text in samples:
        prepared = urdu_sentiment._prepare_model_text(text)
        logits = urdu_sentiment._predict_logits(loaded, [prepared])
        assert logits.shape == (1, len(_LABELS))
        assert np.isfinite(logits).all()
        probabilities = urdu_sentiment.calibrate_emotion_logits(
            logits[0], loaded["native_labels"], loaded["label_map"], loaded["temperature"]
        )["probabilities"]
        assert list(probabilities) == _LABELS
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)

    started = time.perf_counter()
    result = urdu_sentiment.analyze_urdu_sentiment(samples[1])
    elapsed = time.perf_counter() - started
    assert output_keys.issubset(result)
    assert result["model_source"]["ref"] == loaded["source"]["ref"]
    assert list(result["emotion_probabilities"]) == _LABELS
    assert sum(result["emotion_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert urdu_sentiment.analyze_urdu_sentiment(samples[-1])["truncated"] is True
    assert urdu_sentiment.analyze_urdu_sentiment(samples[3])["uncertain"] is True
    print(f"local checkpoint end-to-end single-input inference: {elapsed:.3f}s")
