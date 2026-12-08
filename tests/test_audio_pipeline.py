from __future__ import annotations

import numpy as np

from modules.audio_emotion import predictor
from modules.audio_emotion.config import TARGET_SAMPLE_RATE
from modules.audio_emotion.preprocessing import assess_quality


def test_audio_quality_gate_rejects_silence_and_noise_but_accepts_voiced_clip(generated_audio_files):
    voiced = predictor.load_audio_from_path(str(generated_audio_files["voiced"]))[0]
    silent = predictor.load_audio_from_path(str(generated_audio_files["silent"]))[0]
    noisy = predictor.load_audio_from_path(str(generated_audio_files["noise"]))[0]

    assert assess_quality(voiced).is_acceptable
    assert not assess_quality(silent).is_acceptable
    assert not assess_quality(noisy).is_acceptable


def test_silent_wav_is_skipped_without_a_fabricated_emotion(generated_audio_files):
    result = predictor.predict_bytes(
        generated_audio_files["silent"].read_bytes(),
        filename_hint="silent.wav",
        language="english",
    )

    assert result["status"] == "skipped"
    assert result.get("emotion") is None
    assert "clinical_indicators" in result
    assert "not a mental-health diagnosis" in result["disclaimer"].lower()


def test_predict_accepts_a_dynamic_wav_path_and_preserves_contract(
    dynamic_audio_path, monkeypatch
):
    received = {}

    def fake_predict_waveform(samples, sample_rate, language):
        received.update(
            samples=samples,
            sample_rate=sample_rate,
            language=language,
        )
        return {
            "status": "success",
            "emotion": "neutral",
            "clinical_indicators": {"vocal_monotony": 0.2},
            "disclaimer": "Descriptive voice indicators only; not a diagnosis.",
        }

    monkeypatch.setattr(predictor, "predict_waveform", fake_predict_waveform)
    result = predictor.predict(str(dynamic_audio_path), language="english")

    assert result["status"] == "success"
    assert received["sample_rate"] == TARGET_SAMPLE_RATE
    assert received["samples"].ndim == 1
    assert received["language"] == "english"
    assert result["duration_seconds"] > 0
    assert "not a diagnosis" in result["disclaimer"].lower()


def test_quiet_audio_path_remains_decodable(generated_audio_files):
    samples, sample_rate, duration = predictor.load_audio_from_path(
        str(generated_audio_files["quiet"])
    )

    assert sample_rate == TARGET_SAMPLE_RATE
    assert samples.dtype == np.float32
    assert duration == 2.0
    assert 0.0 < float(np.max(np.abs(samples))) < 0.1
