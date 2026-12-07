"""
tests/test_emotion_modules.py — Phase 5 tests for modules/image_emotion and modules/audio_emotion.

OFFLINE SELF-TESTS (no model weights, no network):      python tests/test_emotion_modules.py --selftest
URDU RECORDING, full debug output:                      python tests/test_emotion_modules.py --audio clip_urdu.wav
5 IMAGES -> emotion + confidence:                       python tests/test_emotion_modules.py --images a.jpg b.jpg c.jpg d.jpg e.jpg
ACCURACY vs labels (csv: path,label ; labels in angry|disgust|fear|happy|neutral|sad|surprise):
                                                        python tests/test_emotion_modules.py --image-labels labels.csv
AUDIO ACCURACY (csv: path,label ; happy|neutral|sad|angry):  --audio-labels audio_labels.csv
Run from the project root (the folder that contains modules/). Also works with pytest (test_* functions).
"""
import argparse
import csv
import io
import os
import sys
import traceback

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

# ══════════════════════════════════════════════════════════════════════════════
# OFFLINE self-tests
# ══════════════════════════════════════════════════════════════════════════════
def test_label_remap_follows_checkpoint_order():
    from modules.image_emotion.config import EMOTION_LABELS, build_label_remap
    # FER2013-CSV order: a checkpoint trained this way would turn 'happy' faces into 'sad' without a remap
    fer_csv = {0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}
    remap = build_label_remap(fer_csv)
    assert [EMOTION_LABELS[c] for c in remap] == ["anger", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    assert remap[4] == EMOTION_LABELS.index("sad") and remap[6] == EMOTION_LABELS.index("neutral")


def test_label_remap_rejects_generic_names():
    from modules.image_emotion.config import LabelMismatchError, build_label_remap
    try:
        build_label_remap({i: f"LABEL_{i}" for i in range(7)})
    except LabelMismatchError:
        pass
    else:
        raise AssertionError("generic LABEL_n names must be refused")
    assert build_label_remap({i: f"LABEL_{i}" for i in range(7)},
                             "angry,disgust,fear,happy,neutral,sad,surprise") == list(range(7))


def test_training_class_to_idx_uses_checkpoint_head():
    from modules.image_emotion.config import build_class_to_idx
    c2i = build_class_to_idx({0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"})
    assert c2i["happiness"] == 3 and c2i["sadness"] == 4 and c2i["neutral"] == 6 and c2i["anger"] == 0


def test_padded_crop_matches_training_padding():
    from modules.image_emotion.detector import FaceBox, crop_face_padded
    img = np.zeros((400, 400, 3), np.uint8)
    crop = crop_face_padded(img, FaceBox(100, 100, 100, 100, 0.9), 0.15)
    assert crop.shape[:2] == (130, 130), crop.shape            # 100 + 15% each side
    assert crop_face_padded(img, FaceBox(0, 0, 50, 50, 0.9), 0.15).shape[:2] == (58, 58)   # clamped at the border


def test_image_pipeline_with_fake_detector_and_classifier(monkeypatch):
    import modules.image_emotion.model as M
    import modules.image_emotion.predictor as P
    from modules.image_emotion.config import EMOTION_LABELS
    from modules.image_emotion.detector import FaceBox
    rng = np.random.RandomState(0)
    img = rng.randint(60, 200, (300, 300, 3)).astype(np.uint8)            # textured: passes blur/brightness gate

    class FakeDet:
        def detect(self, im): return [FaceBox(80, 80, 140, 140, 0.9)]
        def backend_name(self): return "fake"
    monkeypatch.setattr(P, "_get_detector", lambda: FakeDet())
    probs = {l: (0.9 if l == "happy" else 0.1 / 6) for l in EMOTION_LABELS}
    monkeypatch.setattr(
        M, "classify_faces_batch",
        lambda crops: [{"emotion": "happy", "confidence": 0.9, "probabilities": probs, "top3": []}
                       for _ in crops],
    )
    out = P._predict_from_bgr(img)
    expected = P.calibrate_probabilities(probs)
    assert out["face_detected"] and out["emotion"] == "happy", out
    assert out["confidence"] == pytest.approx(round(expected["happy"], 4))
    assert out["probabilities"] == pytest.approx(expected)
    assert set(out["probabilities"]) == set(EMOTION_LABELS)


def test_tracked_frame_moves_unsupported_anger_to_neutral(monkeypatch):
    import modules.image_emotion.model as M
    import modules.image_emotion.predictor as P
    from modules.image_emotion.config import EMOTION_LABELS
    from modules.image_emotion.detector import FaceBox

    box = FaceBox(80, 80, 140, 140, 0.9)
    probs = {label: (0.9 if label == "anger" else 0.02 if label == "neutral" else 0.08 / 5)
             for label in EMOTION_LABELS}

    class FakeDetector:
        def detect(self, image):
            return [box]

    class FakeTracker:
        def update(self, boxes, timestamp):
            return {1: box}

    monkeypatch.setattr(P, "_get_detector", lambda: FakeDetector())
    monkeypatch.setattr(M, "classify_faces_batch", lambda crops: [
        {"emotion": "anger", "confidence": 0.9, "probabilities": probs, "top3": []}
        for _ in crops
    ])
    monkeypatch.setattr(P, "_pose_for", lambda image, face_box: {})
    monkeypatch.setattr(P, "_au_for", lambda image, face_box: {
        "available": True,
        "calibrated": True,
        "aus": {"AU04": 0.0, "AU05": 0.0, "AU07": 0.0, "AU23": 0.0},
    })
    monkeypatch.setattr(P, "_apply_au_reliability", lambda au_data, face_box, pose_data: au_data)
    monkeypatch.setattr(P, "_refine_surprise_vs_sad", lambda probabilities, au_data: probabilities)
    monkeypatch.setattr(P, "_resolve_au_ambiguity", lambda probabilities, au_data: probabilities)

    frame = np.random.RandomState(0).randint(60, 200, (300, 300, 3)).astype(np.uint8)
    result = P.predict_frame(frame, tracker=FakeTracker())

    assert result["probabilities"]["neutral"] > result["probabilities"]["anger"]


def test_image_low_emotion_confidence_keeps_landmark_indicators(monkeypatch):
    import modules.image_emotion.model as M
    import modules.image_emotion.predictor as P
    from modules.image_emotion.config import EMOTION_LABELS
    from modules.image_emotion.detector import FaceBox

    class FakeDet:
        def detect(self, image):
            return [FaceBox(80, 80, 140, 140, 0.9)]

        def backend_name(self):
            return "fake"

    uniform = {label: 1.0 / len(EMOTION_LABELS) for label in EMOTION_LABELS}
    monkeypatch.setattr(P, "_get_detector", lambda: FakeDet())
    monkeypatch.setattr(P, "_pose_for", lambda image, box: {"head_pitch_deg": 30.0})
    monkeypatch.setattr(P, "_au_for", lambda image, box: {
        "available": True,
        "aus": {"AU04": 0.9, "AU06": 0.1, "AU07": 0.8, "AU12": 0.1, "AU15": 0.6},
        "summary": {"mean_intensity": 0.4},
    })
    monkeypatch.setattr(
        M, "classify_faces_batch",
        lambda crops: [{"emotion": "neutral", "confidence": 0.1,
                        "probabilities": uniform, "top3": []} for _ in crops],
    )

    image = np.random.RandomState(1).randint(60, 200, (300, 300, 3)).astype(np.uint8)
    result = P._predict_from_bgr(image)
    assert result["emotion"] is None
    assert result["clinical_indicators"]["upper_face_tension"] > 0.0
    assert result["clinical_indicators"]["pose_grounded"]


def test_image_geometric_au_proxies_normalize_smile_and_open_mouth():
    from modules.image_emotion.au_detector import _compute_geometric_proxies

    points = {
        33: (20, 40), 263: (120, 40),
        107: (58, 12), 336: (82, 12),
        70: (48, 16), 300: (92, 16),
        159: (58, 42), 386: (82, 42),
        158: (48, 42), 385: (92, 42),
        61: (45, 70), 291: (95, 70),
        13: (70, 78), 14: (70, 88),
    }

    proxies = _compute_geometric_proxies(points)
    assert all(0.0 <= proxies[name] <= 1.0 for name in (
        "AU01", "AU02", "AU04", "AU06", "AU12", "AU15", "AU25",
    ))
    assert proxies["AU12"] > 0.5 and proxies["AU06"] == proxies["AU12"]
    assert proxies["AU25"] > 0.0


def test_image_empty_pyfeat_aus_fall_back_to_geometry(monkeypatch):
    import modules.image_emotion.au_detector as AU
    names = AU._PYFEAT_AU_NAMES

    class EmptyAuTable:
        columns = names
        iloc = [{name: None for name in names}]

        def __len__(self):
            return 1

    class FakeDetector:
        def detect(self, path):
            return EmptyAuTable()

    monkeypatch.setattr(AU, "_detector", FakeDetector())
    monkeypatch.setattr(AU, "ensure_loaded", lambda: True)
    points = {
        33: (20, 40), 263: (120, 40),
        107: (58, 12), 336: (82, 12),
        70: (48, 16), 300: (92, 16),
        159: (58, 42), 386: (82, 42),
        158: (48, 42), 385: (92, 42),
        61: (45, 70), 291: (95, 70),
        13: (70, 78), 14: (70, 88),
    }
    monkeypatch.setattr(
        AU,
        "_mesh_points",
        lambda image: (points, [0, 0, image.shape[1], image.shape[0]]),
    )

    result = AU.detect_au(np.zeros((64, 64, 3), dtype=np.uint8))
    assert result["source"] == "mediapipe_face_mesh"
    assert result["calibrated"] is False
    assert result["geometric_proxies"]["AU12"] > 0.5
    assert result["aus"]["AU12"] is None


def test_image_offline_without_landmarks_does_not_fabricate_aus(monkeypatch):
    import modules.image_emotion.au_detector as AU

    monkeypatch.setattr(AU, "ensure_loaded", lambda: False)
    monkeypatch.setattr(AU, "_mesh_points", lambda image: None)

    result = AU.detect_au(
        np.zeros((64, 64, 3), dtype=np.uint8), face_hint=(10, 20, 64, 64)
    )
    assert result["source"] == "none"
    assert result["available"] is False
    assert all(value is None for value in result["aus"].values())


def test_image_visual_indicators_consume_geometric_aus_and_downward_pitch():
    from modules.image_emotion.clinical_metrics import compute_visual_clinical_indicators

    indicators = compute_visual_clinical_indicators(
        {"neutral": 0.7, "sad": 0.1, "text_distress": 0.8},
        {
            "available": True,
            "source": "mediapipe_face_mesh",
            "calibrated": False,
            "geometric_proxies": {"AU04": 0.8, "AU06": 0.7, "AU12": 0.7, "AU15": 0.2},
        },
        {"head_pitch_deg": 30.0},
    )
    assert not indicators["au_grounded"] and indicators["pose_grounded"]
    assert indicators["psychomotor_slumping"] > 0.0
    assert indicators["upper_face_tension"] > 0.0
    assert indicators["masked_affect"] is None


def test_image_classifier_does_not_relabel_without_calibrated_aus(monkeypatch):
    import modules.image_emotion.model as M

    monkeypatch.setattr(M, "get_model_and_processor", lambda: None)
    monkeypatch.setattr(M, "preprocess_crop", lambda crop: None)
    monkeypatch.setattr(M, "USE_TTA_FLIP", False)
    monkeypatch.setattr(
        M, "_forward",
        lambda pils: (None, None, np.array([[0.05, 0.05, 0.05, 0.30, 0.05, 0.10, 0.40]]), None),
    )
    monkeypatch.setattr(M, "_to_canonical", lambda probs: probs.copy())

    result = M.classify_faces_batch([np.zeros((64, 64, 3), dtype=np.uint8)])[0]
    assert result["emotion"] == "surprise"
    assert result["probabilities"]["happy"] == 0.30
    assert result["probabilities"]["surprise"] == 0.40


def test_image_surprise_transfer_includes_top_two_but_excludes_shock_brows():
    from modules.image_emotion.model import _transfer_surprise_to_happy
    from modules.image_emotion.config import EMOTION_LABELS

    row = np.array([0.05, 0.05, 0.05, 0.40, 0.05, 0.10, 0.30])
    _transfer_surprise_to_happy(
        row, {"AU01": 0.35, "AU02": 0.35, "AU12": 0.8, "AU25": 0.8}
    )
    assert np.isclose(row[EMOTION_LABELS.index("happy")], 0.58)
    assert np.isclose(row[EMOTION_LABELS.index("surprise")], 0.12)

    shock_row = np.array([0.05, 0.05, 0.05, 0.30, 0.05, 0.10, 0.40])
    original = shock_row.copy()
    _transfer_surprise_to_happy(
        shock_row, {"AU01": 0.9, "AU02": 0.9, "AU12": 0.8, "AU25": 0.8}
    )
    assert np.array_equal(shock_row, original)


def _wav_bytes(sr, ch, seconds=3.0, amp=0.3, f=180.0):
    import soundfile as sf
    t = np.arange(int(sr * seconds)) / sr
    y = amp * np.sin(2 * np.pi * f * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    y = np.stack([y] * ch, axis=1) if ch > 1 else y
    b = io.BytesIO()
    sf.write(b, y.astype(np.float32), sr, format="WAV")
    return b.getvalue()


def test_audio_stereo_44k_becomes_mono_16k_and_fixed_mfcc():
    from modules.audio_emotion.preprocessing import decode_audio_bytes, extract_mfcc_fixed, prepare_waveform, fixed_n_frames
    wave, meta = decode_audio_bytes(_wav_bytes(44100, 2), "mic.wav")
    assert meta["orig_sample_rate"] == 44100 and meta["orig_channels"] == 2
    assert wave.ndim == 1 and abs(len(wave) / 16000 - 3.0) < 0.05          # mono, 16 kHz
    prep = prepare_waveform(wave)
    assert extract_mfcc_fixed(prep.proc).shape == (40, fixed_n_frames())    # (n_mfcc, 94) for 3 s


def test_quiet_microphone_is_normalised_not_rejected():
    from modules.audio_emotion.preprocessing import decode_audio_bytes, prepare_waveform
    wave, _ = decode_audio_bytes(_wav_bytes(16000, 1, amp=0.01), "quiet.wav")      # ~ -43 dBFS laptop mic
    prep = prepare_waveform(wave)
    assert prep.quality.is_acceptable and prep.gain_db > 10, (prep.quality, prep.gain_db)


def test_silent_clip_is_reported_skipped_never_fake_neutral():
    from modules.audio_emotion.predictor import predict_bytes
    res = predict_bytes(_wav_bytes(16000, 1, amp=0.0005), "silence.wav", language="urdu")
    assert res["status"] == "skipped" and res["emotion"] is None, res
    assert set(res["clinical_indicators"]) == {
        "vocal_monotony", "psychomotor_speech_retardation", "vocal_strain_arousal",
        "articulatory_rigidity", "psychomotor_retardation", "evidence",
    }


def test_noise_only_audio_fails_voiced_speech_quality_gate():
    from modules.audio_emotion.preprocessing import assess_quality

    noise = np.random.default_rng(42).normal(0.0, 0.08, 3 * 16000).astype(np.float32)
    quality = assess_quality(noise)

    assert not quality.is_acceptable
    assert "voiced speech" in quality.quality_label
    assert quality.voiced_speech_sec < 0.25


def test_low_confidence_asr_text_is_excluded_from_emotion_fusion(monkeypatch):
    import modules.audio_emotion.urdu as U

    class FakeAsr:
        def transcribe(self, waveform, sr):
            return {
                "available": True,
                "text": "منفی جذباتی متن",
                "asr_confidence": 0.2,
                "low_confidence": True,
            }

    fusion_text = {}
    monkeypatch.setattr(U, "get_asr", lambda: FakeAsr())
    monkeypatch.setattr(U, "extract_prosody", lambda *args, **kwargs: (None, {}, "fake"))
    monkeypatch.setattr(
        U,
        "fuse_emotion",
        lambda probabilities, text, **kwargs: fusion_text.setdefault("text", text) or {},
    )

    result = U.enrich_audio_result(
        np.ones(16000, dtype=np.float32),
        16000,
        existing={"probabilities": {"neutral": 0.7, "happy": 0.3}},
    )

    assert result["captured_text"] == "منفی جذباتی متن"
    assert result["semantic_text"] == ""
    assert result["semantic_fusion_excluded"] is True
    assert fusion_text["text"] == ""


def test_audio_clinical_indicators_use_existing_features():
    from modules.audio_emotion.predictor import compute_audio_clinical_indicators

    features = {
        "waveform_tone_analysis": {
            "pitch_std_hz": 2.0,
            "dynamic_range_db": 3.0,
            "pause_ratio": 0.8,
        },
        "probabilities": {"neutral": 0.9, "sad": 0.2, "angry": 0.7},
        "prosody_features": {
            "speech_rate_wps": 0.5,
            "pause_mean_sec": 1.5,
            "f0_jitter": 0.08,
            "f0_slope_hz_s": 90.0,
            **{f"mfcc{i}_std": 2.0 for i in range(13)},
        },
    }
    indicators = compute_audio_clinical_indicators(features)
    assert indicators["vocal_monotony"] == 0.96
    assert indicators["psychomotor_speech_retardation"] > 0.8
    assert indicators["vocal_strain_arousal"] == 0.6414
    assert indicators["articulatory_rigidity"] == 1.0
    assert indicators["evidence"]
    assert all(0.0 <= indicators[key] <= 1.0 for key in (
        "vocal_monotony", "psychomotor_speech_retardation",
        "vocal_strain_arousal", "articulatory_rigidity",
    ))


def test_happy_pitch_slope_does_not_saturate_vocal_strain():
    from modules.audio_emotion.predictor import compute_audio_clinical_indicators

    indicators = compute_audio_clinical_indicators({
        "probabilities": {"happy": 0.95, "anxious": 0.0, "angry": 0.0},
        "prosody_features": {"f0_jitter": 0.0, "f0_slope_hz_s": 350.0},
    })

    assert indicators["vocal_strain_arousal"] == 0.2


def test_audio_prediction_errors_include_zeroed_clinical_indicators():
    from modules.audio_emotion.predictor import predict

    result = predict("missing-audio-file.wav")
    assert result["status"] == "failed"
    assert result["clinical_indicators"]["evidence"] == []
    assert all(result["clinical_indicators"][key] == 0.0 for key in (
        "vocal_monotony", "psychomotor_speech_retardation",
        "vocal_strain_arousal", "articulatory_rigidity",
    ))


def test_openai_whisper_fallback_disables_grad_and_clears_cuda(monkeypatch):
    import sys
    import types
    import torch
    from modules.audio_emotion.urdu_asr import UrduASR

    grad_states = []
    cache_clears = []

    class FakeModel:
        device = "cpu"

        def detect_language(self, mel):
            grad_states.append(torch.is_grad_enabled())
            return None, {"ur": 1.0}

        def transcribe(self, audio, **kwargs):
            grad_states.append(torch.is_grad_enabled())
            return {"segments": []}

    class FakeMel:
        def to(self, device):
            return self

    whisper = types.ModuleType("whisper")
    whisper.pad_or_trim = lambda wave: wave
    whisper.log_mel_spectrogram = lambda wave: FakeMel()
    monkeypatch.setitem(sys.modules, "whisper", whisper)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_clears.append(True))

    engine = UrduASR()
    engine._tried = True
    engine.backend = "openai-whisper"
    engine.device = "cuda"
    engine.model = FakeModel()
    assert engine.detect_language(np.zeros(16000, dtype=np.float32)) == {"ur": 1.0}
    assert engine._decode(np.zeros(16000, dtype=np.float32), vad=False)["chars"] == 0
    assert grad_states == [False, False]
    assert len(cache_clears) == 2


def test_urdu_checkpoint_loads_or_reports_unavailable():
    from modules.audio_emotion import model as AM
    from modules.audio_emotion.config import DISABLE_MINDCARE_SER, URDU_SER_LOCAL_DIR, URDU_SER_MINDCARE_DIR

    if not DISABLE_MINDCARE_SER and AM.mindcare_ser_present():
        assert AM.get_model("ur")
        status = AM.model_status("ur")["urdu"]
        assert status["source"] == f"urdu_ser_mindcare:{URDU_SER_MINDCARE_DIR}"
        assert status["labels"] == ["sad", "anxious", "angry", "happy", "neutral", "surprise"]
        return

    checkpoint_path = os.path.join(URDU_SER_LOCAL_DIR, "checkpoint_best.pt")
    if os.path.isfile(checkpoint_path):
        assert AM.get_model("ur")
        status = AM.model_status("ur")["urdu"]
        assert status["source"].endswith("checkpoint_best.pt")
        assert status["labels"] == ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
        return
    if AM.get_model("urdu"):
        return                                                              # a real Urdu model is installed: nothing to assert
    res = AM.classify_waveform(np.random.randn(16000 * 2).astype(np.float32) * 0.1, language="urdu")
    assert res["status"] == "language_not_supported" and "dominant_emotion" not in res


def test_urdu_text_sentiment_uses_only_temperature_scaled_model_probabilities(monkeypatch):
    from types import SimpleNamespace
    import torch
    import modules.text.urdu_sentiment as US

    class FakeTokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": torch.tensor([[1]])}

    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    class FakeModel:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)

    monkeypatch.setattr(US, "_get_xlmr_urdu", lambda: {
        "tokenizer": FakeTokenizer(),
        "model": FakeModel(),
        "temperature": 1.0,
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
        "torch": torch,
        "source": {"origin": "test", "ref": "in-memory"},
    })

    result = US.analyze_urdu_sentiment("sukoon nahi")
    expected = torch.softmax(logits, dim=-1)[0].numpy()
    assert result["selected_emotion"] == "sad"
    assert result["explainability"]["confidence_trace"]["rule_probs"] is None
    assert np.allclose(
        [result["emotion_probabilities"][label] for label in US._XLMR_URDU_LABELS],
        expected,
        atol=5e-5,
    )
    assert result["urdu_model_used"] == "xlm-roberta-urdu"
    assert abs(sum(result["emotion_probabilities"].values()) - 1.0) < 0.001


def test_urdu_crisis_safety_check_does_not_replace_model_probabilities(monkeypatch):
    from types import SimpleNamespace
    import modules.text.urdu_sentiment as US
    import torch

    logits = torch.tensor([[0.0, 3.0, 0.0, 0.0, 0.0, 0.0]])

    class FakeTokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": torch.tensor([[1]])}

    class FakeModel:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)

    monkeypatch.setattr(US, "_get_xlmr_urdu", lambda: {
        "tokenizer": FakeTokenizer(),
        "model": FakeModel(),
        "temperature": 1.0,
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
        "torch": torch,
        "source": {"origin": "test", "ref": "in-memory"},
    })
    result = US.analyze_urdu_sentiment("khudkushi")
    assert result["urgent"]
    assert result["selected_emotion"] == "anxious"
    assert result["urdu_model_used"] == "xlm-roberta-urdu"


def test_non_english_prediction_falls_back_to_cached_english_or_acoustics(monkeypatch):
    from modules.audio_emotion import predictor as AP

    calls = []

    def classify(_waveform, language, tone_waveform=None):
        calls.append(language)
        if language == "urdu":
            return {"status": "language_not_supported"}
        return {"status": "ok", "backend_used": "waveform_tone_acoustic_dsp"}

    monkeypatch.setattr(AP, "_get_cached_model", lambda language: False)
    monkeypatch.setattr(AP, "_classify_with_urdu_probe", lambda tone_waveform: None)
    monkeypatch.setattr(AP, "classify_waveform", classify)

    result = AP._classify_with_cached_fallback(np.zeros(16000, dtype=np.float32), "urdu",
                                               np.zeros(16000, dtype=np.float32))
    assert calls == ["urdu", "english"]
    assert result["status"] == "ok" and result["backend_used"] == "waveform_tone_acoustic_dsp"


def test_urdu_probe_is_checked_before_existing_models(monkeypatch):
    from modules.audio_emotion import predictor as AP

    probe_result = {"status": "ok", "backend_used": "wav2vec2_urdu_probe"}
    calls = []
    monkeypatch.setattr(AP, "mindcare_ser_ready", lambda: False)
    monkeypatch.setattr(AP, "_classify_with_urdu_probe",
                        lambda tone_waveform: calls.append("probe") or probe_result)
    monkeypatch.setattr(AP, "classify_waveform",
                        lambda *args, **kwargs: calls.append("legacy") or {"status": "unexpected"})

    result = AP._classify_with_cached_fallback(
        np.zeros(16000, dtype=np.float32), "ur", np.zeros(16000, dtype=np.float32)
    )

    assert result is probe_result and calls == ["probe"]


def test_urdu_probe_probability_map_has_zeroes_for_missing_labels():
    from modules.audio_emotion.predictor import _map_urdu_probe_probabilities

    probabilities = _map_urdu_probe_probabilities(["angry", "sad"], [0.75, 0.25], 1.0)

    assert probabilities == {"angry": 0.75, "happy": 0.0, "neutral": 0.0, "sad": 0.25}


def test_urdu_probe_training_excludes_manifest_test_wavs(tmp_path):
    from modules.audio_emotion.train_urdu_ser import collect_training_files, read_test_paths

    dataset = tmp_path / "UrduSER"
    angry = dataset / "Angry"
    happy = dataset / "Happy"
    other = dataset / "Boredom"
    angry.mkdir(parents=True)
    happy.mkdir()
    other.mkdir()
    train_file = angry / "1_0_1_01.wav"
    test_file = angry / "1_0_1_02.wav"
    ignored_file = other / "1_0_8_01.wav"
    for path in (train_file, test_file, ignored_file, happy / "1_0_5_01.wav"):
        path.touch()
    manifest = tmp_path / "test.csv"
    manifest.write_text(f"id,input\n1,{test_file}\n", encoding="utf-8")

    test_paths = read_test_paths(manifest, tmp_path)
    records, excluded = collect_training_files(dataset, test_paths)

    assert excluded == 1
    assert {path for path, _ in records} == {train_file, happy / "1_0_5_01.wav"}
    assert {label for _, label in records} == {"angry", "happy"}


def test_audio_harness_normalizes_ur_language_code(monkeypatch):
    from types import ModuleType
    from eval import harness

    calls = []
    predictor = ModuleType("modules.audio_emotion.predictor")

    def fake_predict(path, language=None):
        calls.append((path, language))
        return {"status": "success", "emotion": "neutral", "probabilities": {"neutral": 1.0}}

    predictor.predict = fake_predict
    monkeypatch.setitem(sys.modules, "modules.audio_emotion.predictor", predictor)
    result = harness._adapter_audio({"input": "clip.wav", "language": "ur"}, ["neutral"])

    assert calls == [("clip.wav", "urdu")]
    assert result == {"pred": "neutral", "probs": {"neutral": 1.0}}


def test_urdu_text_cleanup():
    from modules.audio_emotion.urdu_asr import postprocess_urdu_text
    t, _ = postprocess_urdu_text("میں بہت پریشان ہوں, مجھے نیند نہی آتی  . نہیں نہیں نہیں نہیں نہیں")
    assert "،" in t and "نہیں" in t and "نہی " not in t + " " and t.endswith("۔"), t
    assert t.count("نہیں") <= 4, t                                          # repetition loop collapsed


def test_urdu_grammar_mental_state():
    from modules.audio_emotion.urdu_linguistic import analyze_urdu_linguistic_state as A
    cases = [
        ("میں بہت اداس ہوں اور مجھے لگتا ہے کہ کوئی امید نہیں ہے۔ میں ہمیشہ اکیلا رہتا ہوں اور کوئی نہیں سمجھتا۔", {"sad"}),
        ("مجھے بہت گھبراہٹ ہو رہی ہے اور ڈر لگتا ہے کہ کل کیا ہوگا۔ دل کی دھڑکن تیز ہے اور میں بہت پریشان ہوں۔", {"anxious"}),
        ("مجھے بہت غصہ آ رہا ہے، یہ ناانصافی ہے اور میں برداشت نہیں کر سکتا۔", {"angry", "frustrated"}),
        ("آج میں بہت خوش ہوں، سب کچھ اچھا چل رہا ہے اور الحمدللہ بہت سکون ہے۔", {"happy"}),
        ("کل میں بازار گیا تھا اور کچھ سامان خریدا۔", {"normal"}),
        ("میں خودکشی کرنا چاہتا ہوں", {"crisis"}),
    ]
    for text, expected in cases:
        r = A(text)
        assert r["mental_state"]["label"] in expected, (text, r["mental_state"], r["indicators"])
    neg = A("میں خوش نہیں ہوں")                                              # negated positive must NOT read as happy
    assert neg["mental_state"]["label"] != "happy", neg["mental_state"]


def _run_selftests() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}\n{traceback.format_exc()}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


# ══════════════════════════════════════════════════════════════════════════════
# Integration helpers (need models / real files)
# ══════════════════════════════════════════════════════════════════════════════
def _permutation_diagnosis(conf, labels):
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return
    r, c = linear_sum_assignment(-conf)
    wrong = [(labels[i], labels[j]) for i, j in zip(r, c) if i != j and conf[i, j] > 0]
    if wrong:
        print("\nLABEL-ORDER DIAGNOSIS: the best one-to-one matching is NOT the identity. Pairs (true -> mostly predicted):")
        for t, p in wrong:
            print(f"   {t:9s} -> {p}")
        print("   If most classes look permuted, the checkpoint's index order differs from its config.json: set "
              "MINDCARE_FACE_LABEL_ORDER to the TRUE training order, or retrain with train_ensemble.py (label-safe).")


def run_images(paths):
    from modules.image_emotion.predictor import predict
    for p in paths:
        r = predict(p, debug=False)
        top = r.get("top3") or []
        print(f"{os.path.basename(p):28s} faces={r.get('num_faces')} emotion={r.get('emotion')} "
              f"conf={r.get('confidence'):.3f} top3={top} {('| ' + r['reason']) if r.get('reason') else ''}")


def run_image_accuracy(csv_path):
    from modules.image_emotion.config import EMOTION_LABELS
    from modules.image_emotion.predictor import predict
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    conf = np.zeros((len(EMOTION_LABELS),) * 2)
    ok = n = skipped = 0
    for row in rows:
        t = row["label"].strip().lower()
        if t not in EMOTION_LABELS:
            print(f"skip {row['path']}: unknown label '{t}'")
            continue
        r = predict(row["path"])
        if not r.get("emotion"):
            skipped += 1
            continue
        conf[EMOTION_LABELS.index(t), EMOTION_LABELS.index(r["emotion"])] += 1
        ok += int(r["emotion"] == t)
        n += 1
    print(f"\nIMAGE ACCURACY: {ok}/{n} = {ok / max(n, 1):.1%}   (skipped/no prediction: {skipped})")
    print("confusion (rows=true, cols=pred):", EMOTION_LABELS)
    print(conf.astype(int))
    _permutation_diagnosis(conf, EMOTION_LABELS)


def run_audio(path, language=None):
    from modules.audio_emotion.predictor import debug_predict_audio
    return debug_predict_audio(path, language=language)


def run_audio_accuracy(csv_path, language=None):
    from modules.audio_emotion.model import TARGET_4_CLASSES
    from modules.audio_emotion.predictor import predict
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    conf = np.zeros((4, 4))
    ok = n = 0
    for row in rows:
        r = predict(row["path"], language=language)
        t = row["label"].strip().lower()
        if r.get("status") != "success" or t not in TARGET_4_CLASSES:
            print(f"{os.path.basename(row['path'])}: {r.get('status')} {r.get('reason') or ''}")
            continue
        conf[TARGET_4_CLASSES.index(t), TARGET_4_CLASSES.index(r["emotion"])] += 1
        ok += int(r["emotion"] == t)
        n += 1
    print(f"\nAUDIO ACCURACY: {ok}/{n} = {ok / max(n, 1):.1%}\nconfusion:", TARGET_4_CLASSES)
    print(conf.astype(int))
    _permutation_diagnosis(conf, TARGET_4_CLASSES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audio")
    ap.add_argument("--language", default=None, help="force urdu|english (skips detection)")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--image-labels")
    ap.add_argument("--audio-labels")
    a = ap.parse_args()
    if a.selftest or not any([a.audio, a.images, a.image_labels, a.audio_labels]):
        sys.exit(1 if _run_selftests() else 0)
    if a.audio:
        run_audio(a.audio, a.language)
    if a.images:
        run_images(a.images)
    if a.image_labels:
        run_image_accuracy(a.image_labels)
    if a.audio_labels:
        run_audio_accuracy(a.audio_labels, a.language)
