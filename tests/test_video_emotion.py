import io
import sys
from types import SimpleNamespace

import inference
from api.media_routes import media_bp
from flask import Flask
import modules.audio_emotion.predictor as audio_predictor
import modules.image_emotion.predictor as image_predictor
import modules.video_emotion as video_emotion
from modules.video_emotion import compute_av_similarity_if_valid
import numpy as np
import pytest


def test_similarity_is_unavailable_without_valid_visual_frames():
    vision = {
        "frames_checked": 0,
        "probabilities": {"neutral": 1.0},
    }

    assert compute_av_similarity_if_valid(vision, {"neutral": 1.0}) is None


def test_similarity_is_unavailable_without_audio_evidence():
    vision = {
        "frames_checked": 1,
        "probabilities": {"neutral": 1.0},
    }

    assert compute_av_similarity_if_valid(vision, {}) is None


def test_similarity_is_unavailable_for_invalid_distributions():
    assert compute_av_similarity_if_valid(
        {"frames_checked": 1, "probabilities": {"neutral": 1.0}},
        {"happy": float("nan")},
    ) is None


def test_similarity_is_computed_for_valid_modalities():
    vision = {
        "frames_checked": 1,
        "probabilities": {"happy": 1.0},
    }

    result = compute_av_similarity_if_valid(vision, {"happy": 1.0})

    assert result is not None
    assert result["cross_modal_congruence"] == 1.0


def test_similarity_is_gated_by_explicit_visual_reliability():
    vision = {
        "frames_checked": 2,
        "visual_reliability": 0.0,
        "probabilities": {"happy": 1.0},
    }

    assert compute_av_similarity_if_valid(vision, {"happy": 1.0}) is None


def test_keyframe_aggregation_requires_accepted_quality_and_weights_detection_confidence(monkeypatch):
    predictions = iter([
        {
            "face_detected": True,
            "emotion": "happy",
            "probabilities": {"happy": 1.0},
            "faces": [{
                "detector_confidence": 0.8,
                "quality": {"is_acceptable": True},
            }],
        },
        {
            "face_detected": True,
            "emotion": "angry",
            "probabilities": {"angry": 1.0},
            "faces": [{
                "detector_confidence": 1.0,
                "quality": {"is_acceptable": False},
            }],
        },
    ])
    monkeypatch.setattr(
        image_predictor,
        "predict_image_emotion",
        lambda frame: next(predictions),
    )

    result = video_emotion._evaluate_keyframes([None, None])

    assert result["frames_checked"] == 1
    assert result["visual_reliability"] == pytest.approx(0.8)
    assert result["dominant"] == "happy"


def test_analyze_text_exposes_legacy_probabilities_key(monkeypatch):
    trace = {"emotion_probabilities": {"happy": 0.9}}
    monkeypatch.setattr(inference, "predict_pipeline", lambda text: trace)

    result = inference.analyze_text("clear semantic input")

    assert result["probabilities"]["happy"] == 1.0
    assert set(result["probabilities"]) == {"sad", "anxious", "angry", "happy", "neutral", "surprise"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("text", ["میں بہت اداس ہوں", "main khush nahi hun"])
def test_analyze_text_uses_mbert_without_lexicon_boosting(monkeypatch, text):
    import modules.audio_emotion.semantic_fusion as semantic_fusion
    from modules.text import urdu_sentiment

    probabilities = {
        "sad": 0.55,
        "anxious": 0.15,
        "frustrated": 0.1,
        "angry": 0.05,
        "happy": 0.1,
        "normal": 0.05,
    }
    monkeypatch.setattr(
        semantic_fusion,
        "text_emotion_six",
        lambda *_args: pytest.fail("dictionary emotion fallback must not run"),
    )
    monkeypatch.setattr(
        urdu_sentiment,
        "analyze_urdu_sentiment",
        lambda _text: {
            "emotion_probabilities": probabilities,
            "urdu_model_used": "mbert-six-emotion",
        },
    )

    result = inference.analyze_text(text)

    assert result["probabilities"]["sad"] == probabilities["sad"]
    assert result["probabilities"]["angry"] == pytest.approx(
        probabilities["angry"] + probabilities["frustrated"]
    )
    assert result["probabilities"]["neutral"] == probabilities["normal"]
    assert result["text_source"] == "mbert-six-emotion"


def test_semantic_text_can_override_acoustic_happiness():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic

    result = fuse_semantic_acoustic(
        {"happy": 0.8, "neutral": 0.2},
        text="یہ ایک سنجیدہ بیان ہے",
        text_trace={
            "language_supported": True,
            "emotion_probabilities": {"angry": 0.9, "neutral": 0.1},
        },
    )

    assert result["weights"]["semantic"] > result["weights"]["acoustic"]
    assert result["probabilities"]["happy"] < result["probabilities"]["angry"]


def test_standalone_blending_uses_semantics_first_and_audio_fallback(monkeypatch):
    import runpy
    from pathlib import Path
    from modules.audio_emotion import urdu_asr

    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "backend" / "image_audio-combine.py"))
    blend = runner["semantic_first_audio_blend"]
    pipeline_globals = runner["run_video_pipeline"].__globals__

    probabilities, w_text, w_audio = blend(
        {"happy": 0.8, "neutral": 0.2},
        {"angry": 0.9, "neutral": 0.1},
        "This is a serious warning.",
    )

    assert w_text > w_audio
    assert probabilities["angry"] > probabilities["happy"]
    _, w_text, w_audio = blend({"happy": 0.7, "neutral": 0.3}, None, "")
    assert (w_text, w_audio) == (0.0, 1.0)

    class FakeAsr:
        def transcribe(self, wave):
            return {"text": "یہ ایک سنجیدہ بیان ہے"}

        def translate_to_english(self, wave):
            return {"text": "This is a serious warning."}

    class FakeAudioEngine:
        def predict(self, wave):
            return {"probabilities": {"happy": 0.8, "neutral": 0.2}, "prosody_normalized": {}}

    monkeypatch.setitem(pipeline_globals, "separate_video_channels", lambda path, num_keyframes: (
        np.ones(16000, dtype=np.float32), [], 1.0
    ))
    monkeypatch.setitem(pipeline_globals, "UrduAudioEmotionEngine", FakeAudioEngine)
    monkeypatch.setitem(pipeline_globals, "evaluate_visual_keyframes", lambda frames: {
        "dominant": None, "confidence": 0.0, "probabilities": {}, "frames_checked": 0,
    })
    monkeypatch.setattr(urdu_asr, "get_urdu_asr", lambda: FakeAsr())
    monkeypatch.setattr(inference, "analyze_text", lambda text: {
        "probabilities": {"angry": 0.9, "neutral": 0.1},
    })
    result = runner["run_video_pipeline"]("unused.mp4")

    assert result["transcript_en_translation"] == "This is a serious warning."
    assert result["weights_applied"]["w_text"] > 0
    assert result["audio_semantic_blended"]["angry"] > result["audio_semantic_blended"]["happy"]
    assert result["audio_visual_similarity"] is None


def test_visual_compatibility_wrapper_accepts_opencv_bgr(monkeypatch):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(
        image_predictor,
        "_predict_from_bgr",
        lambda frame, debug=False: {"face_detected": True, "emotion": "happy"},
    )

    assert image_predictor.predict_image_emotion(image)["emotion"] == "happy"
    with pytest.raises(image_predictor.ImageValidationError):
        image_predictor.predict_image_emotion(image.astype(np.float32))


def test_haar_cascade_loading_skips_missing_opencv_classifier(monkeypatch, caplog):
    from modules import exercise_verifier

    monkeypatch.setattr(exercise_verifier.cv2, "CascadeClassifier", None, raising=False)

    assert exercise_verifier._load_cascade("missing.xml") is None
    assert "CascadeClassifier or cascade data is unavailable" in caplog.text


def test_vision_warmup_skips_missing_opencv_classifier(monkeypatch, caplog):
    monkeypatch.setattr(inference, "_cv2", lambda: SimpleNamespace())
    monkeypatch.setattr(inference, "_MeshBackend", lambda _max_faces: SimpleNamespace(kind="test"))
    monkeypatch.setattr(inference, "_MPDetBackend", lambda _threshold: SimpleNamespace(kind="test"))
    detector = inference.EnsembleFaceDetector()

    detector._ensure()

    assert detector._ready
    assert "haar" in detector.errors
    assert "CascadeClassifier or cascade data is missing" in caplog.text


def test_default_text_artifacts_use_six_class_model_without_legacy_files(monkeypatch):
    from modules.text import urdu_sentiment

    labels = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
    model = {"model": object(), "native_labels": labels, "source": {"ref": "local-checkpoint"}}
    monkeypatch.setattr(inference, "_STATE", None)
    monkeypatch.setattr(urdu_sentiment, "_get_xlmr_urdu", lambda: model)

    state = inference.load_artifacts()

    assert state["emotions"] == labels
    assert state["disorders"] == []
    assert state["folder"] == "local-checkpoint"


def test_predict_pipeline_uses_ordered_mbert_probabilities_without_legacy_loader(monkeypatch):
    from modules.text import urdu_sentiment

    labels = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
    monkeypatch.setattr(
        urdu_sentiment,
        "analyze_urdu_sentiment",
        lambda _text: {
            "emotion_probabilities": {label: index / 15 for index, label in enumerate(reversed(labels), 1)},
            "urdu_model_used": "mbert-six-emotion",
        },
    )
    monkeypatch.setattr(inference, "load_artifacts", lambda: pytest.fail("legacy loader must not run"))

    result = inference.predict_pipeline("aaj main theek hun")

    assert list(result["emotion_probabilities"]) == labels
    assert result["probabilities"] == result["emotion_probabilities"]
    assert result["text_source"] == "mbert-six-emotion"


def test_inference_and_audio_share_one_urdu_asr_singleton():
    from modules.audio_emotion.urdu_asr import get_urdu_asr

    assert inference.get_asr() is get_urdu_asr()


def test_cpu_whisper_uses_bounded_thread_configuration(monkeypatch):
    from modules.audio_emotion import urdu_asr

    calls = []

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=FakeWhisperModel),
    )
    engine = urdu_asr.UrduASR(size="small")

    assert engine.available()
    assert engine.available()
    assert len(calls) == 1
    assert calls[0][1]["device"] == "cpu"
    assert calls[0][1]["compute_type"] == "int8"
    assert calls[0][1]["cpu_threads"] == 2
    assert calls[0][1]["num_workers"] == 1


def test_face_detector_reports_missing_haar_cascades(monkeypatch):
    from modules.image_emotion import detector

    class EmptyCascade:
        def empty(self):
            return True

    face_detector = detector.FaceDetector()
    monkeypatch.setattr(face_detector, "_try_load_mediapipe", lambda: False)
    monkeypatch.setattr(detector.cv2, "CascadeClassifier", lambda path: EmptyCascade())

    assert face_detector.detect(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    assert face_detector.backend_name() == "unavailable"
    assert face_detector.unavailable_reason


def test_video_analysis_uses_translation_and_gates_similarity(monkeypatch):
    import modules.audio_emotion.predictor as audio_predictor

    class FakeAsr:
        def transcribe(self, wave, sample_rate):
            return {"available": True, "text": "یہ ایک سنجیدہ بیان ہے"}

        def translate_to_english(self, wave, sample_rate):
            return {"available": True, "text": "This is a serious warning."}

    monkeypatch.setattr(video_emotion, "_extract_keyframes", lambda path, num_keyframes: ([np.zeros((4, 4, 3), dtype=np.uint8)], 1.0))
    monkeypatch.setattr(video_emotion, "_load_audio", lambda path, audio_path: (np.ones(16000, dtype=np.float32), 16000, None))
    monkeypatch.setattr(image_predictor, "predict_image_emotion", lambda frame: {
        "face_detected": True,
        "emotion": "neutral",
        "probabilities": {"neutral": 1.0},
        "faces": [{
            "detector_confidence": 0.9,
            "quality": {"is_acceptable": True},
        }],
    })
    monkeypatch.setattr(audio_predictor, "predict_waveform", lambda wave, sample_rate, language: {
        "status": "success",
        "probabilities": {"happy": 0.8, "neutral": 0.2},
        "prosody_normalized": {},
    })
    monkeypatch.setattr("modules.audio_emotion.urdu_asr.get_urdu_asr", lambda: FakeAsr())
    monkeypatch.setattr(inference, "analyze_text", lambda text: {
        "language_supported": True,
        "emotion_probabilities": {"angry": 0.9, "neutral": 0.1},
    })

    result = video_emotion.analyze_video("unused.mp4")

    assert result["transcript_en_translation"] == "This is a serious warning."
    assert result["audio_semantic_fusion"]["weights"]["semantic"] > 0
    assert result["audio_visual_similarity"] is not None


def test_media_blueprint_adds_separate_routes():
    app = Flask(__name__)
    app.register_blueprint(media_bp)
    paths = {rule.rule for rule in app.url_map.iter_rules()}

    assert {
        "/api/v1/audio/ser",
        "/api/v1/video/analyze",
        "/api/v1/video/av-similarity",
    }.issubset(paths)


def test_video_route_calls_video_pipeline(monkeypatch):
    monkeypatch.setattr(
        video_emotion,
        "analyze_video",
        lambda path, audio_path=None, asr=True: {
            "audio_visual_similarity": None,
            "vision": {"frames_checked": 0},
            "audio_raw": {"status": "unavailable"},
            "diagnostics": [],
        },
    )
    app = Flask(__name__)
    app.register_blueprint(media_bp)

    response = app.test_client().post(
        "/api/v1/video/analyze",
        data={"video": (io.BytesIO(b"video"), "sample.mp4")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json()["result"]["vision"]["frames_checked"] == 0


def test_av_similarity_route_exposes_semantic_audio_weights(monkeypatch):
    monkeypatch.setattr(
        video_emotion,
        "analyze_video",
        lambda path, audio_path=None, asr=False: {
            "audio_visual_similarity": {"cross_modal_congruence": 0.8},
            "vision": {"frames_checked": 2},
            "audio_raw": {"status": "success"},
            "audio_semantic_fusion": {
                "weights": {"semantic": 0.65, "acoustic": 0.35},
            },
            "diagnostics": [],
        },
    )
    app = Flask(__name__)
    app.register_blueprint(media_bp)

    response = app.test_client().post(
        "/api/v1/video/av-similarity",
        data={"video": (io.BytesIO(b"video"), "sample.mp4")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    result = response.get_json()["result"]
    assert result["audio_visual_similarity"]["cross_modal_congruence"] == 0.8
    assert result["w_text"] == 0.65
    assert result["w_audio"] == 0.35


def test_audio_ser_route_calls_cached_audio_predictor(monkeypatch):
    monkeypatch.setattr(
        audio_predictor,
        "predict_bytes",
        lambda raw, filename_hint, language: {"status": "success", "emotion": "neutral"},
    )
    app = Flask(__name__)
    app.register_blueprint(media_bp)

    response = app.test_client().post(
        "/api/v1/audio/ser",
        data={"audio": (io.BytesIO(b"audio"), "sample.wav")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json()["result"]["emotion"] == "neutral"
