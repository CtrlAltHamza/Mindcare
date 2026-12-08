import pytest

from backend.core.analyzers import (
    AudioEmotionAnalyzer,
    ClinicalRAGRetriever,
    CrisisGuard,
    MultimodalFusionEngine,
    TextSentimentAnalyzer,
    VisionEmotionAnalyzer,
)
from backend.core.interfaces import BaseModalityAnalyzer, BaseRetriever
from backend.inference import TriageOrchestrator
from backend.model_paths import ModelPaths


def test_analyzer_contracts_and_non_diagnostic_fallbacks(tmp_path):
    paths = ModelPaths(tmp_path)
    analyzers = (
        VisionEmotionAnalyzer(paths),
        AudioEmotionAnalyzer(paths),
        TextSentimentAnalyzer(paths),
    )
    assert all(isinstance(analyzer, BaseModalityAnalyzer) for analyzer in analyzers)
    assert all(analyzer.fallback_result("model unavailable")["is_diagnosis"] is False
               for analyzer in analyzers)

    text_artifacts = (
        paths.text_keras_h5,
        paths.text_tokenizer_pkl,
        paths.text_labels_pkl,
    )
    for artifact in text_artifacts:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"artifact")
    assert analyzers[2].is_ready()


def test_crisis_guard_and_clinical_retriever_contracts():
    guard = CrisisGuard()
    assert guard.is_ready()
    assert guard.check("I want to hurt myself")["hit"] is True
    assert guard.fallback_result("rules unavailable")["is_diagnosis"] is False
    assert MultimodalFusionEngine().fallback_result("fusion unavailable")[
        "is_diagnosis"
    ] is False

    class Retriever:
        def retrieve(self, query, top_k=3):
            return [{"query": query, "top_k": top_k}]

    retriever = ClinicalRAGRetriever(engine=Retriever())
    assert isinstance(retriever, BaseRetriever)
    assert retriever.retrieve("support options", top_k=2) == [
        {"query": "support options", "top_k": 2}
    ]
    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve(" ")


def test_triage_orchestrator_delegates_to_injected_domain_components():
    class Vision:
        def analyze_image(self, path, **kwargs):
            return {"path": path}, []

        def analyze_stream_frame(self, session, frame):
            return {"session": session, "frame": frame}

    class Audio:
        def predict(self, path, **kwargs):
            return {"path": path, **kwargs}

    class Text:
        def predict(self, text):
            return {"text": text}

        def predict_batch(self, texts):
            return [{"text": text} for text in texts]

    class Crisis:
        def check(self, text, extra_texts=None):
            return {"text": text, "extra_texts": extra_texts}

    class Fusion:
        pass

    orchestrator = TriageOrchestrator(
        vision=Vision(), audio=Audio(), text=Text(), crisis=Crisis(), fusion=Fusion()
    )
    assert orchestrator.analyze_image("image.jpg") == ({"path": "image.jpg"}, [])
    assert orchestrator.analyze_audio("audio.wav", asr=False) == {
        "path": "audio.wav",
        "asr": False,
    }
    assert orchestrator.analyze_text("typed words") == {"text": "typed words"}
    assert orchestrator.predict_text_batch(["a", "b"]) == [{"text": "a"}, {"text": "b"}]
    assert orchestrator.check_crisis("typed words") == {
        "text": "typed words",
        "extra_texts": None,
    }
