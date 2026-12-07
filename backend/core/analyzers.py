"""Domain adapters for the existing MindCare inference and retrieval modules."""

import os
import sys
from typing import Any, Optional

try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

from .interfaces import BaseModalityAnalyzer, BaseRetriever


def _inference_module(module=None):
    if module is not None:
        return module
    module = sys.modules.get("backend.inference")
    if module is not None:
        return module
    module = sys.modules.get("inference")
    if module is not None:
        return module
    try:
        import inference
    except ModuleNotFoundError:
        from backend import inference
    return inference


def _disclaimer(module=None) -> str:
    return _inference_module(module).DIAGNOSTIC_DISCLAIMER


class VisionEmotionAnalyzer(BaseModalityAnalyzer):
    def __init__(self, model_paths: Optional[ModelPaths] = None, inference_module=None):
        self.model_paths = model_paths or ModelPaths()
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        return any(is_nonempty_file(path) for path in (
            self.model_paths.vision_vit,
            self.model_paths.vision_convnext,
            self.model_paths.vision_face_landmarker,
            self.model_paths.vision_face_detector,
        ))

    def validate_input(self, value: Any) -> str:
        path = os.fspath(value)
        if not os.path.isfile(path):
            raise _inference_module(self.inference_module).VisionError(f"Image not found: {path}")
        return path

    def predict(self, value: Any, **kwargs) -> dict:
        result, _records = self.analyze_image(value, **kwargs)
        return result

    def analyze_image(self, path: Any, **kwargs) -> tuple[dict, list]:
        validated = self.validate_input(path)
        return _inference_module(self.inference_module).get_vision().analyze_image(validated, **kwargs)

    def analyze_video(self, path: Any, **kwargs) -> dict:
        validated = os.fspath(path)
        if not os.path.isfile(validated):
            raise _inference_module(self.inference_module).VisionError(f"Video not found: {validated}")
        return _inference_module(self.inference_module).get_vision().analyze_video(validated, **kwargs)

    def analyze_stream_frame(self, session, frame):
        return _inference_module(self.inference_module).get_vision().analyze_stream_frame(session, frame)

    def fallback_result(self, reason: str) -> dict:
        return {
            "status": "unavailable",
            "face_detected": False,
            "emotion": None,
            "confidence": 0.0,
            "probabilities": {},
            "faces": [],
            "reason": reason,
            "disclaimer": _disclaimer(self.inference_module),
            "is_diagnosis": False,
        }


class AudioEmotionAnalyzer(BaseModalityAnalyzer):
    def __init__(self, model_paths: Optional[ModelPaths] = None, inference_module=None):
        self.model_paths = model_paths or ModelPaths()
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        return any(is_nonempty_file(path) for path in (
            self.model_paths.audio_ser,
            self.model_paths.audio_fusion,
        ))

    def validate_input(self, value: Any) -> str:
        path = os.fspath(value)
        if not os.path.isfile(path):
            raise _inference_module(self.inference_module).AudioError(f"Audio not found: {path}")
        return path

    def predict(self, value: Any, **kwargs) -> dict:
        return _inference_module(self.inference_module).analyze_audio_path(
            self.validate_input(value), **kwargs
        )

    def fallback_result(self, reason: str) -> dict:
        return {
            "status": "unavailable",
            "emotion": "unavailable",
            "confidence": 0.0,
            "probabilities": {},
            "reason": reason,
            "disclaimer": _disclaimer(self.inference_module),
            "is_diagnosis": False,
        }


class TextSentimentAnalyzer(BaseModalityAnalyzer):
    def __init__(self, model_paths: Optional[ModelPaths] = None, inference_module=None):
        self.model_paths = model_paths or ModelPaths()
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        central_files = (
            self.model_paths.text_keras_h5,
            self.model_paths.text_tokenizer_pkl,
            self.model_paths.text_labels_pkl,
        )
        legacy_files = (
            self.model_paths.legacy_models / "expanded_9disorder_model.h5",
            self.model_paths.legacy_models / "expanded_tokenizer.pkl",
            self.model_paths.legacy_models / "expanded_labels.pkl",
        )
        return all(is_nonempty_file(path) for path in central_files) or all(
            is_nonempty_file(path) for path in legacy_files
        )

    def validate_input(self, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Text must be a non-empty string.")
        return value

    def predict(self, value: Any, **kwargs) -> dict:
        return _inference_module(self.inference_module).predict_pipeline(self.validate_input(value))

    def analyze(self, value: Any) -> dict:
        return _inference_module(self.inference_module).analyze_text(self.validate_input(value))

    def analyze_safe(self, value: Any) -> Optional[dict]:
        return _inference_module(self.inference_module).analyze_text_safe(value)

    def predict_batch(self, values: list[str]) -> list[dict]:
        return _inference_module(self.inference_module).predict_batch(values)

    def fallback_result(self, reason: str) -> dict:
        return {
            "status": "unavailable",
            "selected_emotion": None,
            "emotion_probabilities": {},
            "reason": reason,
            "disclaimer": _disclaimer(self.inference_module),
            "is_diagnosis": False,
        }


class CrisisGuard:
    """Single adapter to the centralized English, Urdu, and Roman Urdu guard."""

    def __init__(self, inference_module=None):
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        return True

    def validate_input(self, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Crisis-check input must be text.")
        return value

    def check(self, text: Any, extra_texts: Optional[list[str]] = None) -> dict:
        try:
            from modules.safety.crisis import detect
        except ModuleNotFoundError:
            from backend.modules.safety.crisis import detect

        return detect(self.validate_input(text), extra_texts=extra_texts)

    def fallback_result(self, reason: str) -> dict:
        return {
            "status": "unavailable",
            "hit": None,
            "reason": reason,
            "disclaimer": _disclaimer(self.inference_module),
            "is_diagnosis": False,
        }


class MultimodalFusionEngine:
    def __init__(self, inference_module=None):
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        status = _inference_module(self.inference_module).get_fusion().status()
        return bool(status.get("feature_available", status.get("available")))

    def predict(self, vision, acoustic, text_embedding) -> dict:
        return _inference_module(self.inference_module).get_fusion().predict(
            vision, acoustic, text_embedding
        )

    def fallback_result(self, reason: str) -> dict:
        return {
            "available": False,
            "reason": reason,
            "disclaimer": _disclaimer(self.inference_module),
            "is_diagnosis": False,
        }


class ClinicalRAGRetriever(BaseRetriever):
    def __init__(self, model_paths: Optional[ModelPaths] = None, engine=None):
        self.model_paths = model_paths or ModelPaths()
        if engine is None:
            try:
                from backend.services.rag_engine import RAGEngine
            except ModuleNotFoundError:
                from services.rag_engine import RAGEngine

            engine = RAGEngine(corpus_path=self.model_paths.knowledge_corpus)
        self.engine = engine

    def is_ready(self) -> bool:
        return is_nonempty_file(self.model_paths.knowledge_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        return self.engine.retrieve(query, top_k=top_k)

    @staticmethod
    def format_citations(passages: list) -> list:
        try:
            from backend.services.rag_engine import RAGEngine
        except ModuleNotFoundError:
            from services.rag_engine import RAGEngine

        return RAGEngine.format_citations(passages)
