"""Orchestration that keeps screening, ML signals, and references separate."""

from ..core.screening import score_screening
from ..models.calibration import build_model_signal
from .rag_engine import NON_DIAGNOSTIC_DISCLAIMER, RAGEngine


class ScreeningService:
    def __init__(self, repository=None, rag_engine=None):
        self.repository = repository
        self.rag_engine = rag_engine or RAGEngine()

    def screen(self, instrument: str, responses, *, patient_id=None,
               model_signal=None, guidance_query=None) -> dict:
        structured = score_screening(instrument, responses).to_dict()
        model = (
            build_model_signal(
                model_id=model_signal.get("model_id", "unspecified"),
                classes=model_signal.get("classes", []),
                trained=model_signal.get("trained", False),
                calibrated=model_signal.get("calibrated", False),
                ece=model_signal.get("ece"),
                probabilities=model_signal.get("probabilities"),
            )
            if model_signal is not None else {
                "model_id": None,
                "classes": [],
                "trained": False,
                "calibrated": False,
                "ece": None,
                "probabilities": None,
                "status": "not_provided",
                "interpretation": "no model signal supplied",
            }
        )
        passages = self.rag_engine.retrieve(
            guidance_query or instrument, top_k=3
        )
        if patient_id is not None:
            if self.repository is None:
                raise ValueError("patient persistence requires a repository")
            structured = self.repository.record_screening(patient_id, structured)
        return {
            "structured_screening": structured,
            "ml_model_signal": model,
            "grounded_guidance": {
                "passages": passages,
                "citations": self.rag_engine.format_citations(passages),
                "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
            },
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }
