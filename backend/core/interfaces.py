"""Contracts for inference components and clinical-information retrieval."""

from abc import ABC, abstractmethod
from typing import Any


class BaseModalityAnalyzer(ABC):
    """Common contract for analyzers that consume one input modality."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return whether the analyzer's primary model artifacts are available."""

    @abstractmethod
    def validate_input(self, value: Any) -> Any:
        """Validate and normalize an analyzer input."""

    @abstractmethod
    def predict(self, value: Any, **kwargs) -> dict:
        """Return descriptive behavioral indicators for one input."""

    @abstractmethod
    def fallback_result(self, reason: str) -> dict:
        """Describe unavailable analysis without fabricating a prediction."""


class BaseRetriever(ABC):
    """Contract for retrieval of cited clinical-education material."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return whether the retrieval corpus is available."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list:
        """Return relevant passages with source citations."""
