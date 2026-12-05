"""ONNX-first inference router with an explicit optional Python fallback."""

import logging

from .onnx_runtime import OnnxModel


logger = logging.getLogger(__name__)


class InferenceRouter:
    def __init__(self, model_path, python_fallback=None):
        self.model_path = model_path
        self.python_fallback = python_fallback
        self._onnx_model = None

    def predict(self, inputs):
        try:
            if self._onnx_model is None:
                self._onnx_model = OnnxModel(self.model_path)
            return {
                "output": self._onnx_model.predict(inputs),
                "runtime": "onnx_cpu",
                "fallback_reason": None,
            }
        except (OSError, RuntimeError) as onnx_error:
            if self.python_fallback is None:
                raise RuntimeError(
                    f"ONNX inference unavailable for {self.model_path}: {onnx_error}"
                ) from onnx_error
            logger.warning(
                "ONNX inference unavailable for %s; using the configured Python fallback",
                self.model_path,
                exc_info=onnx_error,
            )
            return {
                "output": self.python_fallback(inputs),
                "runtime": "python_fallback",
                "fallback_reason": str(onnx_error),
            }
