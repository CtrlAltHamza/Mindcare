from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.model_eval]

from scripts.validate_unified_onnx import validate_model
from backend.models.inference_router import InferenceRouter
from backend.models.onnx_runtime import OnnxModel


MODEL_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "unified" / "onnx"


@pytest.mark.parametrize(
    "model_path",
    sorted(MODEL_DIR.glob("*.onnx")),
    ids=lambda path: path.name,
)
def test_unified_opset17_model_loads_and_infers_on_cpu(model_path):
    manifest = validate_model(model_path)
    assert manifest["status"] == "onnx_checker_passed_and_cpu_inference_passed"
    assert manifest["providers"][0] == "CPUExecutionProvider"
    assert manifest["outputs"]


def test_router_reports_configured_fallback():
    model_path = MODEL_DIR / "text_disorder_bilstm_attention.onnx"
    inputs = {"embeddings": np.zeros((1, 32, 512), dtype=np.float32)}
    with pytest.raises(RuntimeError, match="non-finite output"):
        OnnxModel(model_path).predict(inputs)

    fallback = InferenceRouter(
        model_path,
        python_fallback=lambda inputs: {"logits": "python-result"},
    ).predict(inputs)
    assert fallback["runtime"] == "python_fallback"
    assert fallback["output"] == {"logits": "python-result"}
    assert fallback["fallback_reason"]
