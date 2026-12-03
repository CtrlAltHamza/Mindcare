"""CPU-only ONNX Runtime wrapper with explicit model input contracts."""

from pathlib import Path
from typing import Mapping

import numpy as np


class OnnxModel:
    def __init__(self, model_path: str):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "ONNX Runtime is unavailable; install the optional onnxruntime dependency"
            ) from error
        self.path = Path(model_path)
        try:
            if not self.path.is_file() or self.path.stat().st_size == 0:
                raise FileNotFoundError(f"ONNX model is missing or empty: {self.path}")
        except OSError as error:
            raise FileNotFoundError(f"ONNX model is unavailable: {self.path}") from error
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = tuple(item.name for item in self.session.get_inputs())
        self.output_names = tuple(item.name for item in self.session.get_outputs())

    def predict(self, inputs: Mapping[str, np.ndarray]) -> dict:
        if set(inputs) != set(self.input_names):
            raise ValueError(
                f"expected ONNX inputs {self.input_names}; received {tuple(inputs)}"
            )
        outputs = self.session.run(
            list(self.output_names),
            {name: np.asarray(value) for name, value in inputs.items()},
        )
        for name, output in zip(self.output_names, outputs):
            if np.issubdtype(output.dtype, np.number) and not np.isfinite(output).all():
                raise RuntimeError(f"ONNX model returned non-finite output: {name}")
        return dict(zip(self.output_names, outputs))
