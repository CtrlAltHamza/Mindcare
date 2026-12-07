"""Check opset-17 ONNX graphs and run one CPU-only inference per graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def _input_array(value_info) -> np.ndarray:
    tensor = value_info.type.tensor_type
    type_map = {
        onnx.TensorProto.FLOAT: np.float32,
        onnx.TensorProto.DOUBLE: np.float64,
        onnx.TensorProto.INT64: np.int64,
        onnx.TensorProto.INT32: np.int32,
        onnx.TensorProto.BOOL: np.bool_,
    }
    if tensor.elem_type not in type_map:
        raise TypeError(f"unsupported input tensor type for {value_info.name}")
    dimensions = [
        dimension.dim_value if dimension.dim_value else
        32 if dimension.dim_param in ("seq_len", "sequence_length") else 1
        for dimension in tensor.shape.dim
    ]
    dtype = type_map[tensor.elem_type]
    fill_value = 0.01 if np.issubdtype(dtype, np.floating) else 0
    return np.full(dimensions, fill_value, dtype=dtype)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model(model_path: Path, write_manifest: bool = False) -> dict:
    model = onnx.load(str(model_path), load_external_data=False)
    onnx.checker.check_model(model)
    opsets = {item.domain: item.version for item in model.opset_import}
    if opsets.get("", 0) != 17:
        raise ValueError(f"{model_path} uses opsets {opsets}; expected default opset 17")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    inputs = {item.name: _input_array(item) for item in model.graph.input}
    outputs = session.run(None, inputs)
    if len(outputs) != len(session.get_outputs()):
        raise AssertionError(f"output count mismatch for {model_path}")
    output_shapes = []
    for output in outputs:
        if not np.isfinite(output).all():
            raise AssertionError(f"non-finite inference output for {model_path}")
        output_shapes.append(list(output.shape))

    manifest = {
        "model": model_path.name,
        "size_bytes": model_path.stat().st_size,
        "sha256": _sha256(model_path),
        "opsets": opsets,
        "providers": session.get_providers(),
        "inputs": [
            {
                "name": item.name,
                "type": onnx.TensorProto.DataType.Name(
                    item.type.tensor_type.elem_type
                ).lower(),
                "shape": [
                    dimension.dim_value or dimension.dim_param
                    for dimension in item.type.tensor_type.shape.dim
                ],
            }
            for item in model.graph.input
        ],
        "outputs": [
            {
                "name": item.name,
                "shape": [
                    dimension.dim_value or dimension.dim_param
                    for dimension in item.type.tensor_type.shape.dim
                ],
                "smoke_test_shape": output_shapes[index],
            }
            for index, item in enumerate(model.graph.output)
        ],
        "status": "onnx_checker_passed_and_cpu_inference_passed",
    }
    if write_manifest:
        target = model_path.with_name(model_path.name + ".manifest.json")
        target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "unified" / "onnx",
    )
    parser.add_argument("--write-manifests", action="store_true")
    args = parser.parse_args()
    models = sorted(args.directory.glob("*.onnx"))
    if not models:
        parser.error(f"no ONNX models found in {args.directory}")
    results = [validate_model(path, args.write_manifests) for path in models]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
