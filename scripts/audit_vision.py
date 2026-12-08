"""Audit the active vision checkpoint against a clean, leakage-checked FER-2013 test split."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from eval import metrics
from eval.vision_data import LABELS, prepare_fer2013_manifest, write_json_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_temperature(
    logits: np.ndarray,
    flipped_logits: Optional[np.ndarray],
    labels: np.ndarray,
) -> float:
    grid = np.exp(np.linspace(math.log(0.05), math.log(10.0), 400))
    best_temperature, best_nll = 1.0, float("inf")
    row_indices = np.arange(len(labels))
    for temperature in grid:
        probs = _softmax(logits, float(temperature))
        if flipped_logits is not None:
            probs = (probs + _softmax(flipped_logits, float(temperature))) / 2.0
        nll = float(-np.log(np.clip(probs[row_indices, labels], 1e-12, 1.0)).mean())
        if nll < best_nll:
            best_temperature, best_nll = float(temperature), nll
    return best_temperature


def _metrics_for_probabilities(labels_true: List[str], probs: np.ndarray) -> Dict:
    predictions = [LABELS[int(index)] for index in probs.argmax(axis=1)]
    matrix = metrics.confusion_matrix(labels_true, predictions, LABELS)
    label_indices = np.asarray([LABELS.index(label) for label in labels_true], dtype=np.int64)
    return {
        "n": len(labels_true),
        "answered": len(predictions),
        "coverage": 1.0 if predictions else 0.0,
        "accuracy_strict": round(metrics.accuracy(labels_true, predictions), 4),
        "accuracy_answered": round(metrics.accuracy(labels_true, predictions), 4),
        "macro_f1_strict": round(metrics.macro_f1_from_cm(matrix, LABELS), 4),
        "macro_f1_answered": round(metrics.macro_f1_from_cm(matrix, LABELS), 4),
        "per_class": metrics.per_class(matrix, LABELS),
        "class_support": {label: int(matrix[index].sum()) for index, label in enumerate(LABELS)},
        "confusion_matrix": matrix[:, :len(LABELS)].tolist(),
        "confusion_labels": list(LABELS),
        "ece": round(metrics.ece(probs, label_indices), 4),
    }


def _canonical_logits(logits: np.ndarray, remap: List[int]) -> np.ndarray:
    canonical = np.zeros((len(logits), len(LABELS)), dtype=np.float32)
    for output_index, canonical_index in enumerate(remap):
        if canonical_index >= 0:
            canonical[:, canonical_index] = logits[:, output_index]
    return canonical


def _run_inference(records: List[Dict[str, str]], batch_size: int, model_module) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import cv2
    import torch

    model, processor, device = model_module.get_model_and_processor()
    original_logits = []
    mirrored_logits = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        crops = []
        for record in batch:
            image = cv2.imread(record["input"], cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"OpenCV could not decode a verified image: {record['input']}")
            crops.append(model_module.preprocess_crop(image))

        inputs = processor(images=crops, return_tensors="pt")
        with torch.inference_mode():
            logits = model(pixel_values=inputs["pixel_values"].to(device)).logits
            original_logits.append(_canonical_logits(logits.float().cpu().numpy(), model_module._remap))
            if model_module.USE_TTA_FLIP:
                mirrored = [image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in crops]
                mirror_inputs = processor(images=mirrored, return_tensors="pt")
                mirror_logits = model(pixel_values=mirror_inputs["pixel_values"].to(device)).logits
                mirrored_logits.append(_canonical_logits(mirror_logits.float().cpu().numpy(), model_module._remap))

    return (
        np.concatenate(original_logits, axis=0),
        np.concatenate(mirrored_logits, axis=0) if mirrored_logits else None,
    )


def _old_evaluation(legacy_manifest: Path, legacy_result: Path) -> Dict:
    rows = _read_manifest(legacy_manifest)
    class_support = {label: sum(row["label"] == label for row in rows) for label in LABELS}
    source_counts = {"fer2013_train": 0, "fer2013_public_test": 0, "fer2013_private_test": 0, "dataset_raw": 0}
    source_answer_counts = {}
    source_abstention_counts = {}
    crop_dimensions = {}
    prediction_path = legacy_result.with_suffix(".preds.csv")
    predictions = {
        row["id"]: row
        for row in _read_manifest(prediction_path)
    } if prediction_path.is_file() else {}
    for row in rows:
        normalized = row["input"].replace("/", "\\").lower()
        if "\\uploads\\fer2013\\train\\" in normalized:
            source = "fer2013_train"
        elif "\\uploads\\fer2013\\test\\" in normalized and "publictest_" in normalized:
            source = "fer2013_public_test"
        elif "\\uploads\\fer2013\\test\\" in normalized and "privatetest_" in normalized:
            source = "fer2013_private_test"
        elif "\\uploads\\dataset_raw\\" in normalized:
            source = "dataset_raw"
        else:
            source = "other"
        source_counts[source] = source_counts.get(source, 0) + 1
        prediction = predictions.get(row["id"])
        if prediction is not None:
            key = source_answer_counts if prediction.get("pred") else source_abstention_counts
            key[source] = key.get(source, 0) + 1
        if source.startswith("fer2013_"):
            with Image.open(row["input"]) as image:
                dimension = f"{image.width}x{image.height}"
            crop_dimensions[dimension] = crop_dimensions.get(dimension, 0) + 1

    result = {}
    if legacy_result.is_file():
        with legacy_result.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        result = payload.get("metrics", {})
    return {
        "manifest_path": str(legacy_manifest.resolve()),
        "manifest_rows": len(rows),
        "manifest_source_counts": source_counts,
        "ground_truth_class_support": class_support,
        "stored_answered_by_source": source_answer_counts,
        "stored_abstentions_by_source": source_abstention_counts,
        "fer2013_face_crop_dimensions": crop_dimensions,
        "quality_gate_context": (
            "The production whole-image predictor applies face detection and a 64-pixel minimum face-size gate, "
            "while FER-2013 inputs are already 48x48 face crops. Saved blank predictions do not identify whether "
            "each row abstained at that gate or failed in another adapter/predictor step."
        ),
        "metrics_path": str(legacy_result.resolve()) if legacy_result.is_file() else None,
        "metrics": result,
        "evaluation_limitations": [
            "The 37-row manifest mixes Training_, PublicTest_, PrivateTest_, and dataset_raw images.",
            "The same image-level predictor applies face detection and low-resolution quality gates to aligned 48x48 face crops.",
            "The stored per-class answered-only support is not the ground-truth support of the full manifest.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "uploads" / "fer2013")
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "datasets" / "manifests" / "vision_fer2013_clean.csv")
    parser.add_argument("--legacy-manifest", type=Path, default=ROOT / "eval" / "datasets" / "manifests" / "vision_test.csv")
    parser.add_argument("--legacy-result", type=Path, default=ROOT / "eval" / "results" / "vision_L1_vit_v2_20261121-235644.json")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts" / "unified" / "reports" / "vision_audit_report.json")
    parser.add_argument("--training-report", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-accuracy", type=float, default=0.75)
    parser.add_argument("--target-macro-f1", type=float, default=0.60)
    parser.add_argument("--vram-limit-gib", type=float, default=3.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for output in (args.manifest, args.report):
        if output.exists() and not args.overwrite:
            parser.error(f"Refusing to overwrite existing output without --overwrite: {output}")
    if args.training_report is not None and not args.training_report.is_file():
        parser.error(f"Training report does not exist: {args.training_report}")

    dataset_report = prepare_fer2013_manifest(args.dataset_root, args.manifest)

    import torch

    selected_device = "cpu"
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        if free_bytes >= args.vram_limit_gib * 1024 ** 3:
            selected_device = "cuda"
            torch.cuda.set_per_process_memory_fraction(
                min(args.vram_limit_gib / (total_bytes / 1024 ** 3), 0.99), 0
            )

    from modules.image_emotion import model as model_module

    if selected_device == "cpu":
        model_module._detect_device = lambda: torch.device("cpu")

    model, processor, device = model_module.get_model_and_processor()
    manifest_rows = _read_manifest(args.manifest)
    validation_rows = [row for row in manifest_rows if row["split"] == "validation"]
    test_rows = [row for row in manifest_rows if row["split"] == "test"]
    validation_logits, validation_flipped = _run_inference(validation_rows, args.batch_size, model_module)
    test_logits, test_flipped = _run_inference(test_rows, args.batch_size, model_module)
    validation_targets = np.asarray([LABELS.index(row["label"]) for row in validation_rows], dtype=np.int64)
    test_labels = [row["label"] for row in test_rows]
    temperature = _fit_temperature(validation_logits, validation_flipped, validation_targets)

    test_uncalibrated = _softmax(test_logits, 1.0)
    if test_flipped is not None:
        test_uncalibrated = (test_uncalibrated + _softmax(test_flipped, 1.0)) / 2.0
        test_calibrated = (
            _softmax(test_logits, temperature) + _softmax(test_flipped, temperature)
        ) / 2.0
    else:
        test_calibrated = _softmax(test_logits, temperature)

    model_status = model_module.model_status()
    model_source = Path(model_status["source"])
    weight_path = next(
        (model_source / name for name in ("model.safetensors", "pytorch_model.bin") if (model_source / name).is_file()),
        None,
    )
    if weight_path is None:
        raise FileNotFoundError(f"Loaded model weight file was not found in {model_source}")
    config_path = model_source / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    processor_config_path = model_source / "preprocessor_config.json"
    classifier_shape = list(model.classifier.weight.shape) if hasattr(model.classifier, "weight") else None
    if len(model.config.id2label) != len(LABELS) or classifier_shape is None or classifier_shape[0] != len(LABELS):
        raise ValueError("The loaded classifier architecture does not provide the required seven output classes.")

    backup_path = ROOT / "models" / "face" / "checkpoint_best (1).pt"
    backup = None
    if backup_path.is_file():
        backup = {
            "path": str(backup_path.resolve()),
            "size_bytes": backup_path.stat().st_size,
            "sha256": _sha256(backup_path),
            "loaded_by_inference": False,
        }

    alternative_config_path = ROOT / "models" / "face_finetuned" / "config.json"
    alternative = None
    if alternative_config_path.is_file():
        alternative_weight_path = alternative_config_path.parent / "model.safetensors"
        alternative = {
            "path": str(alternative_config_path.resolve()),
            "id2label": json.loads(alternative_config_path.read_text(encoding="utf-8")).get("id2label", {}),
            "weight_path": str(alternative_weight_path.resolve()) if alternative_weight_path.is_file() else None,
            "weight_size_bytes": alternative_weight_path.stat().st_size if alternative_weight_path.is_file() else None,
            "weight_sha256": _sha256(alternative_weight_path) if alternative_weight_path.is_file() else None,
            "usable_for_seven_class_task": False,
            "reason": "The checkpoint exposes four emotion classes and omits three canonical outputs.",
        }

    unselected_path = ROOT / "models" / "face_trpakov_vit"
    unselected_weight_path = unselected_path / "model.safetensors"
    unselected_config_path = unselected_path / "config.json"
    unselected = None
    if unselected_weight_path.is_file() and unselected_config_path.is_file():
        unselected_config = json.loads(unselected_config_path.read_text(encoding="utf-8"))
        unselected = {
            "path": str(unselected_path.resolve()),
            "weight_path": str(unselected_weight_path.resolve()),
            "weight_size_bytes": unselected_weight_path.stat().st_size,
            "weight_sha256": _sha256(unselected_weight_path),
            "id2label": unselected_config.get("id2label", {}),
            "usable_for_seven_class_task": len(unselected_config.get("id2label", {})) == len(LABELS),
            "loaded_by_current_resolver": False,
            "reason": "Seven-class-compatible local weights, but this directory is not in the current resolver candidate list.",
        }
    report = {
        "report_kind": "vision model and dataset audit",
        "loaded_model": {
            "resolved_source": str(model_source.resolve()),
            "weight_path": str(weight_path.resolve()),
            "weight_size_bytes": weight_path.stat().st_size,
            "weight_sha256": _sha256(weight_path),
            "config_path": str(config_path.resolve()),
            "preprocessor_config_path": str(processor_config_path.resolve()) if processor_config_path.is_file() else None,
            "architecture": config.get("architectures"),
            "class_count": len(model.config.id2label),
            "checkpoint_id2label": {str(key): value for key, value in model.config.id2label.items()},
            "canonical_remap": model_status["remap_model_to_canonical"],
            "classifier_weight_shape": classifier_shape,
            "processor_image_mean": list(processor.image_mean),
            "processor_image_std": list(processor.image_std),
            "processor_size": dict(processor.size),
            "temperature": model_status["temperature"],
            "tta_enabled": model_status["tta_enabled"],
            "checkpoint_load_status": "loaded successfully by Transformers; full model inference completed",
        },
        "other_vision_weights": {
            "checkpoint_best_pt": backup,
            "four_class_candidate": alternative,
            "unselected_seven_class_candidate": unselected,
        },
        "legacy_evaluation": _old_evaluation(args.legacy_manifest, args.legacy_result),
        "clean_dataset": dataset_report,
        "direct_aligned_crop_evaluation": {
            "protocol": (
                "The classifier is evaluated directly on verified aligned 48x48 face crops. "
                "The whole-image face detector and quality gate are intentionally bypassed."
            ),
            "device": str(device),
            "batch_size": args.batch_size,
            "validation_samples": len(validation_rows),
            "test_samples": len(test_rows),
            "calibration": {
                "method": "temperature scaling on the validation split only; test split is not used to fit temperature",
                "temperature": temperature,
                "validation_split": "PublicTest_",
            },
            "test_uncalibrated": _metrics_for_probabilities(test_labels, test_uncalibrated),
            "test_calibrated": _metrics_for_probabilities(test_labels, test_calibrated),
            "peak_cuda_allocated_gib": (
                round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3) if str(device).startswith("cuda") else 0.0
            ),
            "peak_cuda_reserved_gib": (
                round(torch.cuda.max_memory_reserved(0) / 1024 ** 3, 3) if str(device).startswith("cuda") else 0.0
            ),
        },
        "decision": {
            "target_accuracy": args.target_accuracy,
            "target_macro_f1": args.target_macro_f1,
            "retraining_required": (
                _metrics_for_probabilities(test_labels, test_calibrated)["accuracy_strict"] < args.target_accuracy
                or _metrics_for_probabilities(test_labels, test_calibrated)["macro_f1_strict"] < args.target_macro_f1
            ),
        },
    }
    if args.training_report is not None:
        training_report = json.loads(args.training_report.read_text(encoding="utf-8"))
        promotion_checks = training_report["promotion_checks"]
        report["training"] = training_report
        report["direct_aligned_crop_evaluation"].update({
            "retrained_test_uncalibrated": training_report["test_uncalibrated"],
            "retrained_test_calibrated": training_report["test_calibrated"],
            "retrained_calibration_temperature": training_report["temperature_calibration"]["temperature"],
        })
        report["decision"] = {
            "target_accuracy": promotion_checks["target_accuracy"],
            "target_macro_f1": promotion_checks["target_macro_f1"],
            "retraining_required": not promotion_checks["performance_passed"],
            "retraining_completed": training_report["status"] == "trained",
            "model_promoted": promotion_checks["promoted"],
            "production_vision_target_met": (
                promotion_checks["performance_passed"] and promotion_checks["promoted"]
            ),
        }
    write_json_report(args.report, report)
    print(json.dumps({
        "loaded_weights": report["loaded_model"]["weight_path"],
        "weight_size_bytes": report["loaded_model"]["weight_size_bytes"],
        "weight_sha256": report["loaded_model"]["weight_sha256"],
        "legacy_strict_accuracy": report["legacy_evaluation"]["metrics"].get("accuracy_strict"),
        "legacy_answered_accuracy": report["legacy_evaluation"]["metrics"].get("accuracy_answered"),
        "clean_test_accuracy": report["direct_aligned_crop_evaluation"]["test_calibrated"]["accuracy_strict"],
        "clean_test_macro_f1": report["direct_aligned_crop_evaluation"]["test_calibrated"]["macro_f1_strict"],
        "clean_test_ece_before": report["direct_aligned_crop_evaluation"]["test_uncalibrated"]["ece"],
        "clean_test_ece_after": report["direct_aligned_crop_evaluation"]["test_calibrated"]["ece"],
        "clean_test_samples": len(test_rows),
        "retraining_required": report["decision"]["retraining_required"],
        "dataset_manifest": str(args.manifest.resolve()),
        "report": str(args.report.resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
