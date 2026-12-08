"""Transfer-train the vision classifier head on leakage-checked FER-2013 data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from eval.vision_data import LABELS, write_json_report
from scripts.audit_vision import _fit_temperature, _metrics_for_probabilities, _sha256, _softmax


def _read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _set_seed(seed: int, torch) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FaceCropDataset:
    def __init__(self, rows: List[Dict[str, str]], label_to_output: Dict[str, int]):
        self.rows = rows
        self.label_to_output = label_to_output

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["input"]) as source:
            image = source.convert("RGB")
        return image, self.label_to_output[row["label"]]


def _make_loader(rows, processor, label_to_output, batch_size, torch, device):
    from torch.utils.data import DataLoader

    def collate(batch):
        images, labels = zip(*batch)
        pixel_values = processor(images=list(images), return_tensors="pt")["pixel_values"]
        return pixel_values, torch.tensor(labels, dtype=torch.long)

    return DataLoader(
        FaceCropDataset(rows, label_to_output),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=str(device).startswith("cuda"),
        collate_fn=collate,
    )


def _capture_features(
    rows,
    model,
    processor,
    device,
    label_to_output,
    batch_size,
    torch,
    use_mirror: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], np.ndarray, int]:
    loader = _make_loader(rows, processor, label_to_output, batch_size, torch, device)
    collected = []
    mirrored = []
    targets = []
    captured = {}
    peak_device_used = 0

    def capture_classifier_input(_module, inputs):
        captured["features"] = inputs[0].detach().cpu().clone()

    hook = model.classifier.register_forward_pre_hook(capture_classifier_input)
    model.eval()
    try:
        with torch.no_grad():
            for batch_index, (pixels, labels) in enumerate(loader, start=1):
                pixels = pixels.to(device, non_blocking=True)
                model(pixel_values=pixels)
                collected.append(captured.pop("features"))
                if use_mirror:
                    model(pixel_values=torch.flip(pixels, dims=(3,)))
                    mirrored.append(captured.pop("features"))
                targets.append(labels.numpy())
                if str(device).startswith("cuda"):
                    used_bytes = torch.cuda.get_device_properties(0).total_memory - torch.cuda.mem_get_info(0)[0]
                    peak_device_used = max(peak_device_used, used_bytes)
                    if used_bytes >= 4 * 1024 ** 3:
                        raise RuntimeError(
                            f"Device-wide GPU memory reached {used_bytes / 1024 ** 3:.3f} GiB; "
                            "aborting to preserve the 4 GiB guardrail."
                        )
                    if batch_index % 250 == 0:
                        print(json.dumps({
                            "feature_extraction": "running",
                            "processed_batches": batch_index,
                            "device_used_gib": round(used_bytes / 1024 ** 3, 3),
                        }), flush=True)
    finally:
        hook.remove()

    return (
        torch.cat(collected, dim=0),
        torch.cat(mirrored, dim=0) if mirrored else None,
        np.concatenate(targets),
        peak_device_used,
    )


def _canonicalize_columns(values: np.ndarray, remap: List[int]) -> np.ndarray:
    canonical = np.zeros((len(values), len(LABELS)), dtype=np.float32)
    for model_index, canonical_index in enumerate(remap):
        if canonical_index >= 0:
            canonical[:, canonical_index] = values[:, model_index]
    return canonical


def _head_probabilities(head, features, mirrored, remap, temperature):
    import torch

    head.eval()
    with torch.no_grad():
        original_logits = head(features).cpu().numpy()
        flipped_logits = head(mirrored).cpu().numpy() if mirrored is not None else None
    original_logits = _canonicalize_columns(original_logits, remap)
    flipped_logits = (
        _canonicalize_columns(flipped_logits, remap) if flipped_logits is not None else None
    )
    original_probs = _softmax(original_logits, temperature)
    if flipped_logits is not None:
        original_probs = (original_probs + _softmax(flipped_logits, temperature)) / 2.0
    return original_probs, original_logits, flipped_logits


def _save_predictions(path: Path, rows, probs):
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["id", "true", "pred"] + [f"p_{label}" for label in LABELS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, values in zip(rows, probs):
            writer.writerow({
                "id": row["id"],
                "true": row["label"],
                "pred": LABELS[int(values.argmax())],
                **{f"p_{label}": float(values[index]) for index, label in enumerate(LABELS)},
            })


def _export_and_validate(model, processor, temperature, rows, output_path, torch) -> Dict:
    import onnxruntime as ort

    class CalibratedVisionModel(torch.nn.Module):
        def __init__(self, wrapped, scale):
            super().__init__()
            self.wrapped = wrapped
            self.scale = scale

        def forward(self, pixel_values):
            original = self.wrapped(pixel_values=pixel_values).logits / self.scale
            mirrored = self.wrapped(pixel_values=torch.flip(pixel_values, dims=(3,))).logits / self.scale
            return (torch.softmax(original, dim=-1) + torch.softmax(mirrored, dim=-1)) / 2.0

    model.eval()
    wrapper = CalibratedVisionModel(model, temperature).cpu().eval()
    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        input_names=["pixel_values"],
        output_names=["probabilities"],
        dynamic_axes={"pixel_values": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx

    graph = onnx.load(str(output_path), load_external_data=False)
    onnx.checker.check_model(graph)
    opsets = {item.domain: item.version for item in graph.opset_import}
    if opsets.get("", 0) != 17:
        raise ValueError(f"Vision export uses opset {opsets}; expected default opset 17.")

    with Image.open(rows[0]["input"]) as source:
        image = source.convert("RGB")
    sample = processor(images=image, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        torch_output = wrapper(sample).cpu().numpy()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output_path), sess_options=options, providers=["CPUExecutionProvider"])
    onnx_output = session.run(["probabilities"], {"pixel_values": sample.numpy()})[0]
    if onnx_output.shape != (1, len(LABELS)) or not np.isfinite(onnx_output).all():
        raise AssertionError(f"Vision ONNX output has an invalid shape or values: {onnx_output.shape}")
    np.testing.assert_allclose(onnx_output, torch_output, rtol=1e-3, atol=1e-3)
    return {
        "path": str(output_path.resolve()),
        "opset": 17,
        "cpu_provider": session.get_providers()[0],
        "input_shape": [1, 3, 224, 224],
        "output_shape": list(onnx_output.shape),
        "real_crop_parity": "passed",
        "onnx_checker": "passed",
        "sha256": _sha256(output_path),
        "size_bytes": output_path.stat().st_size,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "datasets" / "manifests" / "vision_fer2013_clean.csv")
    parser.add_argument("--audit-report", type=Path, default=ROOT / "artifacts" / "unified" / "reports" / "vision_audit_report.json")
    parser.add_argument("--target-accuracy", type=float, default=0.75)
    parser.add_argument("--target-macro-f1", type=float, default=0.65)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--head-batch-size", type=int, default=512)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--vram-limit-gib", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not args.manifest.is_file() or not args.audit_report.is_file():
        parser.error("The clean manifest and its baseline vision audit report must exist.")

    report = json.loads(args.audit_report.read_text(encoding="utf-8"))
    baseline = report["direct_aligned_crop_evaluation"]["test_calibrated"]
    if baseline["accuracy_strict"] >= args.target_accuracy and baseline["macro_f1_strict"] >= args.target_macro_f1:
        parser.error("The audited model meets the configured accuracy and Macro-F1 targets; retraining is not required.")
    manifest_hash = _sha256(args.manifest)
    if report["clean_dataset"]["manifest_sha256"] != manifest_hash:
        parser.error("The manifest changed after the baseline audit; rerun scripts/audit_vision.py first.")
    if args.batch_size < 1 or args.head_batch_size < 1 or args.epochs < 1:
        parser.error("Batch sizes and epoch count must be positive.")

    run_id = datetime.now(timezone.utc).strftime("vision_fer2013_%Y%m%d_%H%M%S")
    run_dir = ROOT / "artifacts" / "candidates" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    import torch

    _set_seed(args.seed, torch)
    device_name = "cpu"
    initial_free = initial_total = 0
    process_memory_cap_bytes = 0
    if torch.cuda.is_available():
        initial_free, initial_total = torch.cuda.mem_get_info(0)
        device_used = initial_total - initial_free
        safety_bytes = int(0.25 * 1024 ** 3)
        device_budget = 4 * 1024 ** 3 - device_used - safety_bytes
        process_memory_cap_bytes = min(
            int(args.vram_limit_gib * 1024 ** 3),
            max(device_budget, 0),
        )
        if process_memory_cap_bytes >= int(0.55 * 1024 ** 3):
            device_name = "cuda"
            torch.cuda.set_per_process_memory_fraction(process_memory_cap_bytes / initial_total, 0)

    from modules.image_emotion import model as model_module

    if device_name == "cpu":
        model_module._detect_device = lambda: torch.device("cpu")
    model, processor, device = model_module.get_model_and_processor()
    baseline_weight = Path(model_module.model_status()["source"]) / "model.safetensors"
    if not baseline_weight.is_file():
        raise FileNotFoundError(f"Expected active safetensors checkpoint was not found: {baseline_weight}")
    baseline_hash = _sha256(baseline_weight)
    if baseline_hash != report["loaded_model"]["weight_sha256"]:
        parser.error("The active vision weights differ from the checkpoint used for the baseline audit.")

    rows = _read_manifest(args.manifest)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not train_rows or not validation_rows or not test_rows:
        raise ValueError("Clean train, validation, and test splits must all be non-empty.")

    canonical_to_model = {canonical: model_index for model_index, canonical in enumerate(model_module._remap)}
    if set(canonical_to_model) != set(range(len(LABELS))):
        raise ValueError("Active model label mapping does not cover every canonical vision class.")
    label_to_output = {label: canonical_to_model[LABELS.index(label)] for label in LABELS}
    train_counts = {label: sum(row["label"] == label for row in train_rows) for label in LABELS}
    if any(count == 0 for count in train_counts.values()):
        raise ValueError(f"Training split lacks class support: {train_counts}")
    mean_count = sum(train_counts.values()) / len(LABELS)
    weight_by_canonical = {
        LABELS.index(label): min(3.0, max(0.5, (mean_count / train_counts[label]) ** 0.5))
        for label in LABELS
    }
    class_weights = torch.tensor(
        [weight_by_canonical[canonical] for canonical in model_module._remap],
        dtype=torch.float32,
    )

    train_features, _, train_output_targets, train_peak_used = _capture_features(
        train_rows, model, processor, device, label_to_output, args.batch_size, torch, False
    )
    validation_features, validation_mirrored, _, validation_peak_used = _capture_features(
        validation_rows, model, processor, device, label_to_output, args.batch_size, torch, True
    )
    test_features, test_mirrored, _, test_peak_used = _capture_features(
        test_rows, model, processor, device, label_to_output, args.batch_size, torch, True
    )
    if device_name == "cuda":
        peak_allocated = round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3)
        peak_reserved = round(torch.cuda.max_memory_reserved(0) / 1024 ** 3, 3)
        peak_device_used = round(max(train_peak_used, validation_peak_used, test_peak_used) / 1024 ** 3, 3)
    else:
        peak_allocated = peak_reserved = peak_device_used = 0.0
    model.cpu()
    if device_name == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    head = model.classifier.cpu()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05,
    )
    targets = torch.tensor(train_output_targets, dtype=torch.long)
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    epoch_history = []
    candidate_checkpoint = run_dir / "checkpoint_best.pt"

    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_features))
        total_loss = 0.0
        for start in range(0, len(order), args.head_batch_size):
            indices = order[start:start + args.head_batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_features[indices])
            loss = criterion(logits, targets[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)

        val_probs, val_logits, val_flipped_logits = _head_probabilities(
            head, validation_features, validation_mirrored, model_module._remap, 1.0
        )
        val_metrics = _metrics_for_probabilities(
            [row["label"] for row in validation_rows], val_probs
        )
        result = {
            "epoch": epoch,
            "train_loss": round(total_loss / len(train_features), 6),
            "validation_accuracy": val_metrics["accuracy_strict"],
            "validation_macro_f1": val_metrics["macro_f1_strict"],
            "validation_ece_uncalibrated": val_metrics["ece"],
        }
        epoch_history.append(result)
        print(json.dumps(result), flush=True)

        if val_metrics["macro_f1_strict"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1_strict"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "classifier_state": {
                    name: value.detach().cpu().clone()
                    for name, value in head.state_dict().items()
                },
                "base_model_path": str(baseline_weight.resolve()),
                "base_model_sha256": baseline_hash,
                "manifest_sha256": manifest_hash,
                "canonical_labels": list(LABELS),
                "validation_metrics": val_metrics,
            }, candidate_checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    checkpoint = torch.load(candidate_checkpoint, map_location="cpu", weights_only=True)
    head.load_state_dict(checkpoint["classifier_state"], strict=True)
    model.classifier.load_state_dict(checkpoint["classifier_state"], strict=True)

    _, val_logits, val_flipped_logits = _head_probabilities(
        head, validation_features, validation_mirrored, model_module._remap, 1.0
    )
    temperature = _fit_temperature(
        val_logits,
        val_flipped_logits,
        np.asarray([LABELS.index(row["label"]) for row in validation_rows], dtype=np.int64),
    )
    train_probs, _, _ = _head_probabilities(head, train_features, None, model_module._remap, temperature)
    validation_probs, _, _ = _head_probabilities(
        head, validation_features, validation_mirrored, model_module._remap, temperature
    )
    test_uncalibrated_probs, _, _ = _head_probabilities(
        head, test_features, test_mirrored, model_module._remap, 1.0
    )
    test_calibrated_probs, _, _ = _head_probabilities(
        head, test_features, test_mirrored, model_module._remap, temperature
    )
    train_metrics = _metrics_for_probabilities([row["label"] for row in train_rows], train_probs)
    validation_metrics = _metrics_for_probabilities(
        [row["label"] for row in validation_rows], validation_probs
    )
    test_uncalibrated = _metrics_for_probabilities(
        [row["label"] for row in test_rows], test_uncalibrated_probs
    )
    test_calibrated = _metrics_for_probabilities(
        [row["label"] for row in test_rows], test_calibrated_probs
    )
    _save_predictions(run_dir / "validation_predictions.csv", validation_rows, validation_probs)
    _save_predictions(run_dir / "test_predictions.csv", test_rows, test_calibrated_probs)

    calibration_improved = test_calibrated["ece"] < test_uncalibrated["ece"]
    performance_passed = (
        test_calibrated["accuracy_strict"] >= args.target_accuracy
        and test_calibrated["macro_f1_strict"] >= args.target_macro_f1
        and calibration_improved
    )
    training_report = {
        "status": "trained",
        "candidate_run_directory": str(run_dir.resolve()),
        "candidate_checkpoint": str(candidate_checkpoint.resolve()),
        "base_model_path": str(baseline_weight.resolve()),
        "base_model_sha256": baseline_hash,
        "clean_manifest_path": str(args.manifest.resolve()),
        "clean_manifest_sha256": manifest_hash,
        "data_counts": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
            "class_counts_train": train_counts,
        },
        "training_setup": {
            "method": "frozen ViT feature extraction followed by a class-weighted linear-head transfer fit",
            "device": str(device),
            "device_memory_used_before_gib": round((initial_total - initial_free) / 1024 ** 3, 3) if device_name == "cuda" else 0.0,
            "process_vram_cap_gib": round(process_memory_cap_bytes / 1024 ** 3, 3) if device_name == "cuda" else 0.0,
            "peak_cuda_allocated_gib": peak_allocated,
            "peak_cuda_reserved_gib": peak_reserved,
            "peak_device_used_gib": peak_device_used,
            "batch_size": args.batch_size,
            "head_batch_size": args.head_batch_size,
            "class_weighting": "square-root inverse frequency, clipped to [0.5, 3.0]",
            "feature_extractor_frozen": True,
            "early_stopping_metric": "validation Macro-F1",
            "best_epoch": best_epoch,
            "epochs_run": len(epoch_history),
            "epoch_history": epoch_history,
        },
        "temperature_calibration": {
            "method": "temperature scaling fitted on validation logits only",
            "temperature": temperature,
            "fit_split": "PublicTest_",
            "test_ece_before": test_uncalibrated["ece"],
            "test_ece_after": test_calibrated["ece"],
            "improved_on_held_out_test": calibration_improved,
        },
        "train": train_metrics,
        "validation": validation_metrics,
        "test_uncalibrated": test_uncalibrated,
        "test_calibrated": test_calibrated,
        "promotion_checks": {
            "target_accuracy": args.target_accuracy,
            "target_macro_f1": args.target_macro_f1,
            "accuracy_passed": test_calibrated["accuracy_strict"] >= args.target_accuracy,
            "macro_f1_passed": test_calibrated["macro_f1_strict"] >= args.target_macro_f1,
            "calibration_ece_improved": calibration_improved,
            "performance_passed": performance_passed,
            "onnx_validation_passed": False,
            "promoted": False,
        },
    }

    onnx_report = None
    checkpoint_dir = ROOT / "artifacts" / "unified" / "checkpoints" / "vision_fer2013_retrained"
    onnx_dir = ROOT / "artifacts" / "unified" / "onnx"
    promoted_onnx = onnx_dir / "vision_fer2013_retrained.onnx"
    if performance_passed:
        if checkpoint_dir.exists() or promoted_onnx.exists():
            training_report["promotion_checks"]["reason"] = (
                "A promoted vision artifact already exists; existing files were preserved and not overwritten."
            )
        else:
            model.cpu().eval()
            candidate_onnx = run_dir / "vision_fer2013_retrained.onnx"
            try:
                onnx_report = _export_and_validate(
                    model, processor, temperature, test_rows, candidate_onnx, torch
                )
            except Exception as exc:
                training_report["promotion_checks"]["reason"] = (
                    f"Candidate performance passed but ONNX export/validation failed: {type(exc).__name__}: {exc}"
                )
            else:
                training_report["promotion_checks"]["onnx_validation_passed"] = True
                checkpoint_dir.mkdir(parents=True, exist_ok=False)
                model.save_pretrained(checkpoint_dir, safe_serialization=True)
                processor.save_pretrained(checkpoint_dir)
                (checkpoint_dir / "canonical_classes.json").write_text(
                    json.dumps({"classes": list(LABELS), "class_to_idx": {
                        label: index for index, label in enumerate(LABELS)
                    }}, indent=2) + "\n",
                    encoding="utf-8",
                )
                (checkpoint_dir / "calibration.json").write_text(
                    json.dumps({
                        "method": "validation_temperature_scaling",
                        "temperature": temperature,
                        "validation_split": "PublicTest_",
                        "calibrated_model_probabilities": True,
                    }, indent=2) + "\n",
                    encoding="utf-8",
                )
                onnx_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate_onnx, promoted_onnx)
                sidecar = {
                    **onnx_report,
                    "path": str(promoted_onnx.resolve()),
                    "calibration_temperature": temperature,
                    "labels": list(LABELS),
                    "preprocessing": {
                        "size": {"height": 224, "width": 224},
                        "color_order": "RGB",
                        "resize": "bilinear",
                        "rescale_factor": 1.0 / 255.0,
                        "mean": [0.5, 0.5, 0.5],
                        "std": [0.5, 0.5, 0.5],
                    },
                    "training_report": str((run_dir / "training_report.json").resolve()),
                }
                (onnx_dir / "vision_fer2013_retrained.json").write_text(
                    json.dumps(sidecar, indent=2) + "\n",
                    encoding="utf-8",
                )
                training_report["promotion_checks"].update({
                    "promoted": True,
                    "checkpoint_directory": str(checkpoint_dir.resolve()),
                    "onnx_path": str(promoted_onnx.resolve()),
                    "onnx_validation_passed": True,
                })

    report["training"] = training_report
    report["decision"] = {
        **report["decision"],
        "target_accuracy": args.target_accuracy,
        "target_macro_f1": args.target_macro_f1,
        "retraining_required": not performance_passed,
        "retraining_completed": True,
        "model_promoted": training_report["promotion_checks"]["promoted"],
        "production_vision_target_met": (
            performance_passed and training_report["promotion_checks"]["promoted"]
        ),
    }
    report["direct_aligned_crop_evaluation"]["retrained_test_calibrated"] = test_calibrated
    report["direct_aligned_crop_evaluation"]["retrained_test_uncalibrated"] = test_uncalibrated
    report["direct_aligned_crop_evaluation"]["retrained_calibration_temperature"] = temperature
    write_json_report(run_dir / "training_report.json", training_report)
    write_json_report(args.audit_report, report)
    print(json.dumps({
        "best_epoch": best_epoch,
        "train_accuracy": train_metrics["accuracy_strict"],
        "train_macro_f1": train_metrics["macro_f1_strict"],
        "validation_accuracy": validation_metrics["accuracy_strict"],
        "validation_macro_f1": validation_metrics["macro_f1_strict"],
        "test_accuracy_before_calibration": test_uncalibrated["accuracy_strict"],
        "test_accuracy_after_calibration": test_calibrated["accuracy_strict"],
        "test_macro_f1": test_calibrated["macro_f1_strict"],
        "test_ece_before": test_uncalibrated["ece"],
        "test_ece_after": test_calibrated["ece"],
        "peak_cuda_allocated_gib": peak_allocated,
        "peak_cuda_reserved_gib": peak_reserved,
        "peak_device_used_gib": peak_device_used,
        "performance_passed": performance_passed,
        "promoted": training_report["promotion_checks"]["promoted"],
        "candidate_run_directory": str(run_dir.resolve()),
        "audit_report": str(args.audit_report.resolve()),
        "onnx_validation": onnx_report,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
