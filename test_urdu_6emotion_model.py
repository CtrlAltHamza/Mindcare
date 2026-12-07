import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer


EXPECTED_LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
DISTRESS = set(EXPECTED_LABELS[:4])


PROBES = {
    "roman_positive": (
        "aaj mein bohat khush hoon aur sab kuch acha chal raha hai",
        {"happy"},
    ),
    "roman_distress": (
        "mein bohat pareshan aur udas hoon kuch acha nahi lag raha",
        DISTRESS,
    ),
    "roman_angry": (
        "mujhe bohat gussa aa raha hai yeh kya bakwas hai",
        {"angry", "frustrated"},
    ),
    "urdu_sad": ("میں بہت اداس ہوں اور میرا دل ٹوٹ گیا ہے", DISTRESS),
    "urdu_anxious": (
        "مجھے مستقبل کے بارے میں بہت فکر اور گھبراہٹ ہو رہی ہے",
        {"anxious"},
    ),
    "urdu_normal": ("آج موسم ابر آلود ہے اور کل بارش کا امکان ہے", {"normal"}),
    "negated_anxiety": ("ab mujhe koi dar ya fikar nahi hai", {"normal"}),
}


def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    model.eval()
    return tokenizer, model


def predict(tokenizer, model, text: str):
    import torch

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=96,
    )
    with torch.no_grad():
        logits = model(**encoded).logits
    probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return probabilities


def validate(model_dir: str):
    model_dir = Path(model_dir)
    mapping_path = model_dir / "label_mapping.json"
    metrics_path = model_dir / "metrics_summary.json"
    required = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        mapping_path,
        metrics_path,
        model_dir / "model.onnx",
    ]
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing package artifacts: {missing}")

    zip_path = model_dir.parent / f"{model_dir.name}.zip"
    if not zip_path.is_file():
        print(f"Warning: package zip not found at {zip_path}")

    plots_dir = model_dir / "plots"
    required_plots = [
        "training_curves.png",
        "confusion_matrix.png",
        "per_class_f1.png",
        "explainability_samples.png",
    ]
    missing_plots = [
        name for name in required_plots
        if not (plots_dir / name).is_file()
    ]
    if missing_plots:
        raise FileNotFoundError(f"Missing plot artifacts: {missing_plots}")

    with open(mapping_path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    if mapping["labels"] != EXPECTED_LABELS:
        raise ValueError(
            f"Unexpected labels: {mapping['labels']} != {EXPECTED_LABELS}"
        )

    tokenizer, model = load_model(str(model_dir))
    config = model.config
    if config.num_labels != 6:
        raise ValueError(f"Expected 6 labels, got {config.num_labels}")
    configured = [
        str(config.id2label[index]).strip().lower()
        for index in range(config.num_labels)
    ]
    if configured != EXPECTED_LABELS:
        raise ValueError(f"Unexpected id2label order: {configured}")

    results = {}
    for name, (text, expected) in PROBES.items():
        probabilities = predict(tokenizer, model, text)
        top = EXPECTED_LABELS[int(probabilities.argmax())]
        passed = top in expected
        results[name] = {
            "text": text,
            "top": top,
            "expected": sorted(expected),
            "passed": passed,
            "probabilities": {
                label: float(probability)
                for label, probability in zip(EXPECTED_LABELS, probabilities)
            },
        }
        print(
            f"{name:17s} top={top:11s} "
            f"prob_sum={probabilities.sum():.6f} passed={passed}"
        )
        if not passed:
            raise AssertionError(
                f"Probe {name} failed: expected {sorted(expected)}, got {top}"
            )

    onnx_report = {"onnxruntime_available": False, "max_diff": None}
    try:
        import onnxruntime as ort
        import torch

        sample = tokenizer(
            "mera haal kaafi kharab hai",
            return_tensors="pt",
            truncation=True,
            max_length=96,
        )
        with torch.no_grad():
            torch_logits = model(
                input_ids=sample["input_ids"],
                attention_mask=sample["attention_mask"],
            ).logits.cpu().numpy()[0]
        session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        start = time.perf_counter()
        ort_logits = session.run(
            ["logits"],
            {
                "input_ids": sample["input_ids"].numpy(),
                "attention_mask": sample["attention_mask"].numpy(),
            },
        )[0][0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        max_diff = float(np.max(np.abs(torch_logits - ort_logits)))
        onnx_report = {
            "onnxruntime_available": True,
            "max_diff": max_diff,
            "latency_ms": elapsed_ms,
        }
        if max_diff > 1e-3:
            raise AssertionError(
                f"PyTorch/ONNX numerical mismatch: max_diff={max_diff}"
            )
    except ImportError:
        pass

    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    for metric_name in (
        "best_epoch",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "val_acc",
        "per_class_f1",
        "classification_report",
        "probe_gate",
    ):
        if metric_name not in metrics:
            raise ValueError(f"metrics_summary.json missing {metric_name}")
    return {
        "model_dir": str(model_dir.resolve()),
        "id2label": configured,
        "probe_gate": results,
        "onnx": onnx_report,
        "metrics_summary": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./urdu_6emotion_verified")
    args = parser.parse_args()
    report = validate(args.model_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
