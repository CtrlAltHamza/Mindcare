import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
DISTRESS_LABELS = {"sad", "anxious", "frustrated", "angry"}
WORD_RE = re.compile(r"[A-Za-z0-9']+|[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = (
        text.replace("ي", "ی")
        .replace("ى", "ی")
        .replace("ك", "ک")
        .replace("ه", "ہ")
        .replace("ۀ", "ہ")
        .replace("ة", "ہ")
    )
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_subword_tokens(tokens):
    """Merge SentencePiece and WordPiece fragments into readable words."""
    words = []
    current = ""
    sentencepiece = any(str(token).startswith("▁") for token in tokens)
    for token in tokens:
        token = str(token)
        if token in {"<s>", "</s>", "<pad>", "[CLS]", "[SEP]", "[PAD]"}:
            continue
        if token.startswith("##"):
            current += token[2:]
        elif token.startswith("▁"):
            if current:
                words.append(current)
            current = token[1:]
        elif sentencepiece:
            current += token
        elif current:
            words.append(current)
            current = token
        else:
            current = token
    if current:
        words.append(current)
    return words


class ModelRunner:
    def __init__(self, model_dir: Path, backend: str, device: str):
        self.model_dir = model_dir
        self.backend = backend
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
        self.config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        if self.config.num_labels != len(LABELS):
            raise ValueError(f"Expected {len(LABELS)} labels, found {self.config.num_labels}.")
        configured_labels = [
            str(self.config.id2label.get(index, self.config.id2label.get(str(index), ""))).lower()
            for index in range(len(LABELS))
        ]
        if configured_labels != LABELS:
            raise ValueError(
                f"Checkpoint label order {configured_labels!r} does not match {LABELS!r}."
            )
        self.multi_label = self.config.problem_type == "multi_label_classification"
        self.max_length = int(getattr(self.config, "mindcare_max_length", 160))
        self.model = None
        self.session = None
        if backend == "pytorch":
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir),
                local_files_only=True,
            ).to(device).eval()
            self.config = self.model.config
            self.multi_label = self.config.problem_type == "multi_label_classification"
        else:
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(model_dir / "model.onnx"),
                providers=["CPUExecutionProvider"],
            )

    def logits(self, texts, batch_size=16):
        rows = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer(
                [normalize_text(text) for text in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            if self.backend == "onnx":
                output = self.session.run(
                    ["logits"],
                    {
                        "input_ids": encoded["input_ids"].numpy(),
                        "attention_mask": encoded["attention_mask"].numpy(),
                    },
                )[0]
            else:
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                with torch.inference_mode():
                    output = self.model(**encoded).logits.detach().cpu().numpy()
            rows.extend(np.asarray(output))
        return np.asarray(rows)


def probabilities(logits, multi_label=False):
    logits = np.asarray(logits, dtype=np.float64)
    if multi_label:
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    logits -= logits.max(axis=-1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=-1, keepdims=True)


def explain_text(runner: ModelRunner, text: str):
    clean_text = normalize_text(text)
    words = [match.group(0) for match in WORD_RE.finditer(clean_text)]
    full_logits = runner.logits([clean_text])[0]
    full_probs = probabilities(full_logits, runner.multi_label)
    target_index = int(full_probs.argmax())
    target_label = LABELS[target_index]
    merged_tokens = merge_subword_tokens(runner.tokenizer.tokenize(clean_text))

    standalone_logits = runner.logits(words) if words else np.empty((0, len(LABELS)))
    standalone_probs = probabilities(standalone_logits, runner.multi_label) if len(words) else standalone_logits
    removed_texts = []
    for match in WORD_RE.finditer(clean_text):
        removed_texts.append(
            re.sub(r"\s+", " ", clean_text[:match.start()] + " " + clean_text[match.end():]).strip()
        )
    removed_logits = runner.logits(removed_texts) if removed_texts else np.empty((0, len(LABELS)))
    removed_probs = probabilities(removed_logits, runner.multi_label) if len(removed_texts) else removed_logits

    base_distress = float(sum(full_probs[LABELS.index(label)] for label in DISTRESS_LABELS))
    per_word = []
    for word, standalone, without in zip(words, standalone_probs, removed_probs):
        distress_without = float(sum(without[LABELS.index(label)] for label in DISTRESS_LABELS))
        per_word.append({
            "word": word,
            "standalone_probabilities": {
                label: float(prob) for label, prob in zip(LABELS, standalone)
            },
            "delta_distress": base_distress - distress_without,
            "delta_target_class": float(full_probs[target_index] - without[target_index]),
            "contextual_delta": float(full_probs[target_index] - without[target_index]),
            "target_class": target_label,
        })

    positive = float(sum(max(item["delta_distress"], 0.0) for item in per_word))
    negative = float(sum(min(item["delta_distress"], 0.0) for item in per_word))
    return {
        "text": text,
        "target_class": target_label,
        "merged_tokenizer_words": merged_tokens,
        "full_sentence_probabilities": {
            label: float(prob) for label, prob in zip(LABELS, full_probs)
        },
        "word_analysis": per_word,
        "semantic_weight_totals": {
            "total_positive_support_weight": positive,
            "total_negative_dampening_weight": negative,
            "net_semantic_distress_weight": positive + negative,
            "total_positive_weight": positive,
            "total_negative_weight": negative,
            "net_semantic_weight": positive + negative,
            "full_sentence_distress_probability": base_distress,
        },
    }


def export_onnx(runner: ModelRunner, output_path: Path):
    if runner.backend != "pytorch":
        raise ValueError("ONNX export requires --backend pytorch.")
    sample = runner.tokenizer(
        "mujhe bohat udaas mehsoos ho raha hai",
        return_tensors="pt",
        truncation=True,
        max_length=runner.max_length,
    )
    export_model = runner.model.to("cpu").eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        (sample["input_ids"], sample["attention_mask"]),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    runner.model.to(runner.device)
    print(f"ONNX model exported: {output_path}")

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )
    sample_text = "mujhe bohat udaas mehsoos ho raha hai"
    encoded = runner.tokenizer(
        sample_text,
        return_tensors="pt",
        truncation=True,
        max_length=runner.max_length,
    )
    with torch.inference_mode():
        torch_logits = runner.model(
            input_ids=encoded["input_ids"].to(runner.device),
            attention_mask=encoded["attention_mask"].to(runner.device),
        ).logits.detach().cpu().numpy()[0]
    started = time.perf_counter()
    onnx_logits = session.run(
        ["logits"],
        {
            "input_ids": encoded["input_ids"].numpy(),
            "attention_mask": encoded["attention_mask"].numpy(),
        },
    )[0][0]
    latency_ms = (time.perf_counter() - started) * 1000.0
    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    print(f"ONNX parity max_diff={max_diff:.8f}; CPU latency={latency_ms:.3f} ms")
    if max_diff >= 1e-3:
        raise RuntimeError(f"ONNX/PyTorch parity failed: max_abs_diff={max_diff:.8f} (limit 1e-3)")
    return {
        "onnxruntime_available": True,
        "max_diff": max_diff,
        "max_abs_diff": max_diff,
        "latency_ms": latency_ms,
    }


def save_explainability_artifacts(model_dir: Path, reports, export_summary=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = model_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    sample_count = len(reports)
    fig, axes = plt.subplots(sample_count, 1, figsize=(10, max(3, sample_count * 3)))
    if sample_count == 1:
        axes = [axes]
    for axis, report in zip(axes, reports):
        words = report["word_analysis"]
        selected = sorted(words, key=lambda row: abs(row["contextual_delta"]), reverse=True)[:12]
        selected.reverse()
        axis.barh(
            [row["word"] for row in selected],
            [row["contextual_delta"] for row in selected],
            color=["#E76F51" if row["contextual_delta"] >= 0 else "#457B9D" for row in selected],
        )
        axis.axvline(0.0, color="#555", linewidth=0.8)
        axis.set_title(f"{report['target_class']} · {report['text'][:72]}")
        axis.set_xlabel("Contextual leave-one-word-out contribution")
    fig.tight_layout()
    fig.savefig(plots_dir / "explainability_samples.png", dpi=160)
    plt.close(fig)

    report_path = model_dir / "xai_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"onnx": export_summary, "explanations": reports},
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return report_path, plots_dir / "explainability_samples.png"


def main():
    parser = argparse.ArgumentParser(
        description="Export the Urdu six-emotion checkpoint and inspect word-level XAI."
    )
    parser.add_argument("--model-dir", default="./urdu_6emotion_verified")
    parser.add_argument("--backend", choices=("pytorch", "onnx"), default="pytorch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument(
        "--text",
        action="append",
        default=[],
        help="Text to explain; repeat for multiple samples.",
    )
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    runner = ModelRunner(model_dir, args.backend, args.device)
    export_summary = None
    if args.export_onnx:
        export_summary = export_onnx(runner, model_dir / "model.onnx")

    texts = args.text or [
        "Merey pas karney ko kuch ni hai, mujhe lagta hai sab kuch khatam hujayga",
        "sab kuch khaali hai aur kuch samajh nahi aa raha",
        "mujhe dar nahi hai aur ab koi fikar nahi hai",
    ]
    reports = []
    for text in texts:
        report = explain_text(runner, text)
        reports.append(report)
        print(f"\nInput: {text}")
        print("Merged tokenizer subwords:", " ".join(report["merged_tokenizer_words"]))
        print("Full sentence probabilities:", json.dumps(report["full_sentence_probabilities"], ensure_ascii=False))
        for row in report["word_analysis"]:
            print(
                f"  {row['word']}: P={json.dumps(row['standalone_probabilities'], ensure_ascii=False)} "
                f"delta_distress={row['delta_distress']:+.5f} "
                f"delta_target_class={row['delta_target_class']:+.5f}"
            )
        totals = report["semantic_weight_totals"]
        print(f"Total Positive/Support Weight: {totals['total_positive_support_weight']:+.5f}")
        print(f"Total Negative/Dampening Weight: {totals['total_negative_dampening_weight']:+.5f}")
        print(f"Net Semantic Distress Weight: {totals['net_semantic_distress_weight']:+.5f}")

    report_path, plot_path = save_explainability_artifacts(
        model_dir, reports, export_summary
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {"onnx": export_summary, "explanations": reports},
                handle,
                ensure_ascii=False,
                indent=2,
            )
    print(f"XAI report saved: {report_path}")
    print(f"XAI plot saved: {plot_path}")


if __name__ == "__main__":
    main()
