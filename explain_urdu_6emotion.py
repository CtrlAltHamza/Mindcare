import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = (
        text.replace("ي", "ی")
        .replace("ى", "ی")
        .replace("ك", "ک")
        .replace("ه", "ہ")
        .replace("ۀ", "ہ")
        .replace("ة", "ہ")
    )
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class DualBackendExplainer:
    def __init__(self, model_dir: str, backend: str = "pytorch"):
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.labels = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]

        with open(self.model_dir / "label_mapping.json", "r", encoding="utf-8") as handle:
            mapping = json.load(handle)
        if mapping.get("labels"):
            self.labels = mapping["labels"]

        if backend == "onnx":
            import onnxruntime as ort
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            )
            self.session = ort.InferenceSession(
                str(self.model_dir / "model.onnx"),
                providers=["CPUExecutionProvider"],
            )
        else:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            ).to(self.device)
            self.model.eval()

    def probs(self, text: str) -> np.ndarray:
        clean = norm_text(text)
        encoded = self.tokenizer(
            clean,
            return_tensors="pt",
            truncation=True,
            max_length=96,
        )
        if self.backend == "onnx":
            feeds = {
                "input_ids": encoded["input_ids"].numpy(),
                "attention_mask": encoded["attention_mask"].numpy(),
            }
            logits = np.asarray(self.session.run(["logits"], feeds)[0])
        else:
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.no_grad():
                logits = self.model(**encoded).logits.detach().cpu().numpy()
        logits = logits - logits.max(axis=-1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits[0] / exp_logits[0].sum()

    def explain(self, text: str, target_emotion: str = None, top_k: int = 8):
        base_probs = self.probs(text)
        target = (
            self.labels.index(target_emotion)
            if target_emotion in self.labels
            else int(np.argmax(base_probs))
        )
        target_name = self.labels[target]
        tokens = re.findall(r"[A-Za-z0-9']+|[\u0600-\u06FF]+", norm_text(text))
        attributions = []
        for index, token in enumerate(tokens):
            occluded_tokens = tokens[:index] + tokens[index + 1:]
            occluded_text = " ".join(occluded_tokens)
            occluded_probs = self.probs(occluded_text)
            delta = float(base_probs[target] - occluded_probs[target])
            attributions.append({"token": token, "attribution": delta})
        attributions.sort(key=lambda item: abs(item["attribution"]), reverse=True)
        return {
            "target_emotion": target_name,
            "base_probability": float(base_probs[target]),
            "base_probabilities": {
                label: float(probability)
                for label, probability in zip(self.labels, base_probs)
            },
            "attributions": attributions[:top_k],
        }


def plot_explanations(results, output_path: Path):
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 3.2 * len(results)), squeeze=False)
    for axis, (name, result) in zip(axes[:, 0], results.items()):
        attributions = result["attributions"]
        tokens = [item["token"] for item in attributions]
        values = [item["attribution"] for item in attributions]
        colors = ["#D62728" if value >= 0 else "#1F77B4" for value in values]
        axis.barh(tokens, values, color=colors)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(
            f"{name}: target={result['target_emotion']} "
            f"(base={result['base_probability']:.3f})"
        )
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./urdu_6emotion_verified")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument(
        "--texts",
        nargs="*",
        default=[
            "mujhe bohat udas aur akela mehsoos ho raha hai",
            "mujhe dar nahi hai aur ab koi fikar nahi hai",
            "میں بہت اداس ہوں اور میرا دل ٹوٹ گیا ہے",
        ],
    )
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--output-png",
        default="./urdu_6emotion_verified/plots/explainability_samples.png",
    )
    args = parser.parse_args()

    explainer = DualBackendExplainer(args.model_dir, args.backend)
    results = {}
    for index, text in enumerate(args.texts):
        name = f"sample_{index + 1}"
        result = explainer.explain(text)
        results[name] = {
            "text": text,
            **result,
        }
        print(
            json.dumps(
                results[name],
                ensure_ascii=False,
                indent=2,
            )
        )

    output_png = Path(args.output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plot_explanations(
        {name: value for name, value in results.items()},
        output_png,
    )
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
