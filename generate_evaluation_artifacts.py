"""Create high-resolution charts from recorded MindCare evaluation artifacts.

Missing labels or paired test results are shown as missing, never filled with
made-up performance values.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evaluation_plots"
OUT.mkdir(parents=True, exist_ok=True)

TEXT_NAMES = [
    "Well-being", "Stress", "Attention / behavior", "Worry",
    "Low mood / fatigue", "Interpersonal strain", "Persistent distress", "Safety concern",
]
TEXT_LABELS = {
    "normal": 0, "wellness": 0, "fitness": 0, "meditation": 0, "jokes": 0,
    "stress": 1, "mild stress": 1, "relationships": 1, "life stress": 1,
    "adhd": 2, "autism": 2, "behavioral": 2,
    "anxiety": 3, "health anxiety": 3, "social anxiety": 3,
    "depression": 4, "depressed": 4, "bipolar": 4, "ptsd": 4,
    "bpd": 5, "lonely": 5, "personality disorder": 5,
    "schizophrenia": 6, "addiction": 6, "alcoholism": 6,
    "suicidal": 7, "suicide": 7, "suicidewatch": 7,
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _audio_counts() -> dict[str, int]:
    root = ROOT / "uploads" / "UrduSER"
    counts: dict[str, int] = {}
    if root.is_dir():
        for audio_path in root.rglob("*.wav"):
            label = audio_path.parent.name
            counts[label] = counts.get(label, 0) + 1
    return counts


def _text_counts() -> list[int]:
    path = ROOT / "MindCare_Retraining_Artifacts" / "reports" / "class_statistics.csv"
    if not path.is_file():
        return [0] * 8
    counts = [0] * 8
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            target = TEXT_LABELS.get(row.get("label", "").strip().lower())
            if target is not None:
                counts[target] += int(row["samples"])
    return counts


def plot_dataset_distribution() -> None:
    audio = _audio_counts()
    text = _text_counts()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    if audio:
        labels = list(audio)
        axes[0].bar(labels, [audio[label] for label in labels], color="#5286c8")
        axes[0].set_title("Urdu SER audio corpus (local WAV counts)")
        axes[0].tick_params(axis="x", rotation=35)
        axes[0].set_ylabel("Files")
    else:
        axes[0].text(0.5, 0.5, "No local Urdu audio corpus found", ha="center", va="center")
        axes[0].set_title("Audio class counts unavailable")
    axes[0].text(
        0.02, 0.98, "EMO-DB and RAVDESS counts are not present in the workspace.",
        transform=axes[0].transAxes, va="top", fontsize=9,
    )
    axes[1].bar(TEXT_NAMES, text, color="#59a17a")
    axes[1].set_title("8-class text training distribution")
    axes[1].set_ylabel("Samples")
    axes[1].tick_params(axis="x", rotation=35)
    fig.suptitle("Observed dataset class counts (not a clinical prevalence estimate)")
    fig.tight_layout()
    fig.savefig(OUT / "01_dataset_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _history(path: Path) -> dict[str, Any]:
    data = _read_json(path)
    return data if isinstance(data, dict) else {}


def plot_training_curves() -> None:
    runs = [
        ("Saved text run A", ROOT / "MindCare_Retraining_Artifacts" / "reports" / "sbert_bilstm_ensemble_history.json"),
        ("Saved text run B", ROOT / "mindcare_outputs" / "reports" / "sbert_bilstm_ensemble_history.json"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, path in runs:
        history = _history(path)
        if history.get("train_loss"):
            epochs = np.arange(1, len(history["train_loss"]) + 1)
            axes[0].plot(epochs, history["train_loss"], label=f"{label} train")
        if history.get("val_loss"):
            epochs = np.arange(1, len(history["val_loss"]) + 1)
            axes[0].plot(epochs, history["val_loss"], linestyle="--", label=f"{label} validation")
        if history.get("val_macro_f1"):
            epochs = np.arange(1, len(history["val_macro_f1"]) + 1)
            axes[1].plot(epochs, history["val_macro_f1"], marker=".", label=label)

    audit = _read_json(OUT / "model_quality_audit.json")
    upgrade = (audit.get("text") or {}).get("upgrade") or {}
    history = upgrade.get("history", [])
    if history:
        epochs = np.arange(1, len(history) + 1)
        axes[0].plot(epochs, [item["train_loss"] for item in history], label="Upgrade train")
        axes[0].plot(epochs, [item["val_loss"] for item in history], linestyle="--", label="Upgrade validation")
        axes[1].plot(epochs, [item["val_macro_f1"] for item in history], marker=".", label="Upgrade")

    axes[0].set_title("Text-model loss by saved training run")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Available validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    for axis in axes:
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=8)
    text_report = audit.get("text") or {}
    text_metrics = text_report.get("post_upgrade_metrics") or text_report.get("metrics") or {}
    metric_note = (
        f"Audited validation: accuracy {text_metrics['accuracy']:.3f}, "
        f"Macro-F1 {text_metrics['macro_f1']:.3f}, ECE {text_metrics['ece_15']:.3f}"
        if {"accuracy", "macro_f1", "ece_15"}.issubset(text_metrics)
        else "Text validation metrics unavailable"
    )
    fig.suptitle(f"Recorded text history; audio epoch curves were not saved\n{metric_note}")
    fig.tight_layout()
    fig.savefig(OUT / "02_training_convergence_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _latest_modality_scores() -> dict[str, tuple[float, float]]:
    path = ROOT / "eval" / "results" / "runs.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    result = {}
    for module, label in (("vision", "Vision"), ("audio", "Audio"), ("text", "Text")):
        rows = frame[frame["module"].astype(str).str.lower() == module].sort_values("timestamp_utc")
        if not rows.empty and pd.notna(rows.iloc[-1].get("macro_f1_strict")):
            result[label] = (
                float(rows.iloc[-1]["macro_f1_strict"]),
                float(rows.iloc[-1].get("coverage", 0.0)),
            )
    return result


def plot_confusion_and_ablation() -> None:
    source = ROOT / "eval" / "results" / "audio_L1_audio_urduser_boosted_20261120-231605.json"
    metrics = _read_json(source).get("metrics", {})
    confusion = np.asarray(metrics.get("confusion_matrix", []), dtype=int)
    labels = metrics.get("confusion_labels", [])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    if confusion.ndim == 2 and confusion.shape[0] == len(labels):
        image = axes[0].imshow(confusion, cmap="Blues")
        axes[0].set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Observed")
        for row in range(confusion.shape[0]):
            for column in range(confusion.shape[1]):
                axes[0].text(column, row, str(confusion[row, column]), ha="center", va="center")
        fig.colorbar(image, ax=axes[0], fraction=0.046)
        axes[0].set_title(
            "Recorded 4-class Urdu test matrix\n"
            "Six-class anxious/fear vs surprise unavailable"
        )
    else:
        axes[0].text(0.5, 0.5, "No compatible recorded confusion matrix", ha="center", va="center")
        axes[0].set_title("Confusion matrix unavailable")
    scores = _latest_modality_scores()
    names = ["Vision", "Audio", "Text", "Semantic-first fusion"]
    values = [scores[name][0] if name in scores else np.nan for name in names]
    bars = axes[1].bar(names, [value if np.isfinite(value) else 0 for value in values],
                       color=["#8a79bd", "#d18b52", "#59a17a", "#777777"])
    for bar, name, value in zip(bars, names, values):
        if np.isfinite(value):
            coverage = scores[name][1]
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                         f"{value:.2f}\ncoverage {coverage:.0%}", ha="center", fontsize=8)
        else:
            axes[1].text(bar.get_x() + bar.get_width() / 2, 0.04, "no paired run", ha="center", fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Strict Macro-F1")
    axes[1].set_title(
        "Independent module runs (not paired)\n"
        "Scores are not directly comparable"
    )
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle("Recorded confusion and modality evidence")
    fig.tight_layout()
    fig.savefig(OUT / "03_ablation_and_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_acoustic_prosody() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    features = ["f0_mean_hz", "pitch_std_semitones", "pause_ratio", "backspace_rate", "mean_pause_ms"]
    axes[0].axis("off")
    axes[0].text(
        0.02, 0.96,
        "No labeled low-/high-distress cohort was found for these measurements:\n\n"
        + "\n".join(f"- {feature}" for feature in features),
        va="top", fontsize=11,
    )
    axes[0].set_title("Feature samples unavailable")
    axes[1].axis("off")
    axes[1].text(
        0.5, 0.5,
        "No violin/box distributions drawn.\n"
        "Unlabeled uploads and unpaired evaluation files are not treated as distress labels.",
        ha="center", va="center", wrap=True, fontsize=11,
    )
    axes[1].set_title("Group comparison not supported by current data")
    fig.suptitle("Observed acoustic/typing feature distribution evidence")
    fig.tight_layout()
    fig.savefig(OUT / "04_acoustic_prosody_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_explainability_summary() -> None:
    fig = plt.figure(figsize=(15, 6))
    left = fig.add_subplot(1, 3, 1)
    radar = fig.add_subplot(1, 3, 2, projection="polar")
    right = fig.add_subplot(1, 3, 3)

    left.axis("off")
    left.text(
        0.03, 0.96,
        "Phrase-level model attributions are not saved.\n"
        "No Urdu/English phrases are generated for this chart.",
        va="top", fontsize=11,
    )
    left.set_title("Token attribution")

    axes_names = [
        "Affect flatness", "Tension", "Speech pace",
        "Pause pattern", "Masked affect", "Movement",
    ]
    angles = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False).tolist()
    radar.set_xticks(angles, axes_names)
    radar.set_yticks([0.25, 0.5, 0.75, 1.0], labels=["", "", "", ""])
    radar.set_ylim(0, 1)
    radar.set_title("6 behavioral indicators\n(no labeled cohort values)", pad=18)

    right.axis("off")
    right.text(
        0.5, 0.55,
        "Paired audio–visual probabilities are unavailable.\n"
        "Cross-modal congruence is therefore unmeasured.",
        ha="center", va="center", wrap=True, fontsize=11,
    )
    right.set_title("Cross-modal similarity")
    fig.suptitle("Explainability evidence availability (no diagnostic interpretation)")
    fig.tight_layout()
    fig.savefig(OUT / "05_xai_explainability_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_dataset_distribution()
    plot_training_curves()
    plot_confusion_and_ablation()
    plot_acoustic_prosody()
    plot_explainability_summary()
    print(f"Generated five 300-DPI charts in {OUT}")


if __name__ == "__main__":
    main()
