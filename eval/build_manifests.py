"""
eval/build_manifests.py — Builds clean test manifests for Vision, Audio, and Text
from local datasets in ./uploads so `python -m eval.harness run` works out of the box.
"""
import csv
import glob
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / "eval" / "datasets" / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS = ROOT / "uploads"

random.seed(42)


def build_audio_manifest(max_per_class: int = 8) -> Path:
    out_path = MANIFEST_DIR / "audio_urduser_test.csv"
    label_map = {
        "angry": "angry",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
    }
    rows = []
    urdu_root = UPLOADS / "UrduSER"
    if urdu_root.exists():
        for folder_name, canon_label in label_map.items():
            matches = [
                p for p in urdu_root.rglob("*.wav")
                if p.parent.name.lower() == folder_name
            ]
            random.shuffle(matches)
            for idx, wav in enumerate(matches[:max_per_class]):
                rows.append({
                    "id": f"aud_{canon_label}_{idx:02d}",
                    "input": str(wav),
                    "label": canon_label,
                    "language": "ur",
                    "split": "test",
                })
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "input", "label", "language", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} audio test rows -> {out_path}")
    return out_path


def build_vision_manifest(max_per_class: int = 6) -> Path:
    out_path = MANIFEST_DIR / "vision_test.csv"
    folder_map = {
        "angry": "anger", "anger": "anger",
        "disgust": "disgust",
        "fear": "fear",
        "happy": "happy", "happiness": "happy",
        "neutral": "neutral",
        "sad": "sad", "sadness": "sad",
        "surprise": "surprise",
    }
    by_label = {v: [] for v in set(folder_map.values())}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img in UPLOADS.rglob(ext):
            parent = img.parent.name.lower()
            if parent in folder_map and img.stat().st_size > 2000:
                by_label[folder_map[parent]].append(img)

    rows = []
    for lbl, imgs in sorted(by_label.items()):
        random.shuffle(imgs)
        for idx, p in enumerate(imgs[:max_per_class]):
            rows.append({
                "id": f"vis_{lbl}_{idx:02d}",
                "input": str(p),
                "label": lbl,
                "split": "test",
            })
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "input", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} vision test rows -> {out_path}")
    return out_path


def build_text_manifest() -> Path:
    out_path = MANIFEST_DIR / "text_test.csv"
    samples = [
        ("I feel completely drained and hopeless about my semester grades.", "sad"),
        ("Everything feels heavy lately, I have no energy to get out of bed.", "sad"),
        ("Mujhe bohot udaasi mehsoos ho rahi hai, kuch acha nahi lag raha.", "sad"),
        ("My heart won't stop racing before tomorrow's viva and I can't breathe.", "anxious"),
        ("I am constantly worrying about failing my final year project.", "anxious"),
        ("Bohat ghabrahat aur tension ho rahi hai exams ki wajah se.", "anxious"),
        ("I am furious that nobody listens when I ask for help at home.", "angry"),
        ("This unfair grading policy makes me so frustrated and mad.", "angry"),
        ("I finally passed my defense and feel so relieved and grateful!", "happy"),
        ("Had a peaceful walk on campus with friends today, feeling great.", "happy"),
        ("Attended my morning lecture and completed my lab assignment on time.", "normal"),
        ("Just reviewing notes in the library before heading back to the hostel.", "normal"),
    ]
    rows = [
        {"id": f"txt_{i:02d}", "input": text, "label": lbl, "split": "test"}
        for i, (text, lbl) in enumerate(samples)
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "input", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} text test rows -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_audio_manifest()
    build_vision_manifest()
    build_text_manifest()
