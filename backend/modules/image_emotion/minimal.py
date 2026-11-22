"""
verify_minimal_vision.py — Tests MindCare's upgraded image pipeline on a minimal
subset (2 samples per class) of your existing AffectNet / FER2013 dataset in ./uploads.

Verifies:
  1. Dataset scanner compatibility (_scan_affectnet / _scan_fer2013)
  2. Real clinical indicator extraction (affective_flatness, psychomotor_slumping,
     masked_affect, upper_face_tension) across different emotion classes
  3. RTX 6GB VRAM usage and inference latency per image
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch

sys.path.insert(0, os.path.abspath("backend"))

from modules.image_emotion.predictor import _predict_from_bgr
from modules.image_emotion.train_ensemble import _scan_affectnet, _scan_fer2013


def find_dataset_dir(root: Path, aliases):
    if not root.exists():
        return None
    for entry in root.rglob("*"):
        if entry.is_dir() and entry.name.lower() in aliases:
            return entry
    return None


def main():
    print("=" * 75)
    print("MINDCARE MINIMAL DATASET CLINICAL FEATURE VERIFICATION")
    print("=" * 75)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_properties(0).name
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU Active : {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("GPU Active : None (Running on CPU)")

    data_root = Path("./uploads")
    an_dir = find_dataset_dir(data_root, {"affectnet", "affect_net"})
    fer_dir = find_dataset_dir(data_root, {"fer2013", "fer-2013", "fer_2013"})

    samples = []
    if an_dir:
        samples.extend(_scan_affectnet(an_dir))
    if fer_dir:
        samples.extend(_scan_fer2013(fer_dir))

    # Filter out memory-only CSV rows so we test actual image files on disk
    disk_samples = [s for s in samples if not s.path.startswith("mem://") and os.path.exists(s.path)]
    if not disk_samples:
        print("No disk images found in AffectNet/FER2013 folders under ./uploads.")
        return

    # Pick up to 2 samples per emotion class for a fast minimal batch (~14 images total)
    minimal_subset = []
    counts = defaultdict(int)
    for s in disk_samples:
        if counts[s.label] < 2:
            minimal_subset.append(s)
            counts[s.label] += 1
        if len(minimal_subset) >= 14:
            break

    print(f"Running clinical feature extraction on {len(minimal_subset)} minimal dataset images...\n")

    t0 = time.perf_counter()
    for idx, sample in enumerate(minimal_subset, 1):
        img_bgr = cv2.imread(sample.path)
        if img_bgr is None:
            continue

        # If AffectNet YOLO bbox exists, crop slightly padded region so face detector finds it cleanly
        if sample.bbox is not None:
            h, w = img_bgr.shape[:2]
            x1, y1, x2, y2 = sample.bbox
            px1, py1 = max(0, int((x1 - 0.2) * w)), max(0, int((y1 - 0.2) * h))
            px2, py2 = min(w, int((x2 + 0.2) * w)), min(h, int((y2 + 0.2) * h))
            if px2 > px1 and py2 > py1:
                img_bgr = img_bgr[py1:py2, px1:px2]

        res = _predict_from_bgr(img_bgr)
        ci = res.get("clinical_indicators", {})

        print(f"[{idx:02d}] Ground Truth: {sample.label:<10} | Pred: {str(res.get('emotion')):<8} "
              f"(conf={res.get('confidence', 0.0):.2f}) | Face={res.get('face_detected')}")
        print(f"     -> Clinical Indicators: Flatness={ci.get('affective_flatness'):.3f} | "
              f"Slumping={ci.get('psychomotor_slumping'):.3f} | "
              f"MaskedSmile={ci.get('masked_affect'):.3f} | "
              f"Tension={ci.get('upper_face_tension'):.3f}")
        if ci.get("evidence"):
            print(f"     -> Evidence: {ci['evidence']}")

    elapsed = time.perf_counter() - t0
    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\nDone in {elapsed:.2f}s ({elapsed/max(1, len(minimal_subset)):.2f}s/img) | Peak VRAM: {peak_mb:.1f} MB")
    else:
        print(f"\nDone in {elapsed:.2f}s ({elapsed/max(1, len(minimal_subset)):.2f}s/img)")


if __name__ == "__main__":
    main()
