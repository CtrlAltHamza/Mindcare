"""
test_clinical_report.py — Runs a real end-to-end test across Image + Audio + Text
and prints the full generated Cross-Modal Clinical Report.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath("backend"))

from modules.image_emotion.predictor import predict as predict_image
from modules.audio_emotion.predictor import predict as predict_audio
from modules.fusion.clinical_report import generate_clinical_report
from modules.fusion.labels import to_common
from modules.fusion.runtime import LateFusion
from modules.safety.crisis import detect as detect_crisis
import inference


def find_first_asset(extensions, min_bytes=5000):
    for ext in extensions:
        for path in glob.glob(os.path.join("uploads", "**", ext), recursive=True):
            if os.path.getsize(path) >= min_bytes:
                return path
    return None


def main():
    print("=" * 75)
    print("MINDCARE END-TO-END MULTIMODAL CLINICAL REPORT TEST")
    print("=" * 75)

    sample_img = find_first_asset(["*.jpg", "*.jpeg", "*.png"], min_bytes=10_000)
    sample_aud = find_first_asset(["*.wav", "*.mp3", "*.webm", "*.ogg"], min_bytes=5_000)
    sample_text = "I feel exhausted all the time and cannot focus on my university exams anymore."

    per_modality = {}
    modal_probs = {}

    # 1. Text Pipeline
    print(f"\n[1/3] Analyzing Text: '{sample_text}'")
    crisis = detect_crisis(sample_text)
    trace = inference.predict_pipeline(sample_text)
    per_modality["text"] = {
        "selected_emotion": trace.get("selected_emotion"),
        "emotion_confidence": trace.get("emotion_confidence"),
        "emotion_probabilities": trace.get("emotion_probabilities"),
    }
    modal_probs["text"] = to_common(trace["emotion_probabilities"])

    # 2. Image Pipeline
    if sample_img:
        print(f"[2/3] Analyzing Image: {sample_img}")
        vis_res = predict_image(sample_img)
        per_modality["vision"] = vis_res
        if vis_res.get("probabilities"):
            modal_probs["vision"] = to_common(vis_res["probabilities"])
    else:
        print("[2/3] No image >10KB found in ./uploads — skipping vision.")

    # 3. Audio Pipeline
    if sample_aud:
        print(f"[3/3] Analyzing Audio: {sample_aud}")
        aud_res = predict_audio(sample_aud)
        per_modality["audio"] = aud_res
        if aud_res.get("probabilities"):
            modal_probs["audio"] = to_common(aud_res["probabilities"])
    else:
        print("[3/3] No audio >5KB found in ./uploads — skipping audio.")

    # 4. Fusion & Clinical Report Generation
    fuser = LateFusion(os.path.join("models", "fusion", "stacker.joblib"), 0.40)
    fused = fuser.fuse(modal_probs, crisis)
    report = generate_clinical_report(per_modality, fused, crisis)

    print("\n" + "=" * 75)
    print("GENERATED CLINICAL REPORT OUTPUT")
    print("=" * 75)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
