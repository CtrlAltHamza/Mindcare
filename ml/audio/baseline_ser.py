"""
ml/audio/baseline_ser.py — AU2 baseline speech-emotion model: MFCC + prosody features -> SVM.

WHY: the fine-tuned XLS-R model (AU3) must beat this classical baseline to be justified. Always evaluate with a
SPEAKER-INDEPENDENT split (eval/make_splits.py --group-regex).
Manifest columns: id,input,label,group,split (input = wav path).
  python -m ml.audio.baseline_ser --manifest eval/datasets/manifests/audio_v1.csv --name svm_mfcc --level L1
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from eval import harness

SR = 16000


def features(path: str) -> np.ndarray:
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = y[: SR * 8]
    if len(y) < 2048:
        y = np.pad(y, (0, 2048 - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=1024, hop_length=256)
    d = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=SR, frame_length=1024, hop_length=256)
    voiced = f0[rms[: len(f0)] > 0.5 * np.median(rms)] if len(rms) else f0
    st = lambda v: [float(np.mean(v)), float(np.std(v))] if len(v) else [0.0, 0.0]
    cen = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=1024, hop_length=256)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]
    return np.nan_to_num(np.array(list(mfcc.mean(1)) + list(mfcc.std(1)) + list(d.mean(1)) + st(rms) + st(voiced) +
                                   st(cen) + st(zcr), dtype=np.float64))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", default="svm_mfcc")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--out-dir", default="ml/audio/runs")
    a = ap.parse_args(argv)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8-sig", newline="")))
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == a.eval_split]
    if not tr or not te:
        print("need non-empty train and eval splits")
        return 2
    Xtr = np.stack([features(r["input"]) for r in tr])
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4.0, probability=True, class_weight="balanced", random_state=0))
    clf.fit(Xtr, [r["label"] for r in tr])
    classes = list(clf.classes_)
    os.makedirs(a.out_dir, exist_ok=True)
    preds = os.path.join(a.out_dir, f"{a.name}.preds.csv")
    with open(preds, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "pred", "latency_ms"] + [f"p_{c}" for c in classes])
        for r in te:
            t0 = time.perf_counter()
            p = clf.predict_proba(features(r["input"])[None])[0]
            w.writerow([r.get("id", ""), r["label"], classes[int(np.argmax(p))], round((time.perf_counter() - t0) * 1000, 1)] +
                       [round(float(x), 6) for x in p])
    return harness.main(["score", "--preds", preds, "--module", "audio", "--name", a.name, "--level", a.level])


if __name__ == "__main__":
    sys.exit(main())
