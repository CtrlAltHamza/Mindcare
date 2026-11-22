"""
ml/vision/baseline_eval.py — V1: evaluate the CURRENT face-emotion model on a manifest and diagnose label-order problems.

  python -m ml.vision.baseline_eval --manifest eval/datasets/manifests/vision_v1.csv --split test --name vit_current
Prints the confusion matrix and, if the best one-to-one class matching is not the identity, says which classes look swapped
(this is how the 'happy -> sad' bug is caught in 30 seconds).
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

from eval import harness

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def diagnose(preds_csv: str, labels=LABELS) -> None:
    from scipy.optimize import linear_sum_assignment
    rows = list(csv.DictReader(open(preds_csv, encoding="utf-8", newline="")))
    cm = np.zeros((len(labels), len(labels)))
    for r in rows:
        if r["pred"] in labels and r["true"] in labels:
            cm[labels.index(r["true"]), labels.index(r["pred"])] += 1
    print("confusion (rows=true, cols=pred):", labels)
    print(cm.astype(int))
    ri, ci = linear_sum_assignment(-cm)
    swapped = [(labels[i], labels[j]) for i, j in zip(ri, ci) if i != j and cm[i, j] > 0]
    if swapped:
        print("LABEL-ORDER WARNING: best matching is not the identity ->", swapped,
              "\n  set MINDCARE_FACE_LABEL_ORDER or retrain with the label-safe train_ensemble.py")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default="vit_current")
    ap.add_argument("--level", default="L1")
    a = ap.parse_args(argv)
    rc = harness.main(["run", "--adapter", "vision", "--manifest", a.manifest, "--split", a.split, "--name", a.name,
                       "--level", a.level, "--labels", ",".join(LABELS)])
    newest = sorted(glob.glob(os.path.join(harness.RESULTS, f"vision_{a.level}_{a.name}_*.preds.csv")))
    if newest:
        diagnose(newest[-1])
    return rc


if __name__ == "__main__":
    sys.exit(main())
