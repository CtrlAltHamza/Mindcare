"""
ml/common/calibrate.py — V5 / AU7: temperature scaling + abstention threshold, fitted on VALIDATION, reported on TEST.

WHY: softmax confidence is usually over-confident ("all 0.99"). Temperature T divides the logits so confidence matches
accuracy; the abstention threshold then lets the system say "not sure" instead of guessing. Fit on val, evaluate on test —
never fit on the test set.

  python -m ml.common.calibrate --val ml/audio/runs/val_preds.csv --test ml/audio/runs/test_preds.csv --out models/audio/urdu_ser/calibration.json
Input CSV: id,true,pred + z_<label> logits (preferred) or p_<label> probabilities (from train scripts / eval.harness).
"""
import argparse
import csv
import json
import sys

import numpy as np

from eval import metrics as M
from ml.common.trainutils import softmax


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    zc = [c for c in rows[0] if c.startswith("z_")]
    pc = [c for c in rows[0] if c.startswith("p_")]
    labels = [c[2:] for c in (zc or pc)]
    if zc:
        Z = np.array([[float(r[c]) for c in zc] for r in rows])
    else:
        Z = np.log(np.clip(np.array([[float(r[c]) for c in pc] for r in rows]), 1e-9, 1.0))   # softmax(log p / T) == p^(1/T) normalised
    y = np.array([labels.index(r["true"]) if r["true"] in labels else -1 for r in rows])
    ok = y >= 0
    return Z[ok], y[ok], labels


def report(Z, y, T, thr):
    P = softmax(Z / T)
    ans = P.max(1) >= thr if thr is not None else np.ones(len(y), bool)
    return {"n": int(len(y)), "ece": round(M.ece(P, y), 4), "accuracy_all": round(float((P.argmax(1) == y).mean()), 4),
            "coverage": round(float(ans.mean()), 4),
            "accuracy_answered": round(float((P.argmax(1)[ans] == y[ans]).mean()), 4) if ans.any() else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test")
    ap.add_argument("--target-precision", type=float, default=0.9)
    ap.add_argument("--out", default="calibration.json")
    a = ap.parse_args(argv)
    Zv, yv, labels = load(a.val)
    T = M.fit_temperature(Zv, yv)
    pol = M.threshold_for_precision(softmax(Zv / T), yv, a.target_precision)
    out = {"labels": labels, "temperature": round(T, 4), "abstain_threshold": round(pol["threshold"], 4),
           "target_precision": a.target_precision, "threshold_reachable": pol["reachable"],
           "val_before": report(Zv, yv, 1.0, None), "val_after": report(Zv, yv, T, pol["threshold"])}
    if a.test:
        Zt, yt, lt = load(a.test)
        assert lt == labels, "label order differs between val and test files"
        out["test_before"] = report(Zt, yt, 1.0, None)
        out["test_after"] = report(Zt, yt, T, pol["threshold"])       # honest: T and threshold come from VAL only
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
