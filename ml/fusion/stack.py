"""
ml/fusion/stack.py — F1: calibrated late fusion by STACKING, with full ablation over modality subsets.

Input CSV (one row per multimodal sample):  id,true,split,  and per modality m in {text,vision,audio}:
    <m>_present (0/1)  and  <m>_p_<label> (calibrated probability)       [missing modality -> present=0]
  python -m ml.fusion.stack --data fusion_val_test.csv --fit-split val --eval-split test --out ml/fusion/runs
Method: features = per modality [log(p), present]; multinomial logistic regression per modality SUBSET (so 'audio+text'
is trained as audio+text, not as 'all with audio zeroed'). Reports macro-F1 for every subset + paired bootstrap CI of
(fusion - best single modality). If fusion does not help, the table says so — report it honestly.
"""
import argparse
import csv
import itertools
import json
import os
import sys
from typing import Dict, List

import numpy as np

from eval import metrics as M

MODS = ["text", "vision", "audio"]


def load(path: str):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    labels = sorted({r["true"] for r in rows})
    pcols = {m: [f"{m}_p_{l}" for l in labels] for m in MODS}
    return rows, labels, pcols


def features(rows, labels, pcols, mods: List[str]) -> np.ndarray:
    F = []
    for r in rows:
        f = []
        for m in mods:
            pres = float(r.get(f"{m}_present", 0) or 0)
            p = np.array([float(r.get(c, 0) or 0) for c in pcols[m]]) if pres else np.full(len(labels), 1.0 / len(labels))
            f += list(np.log(np.clip(p, 1e-6, 1.0)) * pres) + [pres]
        F.append(f)
    return np.array(F)


def fit_predict(rows_fit, rows_eval, labels, pcols, mods):
    from sklearn.linear_model import LogisticRegression
    Xf, Xe = features(rows_fit, labels, pcols, mods), features(rows_eval, labels, pcols, mods)
    yf = [r["true"] for r in rows_fit]
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xf, yf)
    P = clf.predict_proba(Xe)
    classes = list(clf.classes_)
    return clf, [classes[i] for i in P.argmax(1)], P


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fit-split", default="val")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--out", default="ml/fusion/runs")
    a = ap.parse_args(argv)
    rows, labels, pcols = load(a.data)
    fit = [r for r in rows if r["split"] == a.fit_split]
    ev = [r for r in rows if r["split"] == a.eval_split]
    if not fit or not ev:
        print("need non-empty fit and eval splits")
        return 2
    y = [r["true"] for r in ev]
    table: Dict[str, Dict] = {}
    preds: Dict[str, List[str]] = {}
    models = {}
    for k in range(1, len(MODS) + 1):
        for sub in itertools.combinations(MODS, k):
            clf, pred, _ = fit_predict(fit, ev, labels, pcols, list(sub))
            key = "+".join(sub)
            preds[key], models[key] = pred, clf
            cm = M.confusion_matrix(y, pred, labels)
            table[key] = {"macro_f1": round(M.macro_f1_from_cm(cm, labels), 4), "accuracy": round(M.accuracy(y, pred), 4)}
    singles = {m: table[m]["macro_f1"] for m in MODS}
    best_single = max(singles, key=singles.get)
    full = "+".join(MODS)
    rng = np.random.RandomState(0)
    diffs = []
    for _ in range(1000):
        i = rng.randint(0, len(y), len(y))
        yt = [y[j] for j in i]
        f1 = lambda p: M.macro_f1_from_cm(M.confusion_matrix(yt, [p[j] for j in i], labels), labels)
        diffs.append(f1(preds[full]) - f1(preds[best_single]))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    verdict = ("fusion helps (CI above 0)" if lo > 0 else "fusion does NOT significantly beat the best single modality"
               if hi >= 0 else "fusion is WORSE than the best single modality")
    out = {"labels": labels, "n_fit": len(fit), "n_eval": len(ev), "ablation": table, "best_single": best_single,
           "fusion_minus_best_single_ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "fusion_ablation.json"), "w", encoding="utf-8"), indent=2)
    import joblib
    joblib.dump({"model": models[full], "labels": labels, "modalities": MODS}, os.path.join(a.out, "stacker.joblib"))
    md = ["| modalities | macro-F1 | accuracy |", "|---|---|---|"] + [f"| {k} | {v['macro_f1']} | {v['accuracy']} |" for k, v in table.items()]
    open(os.path.join(a.out, "fusion_ablation.md"), "w", encoding="utf-8").write("\n".join(md) + f"\n\n{verdict} (CI {out['fusion_minus_best_single_ci95']})\n")
    print("\n".join(md), "\n", verdict, out["fusion_minus_best_single_ci95"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
