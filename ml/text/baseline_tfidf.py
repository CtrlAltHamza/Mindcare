"""
ml/text/baseline_tfidf.py — T1 baseline: TF-IDF (word + character n-grams) + Logistic Regression.

WHY: before claiming a transformer is needed you must show what a simple model achieves on the SAME split. Character
n-grams make it work for Urdu script, Roman Urdu and English without any tokenizer.
Manifest columns: id,input,label,group,split (see eval/make_splits.py).

  python -m ml.text.baseline_tfidf --manifest eval/datasets/manifests/text_v1.csv --name tfidf_v1 --level L1
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from eval import harness


def read(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_pipeline(C: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))])
    return Pipeline([("f", feats), ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", default="tfidf_v1")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--out-dir", default="ml/text/runs")
    a = ap.parse_args(argv)
    rows = read(a.manifest)
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == a.eval_split]
    if not tr or not te:
        print("need non-empty train and eval splits")
        return 2
    from sklearn.metrics import f1_score
    best_C, best = 4.0, -1.0
    if va:                                                          # choose C on VALIDATION only (never on test)
        for C in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            m = build_pipeline(C).fit([r["input"] for r in tr], [r["label"] for r in tr])
            f = f1_score([r["label"] for r in va], m.predict([r["input"] for r in va]), average="macro")
            if f > best:
                best_C, best = C, f
    model = build_pipeline(best_C).fit([r["input"] for r in tr], [r["label"] for r in tr])
    t0 = time.perf_counter()
    P = model.predict_proba([r["input"] for r in te])
    per_item_ms = (time.perf_counter() - t0) * 1000 / len(te)
    classes = list(model.classes_)
    os.makedirs(a.out_dir, exist_ok=True)
    preds = os.path.join(a.out_dir, f"{a.name}.preds.csv")
    with open(preds, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "pred", "latency_ms"] + [f"p_{c}" for c in classes])
        for r, p in zip(te, P):
            w.writerow([r.get("id", ""), r["label"], classes[int(np.argmax(p))], round(per_item_ms, 2)] + [round(float(x), 6) for x in p])
    import joblib
    joblib.dump(model, os.path.join(a.out_dir, f"{a.name}.joblib"))
    print(f"chosen C={best_C} (val macro-F1={best:.3f})")
    return harness.main(["score", "--preds", preds, "--module", "text", "--name", a.name, "--level", a.level])


if __name__ == "__main__":
    sys.exit(main())
