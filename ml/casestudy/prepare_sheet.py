"""
ml/casestudy/prepare_sheet.py — X1/X3: draw a time-stratified random sample from an ARCHIVED dataset and create the annotation sheet.
  python -m ml.casestudy.prepare_sheet --archive tweets.csv --n 400 --out docs/case_studies/annotation_sheet.csv
Archive CSV needs: text,date[,id]  (date like 2019-05-31 or ISO).  Sampling is stratified by month so the timeline analysis has data everywhere.
Give each annotator a COPY with only their own column filled — they must not see each other's labels.
"""
import argparse
import csv
import sys
from collections import defaultdict

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.archive, encoding="utf-8-sig", newline="")))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if (r.get("text") or "").strip():
            by[(r.get("date") or "")[:7]].append(dict(r, id=r.get("id") or str(i)))
    rng = np.random.RandomState(a.seed)
    per = max(1, a.n // max(len(by), 1))
    sample = []
    for k in sorted(by):
        pick = rng.permutation(len(by[k]))[:per]
        sample += [by[k][j] for j in pick]
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "date", "text", "ann1", "ann2", "ann3"])
        for r in sample:
            w.writerow([r["id"], r.get("date", ""), r["text"], "", "", ""])
    print(f"{len(sample)} items from {len(by)} months -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
