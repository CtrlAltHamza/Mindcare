"""
ml/casestudy/timeline.py — X1: emotional-TONE timeline (share of each predicted emotion per month) from a predictions file.
  python -m ml.casestudy.timeline --preds preds_with_dates.csv --out ml/casestudy/runs/x1/timeline.csv
preds CSV: date,pred.  Output = descriptive shares only. Correlation with events is shown, NEVER causation, and NEVER a diagnosis of a person.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chars", type=int, default=7, help="7 = month (YYYY-MM), 4 = year")
    a = ap.parse_args(argv)
    per = defaultdict(Counter)
    for r in csv.DictReader(open(a.preds, encoding="utf-8-sig", newline="")):
        if r.get("date") and r.get("pred"):
            per[r["date"][:a.chars]][r["pred"]] += 1
    labels = sorted({l for c in per.values() for l in c})
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "n"] + labels)
        for k in sorted(per):
            n = sum(per[k].values())
            w.writerow([k, n] + [round(per[k][l] / n, 3) for l in labels])
    print(f"wrote {a.out} ({len(per)} periods)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
