"""
ml/casestudy/agreement.py — D4 / X1-X3: inter-annotator agreement, gold labels, and model-vs-human scoring.

Sheet (wide CSV, filled by 3 annotators):  id,date,text,ann1,ann2,ann3
  python -m ml.casestudy.agreement --sheet docs/case_studies/annotation_sheet.csv --out ml/casestudy/runs/x1
  python -m ml.casestudy.agreement --sheet ... --out ... --model-preds model_preds.csv --name x1_model   # model_preds: id,pred[,p_<label>]
Outputs: gold.csv (majority label where >=2 of 3 agree), agreement.json (Fleiss kappa, % full agreement, excluded items), and with --model-preds
a harness result (macro-F1 vs human gold). Report kappa BEFORE trusting any accuracy number: if humans disagree, the model cannot be 'wrong'.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from typing import List, Optional, Sequence

import numpy as np

from eval import harness


def fleiss_kappa(ratings: Sequence[Sequence[str]], labels: Sequence[str]) -> float:
    """ratings[i] = labels given to item i by each rater (same number of raters for every item)."""
    n = len(ratings[0])
    idx = {l: j for j, l in enumerate(labels)}
    M = np.zeros((len(ratings), len(labels)))
    for i, r in enumerate(ratings):
        for x in r:
            M[i, idx[x]] += 1
    P_i = ((M ** 2).sum(1) - n) / (n * (n - 1))
    p_j = M.sum(0) / (len(ratings) * n)
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else 1.0


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str]) -> float:
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((np.mean([x == l for x in a]) * np.mean([y == l for y in b])) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def majority(votes: Sequence[str]) -> Optional[str]:
    lab, c = Counter(votes).most_common(1)[0]
    return lab if c >= 2 else None


def interpret(k: float) -> str:
    return ("poor" if k < 0 else "slight" if k < 0.21 else "fair" if k < 0.41 else "moderate" if k < 0.61 else "substantial" if k < 0.81 else "almost perfect")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-preds")
    ap.add_argument("--name", default="casestudy")
    ap.add_argument("--level", default="L3")
    a = ap.parse_args(argv)
    rows = [r for r in csv.DictReader(open(a.sheet, encoding="utf-8-sig", newline="")) if all((r.get(f"ann{i}") or "").strip() for i in (1, 2, 3))]
    if not rows:
        print("no fully annotated rows (ann1, ann2, ann3 all filled)")
        return 2
    votes = [[r[f"ann{i}"].strip().lower() for i in (1, 2, 3)] for r in rows]
    labels = sorted({v for vs in votes for v in vs})
    k = fleiss_kappa(votes, labels)
    gold = [(r, majority(v)) for r, v in zip(rows, votes)]
    kept = [(r, g) for r, g in gold if g]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "gold.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "date", "text", "label"])
        for r, g in kept:
            w.writerow([r["id"], r.get("date", ""), r["text"], g])
    rep = {"items_annotated": len(rows), "items_with_majority": len(kept), "excluded_no_majority": len(rows) - len(kept),
           "full_agreement_pct": round(100 * float(np.mean([len(set(v)) == 1 for v in votes])), 1),
           "fleiss_kappa": round(k, 4), "interpretation": interpret(k), "labels": labels}
    json.dump(rep, open(os.path.join(a.out, "agreement.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1))
    if a.model_preds:
        preds = {r["id"]: r for r in csv.DictReader(open(a.model_preds, encoding="utf-8-sig", newline=""))}
        out = [{"id": r["id"], "true": g, "pred": preds[r["id"]]["pred"], **{c: preds[r["id"]][c] for c in preds[r["id"]] if c.startswith("p_")}}
               for r, g in kept if r["id"] in preds]
        path = os.path.join(a.out, "model_vs_gold.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        return harness.main(["score", "--preds", path, "--module", "text", "--name", a.name, "--level", a.level])
    return 0


if __name__ == "__main__":
    sys.exit(main())
