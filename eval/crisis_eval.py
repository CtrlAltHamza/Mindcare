"""
eval/crisis_eval.py — recall / false-positive report for the crisis detector on ANY csv (text,label,lang,category).
  python -m eval.crisis_eval --csv backend/modules/safety/crisis_testset.csv
Report recall on 'explicit' separately from 'indirect' semantic wording.
Use an INDEPENDENT set written by a clinician for the final number; the shipped dev set was written together with the rules.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from modules.safety.crisis import detect  # noqa: E402


def evaluate(rows):
    by = defaultdict(lambda: {"n": 0, "hit": 0})
    miss, fp = [], []
    for r in rows:
        d = detect(r["text"])
        y = int(r["label"])
        for key in ("all", f"lang:{r['lang']}", f"cat:{r['category']}"):
            by[key]["n"] += 1
            by[key]["hit"] += int(d["hit"])
        if y and not d["hit"]:
            miss.append((r["category"], r["text"]))
        if not y and d["hit"]:
            fp.append((r["category"], r["text"], [m["phrase"] for m in d["matches"]]))
    pos = [r for r in rows if int(r["label"])]
    neg = [r for r in rows if not int(r["label"])]
    recall = lambda sub: (sum(detect(r["text"])["hit"] for r in sub) / len(sub)) if sub else None
    out = {"n": len(rows), "positives": len(pos), "negatives": len(neg),
           "recall_all_positives": round(recall(pos), 4), "recall_explicit": round(recall([r for r in pos if r["category"] in ("explicit", "third_person")]), 4),
           "recall_indirect": round(recall([r for r in pos if r["category"] == "indirect"]) or 0.0, 4),
           "false_positive_rate": round(sum(detect(r["text"])["hit"] for r in neg) / max(len(neg), 1), 4),
           "missed": miss, "false_positives": fp}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig", newline="")))
    res = evaluate(rows)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
