"""
eval/make_splits.py — GROUP-AWARE train/val/test split (task D2).

WHY: a random split lets the same person/speaker/author appear in train AND test, so the model "recognises the speaker"
and reported accuracy is inflated. The panel asked for models you can explain — this is the first thing they probe.
Every row has a `group` (subject id / speaker id / author id); a group is never split across partitions.

Input CSV columns : id,input,label[,group]     (input = file path or text)
Output CSV columns: id,input,label,group,split (split in train|val|test)

  python -m eval.make_splits --manifest raw.csv --out eval/datasets/manifests/vision_v1.csv --ratios 0.7,0.15,0.15
  python -m eval.make_splits --manifest raw.csv --out out.csv --group-regex "(spk\\d+)"   # derive group from the path
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

SPLITS = ("train", "val", "test")


def read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def make_splits(rows: List[Dict[str, str]], ratios=(0.7, 0.15, 0.15), seed: int = 42,
                group_regex: str = "") -> List[Dict[str, str]]:
    rng = np.random.RandomState(seed)
    for i, r in enumerate(rows):
        g = r.get("group", "")
        if group_regex:
            m = re.search(group_regex, r.get("input", ""))
            g = m.group(1) if m and m.groups() else (m.group(0) if m else g)
        r["group"] = g or f"_row{i}"           # no group info -> every row is its own group (leakage-prone; warned)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda g: -len(groups[g]))                    # big groups first (stable after shuffle)
    target = np.array(ratios, dtype=float) / sum(ratios)
    total = len(rows)
    counts = np.zeros(3)
    cls_counts = [Counter() for _ in SPLITS]
    assign: Dict[str, int] = {}
    for g in names:
        idxs = groups[g]
        deficit = target * total - counts                          # how far each split is below its target size
        maj = Counter(rows[i]["label"] for i in idxs).most_common(1)[0][0]
        score = deficit - 0.25 * np.array([cls_counts[s][maj] for s in range(3)]) * target
        s = int(np.argmax(score))
        assign[g] = s
        counts[s] += len(idxs)
        for i in idxs:
            cls_counts[s][rows[i]["label"]] += 1
    for r in rows:
        r["split"] = SPLITS[assign[r["group"]]]
    return rows


def check_no_leakage(rows: List[Dict[str, str]]) -> None:
    seen: Dict[str, str] = {}
    for r in rows:
        if r["group"] in seen and seen[r["group"]] != r["split"]:
            raise AssertionError(f"group '{r['group']}' appears in both {seen[r['group']]} and {r['split']}")
        seen[r["group"]] = r["split"]


def summarize(rows: List[Dict[str, str]]) -> str:
    out = []
    for s in SPLITS:
        sub = [r for r in rows if r["split"] == s]
        out.append(f"{s:5s} n={len(sub):5d} groups={len({r['group'] for r in sub}):4d} classes={dict(Counter(r['label'] for r in sub))}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratios", default="0.7,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-regex", default="")
    a = ap.parse_args(argv)
    rows = read_rows(a.manifest)
    if not rows or "label" not in rows[0] or "input" not in rows[0]:
        print("manifest needs columns: id,input,label[,group]")
        return 2
    if not a.group_regex and not any(r.get("group") for r in rows):
        print("WARNING: no group column / regex -> each row is its own group. Same-person leakage is POSSIBLE.")
    rows = make_splits(rows, tuple(float(x) for x in a.ratios.split(",")), a.seed, a.group_regex)
    check_no_leakage(rows)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "input", "label", "group", "split"], extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            r.setdefault("id", str(i))
            w.writerow(r)
    print(summarize(rows))
    missing = [l for l in {r["label"] for r in rows} if not any(r["label"] == l and r["split"] == "test" for r in rows)]
    if missing:
        print(f"WARNING: classes with NO test samples: {missing} (too few groups for them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
