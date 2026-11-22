"""scripts/make_issues.py — G3: turn docs/backlog.csv into GitHub issues.
  python scripts/make_issues.py            # dry run: prints the gh commands
  python scripts/make_issues.py --execute  # creates them (needs the GitHub CLI `gh`, logged in)"""
import argparse
import csv
import os
import shlex
import subprocess

HERE = os.path.dirname(__file__)
MODULE = {"G": "governance", "D": "data", "T": "text", "V": "vision", "A": "audio", "F": "fusion", "B": "backend",
          "N": "android", "X": "validation", "P": "presentation"}


def build_commands(rows):
    cmds = []
    for r in rows:
        mod = MODULE.get(r["ID"][0], "misc")
        if r["ID"].startswith("AU"):
            mod = "audio"
        wk = r["Week"].split("-")[0].split(";")[0]
        body = f"**Owner:** {r['Owner']}  \n**Hours:** {r['Hours']}  \n**Depends on:** {r['Depends'] or '-'}  \n**Acceptance:** {r['Acceptance']}"
        cmds.append(["gh", "issue", "create", "--title", f"[{r['ID']}] {r['Task']}", "--body", body,
                     "--label", f"owner:{r['Owner']},week:{wk},{mod}", "--milestone", f"M{wk}"])
    return cmds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(os.path.join(HERE, "..", "docs", "backlog.csv"), encoding="utf-8", newline="")))
    for c in build_commands(rows):
        print(" ".join(shlex.quote(x) for x in c))
        if a.execute:
            subprocess.run(c, check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
