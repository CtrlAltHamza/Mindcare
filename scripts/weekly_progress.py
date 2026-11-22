"""
scripts/weekly_progress.py — REAL contribution evidence from git history (panel comments #3 and #4).

  python scripts/weekly_progress.py --week 1          # week 1 = Fri 16 Oct 2026 .. Thu 22 Oct 2026
  python scripts/weekly_progress.py --since 2026-10-16 --until 2026-10-22
Prints and writes docs/progress/week-N.md: commits per author, active days, and working days with NO commit.
Nothing is invented — it only reads `git log`. Show this to your supervisor every Friday.
"""
import argparse
import os
import subprocess
from collections import defaultdict
from datetime import date, timedelta

START = date(2026, 10, 16)


def collect(repo: str, since: date, until: date):
    out = subprocess.check_output(
        ["git", "log", f"--since={since} 00:00", f"--until={until} 23:59:59", "--no-merges",
         "--pretty=format:%an%x09%ad%x09%s", "--date=short"], cwd=repo).decode("utf-8", "replace")
    per = defaultdict(lambda: {"commits": 0, "days": set(), "subjects": []})
    for line in out.splitlines():
        a, d, s = line.split("\t", 2)
        per[a]["commits"] += 1
        per[a]["days"].add(d)
        per[a]["subjects"].append(s)
    return per


def render(per, since: date, until: date) -> str:
    days = [since + timedelta(i) for i in range((until - since).days + 1)]
    work = [d for d in days if d.weekday() != 6]                       # Sundays are optional
    lines = [f"# Contribution evidence {since} .. {until}", "", "| author | commits | active days | working days with no commit |", "|---|---|---|---|"]
    for a, v in sorted(per.items(), key=lambda kv: -kv[1]["commits"]):
        missing = [str(d) for d in work if str(d) not in v["days"]]
        lines.append(f"| {a} | {v['commits']} | {len(v['days'])} | {', '.join(missing) or '-'} |")
    lines += ["", "## Commit subjects", ""]
    for a, v in per.items():
        lines.append(f"**{a}**")
        lines += [f"- {s}" for s in v["subjects"]]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int)
    ap.add_argument("--since")
    ap.add_argument("--until")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    if a.week:
        since = START + timedelta(days=7 * (a.week - 1))
        until = since + timedelta(days=6)
    else:
        since, until = date.fromisoformat(a.since), date.fromisoformat(a.until)
    md = render(collect(a.repo, since, until), since, until)
    print(md)
    if a.week:
        os.makedirs(os.path.join(a.repo, "docs", "progress"), exist_ok=True)
        open(os.path.join(a.repo, "docs", "progress", f"week-{a.week}.md"), "w", encoding="utf-8").write(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
