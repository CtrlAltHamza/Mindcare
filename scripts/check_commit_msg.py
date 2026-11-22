"""Commit-message check (G5). Accepts:  "V2: derive CLASS_TO_IDX from checkpoint"  |  "T1,T2: ..."  |  "docs: ..." / "fix(api): ..." etc.
WHY: every commit is traceable to a backlog task ID, so the panel can see WHO did WHICH task and WHEN."""
import re
import sys

TASK = re.compile(r"^[A-Z]{1,2}\d{1,2}[a-z]?(,[A-Z]{1,2}\d{1,2}[a-z]?)*: \S.{4,}")
TYPE = re.compile(r"^(chore|docs|fix|test|ci|refactor|style)(\([\w./-]+\))?: \S.{4,}")


def valid(msg: str) -> bool:
    first = (msg or "").strip().splitlines()[0] if (msg or "").strip() else ""
    return bool(TASK.match(first) or TYPE.match(first) or first.startswith(("Merge ", "Revert ")))


if __name__ == "__main__":
    text = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else sys.stdin.read()
    if not valid(text):
        print("Commit message must start with a task ID, e.g.  'V2: derive label table from checkpoint'\n"
              "or a type, e.g. 'docs: add consent form'. See docs/backlog.csv for task IDs.")
        sys.exit(1)
