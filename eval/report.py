"""eval/report.py — turn eval/results/*.json into Markdown tables for the report/slides.  python -m eval.report"""
import glob
import json
import os

HERE = os.path.dirname(__file__)


def main() -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        m = d.get("metrics", {})
        rows.append((d["module"], d["split"], d["name"], d["timestamp_utc"], m.get("n"), m.get("coverage"),
                     m.get("macro_f1_answered"), m.get("macro_f1_answered_ci95"), m.get("macro_f1_strict"), m.get("ece"),
                     d.get("git_commit")))
    rows.sort(key=lambda r: (r[0], r[1], r[3]))
    out = ["# Evaluation summary (generated — do not edit by hand)", "",
           "| module | level | run | n | coverage | macro-F1 (answered) | 95% CI | macro-F1 (strict) | ECE | commit |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in (r[0], r[1], r[2], r[4], r[5], r[6], r[7], r[8], r[9], r[10])) + " |")
    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    path = os.path.join(HERE, "reports", "summary.md")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"wrote {path} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
