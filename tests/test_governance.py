import csv
import os
import subprocess
import sys
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import check_commit_msg as C  # noqa: E402
import make_issues as I  # noqa: E402
import weekly_progress as W  # noqa: E402


def test_commit_message_rules():
    for ok in ["V2: derive label table from checkpoint", "T1,T2: baselines for text", "AU3: fine-tune xls-r speaker split",
               "docs: add consent form", "fix(api): handle empty audio", "Merge branch 'feat/x'"]:
        assert C.valid(ok), ok
    for bad in ["update", "fixed stuff", "V2:", "wip", ""]:
        assert not C.valid(bad), bad


def _backlog():
    return list(csv.DictReader(open(os.path.join(ROOT, "docs", "backlog.csv"), encoding="utf-8", newline="")))


def test_backlog_is_consistent_and_balanced():
    rows = _backlog()
    ids = [r["ID"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    for r in rows:
        assert r["Owner"] in ("A", "B", "C") and int(r["Hours"]) > 0
        for d in filter(None, r["Depends"].split(";")):
            assert d in ids, f"{r['ID']} depends on unknown {d}"
    tot = {o: sum(int(r["Hours"]) for r in rows if r["Owner"] == o) for o in "ABC"}
    assert all(100 <= v <= 160 for v in tot.values()), tot            # nobody carries the whole project
    assert max(tot.values()) - min(tot.values()) <= 20, tot


def test_issue_commands_one_per_task():
    rows = _backlog()
    cmds = I.build_commands(rows)
    assert len(cmds) == len(rows) and cmds[0][:3] == ["gh", "issue", "create"]
    assert any("owner:C" in c[c.index("--label") + 1] for c in cmds)


def test_weekly_progress_reads_real_git_history(tmp_path):
    def commit(author, day, name):
        env = dict(os.environ, GIT_AUTHOR_NAME=author, GIT_COMMITTER_NAME=author, GIT_AUTHOR_EMAIL="a@x.y", GIT_COMMITTER_EMAIL="a@x.y",
                   GIT_AUTHOR_DATE=f"{day}T12:00:00", GIT_COMMITTER_DATE=f"{day}T12:00:00")
        (tmp_path / name).write_text(name)
        subprocess.check_call(["git", "add", "-A"], cwd=tmp_path, env=env)
        subprocess.check_call(["git", "commit", "-q", "-m", f"G1: add {name}"], cwd=tmp_path, env=env)
    subprocess.check_call(["git", "init", "-q"], cwd=tmp_path)
    for i, d in enumerate(["2026-10-16", "2026-10-17", "2026-10-19"]):
        commit("Member A", d, f"a{i}.txt")
    commit("Member B", "2026-10-16", "b0.txt")
    per = W.collect(str(tmp_path), date(2026, 10, 16), date(2026, 10, 22))
    assert per["Member A"]["commits"] == 3 and per["Member B"]["commits"] == 1
    md = W.render(per, date(2026, 10, 16), date(2026, 10, 22))
    assert "Member B" in md and "2026-10-17" in md.split("Member B")[1].splitlines()[0]     # B has no commit on 17 Oct
