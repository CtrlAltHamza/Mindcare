# Contributing
1. Pick a task ID from `docs/backlog.csv` (you may only take tasks you own, or ask the owner).  2. `git checkout -b feat/<module>-<ID>`.
3. Commit at least daily: `V2: derive CLASS_TO_IDX from checkpoint labels` (hook `scripts/check_commit_msg.py` enforces the task-ID format).
4. Add/adjust tests; run `pytest -q`.  5. Open a PR; **a different member** reviews (CODEOWNERS).  6. Update `HANDOFF.md`.
Results go through `eval.harness` only. Never commit weights, datasets, `.env` or participant data.
