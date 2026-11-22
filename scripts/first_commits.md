# Who commits what first (REAL authorship matters — each member commits their own work from their own account)
Day 1 (Fri 16 Oct): everyone clones the repo; `git config core.hooksPath .githooks`; create branch `feat/<module>-<ID>`.
- **A:** `G1: review repo layout; set CODEOWNERS usernames` · `G2: enable CI` · `D5: run eval harness on first baseline` · `D1: text dataset inventory`
- **B:** `G3: create issues from backlog.csv` (python scripts/make_issues.py --execute) · `D1b: vision dataset inventory` · `V1: baseline eval script + first confusion matrix` · `N1: Capacitor shell`
- **C:** `G4: supervisor meeting minutes #1` · `G6: consent form + privacy statement review` · `D1c: audio dataset inventory` · `AU2: baseline SER on first Urdu clips`
Open a PR for each; a DIFFERENT member reviews and merges. Friday: `python scripts/weekly_progress.py --week 1` and show it to the supervisor.
