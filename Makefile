setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt && git config core.hooksPath .githooks
test:
	pytest -q
report:
	python -m eval.report
run:
	cd backend && python app.py
progress:
	python scripts/weekly_progress.py --week $(W)
issues:
	python scripts/make_issues.py
