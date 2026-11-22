# Windows setup:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\pip install -r backend\requirements.txt
git config core.hooksPath .githooks
Write-Host "Done. Activate with .\.venv\Scripts\activate ; run tests with: pytest -q"
