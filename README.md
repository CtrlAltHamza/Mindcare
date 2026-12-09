# MindCare

MindCare is a multimodal student-support and counselling portal. It reports descriptive behavioral, vocal, facial, and interaction indicators to support human review; it does not provide medical diagnoses.

## Clone and start

```bash
git clone -b new_branch https://github.com/TauseefAhmad-072/MindCare.git
cd MindCare
```

Prerequisites: Python 3.10–3.12, Node.js/npm, and Git LFS. Then run one setup command:

- **Windows PowerShell:** `.\setup_and_run.ps1`
- **macOS/Linux/Git Bash:** `./setup_and_run.sh`

The scripts create `.venv`, install backend/frontend dependencies, copy component `.env.example` files only when their `.env` files are missing, fetch Git LFS model artifacts, run model-file and Flask-import smoke checks, then start the Flask API and Vite frontend.

Local URLs:

- Patient Portal: <http://localhost:3000/>
- Counsellor Portal: <http://localhost:3000/counsellor/portal>
- Backend health: <http://localhost:5000/api/health>

The launch scripts use CPU-only inference (`CUDA_VISIBLE_DEVICES` is disabled) to keep GPU memory below the 4-GB target. Startup logs are written under the ignored `logs/` directory. Stop the backend and frontend processes from Task Manager/Activity Monitor or their launching shell sessions.

## Environment and models

Review `backend/.env` and `Mindcare_Frontend/.env` after setup. `GEMINI_API_KEY` is optional and is only needed for the hosted companion integration. On a fresh local database, the demo staff account is `counsellor@mindcare.edu.pk` (or staff ID `STF-101`). The first successful login establishes its passcode in the local database unless `COUNSELLOR_PASSCODE` is configured; the UI's **Fill Demo Staff Credentials** button supplies local demo values. Do not use demo credentials in a deployed environment. Students can create an account from the Patient Portal.

The checked-in release artifacts are under `model_files/`; the ConvNeXt ONNX model is stored with Git LFS. Install Git LFS before cloning, or the setup script will attempt `git lfs pull`. The scripts validate the packaged vision, text, audio-fusion, and multimodal-fusion models before startup. Optional Hugging Face model downloads use the normal Hugging Face cache; provide a complete local artifact tree with `MINDCARE_MODEL_ROOT` when working offline. Runtime uploads, local SQLite databases, and model caches are not tracked.

## Development checks

```bash
python -m pytest -q
cd Mindcare_Frontend
npm run lint
npm run test:routing
npm run build
```

The backend can also be started manually with `python backend/app.py` from the repository root. The frontend is a Vite app in `Mindcare_Frontend/` and proxies `/api` requests to `http://127.0.0.1:5000`.
