# HANDOFF — last updated 2026-10-16 (Day 1) by assistant session 1
## Current milestone: M1 (due Thu 22 Oct)   Day: 1/31
## Done (scaffolded and tested in a sandbox; owners must review + commit under their own names)
- G1 repo layout, G2 CI workflow, G5 commit hook + weekly_progress.py, G3 make_issues.py + docs/backlog.csv (74 tasks)
- D2 `eval/make_splits.py` (group-aware, leakage-checked), D5 `eval/harness.py`, `metrics.py` (macro-F1, ECE, risk-coverage, temperature, bootstrap CI), `report.py`
- T1 `ml/text/baseline_tfidf.py`, AU1 `ml/audio/asr_eval.py` (WER/CER), AU2 `ml/audio/baseline_ser.py`, V1 `ml/vision/baseline_eval.py` (label-order diagnosis)
- G6 backend: `MINDCARE_RETENTION` (dev|consent|off) + `DELETE /api/uploads/<id>`; web patches (`scripts/apply_web_patches.py`) for honest privacy copy
- N1 prerequisites: `web/src/config.js` (API_BASE), `android/README.md`, `capacitor.config.ts`; K1 pose.py import bug fixed
## Added in session 2 (script-level; still untested on a GPU / real data)
- AU3 `ml/audio/train_urdu_ser.py` (XLS-R, frozen CNN encoder, class-weighted, augmentation, label order saved in config.json, `--smoke` mode)
- T2 `ml/text/train_xlmr.py` (3 seeds, mean +- std, Urdu normalisation) · V5/AU7 `ml/common/calibrate.py` (temperature + abstain threshold, fit on val -> reported on test)
- F1 `ml/fusion/stack.py` (stacking with missing-modality handling; ablation over ALL subsets; paired-bootstrap verdict) · `ml/RUNBOOK_GPU.md`
- N1/N4/N5 helpers: `web/src/api.js`, `web/src/media.js` (recorder with level meter; camera capture), `web/src/components/SettingsPanel.jsx`
## Added in session 3
- T5 `backend/modules/safety/crisis.py` — ONE crisis detector (EN / Urdu script / Roman Urdu; idiom + negation + protective-statement aware; severity; third-person flag) now used by `inference.safety_hit` and `urdu_linguistic.crisis_hit`. DEV set `crisis_testset.csv` (+ `python -m eval.crisis_eval`). **Dev-set numbers are optimistic (written with the rules); indirect wording is a known miss.** Needs: clinician-written independent test set (T5b/X4), native review of Urdu/Roman lists.
- D4/X1/X3 tooling: `ml/casestudy/{prepare_sheet,agreement,timeline}.py` (time-stratified sampling, Fleiss kappa, majority gold, model-vs-human via harness, tone timeline)
## Added in session 4
- B2/B3 API v1: `backend/api/schemas.py`, `/api/v1/*` aliases, request ids, JSON access log, `MINDCARE_API_KEY`, `MINDCARE_RATE_LIMIT`, **`POST /api/v1/analyze`** (text+audio+image -> fused result) — see `docs/API_V1.md`
- F1/F2/F3 runtime: `backend/modules/fusion/{labels,runtime}.py` (shared 6-class space; crisis override first; abstain; honest disagreement; loads `stacker.joblib` if present)
- N2/N3/N4/N5/N6 screens: `web/src/{i18n,consent,AppShell}.js(x)`, `components/{ConsentScreen,CheckInScreen,ResultCard}.jsx` (EN/UR, RTL, traffic-light result, delete-my-data). Rendered + asserted in Node (`node web/tests/run.cjs`) — NOT yet run on a phone.
- B4 Dockerfile/compose written but untested. Crisis detector: 2 dev-set misses fixed ("cannot go on", "keep hurting myself").
## Added in session 5
- `scripts/doctor.py` (environment check with fixes) and `scripts/demo_check.py` (smoke-tests a RUNNING server: health, EN/UR text, EN/UR crisis path, audio, image, latency budgets; tested over real HTTP)
- B1a: monolith's face classifier now delegates to the label-safe `modules.image_emotion.model` (one source of truth for label order/preprocessing); crop padding 15%
- docs: `QA_BANK.md` (70 viva Q&A), `DEMO_SCRIPT.md`, `PRESENTATION_GUIDE.md` (design system, storyline, rehearsal protocol)
## NOT done / needs the team (cannot be done by an AI tool)
- Real data: datasets (D1), own test sets with consent (D3*), manual Urdu transcripts, psychiatrist sessions, supervisor meetings
- Any training run (needs Kaggle/Colab GPU), real-model verification on your machine, Android build on a phone
## Decisions
- `modules/*` is the single source of truth; `backend/inference.py` will be reduced to an orchestrator (B1). Retention default stays `dev` for debugging; use `consent` for volunteers/demo.
## Next 3 tasks: G1/G2/G3 commits by A/B (Day 1) -> D1* inventories + D2* splits -> V1/AU2/T1 baselines with real numbers into eval/results
## How to run now
`pytest -q`  ·  `python scripts/make_issues.py`  ·  `python scripts/weekly_progress.py --week 1`  ·  `python -m eval.harness --help`
## Known issues
K3 hub Urdu SER id unverified · K4 duplicate code paths (B1) · K5 UI copy (run apply_web_patches.py on your pages) · K7 image predictor.py was replaced without seeing the original (diff it)
