# GPU runbook (Kaggle or Colab) — how to run T2 / V2 / AU3 without owning a GPU
Free-tier limits change: check the current GPU quota before planning. Use a SECOND account as backup. Save outputs before the session ends.

## Kaggle (recommended)
1. New Notebook -> Settings -> Accelerator: **GPU T4 x2 / P100**; Internet **On**.
2. Add your data as a *private Kaggle Dataset* (zip of manifests + audio/images/text; only data you may share; no participant data without consent).
3. Cells:
```bash
!git clone https://github.com/<you>/mindcare.git && cd mindcare && pip install -q -r requirements-dev.txt transformers torch faster-whisper
%cd mindcare
# point manifests at /kaggle/input/<dataset>/...  (edit the input column or symlink)
!python -m ml.audio.train_urdu_ser --manifest eval/datasets/manifests/audio_v1.csv --out /kaggle/working/urdu_ser --smoke   # 2-minute check FIRST
!python -m ml.audio.train_urdu_ser --manifest eval/datasets/manifests/audio_v1.csv --out /kaggle/working/urdu_ser
!python -m ml.common.calibrate --val /kaggle/working/urdu_ser/val_preds.csv --test /kaggle/working/urdu_ser/test_preds.csv --out /kaggle/working/urdu_ser/calibration.json
```
4. Download `/kaggle/working/urdu_ser` (model + `*_preds.csv` + `calibration.json`) and `eval/results/*.json`. Put weights in `backend/models/audio/urdu_ser` (git-ignored); commit only the JSON results and logs.

## What to run where
| Task | Command | Rough time on a T4 (ESTIMATE — measure and record) |
|---|---|---|
| AU3 XLS-R 300M, ~2k clips x 4 s | `python -m ml.audio.train_urdu_ser ...` | 1-2 h (use `--base facebook/wav2vec2-base` if memory errors) |
| T2 XLM-R base, ~50k texts, 3 seeds | `python -m ml.text.train_xlmr ...` | 2-3 h total |
| V2 ViT fine-tune, ~35k images | `python -m modules.image_emotion.train_ensemble ...` (from `backend/`) | 1-1.5 h |
| ASR eval, 100 clips | `python -m ml.audio.asr_eval --transcribe medium` | 10-30 min (CPU slower) |

## After EVERY run (this is what the panel will ask for)
- Record the run in `docs/experiments/` (data manifest hash, hyper-parameters, seed, hardware, wall-clock time).
- Run `python -m ml.common.calibrate ...`, then `python -m eval.report`.
- Paste `eval/results/*.json` and error messages (never "it didn't work") when asking an AI tool for the next step; update `HANDOFF.md`.
