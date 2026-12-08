# MindCare architecture and evaluation bundle

This report documents the existing Flask/backend and ML pipeline together with
additive, importable service and persistence layers. Existing routes and
response keys remain unchanged; `backend.api.screening` is a framework-neutral
controller boundary and can be connected to an authenticated route separately.
It accepts model-signal metadata only as a trusted server-side argument, not as
client-supplied request data.

## Diagrams and class references

- `patient_screening_ssd.mmd` — structured screening, optional modality signals,
  cited RAG passages, and human review.
- `counselor_review_ssd.mmd` — assigned counselor review and follow-up status.
- `model_inference_ssd.mmd` — CPU ONNX execution and explicit Python fallback.
- `class_summary.md` / `class_summary.json` — major class responsibilities,
  public methods, key state, and dependencies.

## Boundaries

- `backend/core/`: configuration, input validation, score bands, schemas,
  exceptions.
- `backend/services/`: screening orchestration, deterministic cited retrieval,
  longitudinal trend views, and counselor/patient coordination.
- `backend/models/`: CPU ONNX wrapper, runtime fallback, and calibration
  metadata.
- `backend/repositories/`: SQLite patient/counselor persistence, consent gates,
  screening records, journal/check-ins, counselor notes, and triage queue.
- `backend/api/`: framework-neutral controller; existing Flask routes remain
  owned by `backend/app.py` and `backend/workspace_routes.py`.
- `backend/modules/`: existing modality/fusion/RAG modules and the new
  `longitudinal_tracker.py`.
- `ml/`: existing training, calibration, evaluation, and fusion utilities.

The new SQLite repository defaults to a local database and stores counselor
notes/journal entries as supplied. It is an application persistence layer, not
a production security boundary: production deployment still needs authenticated
role checks, encryption at rest, retention/deletion policy, and a reviewed
consent/revocation workflow.

## Model evidence and limits

Machine-learning outputs are descriptive behavioral signals, not diagnoses.
Structured screening totals, model probabilities/training/calibration state,
and source-backed guidance are represented independently by the new screening
service.

Vision evaluation found that the earlier 37-record run mixed FER-2013
partitions, raw images, and aligned crops; only 11 predictions were answered.
A deduplicated local FER-2013 manifest now keeps 26,912 training, 3,266
validation, and 3,268 held-out test images separate. The active seven-class
checkpoint scored 0.5848 accuracy / 0.5287 Macro-F1 on aligned held-out crops.
A VRAM-capped transfer run fitted a class-weighted linear head on frozen ViT
features; its retained candidate reached 0.7032 test accuracy / 0.6601
Macro-F1, below the 0.75 accuracy target. Calibration did not improve held-out
ECE (0.0278 to 0.0295), so the candidate was not promoted and no vision ONNX
graph was exported. FER-2013 facial-expression labels are descriptive
behavioral indicators, not mental-health labels or diagnoses; test disgust
support is only 38 examples.

The four-class audio test has 32 examples and cannot validate six-class
behavior. Training and model artifacts remain non-destructively retained.
The ONNX smoke checks use `CPUExecutionProvider` only. Fusion remains
experimental without paired multimodal evaluation.

See `../../artifacts/unified/reports/evaluation_summary.json` for sourced
metrics and explicit missing measures. AUC is not present in the recorded
evaluation results and is reported as unavailable, not estimated.
