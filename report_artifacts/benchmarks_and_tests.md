# Benchmarks and Test Results

Generated on 2026-12-04. All MindCare model outputs discussed here are descriptive behavioral indicators for counsellor triage and are not diagnoses.

## Fast pytest suite

**Command:** `python -m pytest -m "not slow" --junitxml=report_artifacts/pytest-fast.xml`  
**Result:** **PASS — 324 passed, 0 failed, 0 errors, 84 deselected** (408 collected; 11 warnings; 96.83 seconds). The JUnit XML was used to aggregate counts by test module and is an intermediate file, not a required report artifact.

| Test module | Passed |
|---|---:|
| `tests.test_api_auth_and_portal` | 58 |
| `tests.test_api_contracts` | 6 |
| `tests.test_architecture_services` | 7 |
| `tests.test_audio_pipeline` | 4 |
| `tests.test_backend_oop` | 3 |
| `tests.test_emotion_modules` | 32 |
| `tests.test_fusion_and_triage` | 19 |
| `tests.test_governance` | 4 |
| `tests.test_image` | 27 |
| `tests.test_image_emotion_model_normalization` | 1 |
| `tests.test_ml_core` | 6 |
| `tests.test_model_paths_and_lfs` | 2 |
| `tests.test_mood_history` | 4 |
| `tests.test_neutral_baseline` | 6 |
| `tests.test_rag_fetch` | 9 |
| `tests.test_rag_retrieval` | 6 |
| `tests.test_safety_casestudy` | 8 |
| `tests.test_semantic_video_tuning` | 72 |
| `tests.test_text_and_urdu_pipeline` | 4 |
| `tests.test_tools` | 5 |
| `tests.test_triage_agent` | 2 |
| `tests.test_video_emotion` | 19 |
| `tests.test_vision_data` | 1 |
| `tests.test_vision_evaluation` | 2 |
| `tests.test_vision_pipeline` | 3 |
| `tests.test_web_patches` | 5 |
| `eval.tests.test_eval` | 9 |
| **Total** | **324** |

Warnings were dependency deprecations, an optional image-pose warning, and a Flask version deprecation. The test process also emitted ignored MediaPipe cleanup exceptions during interpreter shutdown after pytest had exited successfully; they did not fail or error any test.

## Flask test-client route benchmark

Run with:

```powershell
.venv\Scripts\python.exe report_artifacts\benchmark_test_client.py
```

The script calls the real Flask `app.test_client()` routes with 30 measured requests and 3 warm-ups per endpoint. Text/audio/vision, fusion, and RAG are replaced with deterministic adapters; request text/media is synthetic. Flask portal storage and uploads are redirected to temporary directories and removed when the process exits. No production database, upload, model artifact, or evaluation result is written.

**Interpretation:** these measurements represent request validation, route/orchestration, serialization, and isolated temporary-storage overhead only. They are **not** real model inference latency, GPU performance, throughput, or production SLO evidence. P95 uses the sorted sample at `floor(0.95 * (n - 1))`.

| Category | Method and route | Samples | Average (ms) | P95 (ms) | Result |
|---|---|---:|---:|---:|---|
| Health | `GET /api/v1/health` | 30 | 0.349 | 0.426 | PASS |
| Text | `POST /api/v1/predict` | 30 | 0.461 | 0.585 | PASS |
| Audio | `POST /api/v1/audio/analyze` | 30 | 10.059 | 12.434 | PASS |
| Vision | `POST /api/v1/image/predict` | 30 | 7.984 | 9.171 | PASS |
| Multimodal triage | `POST /api/v1/analyze` | 30 | 15.619 | 17.200 | PASS |
| RAG retrieval | `POST /api/v1/rag/query` | 30 | 0.413 | 0.498 | PASS |
| Portal report listing | `GET /api/v1/portal/reports` | 30 | 1.432 | 1.688 | PASS |

## Representative end-to-end test cases

The cases below refer to actual pytest tests from the executed fast suite. Each is marked **PASS** in the JUnit output.

| ID / source test | Objective | Precondition | Steps | Expected result | Status |
|---|---|---|---|---|---|
| **TC-01** `tests/test_backend_oop.py::test_analyzer_contracts_and_non_diagnostic_fallbacks` | Verify modality contracts and non-fabricating fallback framing. | Fast test environment and temporary model-path fixture. | Instantiate analyzers; check readiness/validation; exercise unavailable fallback. | Contract is consistent and fallback is explicitly non-diagnostic. | PASS |
| **TC-02** `tests/test_backend_oop.py::test_crisis_guard_and_clinical_retriever_contracts` | Verify safety guard and retriever contracts. | Shared detector and local retrieval fixture. | Call guard; retrieve cited guidance; submit invalid query. | Delegation works and invalid query is rejected. | PASS |
| **TC-03** `tests/test_backend_oop.py::test_triage_orchestrator_delegates_to_injected_domain_components` | Verify facade coordination. | Orchestrator supplied with test doubles. | Invoke text, crisis, and fusion operations; inspect collaborator calls. | Calls are delegated without loading concrete models. | PASS |
| **TC-04** `tests/test_api_contracts.py::test_analyze_requires_some_input_and_validates` | Verify multimodal HTTP input validation. | Flask test client and isolated database fixture. | Submit empty and invalid analysis payloads; inspect responses. | Structured client errors; no prediction is fabricated. | PASS |
| **TC-05** `tests/test_api_auth_and_portal.py::test_safety_triage_detects_urdu_and_roman_urdu_crisis_language` | Verify multilingual safety phrases. | Central safety detector loaded. | Submit the test Urdu and Roman Urdu phrases. | Both explicit test phrases are recognized by the shared detector. | PASS |
| **TC-06** `tests/test_fusion_and_triage.py::test_crisis_signal_overrides_fused_modalities_with_safety_priority` | Verify safety priority in fusion. | Modality evidence and a positive crisis signal. | Fuse evidence; inspect safety state/response. | Crisis safety signal takes priority; output remains non-diagnostic. | PASS |
| **TC-07** `tests/test_emotion_modules.py::test_urdu_text_sentiment_blends_model_without_normalizing_negation` | Verify Urdu negation handling. | Deterministic Urdu model test data. | Analyze negated Urdu text; inspect blended distribution. | Negation is not erased or incorrectly normalized. | PASS |
| **TC-08** `tests/test_audio_pipeline.py::test_audio_quality_gate_rejects_silence_and_noise_but_accepts_voiced_clip` | Verify audio quality gating. | Synthetic voiced, silent, and noise clips. | Evaluate each clip with the audio gate. | Voiced speech is accepted; silence/noise are rejected without fake neutral predictions. | PASS |
| **TC-09** `tests/test_emotion_modules.py::test_image_pipeline_with_fake_detector_and_classifier` | Verify image pipeline and safety framing. | Synthetic images and detector/classifier doubles. | Run image pipeline; inspect output fields and disclaimer. | Structured indicators are returned with `is_diagnosis: false`. | PASS |
| **TC-10** `tests/test_architecture_services.py::test_rag_citations_and_service_separates_evidence` | Verify cited retrieval and evidence separation. | Local RAG corpus present. | Retrieve passages; execute screening service; inspect source and signal fields. | Guidance contains citations; evidence/model signals remain separate; disclaimer is non-diagnostic. | PASS |
| **TC-11** `tests/test_architecture_services.py::test_repository_consent_crud_triage_and_longitudinal_queries` | Verify consent-aware care persistence and follow-up. | Temporary SQLite repository with pseudonymous patient/counsellor. | Create assignment; save screenings/check-in/review; query trends; attempt storage without consent. | Scoped history and follow-up work; unconsented storage is rejected. | PASS |
| **TC-12** `tests/test_api_auth_and_portal.py::test_cross_role_and_cross_student_requests_are_rejected_before_any_database_access` | Verify role and patient-scope enforcement. | Patient/counsellor tokens and DB-access sentinel. | Attempt cross-role/cross-student requests; inspect status and sentinel. | Requests are rejected before protected database access. | PASS |

## Saved evaluation plots and metrics

`generate_eval_plots.py` uses `eval.harness` and `eval.metrics` with the latest saved prediction CSV for each modality. These prediction files were produced by the existing evaluation adapters to the backend modality modules; plot generation does not rerun inference or append to `eval/results/`.

| Modality | N | Accuracy | Macro precision | Macro recall | Macro F1 | Macro OVR ROC-AUC | Macro PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Audio | 32 | 0.9375 | 0.9410 | 0.9375 | 0.9374 | 0.9922 | 0.9866 |
| Text | 12 | 0.6667 | 0.8500 | 0.6667 | 0.7200 | 0.8463 | 0.7817 |
| Vision | 37 | 0.2432 | 0.4048 | 0.2143 | 0.2619 | 0.5107 | 0.3451 |

These are saved-run evaluation metrics on the repository's existing small held-out prediction sets, not new benchmark data or diagnoses. The relatively weak vision metrics should be treated as an evaluation finding, not hidden by aggregate results.

Generated outputs in `report_artifacts/plots/`:

* `audio_confusion_matrix.png`, `text_confusion_matrix.png`, `vision_confusion_matrix.png`
* `audio_roc.png`, `text_roc.png`, `vision_roc.png`
* `audio_precision_recall.png`, `text_precision_recall.png`, `vision_precision_recall.png`
* `audio_class_distribution.png`, `text_class_distribution.png`, `vision_class_distribution.png`
* `metrics.csv` and `metrics_table.png`

Mermaid and Graphviz command-line renderers were not installed when checked, so the UML diagrams are supplied as Mermaid source in [diagrams.md](./diagrams.md); PNG exports of those diagrams are unavailable. Evaluation charts above were rendered using the already-installed Matplotlib/sklearn dependencies.
