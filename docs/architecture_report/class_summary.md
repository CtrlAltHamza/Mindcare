# Major backend and ML class summaries

This summary covers the central service boundaries and major existing inference,
retrieval, persistence, fusion, and training classes. The existing backend
contains additional helper/adapter classes in the same modules; they remain
listed in the Python source and are not moved or renamed by this additive
refactor. The machine-readable equivalent is `class_summary.json`.

| Class | Responsibility | Key state/methods | Main dependencies |
| --- | --- | --- | --- |
| `ScreeningService` | Keeps structured screening, model signals, and cited guidance separate. | `repository`, `rag_engine`; `screen` | Scorer, repository, `RAGEngine` |
| `RAGEngine` | Locally retrieves authoritative educational passages and formats citations. | `documents`; `retrieve`, `format_citations` | `knowledge_base/corpus.json` |
| `LongitudinalService` | Consent-gated trend query boundary. | `repository`, `tracker`; `patient_trends` | SQLite repository, tracker |
| `CounselorCoordinationService` | Coordinates active caseloads, queued human review, and counselor follow-up notes. | `repository`; caseload, triage, review, and status methods | SQLite repository |
| `LongitudinalTracker` | Computes within-instrument deltas and check-in history views. | `summarize` | Screening delta helper |
| `SQLiteCareRepository` | Consent-gated SQLite records, profiles, assignments, reviews, follow-up, and queue. | `database_path`; create/read/record/update methods | SQLite, core errors |
| `OnnxModel` | CPU-only named-input ONNX session and prediction. | session and I/O names; `predict` | ONNX Runtime, NumPy |
| `InferenceRouter` | ONNX-first execution with explicitly reported optional Python fallback. | model path/fallback; `predict` | `OnnxModel`, configured predictor |
| `ScreeningScore` / `ScoreBand` | Typed structured non-diagnostic score contracts. | instrument, total, band, responses; `to_dict` | None |
| `RAGPipeline` / `VectorStore` | Existing document ingestion, retrieval, and persistence. | documents/vectors; query/upload/index methods | Existing RAG and embedding modules |
| `LateFusion` / `FusionRuntime` | Existing modality combination, abstention, disagreement, and model adapter. | threshold/stacker and runtime; prediction methods | Fusion utilities, NumPy |
| `MindCarePredictor` | Existing text artifact loading and prediction boundary. | metadata, vocabulary, model state; loader methods | BiLSTM/SBERT model classes, PyTorch |
| `BiLSTMAttention` / `SBERTBiLSTMEnsemble` | Existing text sequence classifier variants. | Embedding, recurrent, attention/projection, classifier layers; `forward` | PyTorch, optional sentence embeddings |
| `VisionEngine` / `SERBackend` | Existing vision frame and audio emotion inference adapters. | Detector/classifier/tracking or model state; `process_frame`, `predict` | Existing modality models |
| `MultimodalTriageAgent` / `SmartRoomSession` | Existing orchestration of available media tools and temporary analysis workspace. | Tool/session/workspace state; analysis and cleanup methods | Existing media modules/filesystem |
| `EarlyStopper` | Existing validation-driven training stop helper. | Best score/patience; `step`, `should_stop` | Training loop |

Model classes expose behavioral signals only. They are not diagnostic decision
makers. See the SSD `.mmd` files for key interactions and
`class_summary.json` for module names and dependency lists.
