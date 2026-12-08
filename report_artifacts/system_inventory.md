# MindCare System Inventory

## Scope and evidence

This inventory describes the repository implementation inspected for the FYP-II report: Flask in `backend/`, the Express/React application in `Mindcare_Frontend/`, the care-service layer, saved evaluation data in `eval/`, tests, and `ARCHITECTURE_DIAGRAMS.md`. Functional and quality requirements below are a requirements-oriented synthesis of implemented behavior, not a claim that the repository contains a separate approved requirements specification.

All model outputs and report content are descriptive behavioral indicators for counsellor triage. They are not medical diagnoses or a substitute for professional review. The domain adapters and care/report services explicitly carry non-diagnostic notices or `is_diagnosis: false` / equivalent response fields where applicable.

## System overview

MindCare provides a multimodal wellbeing screening workflow. A client submits text, audio, image, video, or structured check-in data to an HTTP layer. The Flask application validates and stores media according to its retention configuration, then delegates inference coordination to `TriageOrchestrator`. Modality adapters call existing text, image, and audio modules; `CrisisGuard` applies the shared language-safety detector; fusion combines usable modality evidence; and RAG provides cited educational material. The Flask layer assembles the existing response contract and portal/workspace persistence. A separate Express server exposes the frontend-facing workspace API and either proxies requests to Flask or uses its own pipeline. SQLite is used by multiple distinct stores; their schemas are not one shared database.

### Runtime and artifact locations

* `backend/model_paths.py` centralizes local model and knowledge-corpus paths through `ModelPaths`; `MINDCARE_MODEL_ROOT` can override the default `model_files/` root.
* The Flask upload registry stores uploaded assets below `MINDCARE_UPLOAD_DIR` and tracks them in `registry.json`. The retention policy is controlled by `MINDCARE_RETENTION` (`dev` by default, with consent/off handling in the API).
* `backend/modules/portal_db.py` uses repository-root `accounts.db` by default and initializes/migrates portal and workspace tables.
* The care-service repository uses `MINDCARE_CARE_DB` (default `mindcare_care.sqlite3`).
* `Mindcare_Frontend/server/db.ts` uses `MINDCARE_DB_PATH` or `mindcare.db` in the frontend working directory.
* Knowledge corpus, vector/index data, and local model artifacts are local files. The schemas below identify application-managed SQL data; they do not imply that model artifacts or uploaded files are stored in SQL.

## REST API inventory

### Authentication conventions

* **Flask API-key middleware:** every `/api/...` path except `/api/health`, `/api/v1/health`, and CORS `OPTIONS` is subject to `X-API-Key` when `MINDCARE_API_KEY` is configured. The key is optional when that environment variable is empty. Optional rate limiting is configured separately. The `_guard` decorator is an error-to-JSON wrapper, **not** an authentication decorator.
* **Workspace Blueprint:** signed `Authorization: Bearer ...` tokens are required for workspace routes except login/status/enrollment and the explicitly compatible portal bootstrap/appointment paths. Patient and counsellor checks, identity matching, and assignment scope are applied within route handlers. Verification enforcement is opt-in via `MINDCARE_REQUIRE_VERIFIED=1`.
* **Legacy `/api/portal/*`:** these routes use numeric requester/user identifiers and relationship/assignment checks when relevant; they do not share the workspace Blueprint's signed-Bearer gate. Protect access at deployment and do not treat caller-supplied numeric IDs as equivalent to authenticated identity.
* Methods and paths below are canonical routes. `backend/app.py` dynamically registers a `/api/v1/...` alias, with matching methods, for each `/api/...` route not already under `/api/v1/`. Thus legacy paths remain available. The explicit `/api/v1/...` routes and aliases are both included where they are not generated.

### Flask inference, media, safety, and RAG routes

| Method | Path | Auth/RBAC | Purpose |
|---|---|---|---|
| GET | `/api/health` | Public health exception | Readiness, model, optional-module, and multimodal status. |
| POST | `/api/predict` | Optional API key; JSON; text model must be ready | Text-based descriptive emotion indicators and guidance. |
| POST | `/api/predict/batch` | Optional API key; JSON; text model must be ready | Batch text prediction (up to 64 inputs). |
| POST | `/api/explain` | Optional API key; JSON; text model must be ready | Text prediction with an explanatory text response. |
| POST | `/api/assessment` | Optional API key; JSON | Score supported structured screening instruments and return bands/review flags. |
| POST | `/api/image/predict` | Optional API key; multipart image | Image expression/quality and descriptive visual indicators. |
| POST | `/api/video/predict` | Optional API key; multipart video, optional audio | Video or legacy SmartRoom analysis; may combine an audio upload. |
| POST | `/api/video/frame` | Optional API key; multipart frame | Stateful webcam-frame analysis. |
| POST | `/api/audio/analyze`, `/api/audio/predict` | Optional API key; multipart audio | Audio emotion/prosody/transcript analysis; two backward-compatible paths. |
| GET | `/api/uploads` | Optional API key | List registered media assets, optionally by kind. |
| GET | `/api/uploads/<asset_id>` | Optional API key | Retrieve one asset's registry metadata. |
| DELETE | `/api/uploads/<asset_id>` | Optional API key | Delete an asset via the explicit user-facing deletion route. |
| POST | `/api/uploads/scan` | Optional API key | Scan the configured upload directory for supported media. |
| POST | `/api/uploads/label` | Optional API key; JSON | Attach a manual label/note to a registered asset. |
| POST | `/api/scrape/reddit` | Optional API key; JSON; model readiness | Retrieve text posts for an analysis workflow when scraper support is available. |
| POST | `/api/scrape/twitter` | Optional API key; JSON; model readiness | Retrieve tweets for an analysis workflow when scraper support is available. |
| POST | `/api/chat` | Optional API key; JSON | Generate a supportive chat response with safety handling. |
| POST | `/api/chat/reset` | Optional API key; JSON | Reset a chat session. |
| POST | `/api/rag/upload`, `/api/v1/rag/upload` | Optional API key; multipart/document validation | Ingest an uploaded knowledge document. The v1 path is explicit. |
| GET | `/api/rag/documents`, `/api/v1/rag/documents` | Optional API key | List RAG documents and chunk counts. |
| POST | `/api/rag/query` | Optional API key; JSON | Query the RAG pipeline and return retrieved guidance/sources. |
| GET | `/api/baseline/status` | Optional API key | Read neutral-expression baseline status. |
| POST | `/api/baseline/enroll` | Optional API key; explicit consent and user/student context | Enroll a neutral-expression baseline from an image. |
| POST | `/api/v1/portal/mood-checkin` | Optional API key; explicit consent; patient/student context | Record an image-based mood check-in and baseline comparison. |
| POST | `/api/analyze` | Optional API key; text and/or multipart media | End-to-end multimodal triage and structured report assembly. |
| POST | `/api/v1/verify-exercise` | Optional API key; multipart image/frame | Verify exercise-frame presence/progress; returns frame metrics and instruction. |

### Flask legacy portal routes

The legacy portal database has two related but distinct user models: `portal_users` (`user`, `counselor`) for older self-service portal functions, and `users` (`student`, `counsellor`, `admin`) for student reports, assignments, notifications, and the workspace bridge. Unless a row says otherwise, these endpoints have the optional global API key only; authorization is based on route validation and, where provided, numeric ID/assignment/link checks.

| Method | Path | Auth/RBAC | Purpose |
|---|---|---|---|
| GET | `/api/portal/users` | Optional API key | List legacy portal users. |
| GET | `/api/portal/counselors` | Optional API key; optional user existence check | List counsellors and optional connection status. |
| GET | `/api/portal/connections` | Optional API key; counsellor ID must exist | List connection requests for a counsellor. |
| POST | `/api/portal/connect` | Optional API key; JSON; user/counsellor IDs validated | Request or approve a counsellor connection. |
| POST | `/api/portal/reports` | Optional API key; JSON; user or student record required | Save a legacy report or a student clinical-indicator report. |
| GET | `/api/portal/reports` | Optional API key; scoped by requester IDs/active relationship when supplied | Retrieve reports; supports legacy user/counsellor and student/counsellor query modes. |
| POST | `/api/portal/meetings` | Optional API key; JSON; user/counsellor must have active connection | Request a counselling meeting. |
| GET | `/api/portal/meetings` | Optional API key; user/counsellor query scope | List counselling meetings. |
| PATCH | `/api/portal/meetings/<meeting_id>` | Optional API key; JSON | Update meeting status, notes, time, duration, or room URL. |
| GET | `/api/portal/bootstrap` | Optional API key; optional user ID | Return portal users, assignments, notifications, and role-dependent summaries. |
| GET | `/api/portal/trajectory/<student_id>` | Optional API key; student must exist | Return student history and descriptive trajectory forecast. |
| POST | `/api/portal/appointments` | Optional API key; JSON; active counsellor assignment required | Create a student/counsellor appointment. |
| GET | `/api/portal/appointments` | Optional API key; optional student/counsellor filters | List appointments. |
| PATCH | `/api/portal/appointments`, `/api/portal/appointments/<appointment_id>` | Optional API key; JSON | Update appointment status, notes, or scheduled time. |
| POST | `/api/portal/interventions` | Optional API key; JSON; active assignment required | Create a counsellor intervention/milestone. |
| GET | `/api/portal/interventions` | Optional API key; optional student/counsellor filters | List interventions. |
| PATCH | `/api/portal/interventions`, `/api/portal/interventions/<intervention_id>` | Optional API key; JSON | Update intervention milestone or due date. |
| POST | `/api/portal/peer-posts` | Optional API key; JSON; student ID; crisis gate | Publish a peer post unless safety handling locks posting. |
| GET | `/api/portal/peer-posts` | Optional API key; optional student filter | List peer posts. |
| POST | `/api/portal/assign` | Optional API key; JSON; optional admin ID validation | Assign a counsellor to a student and maintain active assignment state. |

### Flask signed-token workspace routes

All rows below use the Blueprint's signed Bearer-token gate except the public authentication endpoints and the explicitly compatible bootstrap/appointment routes. Patient/counsellor rows also use role and resource-scope checks described in the final column.

| Method | Path | Auth/RBAC | Purpose |
|---|---|---|---|
| POST, OPTIONS | `/api/v1/auth/student-enroll` | Public enrollment flow; invitation key and email validation | Create/enroll patient account and issue a patient token. |
| POST | `/api/v1/auth/student-invite` | Counsellor Bearer token; assigned patient scope and enrollment admin key | Issue a time-limited invitation for an assigned patient. |
| POST, OPTIONS | `/api/v1/auth/student-login` | Public login | Authenticate patient and issue signed token. |
| GET | `/api/v1/auth/status` | Public | Report whether counsellor login is configured. |
| GET | `/api/v1/auth/me` | Counsellor Bearer token | Return the authenticated counsellor profile. |
| POST | `/api/v1/auth/counsellor-login` | Public login | Authenticate counsellor and issue signed token. |
| GET | `/api/bootstrap` | Patient or counsellor Bearer token | Return the caller's own workspace or assigned caseload context. |
| GET | `/api/patient/<patient_id>/workspace` | Patient self or assigned counsellor | Return patient workspace data, with patient scope authorization. |
| POST | `/api/patients/<patient_id>/link-counsellor` | Patient Bearer token | Link the authenticated patient to a counsellor, scoped to self. |
| POST | `/api/patients/<patient_id>/request-followup` | Bearer token; patient/resource scope checked in handler | Request follow-up for an in-scope patient. |
| POST | `/api/assessments` | Patient Bearer token | Submit a patient assessment. |
| POST | `/api/medications` | Patient Bearer token | Add a patient medication record. |
| POST | `/api/medications/<med_id>/log` | Patient Bearer token; patient/medication scope | Record medication adherence. |
| POST | `/api/therapy-plans` | Bearer token; handler applies patient/counsellor scope | Create a therapy plan for an in-scope patient. |
| PATCH | `/api/therapy-plans/<plan_id>/milestone` | Bearer token; handler applies resource scope | Update a therapy-plan milestone. |
| POST | `/api/appointments` | Patient Bearer token | Request a workspace appointment. |
| POST | `/api/wellness-logs` | Patient Bearer token | Record a wellness activity/log. |
| POST | `/api/v1/portal/review-note` | Counsellor Bearer token; assigned student relationship | Add a counsellor review note. |
| PATCH | `/api/alerts/<alert_id>` | Counsellor Bearer token; assigned alert | Update an assigned safety alert. |
| GET | `/api/v1/portal/students/<student_id>/mood-history` | Counsellor Bearer token; active student assignment | Read a student's mood-history proxy indicators. |
| POST | `/api/v1/screenings` | Bearer token; patient self or assigned counsellor | Persist a screening/report and associated triage items. |
| PATCH | `/api/appointments/<appointment_id>` | Counsellor Bearer token; appointment assignment | Update an assigned appointment. |
| GET, POST | `/api/v1/portal/appointments` | Patient/counsellor Bearer token with role scope; no-token compatibility delegates to legacy handler | List appointments or create a request. |
| GET | `/api/v1/portal/bootstrap` | Patient/counsellor Bearer token with role scope; no-token compatibility delegates to legacy handler | Return patient workspace or counsellor caseload bootstrap. |
| GET | `/api/counsellor/<counsellor_id>/caseload` | Counsellor Bearer token; caller may read own caseload only | Return assigned patients and related records. |

### Flask dedicated media Blueprint

| Method | Path | Auth/RBAC | Purpose |
|---|---|---|---|
| POST | `/api/v1/audio/ser` | Optional global API key; multipart audio | Dedicated speech-emotion analysis route. |
| POST | `/api/v1/video/analyze` | Optional global API key; multipart video and optional audio | Dedicated video emotion analysis route. |
| POST | `/api/v1/video/av-similarity` | Optional global API key; multipart video and optional audio | Return cross-modal audio/visual similarity and diagnostics. |

### Express frontend server routes

The Express server is a second API surface, not a mirror of every Flask route. Its auth middleware uses the same HMAC token format and configured auth secret as the workspace Blueprint. The UI also calls these routes directly.

| Method | Path | Auth/RBAC | Purpose |
|---|---|---|---|
| GET | `/api/health` | Public | Frontend server health. |
| POST | `/api/v1/auth/student-enroll` | Public enrollment; invitation key | Create patient account and token. |
| POST | `/api/v1/auth/student-invite` | Counsellor token; assigned patient | Issue student enrollment invitation. |
| OPTIONS | `/api/v1/auth/student-login`, `/api/v1/auth/student-enroll` | CORS preflight | Return allowed origin/method/header metadata. |
| POST | `/api/v1/auth/student-login` | Public login | Authenticate patient. |
| GET | `/api/v1/auth/status` | Public | Read counsellor-passcode configuration. |
| GET | `/api/v1/auth/me` | Counsellor token | Return counsellor profile. |
| POST | `/api/v1/auth/counsellor-login` | Public login | Authenticate counsellor. |
| GET | `/api/bootstrap` | Signed Bearer token; self/assigned scope | Return bootstrap workspace payload. |
| GET | `/api/patient/:patientId/workspace` | Signed Bearer token; patient self/assigned counsellor | Return patient workspace. |
| POST | `/api/patients/:patientId/link-counsellor` | Patient token | Link counsellor. |
| POST | `/api/analyze` | Signed Bearer token; patient must match the patient ID or counsellor must be assigned to that patient | Analyze a JSON payload, proxy to Flask when configured, and persist the screening. |
| POST | `/api/v1/portal/mood-checkin` | Patient token; explicit consent and patient scope | Proxy/create mood check-in. |
| POST | `/api/v1/analyze` | Signed Bearer token; patient token must match patient ID; counsellor role is accepted by the route's role check | Proxy Flask multimodal triage or run local pipeline and persist results. |
| POST | `/api/v1/screenings` | Patient token; patient scope | Persist a completed screening. |
| POST | `/api/patients/:patientId/request-followup` | Patient token; self scope | Request counsellor follow-up. |
| POST | `/api/assessments` | Patient token | Save a structured assessment. |
| POST | `/api/medications` | Patient token | Create medication record. |
| POST | `/api/medications/:medId/log` | Patient token | Record medication adherence. |
| POST | `/api/therapy-plans` | Patient/counsellor token; patient scope | Create therapy plan. |
| PATCH | `/api/therapy-plans/:planId/milestone` | Patient/counsellor token; plan scope | Update plan milestone. |
| POST | `/api/appointments` | Patient token; patient scope | Request appointment. |
| PATCH | `/api/appointments/:appointmentId` | Counsellor token; appointment scope | Update appointment. |
| GET | `/api/v1/portal/appointments` | Patient/counsellor token; role and assignment scope | Retrieve appointment queue. |
| GET | `/api/v1/portal/bootstrap` | Patient/counsellor token; role and assignment scope | Retrieve workspace bootstrap. |
| POST | `/api/v1/portal/review-note` | Counsellor token; assigned patient | Add review note. |
| GET | `/api/counsellor/:counsellorId/caseload` | Counsellor token; own ID only | Retrieve counsellor caseload. |
| PATCH | `/api/alerts/:alertId` | Counsellor token; assigned alert | Update alert status. |
| POST | `/api/chat` | Patient token for support chat; counsellor token and linked-student scope for clinical RAG mode | Generate supportive chat or counsellor reference response and persist support-chat turns. |
| POST | `/api/wellness-logs` | Patient token | Save wellness log. |
| POST | `/api/v1/verify-exercise` | Multipart frame; no route-specific token/role check (optional verified-token gate only when enabled) | Proxy exercise-frame verification to Flask when configured. |

**Express scope note:** `/api/analyze` checks that a patient token matches the submitted patient or that a counsellor is assigned to the patient. The multipart `/api/v1/analyze` handler checks patient identity for patient tokens and accepts the counsellor role in its route-level authorization check; it does not perform the same explicit assignment comparison in that handler.

## Object-oriented structure and responsibilities

| Type | Responsibility and collaboration |
|---|---|
| `BaseModalityAnalyzer` | Abstract contract for modality readiness, input validation, prediction, and a non-fabricating fallback response. |
| `BaseRetriever` | Abstract readiness and cited-passage retrieval contract. |
| `VisionEmotionAnalyzer` | Validates image paths, resolves vision readiness from `ModelPaths`, and delegates image/video/frame processing to the compatible vision runtime. |
| `AudioEmotionAnalyzer` | Validates audio paths, checks configured audio artifacts, and delegates to the existing audio path predictor. |
| `TextSentimentAnalyzer` | Validates text, checks supported artifact sets, and delegates single/batch/safe text operations to existing inference functions. |
| `CrisisGuard` | Single adapter to the centralized English, Urdu, and Roman Urdu safety detector; does not determine diagnosis. |
| `MultimodalFusionEngine` | Adapter for fusion readiness, inference, and unavailable fallback behavior. `TriageOrchestrator` holds the calibrated late-fusion runtime for combined modalities. |
| `ClinicalRAGRetriever` | Validates queries, resolves the knowledge corpus through `ModelPaths`, and delegates passage search/citation formatting to `RAGEngine`. |
| `TriageOrchestrator` | Facade that owns modality adapters, the safety guard, optional clinical retriever, and late-fusion runtime. It exposes modality analysis, crisis checking, fusion, and RAG guidance methods. |
| `ModelPaths` | Central artifact resolver used by adapters and inference modules, with environment-based root override and legacy artifact locations. |
| `SQLiteCareRepository` | Consent-aware storage for pseudonymous patients, counsellors, assignments, screenings, check-ins, reviews, and triage queue entries. |
| `ScreeningService`, `LongitudinalService`, `CounselorCoordinationService` | Service-layer use cases that validate/summarize screenings, derive longitudinal descriptive trends, and coordinate counsellor assignments/reviews. |
| `RAGEngine` | Local corpus retrieval and citation formatting used by the retriever and screening service. |
| Flask `app.py` | HTTP concerns: route registration, validation, global API-key/rate limiting, uploads, orchestration calls, and response formatting. |
| Express server | Frontend API, signed-token authentication, role/scope middleware, persistence, and proxy/local-pipeline integration. |

### Selected code listings (actual source excerpts)

The following snippets are taken from the named classes and keep their original public names. They are shown as implementation listings, not as the complete source modules.

#### Listing 1 — modality and retrieval contracts (`backend/core/interfaces.py`)

```python
from abc import ABC, abstractmethod
from typing import Any


class BaseModalityAnalyzer(ABC):
    @abstractmethod
    def is_ready(self) -> bool:
        """Return whether the analyzer's primary model artifacts are available."""

    @abstractmethod
    def validate_input(self, value: Any) -> Any:
        """Validate and normalize an analyzer input."""

    @abstractmethod
    def predict(self, value: Any, **kwargs) -> dict:
        """Return descriptive behavioral indicators for one input."""

    @abstractmethod
    def fallback_result(self, reason: str) -> dict:
        """Describe unavailable analysis without fabricating a prediction."""


class BaseRetriever(ABC):
    @abstractmethod
    def is_ready(self) -> bool:
        """Return whether the retrieval corpus is available."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list:
        """Return relevant passages with source citations."""
```

#### Listing 2 — analysis facade (`backend/inference.py`)

```python
import sys
from typing import Callable, Optional

from backend.core.analyzers import (
    AudioEmotionAnalyzer,
    ClinicalRAGRetriever,
    CrisisGuard,
    MultimodalFusionEngine,
    TextSentimentAnalyzer,
    VisionEmotionAnalyzer,
)


class TriageOrchestrator:
    """Coordinates domain analyzers while leaving HTTP contracts in the API layer."""

    def __init__(
        self, vision=None, audio=None, text=None, crisis=None,
        fusion=None, clinical_rag=None,
    ):
        inference_module = sys.modules[__name__]
        self.vision = vision or VisionEmotionAnalyzer(inference_module=inference_module)
        self.audio = audio or AudioEmotionAnalyzer(inference_module=inference_module)
        self.text = text or TextSentimentAnalyzer(inference_module=inference_module)
        self.crisis = crisis or CrisisGuard(inference_module=inference_module)
        self.fusion = fusion or MultimodalFusionEngine(inference_module=inference_module)
        self._clinical_rag = clinical_rag
        self._clinical_rag_type = ClinicalRAGRetriever
        self._late_fusion = None

    def analyze_image(self, path: str, **kwargs):
        return self.vision.analyze_image(path, **kwargs)

    def analyze_audio(self, path: str, **kwargs) -> dict:
        return self.audio.predict(path, **kwargs)

    def analyze_text(
        self, text: str, predict_fn: Optional[Callable] = None
    ) -> dict:
        if predict_fn is not None:
            return predict_fn(text)
        return self.text.predict(text)

    def check_crisis(self, text: str, extra_texts=None) -> dict:
        return self.crisis.check(text, extra_texts=extra_texts)
```

#### Listing 3 — safety and fusion adapters (`backend/core/analyzers.py`)

```python
import sys
from typing import Any, Optional


def _inference_module(module=None):
    if module is not None:
        return module
    module = sys.modules.get("backend.inference")
    if module is not None:
        return module
    module = sys.modules.get("inference")
    if module is not None:
        return module
    try:
        import inference
    except ModuleNotFoundError:
        from backend import inference
    return inference


class CrisisGuard:
    """Single adapter to the centralized English, Urdu, and Roman Urdu guard."""

    def is_ready(self) -> bool:
        return True

    def validate_input(self, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Crisis-check input must be text.")
        return value

    def check(self, text: Any, extra_texts: Optional[list[str]] = None) -> dict:
        try:
            from modules.safety.crisis import detect
        except ModuleNotFoundError:
            from backend.modules.safety.crisis import detect

        return detect(self.validate_input(text), extra_texts=extra_texts)


class MultimodalFusionEngine:
    def __init__(self, inference_module=None):
        self.inference_module = inference_module

    def is_ready(self) -> bool:
        return bool(_inference_module(self.inference_module).get_fusion().status().get("available"))

    def predict(self, vision, acoustic, text_embedding) -> dict:
        return _inference_module(self.inference_module).get_fusion().predict(
            vision, acoustic, text_embedding
        )
```

#### Listing 4 — cited retrieval adapter (`backend/core/analyzers.py`)

```python
from typing import Optional

from backend.core.interfaces import BaseRetriever
from backend.model_paths import ModelPaths, is_nonempty_file


class ClinicalRAGRetriever(BaseRetriever):
    def __init__(self, model_paths: Optional[ModelPaths] = None, engine=None):
        self.model_paths = model_paths or ModelPaths()
        if engine is None:
            try:
                from backend.services.rag_engine import RAGEngine
            except ModuleNotFoundError:
                from services.rag_engine import RAGEngine

            engine = RAGEngine(corpus_path=self.model_paths.knowledge_corpus)
        self.engine = engine

    def is_ready(self) -> bool:
        return is_nonempty_file(self.model_paths.knowledge_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        return self.engine.retrieve(query, top_k=top_k)
```

#### Listing 5 — model artifact resolution (`backend/model_paths.py`)

```python
import os
from pathlib import Path
from typing import Optional


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_model_root(override_root: Optional[str | Path] = None) -> Path:
    if override_root:
        return Path(override_root).expanduser().resolve()
    env_root = os.getenv("MINDCARE_MODEL_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (_default_repo_root() / "model_files").resolve()


class ModelPaths:
    def __init__(self, root: Optional[str | Path] = None) -> None:
        self.root = get_model_root(root)
        self.legacy_models = _default_repo_root() / "models"
        self.knowledge_corpus = _default_repo_root() / "knowledge_base" / "corpus.json"
        self.vision_vit = self.root / "vision" / "vit_full_finetuned_opset17.onnx"
        self.audio_ser = self.root / "audio" / "urdu_ser_mindcare_opset17.onnx"
        self.text_keras_h5 = self.root / "text" / "expanded_9disorder_model.h5"
        self.fusion_stacker = self.root / "fusion" / "stacker.joblib"
```

## Persistence and database schemas

### Backend portal/workspace SQLite (`accounts.db` by default)

The schema is created/migrated by `backend/modules/portal_db.py`. It contains legacy and workspace/counselling tables in one physical SQLite database. Foreign keys are defined where shown in the DDL; several legacy tables intentionally have no declared relationship.

| Table | Main identifiers and stored information |
|---|---|
| `portal_users` | Numeric user ID, name/email, role (`user` or `counselor`), specialization, city, creation time. |
| `counselor_connections` | Legacy user and counsellor references, pending/active status, creation time. |
| `saved_reports` | Legacy user-owned report ID, triage level, summary, JSON payload, counsellor-sharing flag, time. |
| `user_emotion_baselines` | Legacy user baseline label, emotion distribution JSON, enrollment time, optional embedding. |
| `student_emotion_baselines` | Student baseline label, distribution JSON, enrollment time, optional embedding. |
| `mood_history` | Student, timestamp/source, dominant expression label, probabilities, baseline delta, visual reliability, masked-affect flag. |
| `counseling_meetings` | Legacy user/counsellor, time, duration, mode/topic/status, room URL, counsellor notes. |
| `users` | Numeric ID, name/email, role (`student`, `counsellor`, `admin`), department/specialization, crisis lock. |
| `assignments` | Student/counsellor links and active status. |
| `clinical_reports` | Student report ID, risk-level proxy (1–8), stepped-care JSON/text, summary, full JSON, creation time. |
| `patient_telemetry` | Student, bounded risk score, source, details JSON, recorded time. |
| `appointments` | Student/counsellor, schedule, mode/topic/status, counsellor notes, creation time. |
| `interventions` | Student/counsellor, title/goal, milestone status, due date, creation time. |
| `peer_posts` | Student, content, crisis-flag field, creation time. |
| `notifications` | Recipient user, severity, message, read state, optional report payload, time. |
| `workspace_users` | Text ID plus numeric bridge ID, role, password hash, counsellor assignment, profile fields, language and availability. |
| `student_enrollment_tokens` | Student ID, hashed one-time invitation token, expiry. |
| `workspace_screenings` | Screening/report IDs, patient, risk-level proxy/label, fused state, crisis/masked flags, safety notice, clinical-review JSON, full payload, timestamp. |
| `workspace_assessments` | Assessment ID, patient, instrument/responses, raw/max score, severity band, reaction/accuracy, normalized risk, time. |
| `workspace_medications` | Patient medication, dosage/schedule, prescriber note, active flag, time. |
| `workspace_medication_logs` | Medication/patient IDs, taken/skipped status, side-effect note, logged time. |
| `workspace_therapy_plans` | Patient/counsellor, title/modality/goals, milestones JSON, status, timestamps. |
| `workspace_appointments` | Patient/counsellor, slot/reason/status/session notes/risk-at-session, time. |
| `workspace_alerts` | Patient/counsellor/screening, risk level, trigger channel, similarity proxy, matched markers, report payload, status, time. |
| `workspace_chat_messages` | Patient, sender, message, action metadata, suggested counsellor, crisis flag, time. |
| `workspace_wellness_logs` | Patient, track/title/notes, calm-before/after ratings, time. |

Indexes support active assignments, student report/telemetry/mood-history timelines, and notification retrieval. `portal_db.initialize_db()` also adds compatibility columns and seeds demonstration portal/counsellor records when appropriate.

### Care-service SQLite (`MINDCARE_CARE_DB`)

`SQLiteCareRepository` creates seven consent-aware tables:

| Table | Key fields and relationships |
|---|---|
| `patients` | Pseudonymous patient ID, screening/storage consent flags, privacy-flags JSON, creation time. |
| `counselors` | Counsellor ID, display name, profile JSON, creation time. |
| `caseload_assignments` | Patient/counsellor foreign keys, active flag, assignment time; composite primary key. |
| `screening_records` | Patient FK, instrument, total/maximum, band, optional review flag, responses JSON, submitted time. |
| `checkin_entries` | Patient FK, check-in/journal type, optional mood rating, note, timestamp. |
| `counselor_reviews` | Patient/counsellor FKs, optional screening FK, note, follow-up status, time. |
| `triage_queue` | Screening FK/primary key, patient FK, reason/status/time. |

The repository enforces consent before storage-dependent operations and exposes repository/service-level longitudinal and counsellor workflows.

### Frontend SQLite (`MINDCARE_DB_PATH`)

`Mindcare_Frontend/server/db.ts` creates ten application tables:

* `users`: string ID, identity/contact, patient/counsellor role, preferences/profile, assigned counsellor, available slots, created time (plus additive columns for numeric ID and password hash in later initialization).
* `screenings`: patient FK, modality/text/transcript and diagnostic trace payloads as JSON, fused distribution, risk-level proxy/label, conformal set, crisis fields, feedback/self-report, timestamp; additive report and clinical-review columns.
* `assessments`: patient FK, instrument, responses, raw/max score, severity band, reaction/accuracy, normalized risk, timestamp.
* `medications` and `medication_logs`: patient/medication references, schedule/adherence status, side-effect note, timestamps.
* `therapy_plans`: patient/counsellor, title/modality/goals/milestones, status and timestamps.
* `appointments`: patient/counsellor, slot, reason/status, notes, risk-at-session, timestamp.
* `crisis_alerts`: patient/counsellor/screening, risk proxy, trigger channel, similarity score, markers/status/time.
* `chat_messages`: patient, sender/message/action metadata, crisis flag, timestamp.
* `wellness_logs`: patient, track/title/notes, calm ratings, timestamp.

The Express server adds `student_enrollment_tokens` for hashed invitation tokens. This frontend database is separate from the Flask `accounts.db` and care-service database.

### Non-SQL storage

* Uploaded media and `registry.json` under the configured upload directory.
* Local knowledge corpus and retrieval index/vector data.
* Local vision/audio/text/fusion model artifacts under the configured model root.
* Evaluation manifests, prediction CSVs, and run metadata under `eval/`.

## Requirements synthesis

The following requirements are derived from implemented routes, services, schemas, tests, and repository documentation. They should be checked against the team's approved project proposal/SRS before inclusion as formally baselined requirements.

### Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | Accept text, audio, image, video, and supported structured assessment/check-in inputs through backward-compatible API routes. |
| FR-02 | Validate request payloads and media types; return structured errors for unsupported or incomplete requests. |
| FR-03 | Produce descriptive modality-level behavioral indicators, confidence/probability information where available, and explicit unavailable/abstention results rather than fabricated predictions. |
| FR-04 | Apply centralized safety-language checks, including English, Urdu, and Roman Urdu patterns, and give safety signals priority in fusion/reporting. |
| FR-05 | Combine available modality evidence with reliability-aware fusion and retain per-modality evidence in the response. |
| FR-06 | Return structured clinical-observation reports, triage summaries, notices, and RAG-backed guidance while explicitly avoiding diagnostic claims. |
| FR-07 | Retrieve cited educational passages from the local RAG corpus and support document ingestion/listing/query routes. |
| FR-08 | Maintain optional neutral-expression baselines and compare later observed expression distributions with them. |
| FR-09 | Support patient/counsellor account flows, assignment-scoped workspaces, assessments, check-ins, screenings, care plans, appointments, medication logs, alerts, and follow-up records. |
| FR-10 | Support report persistence, report retrieval, counsellor review, notifications, and descriptive longitudinal summaries. |
| FR-11 | Record/serve chat and wellness activities with crisis checks and suitable escalation or safe fallback behavior. |
| FR-12 | Provide consent-aware storage and media retention/deletion controls. |
| FR-13 | Preserve existing module-level inference imports, route paths, v1 aliases, and response compatibility. |

### Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | **Safety framing:** outputs describe behavioral proxies for counsellor triage and are not diagnoses or autonomous clinical decisions. |
| NFR-02 | **Privacy:** require explicit consent for designated image check-ins/baselines, honor retention configuration, and keep persistence scopes explicit. |
| NFR-03 | **Authorization:** protect configured APIs with API keys; use signed Bearer tokens and role/assignment checks for workspace access. |
| NFR-04 | **Reliability:** isolate optional model capabilities, return clear unavailable/fallback states, and preserve HTTP and module-level compatibility. |
| NFR-05 | **Modularity:** separate HTTP, orchestration, modality adapters, safety/fusion, retrieval, services, and repositories. |
| NFR-06 | **Auditability:** keep source citations and per-modality evidence where available; use structured records and evaluation artifacts. |
| NFR-07 | **Resource awareness:** heavy libraries/model paths are loaded through existing lazy/runtime mechanisms; benchmark harness in this report stubs inference and must not be interpreted as GPU/model throughput. |
| NFR-08 | **Maintainability:** use centralized model-path resolution and typed/service/repository boundaries where implemented. |

## Evaluation and test evidence

The repository contains pytest suites under `tests/` and `eval/tests/`, evaluation manifests for text, Urdu audio, and vision, and saved prediction/result files under `eval/results/`. `eval/harness.py` can run backend adapters or score saved predictions; `eval/metrics.py` provides confusion matrices, accuracy, macro-F1, calibration, abstention, and latency statistics. ROC/PR plotting is added as a report-only utility in this folder and consumes saved prediction data by default.

See [benchmarks_and_tests.md](./benchmarks_and_tests.md) and [benchmarks_and_tests.json](./benchmarks_and_tests.json) for the executed fast-test run, module pass counts, reproducible route benchmark measurements, and 12 representative test cases. Benchmark route latencies use deterministic adapters and isolated temporary storage: they measure HTTP/orchestration overhead, not production inference latency.
