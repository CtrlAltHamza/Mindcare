# Deferred Diagram Specifications

These class / sequence / SSD diagrams are **deferred** until the post-refactoring / post-retraining phase completes. They are documented here as specifications so they can be generated later without redesign work.

## 1. System Class Diagram (deferred)

**Classes**
- `Student` (id, name, email, role, assignedCounsellorId, numericId)
- `Counsellor` (id, name, email, staffId, specialization)
- `Admin` (id, name, email)
- `Screening` (id, patientId, reportId, modalities[], riskLevel, riskLabel, fusedDistribution, reportJson, createdAt)
- `ClinicalReport` (reportId, studentId, riskLevel, steppedCareTier, summaryText, correlates[])
- `Assessment` (id, patientId, type PHQ-9/GAD-7/PSS-10, responses[], rawScore, severityBand, createdAt)
- `CrisisAlert` (id, patientId, counsellorId, screeningId, riskLevel, triggerChannel, matchedMarkers[], status, createdAt)
- `Appointment` (id, patientId, counsellorId, slot, status, notes)
- `Intervention` (id, patientId, title, milestone[], status, createdAt)
- `ModalityResult` (name, label, probabilities[], indicators[])
- `FusionEngine` (fuse(), abstain(), crisisOverride(), steppedCareTier())
- `RAGPipeline` (query(), retrieve(), addDocument())
- `CrisisDetector` (detect(), blank(), negationGuard())
- `Forecaster` (forecast7d(), baseline(), slope())
- `ExpressWorkspace` (bootstrap(), patientWorkspace(), persistScreening())
- `FlaskAPI` (analyze(), chat(), portalReports(), portalBootstrap())

**Associations**
- Student `1`--`*` Screening (a student has many screenings)
- Counsellor `1`--`*` Student (assignment)
- Screening `1`--`1` ClinicalReport
- Student `1`--`*` CrisisAlert
- Screening `1`--`*` CrisisAlert
- Counsellor `1`--`*` Appointment
- Student `1`--`*` Appointment
- Student `1`--`*` Assessment
- ModalityResult `*`--`1` Screening
- FusionEngine `*`--`*` ModalityResult (uses)
- RAGPipeline `*`--`1` ClinicalReport (correlates)

**Generalization**
- `User` (abstract) generalized by `Student`, `Counsellor`, `Admin`

## 2. Sequence Diagram — Multimodal Check-In (deferred)

**Actors / Objects:** Student, Frontend (React), Express Workspace, Flask API, TextModule, AudioModule, VisionModule, RPPGModule, FusionEngine, ClinicalReport, Database

**Flow**
1. Student → Frontend: submit journal text + media + typing cadence + 10s webcam
2. Frontend → Express Workspace: POST /api/v1/analyze (multipart)
3. Express Workspace → Database: INSERT screening row (pending)
4. Express Workspace → Flask API: forward analyze (or Flask serves directly)
5. Flask API → TextModule / AudioModule / VisionModule / RPPGModule: parallel inference
6. Each module → Flask API: return probabilities + indicators
7. Flask API → FusionEngine: fuse(labels, indicators, crisis, ragMatches, rppg)
8. FusionEngine → Flask API: fused state, severity, congruence, stepped-care tier
9. Flask API → Express Workspace: return report payload
10. Express Workspace → Database: UPDATE screening with reportJson + reportId
11. Express Workspace → Frontend: 200 + {id, reportId, ...result}
12. Frontend → Student: render Clinical Observation Report

**Alternatives**
- Crisis hit → FusionEngine tier = CRISIS_IMMEDIATE → Express Workspace → Database: INSERT CrisisAlert routed to assigned/base counsellor

## 3. Sequence Diagram — Counsellor Triage Queue (deferred)

**Actors / Objects:** Counsellor, Frontend, Express Workspace, Flask Portal API, Database

**Flow**
1. Counsellor → Frontend: open /report (counsellor role)
2. Frontend → Express Workspace: GET /api/bootstrap (Bearer token)
3. Express Workspace → Database: SELECT all patients (caseload 'all')
4. Express Workspace → Frontend: patient list + latest screenings
5. Counsellor → Frontend: select patient → view report
6. Frontend → Express Workspace: GET /api/patient/:id/workspace
7. Express Workspace → Database: SELECT screenings, alerts, assessments for patient
8. Express Workspace → Frontend: full workspace payload
9. Frontend → Counsellor: render severity-sorted queue + embedded report
10. Counsellor → Frontend: assign intervention / book appointment / request follow-up
11. Frontend → Express Workspace: POST/PATCH /api/therapy-plans | /api/appointments | /api/patients/:id/request-followup
12. Express Workspace → Database: write record; return 200

## 4. Sequence Diagram — RAG Companion Chat (deferred)

**Actors / Objects:** Student, Frontend, Express Workspace, Flask API, RAGPipeline, VectorStore, CrisisDetector

**Flow**
1. Student → Frontend: type message in companion chat
2. Frontend → Express Workspace: POST /api/chat {patientId, message}
3. Express Workspace → Flask API: forward /api/chat (or serve locally)
4. Flask API → CrisisDetector: check message (threshold 0.62--0.72)
5. CrisisDetector → Flask API: hit / no-hit
6. Flask API → RAGPipeline: query(message) [if no crisis override]
7. RAGPipeline → VectorStore: cosine similarity search (min relevance 0.20)
8. VectorStore → RAGPipeline: top-5 chunks + sources
9. RAGPipeline → Flask API: grounded reply + [Source N] citations
10. Flask API → Express Workspace: 200 + {messages[], crisisTriggered}
11. Express Workspace → Frontend: render assistant turn + source pills
12. Frontend → Student: display reply

**Fallback (index/LLM unavailable):** Offline raw RAG excerpts returned; frontend shows `chatError` banner with retry.

## 5. SSD — System Context (deferred)

**Boundary:** MindCare Platform (Flask backend + Express workspace + React frontend)

**External entities:** Student, Counsellor, Admin, University IT infrastructure, Vector store (local ./vector_store), Model artefacts (local ./models)

**Inputs:** Student check-in (text, voice, video, typing, webcam), counsellor actions (assign, book, note), admin actions (caseload, audit)

**Outputs:** Clinical Observation Report (printable), stepped-care tier, crisis alert, trajectory forecast, chat reply with citations

## Notes

- All diagrams are descriptive behavioural/physiological proxy indicators for counsellor triage; none encode medical or psychiatric diagnoses.
- Class and sequence diagrams will be rendered in LaTeX TikZ/tikz-uml after refactoring/retraining completes.
