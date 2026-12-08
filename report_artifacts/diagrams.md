# MindCare Architecture Diagrams

These diagrams preserve the Class, Sequence, and Component diagrams documented in `ARCHITECTURE_DIAGRAMS.md` and add Use Case, Activity, and Entity-Relationship views. Class names, roles, routes, and storage entities reflect the inspected source. Entity-relationship links are logical/foreign-key relationships; where the SQL schema does not declare a foreign-key constraint, the note says so.

All analysis and report outputs are descriptive behavioral indicators for counsellor triage, not clinical diagnoses.

## UML Class Diagram (existing)

```mermaid
classDiagram
    class BaseModalityAnalyzer {
        <<abstract>>
        +is_ready() bool
        +validate_input(value) Any
        +predict(value, kwargs) dict
        +fallback_result(reason) dict
    }
    class BaseRetriever {
        <<abstract>>
        +is_ready() bool
        +retrieve(query, top_k) list
    }
    class VisionEmotionAnalyzer
    class AudioEmotionAnalyzer
    class TextSentimentAnalyzer
    class CrisisGuard {
        +check(text, extra_texts) dict
    }
    class MultimodalFusionEngine
    class ClinicalRAGRetriever
    class TriageOrchestrator {
        +analyze_image(path) tuple
        +analyze_audio(path, kwargs) dict
        +analyze_video(path, kwargs) dict
        +analyze_text(text) dict
        +check_crisis(text, extra_texts) dict
        +fuse_behavioral_signals(modalities, crisis, observations, reliabilities) dict
        +retrieve_clinical_guidance(query, top_k) list
    }
    class ModelPaths {
        +root
        +vision_vit
        +audio_ser
        +text_keras_h5
        +fusion_stacker
        +knowledge_corpus
    }
    class ExistingInferenceModules {
        <<compatibility entrypoints>>
        +predict_pipeline(text)
        +analyze_audio_path(path)
        +analyze_video_multimodal(path)
        +get_vision()
        +get_fusion()
    }
    class RAGEngine {
        +retrieve(query, top_k) list
        +format_citations(passages) list
    }

    BaseModalityAnalyzer <|-- VisionEmotionAnalyzer
    BaseModalityAnalyzer <|-- AudioEmotionAnalyzer
    BaseModalityAnalyzer <|-- TextSentimentAnalyzer
    BaseRetriever <|-- ClinicalRAGRetriever
    TriageOrchestrator o-- VisionEmotionAnalyzer
    TriageOrchestrator o-- AudioEmotionAnalyzer
    TriageOrchestrator o-- TextSentimentAnalyzer
    TriageOrchestrator o-- CrisisGuard
    TriageOrchestrator o-- MultimodalFusionEngine
    TriageOrchestrator o-- ClinicalRAGRetriever
    VisionEmotionAnalyzer ..> ModelPaths
    AudioEmotionAnalyzer ..> ModelPaths
    TextSentimentAnalyzer ..> ModelPaths
    MultimodalFusionEngine ..> ModelPaths
    ClinicalRAGRetriever --> RAGEngine
    VisionEmotionAnalyzer ..> ExistingInferenceModules
    AudioEmotionAnalyzer ..> ExistingInferenceModules
    TextSentimentAnalyzer ..> ExistingInferenceModules
    MultimodalFusionEngine ..> ExistingInferenceModules
```

## UML Sequence Diagram (existing)

```mermaid
sequenceDiagram
    actor Client
    participant API as Flask app.py
    participant Triage as TriageOrchestrator
    participant Analyzer as Domain analyzer
    participant Guard as CrisisGuard
    participant Fusion as MultimodalFusionEngine
    participant Paths as ModelPaths
    participant Model as Existing inference module/model

    Client->>API: Submit text, image, audio, or video
    API->>API: Authenticate, validate HTTP payload, persist upload
    API->>Triage: Analyze request
    Triage->>Analyzer: Validate and analyze modality
    Analyzer->>Paths: Resolve configured artifact locations
    Analyzer->>Model: Call compatible inference entrypoint
    Model-->>Analyzer: Behavioral indicators and evidence
    opt Text or transcript is available
        Triage->>Guard: Check crisis language
        Guard->>Model: Use centralized crisis rules
        Model-->>Guard: Safety signal and matched evidence
        Guard-->>Triage: Safety result
    end
    opt More than one modality is usable
        Triage->>Fusion: Combine modality vectors and reliability
        Fusion->>Paths: Resolve fusion artifacts
        Fusion->>Model: Run existing fusion runtime
        Model-->>Fusion: Fused descriptive indicators
        Fusion-->>Triage: Fusion result
    end
    Triage-->>API: Analysis result (is_diagnosis: false)
    API->>API: Format backward-compatible REST response
    API-->>Client: JSON response
```

## UML Component Diagram (existing)

```mermaid
flowchart LR
    Client[Web or mobile client] -->|Existing REST endpoints| HTTP[Flask app.py]
    HTTP -->|Validated request and uploaded paths| Facade[TriageOrchestrator]
    Facade --> Vision[VisionEmotionAnalyzer]
    Facade --> Audio[AudioEmotionAnalyzer]
    Facade --> Text[TextSentimentAnalyzer]
    Facade --> Crisis[CrisisGuard]
    Facade --> Fusion[MultimodalFusionEngine]
    Facade --> Retriever[ClinicalRAGRetriever]
    Vision --> LegacyVision[Existing vision pipeline]
    Audio --> LegacyAudio[Existing audio and ASR pipeline]
    Text --> LegacyText[Existing text inference functions]
    Crisis --> SafetyRules[Centralized crisis rules]
    Fusion --> LegacyFusion[Existing fusion runtime]
    Retriever --> RAG[RAGEngine and cited education corpus]
    Vision --> Paths[ModelPaths]
    Audio --> Paths
    Text --> Paths
    Fusion --> Paths
    Retriever --> Paths
    Paths --> Artifacts[(Local model and corpus artifacts)]
    LegacyVision --> Result[Non-diagnostic behavioral indicators]
    LegacyAudio --> Result
    LegacyText --> Result
    SafetyRules --> Result
    LegacyFusion --> Result
    RAG --> Result
    Result --> HTTP
```

## Use Case Diagram

```mermaid
flowchart LR
    Patient[Patient / student]
    Counselor[Counsellor]
    Admin[Administrator]
    Guest[Unauthenticated visitor]
    Analyzer((Submit voluntary text or media))
    Review((Review descriptive screening report))
    Assess((Complete structured assessment))
    Checkin((Record consented mood check-in))
    Wellness((Record wellness activity))
    Appointment((Request or manage appointment))
    Followup((Request counsellor follow-up))
    Caseload((Review assigned caseload))
    ReviewNote((Add review note))
    Alerts((Acknowledge assigned safety alert))
    Manage((Manage user/assignment records))
    Login((Enroll or sign in))
    Guidance((Retrieve cited wellbeing guidance))
    Consent((Provide/withdraw consent))

    Guest --> Login
    Patient --> Consent
    Patient --> Analyzer
    Patient --> Assess
    Patient --> Checkin
    Patient --> Wellness
    Patient --> Appointment
    Patient --> Followup
    Patient --> Guidance
    Patient --> Review
    Counselor --> Login
    Counselor --> Caseload
    Counselor --> Review
    Counselor --> ReviewNote
    Counselor --> Alerts
    Counselor --> Appointment
    Counselor --> Guidance
    Admin --> Manage
    Admin --> Caseload
    Analyzer -. includes .-> Guidance
    Review -. contains .-> Guidance
    Review -. flags for human review, never diagnoses .-> Counselor
```

**Use-case constraints:** patient actions are scoped to the signed-in patient; counsellor actions are scoped to assigned students/alerts; administrator functions are separate. Some legacy portal endpoints use older numeric-ID request contracts and should not be confused with the signed-token workspace flow. Mood-photo check-ins and baseline enrollment require explicit consent.

## Activity Diagram — multimodal triage and reporting

```mermaid
flowchart TD
    Start((Start))
    Submit[Receive voluntary text and/or media]
    Auth{API key/token and role scope valid?}
    Reject[Return structured authorization error]
    Validate{Payload and media valid?}
    Invalid[Return validation error]
    Consent{Explicit consent required and present?}
    ConsentReject[Decline this consent-gated operation]
    Store[Persist uploaded media under retention policy]
    Text[Analyze available text]
    Audio[Analyze available audio]
    Vision[Analyze available image/video]
    Crisis[Run centralized crisis-language check]
    Reliability[Check modality reliability and availability]
    Fusion{Usable modality evidence available?}
    Fuse[Fuse available behavioral indicators]
    Fallback[Return non-fabricating unavailable/partial result]
    RAG[Retrieve cited educational context when available]
    Report[Assemble per-modality evidence and descriptive report]
    Human{Safety or review signal present?}
    HumanReview[Surface safety notice / counsellor follow-up signal]
    Response[Format backward-compatible response with non-diagnostic disclaimer]
    Retain{Retention policy permits storage?}
    Delete[Delete temporary media and registry entry]
    End((End))

    Start --> Submit --> Auth
    Auth -- No --> Reject --> End
    Auth -- Yes --> Validate
    Validate -- No --> Invalid --> End
    Validate -- Yes --> Consent
    Consent -- No --> ConsentReject --> End
    Consent -- Yes / not required --> Store
    Store --> Text
    Store --> Audio
    Store --> Vision
    Text --> Crisis
    Audio --> Crisis
    Vision --> Reliability
    Crisis --> Reliability
    Reliability --> Fusion
    Fusion -- Yes --> Fuse --> RAG
    Fusion -- No --> Fallback --> RAG
    RAG --> Report --> Human
    Human -- Yes --> HumanReview --> Response
    Human -- No --> Response
    Response --> Retain
    Retain -- No --> Delete --> End
    Retain -- Yes --> End
```

The three modality branches are conditional: only submitted modalities are analyzed. Safety handling takes priority, and low-quality or missing model outputs must not be presented as reliable predictions.

## Entity-Relationship Diagrams

The application has three independent SQLite persistence areas: Flask portal/workspace (`accounts.db`), consent-aware care services (`MINDCARE_CARE_DB`), and the Express frontend (`MINDCARE_DB_PATH`). Diagram connectors indicate declared foreign keys where present and application-level links otherwise.

### Flask portal and workspace database

```mermaid
erDiagram
    PORTAL_USERS {
        int id PK
        string role "user or counselor"
        string email
        string name
    }
    COUNSELOR_CONNECTIONS {
        int id PK
        int user_id FK
        int counselor_id FK
        string status
    }
    SAVED_REPORTS {
        int id PK
        int user_id FK
        string report_id
        string report_json
        int shared_with_counselor
    }
    COUNSELING_MEETINGS {
        int id PK
        int user_id FK
        int counselor_id FK
        string status
        string scheduled_for
    }
    USERS {
        int id PK
        string role "student counsellor admin"
        string email
        int crisis_locked
    }
    ASSIGNMENTS {
        int id PK
        int student_id FK
        int counsellor_id FK
        string status
    }
    CLINICAL_REPORTS {
        int id PK
        int student_id FK
        string report_id
        int risk_level
        string report_json
    }
    PATIENT_TELEMETRY {
        int id PK
        int student_id FK
        float risk_score
        string source
    }
    APPOINTMENTS {
        int id PK
        int student_id FK
        int counsellor_id FK
        string scheduled_for
        string status
    }
    INTERVENTIONS {
        int id PK
        int student_id FK
        int counsellor_id FK
        string milestone_status
    }
    PEER_POSTS {
        int id PK
        int student_id FK
        string content
        int flagged_crisis
    }
    NOTIFICATIONS {
        int id PK
        int recipient_id FK
        string severity
        int is_read
    }
    USER_EMOTION_BASELINES {
        int user_id PK
        string label
        string emotion_probabilities_json
    }
    STUDENT_EMOTION_BASELINES {
        int student_id PK
        string label
        string emotion_probabilities_json
    }
    MOOD_HISTORY {
        int id PK
        int student_id FK
        string source
        string probabilities_json
        float visual_reliability
    }
    WORKSPACE_USERS {
        string id PK
        int numeric_id
        string role
        string assigned_counsellor_id
    }
    STUDENT_ENROLLMENT_TOKENS {
        string student_id PK
        string token_hash
        string expires_at
    }
    WORKSPACE_SCREENINGS {
        string id PK
        string patient_id
        string report_id
        int risk_level
        string payload_json
    }
    WORKSPACE_ASSESSMENTS {
        string id PK
        string patient_id
        string type
        int raw_score
    }
    WORKSPACE_MEDICATIONS {
        string id PK
        string patient_id
        string name
        int active
    }
    WORKSPACE_MEDICATION_LOGS {
        string id PK
        string medication_id
        string patient_id
        string status
    }
    WORKSPACE_THERAPY_PLANS {
        string id PK
        string patient_id
        string counsellor_id
        string milestones_json
    }
    WORKSPACE_APPOINTMENTS {
        string id PK
        string patient_id
        string counsellor_id
        string slot_iso
    }
    WORKSPACE_ALERTS {
        string id PK
        string patient_id
        string screening_id
        int risk_level
    }
    WORKSPACE_CHAT_MESSAGES {
        string id PK
        string patient_id
        string sender
        int crisis_flagged
    }
    WORKSPACE_WELLNESS_LOGS {
        string id PK
        string patient_id
        string track
    }

    PORTAL_USERS ||--o{ COUNSELOR_CONNECTIONS : user
    PORTAL_USERS ||--o{ COUNSELOR_CONNECTIONS : counselor
    PORTAL_USERS ||--o{ SAVED_REPORTS : owns
    PORTAL_USERS ||--o{ COUNSELING_MEETINGS : requests
    PORTAL_USERS ||--o{ COUNSELING_MEETINGS : attends
    PORTAL_USERS ||--o| USER_EMOTION_BASELINES : baseline
    USERS ||--o{ ASSIGNMENTS : student
    USERS ||--o{ ASSIGNMENTS : counsellor
    USERS ||--o{ CLINICAL_REPORTS : has
    USERS ||--o{ PATIENT_TELEMETRY : records
    USERS ||--o{ APPOINTMENTS : student
    USERS ||--o{ APPOINTMENTS : counsellor
    USERS ||--o{ INTERVENTIONS : student
    USERS ||--o{ INTERVENTIONS : counsellor
    USERS ||--o{ PEER_POSTS : authors
    USERS ||--o{ NOTIFICATIONS : receives
    USERS ||--o| STUDENT_EMOTION_BASELINES : baseline
    USERS ||--o{ MOOD_HISTORY : history
    WORKSPACE_USERS ||--o{ STUDENT_ENROLLMENT_TOKENS : invitation
    WORKSPACE_USERS ||--o{ WORKSPACE_SCREENINGS : screened
    WORKSPACE_USERS ||--o{ WORKSPACE_ASSESSMENTS : assessed
    WORKSPACE_USERS ||--o{ WORKSPACE_MEDICATIONS : prescribed
    WORKSPACE_MEDICATIONS ||--o{ WORKSPACE_MEDICATION_LOGS : logged
    WORKSPACE_USERS ||--o{ WORKSPACE_THERAPY_PLANS : plan
    WORKSPACE_USERS ||--o{ WORKSPACE_APPOINTMENTS : appointment
    WORKSPACE_USERS ||--o{ WORKSPACE_ALERTS : alert
    WORKSPACE_USERS ||--o{ WORKSPACE_CHAT_MESSAGES : conversation
    WORKSPACE_USERS ||--o{ WORKSPACE_WELLNESS_LOGS : activity
```

The SQL declares some workspace relationships only by ID convention; the workspace table connections in this diagram are logical application links. `workspace_users.numeric_id` bridges selected workspace users to the separate numeric `users` model.

### Consent-aware care-service database

```mermaid
erDiagram
    PATIENTS {
        string patient_id PK
        boolean screening_consent
        boolean storage_consent
        string privacy_flags_json
    }
    COUNSELORS {
        string counselor_id PK
        string display_name
        string profile_json
    }
    CASELOAD_ASSIGNMENTS {
        string patient_id PK
        string counselor_id PK
        boolean active
    }
    SCREENING_RECORDS {
        string screening_id PK
        string patient_id FK
        string instrument
        int total
        int maximum
        string band
    }
    CHECKIN_ENTRIES {
        string checkin_id PK
        string patient_id FK
        string entry_type
        int mood_rating
    }
    COUNSELOR_REVIEWS {
        string review_id PK
        string patient_id FK
        string counselor_id FK
        string screening_id FK
        string follow_up_status
    }
    TRIAGE_QUEUE {
        string screening_id PK
        string patient_id FK
        string reason
        string status
    }

    PATIENTS ||--o{ CASELOAD_ASSIGNMENTS : assigned
    COUNSELORS ||--o{ CASELOAD_ASSIGNMENTS : manages
    PATIENTS ||--o{ SCREENING_RECORDS : completes
    PATIENTS ||--o{ CHECKIN_ENTRIES : records
    PATIENTS ||--o{ COUNSELOR_REVIEWS : reviewed
    COUNSELORS ||--o{ COUNSELOR_REVIEWS : writes
    SCREENING_RECORDS ||--o{ COUNSELOR_REVIEWS : reviewed_in
    SCREENING_RECORDS ||--o| TRIAGE_QUEUE : queued
    PATIENTS ||--o{ TRIAGE_QUEUE : flagged_for_review
```

### Frontend SQLite database

```mermaid
erDiagram
    USERS {
        string id PK
        string role "patient or counsellor"
        string email
        string assigned_counsellor_id
    }
    SCREENINGS {
        string id PK
        string patient_id FK
        string fused_distribution_json
        int risk_level
        int crisis_flagged
    }
    ASSESSMENTS {
        string id PK
        string patient_id FK
        string type
        int raw_score
    }
    MEDICATIONS {
        string id PK
        string patient_id FK
        string name
        int active
    }
    MEDICATION_LOGS {
        string id PK
        string medication_id FK
        string patient_id FK
        string status
    }
    THERAPY_PLANS {
        string id PK
        string patient_id FK
        string counsellor_id
        string status
    }
    APPOINTMENTS {
        string id PK
        string patient_id FK
        string counsellor_id FK
        string status
    }
    CRISIS_ALERTS {
        string id PK
        string patient_id FK
        string screening_id
        int risk_level
        string status
    }
    CHAT_MESSAGES {
        string id PK
        string patient_id FK
        string sender
        int crisis_flagged
    }
    WELLNESS_LOGS {
        string id PK
        string patient_id FK
        string track
        int calm_before
        int calm_after
    }
    STUDENT_ENROLLMENT_TOKENS {
        string student_id PK
        string token_hash
        string expires_at
    }

    USERS ||--o{ SCREENINGS : completes
    USERS ||--o{ ASSESSMENTS : completes
    USERS ||--o{ MEDICATIONS : has
    USERS ||--o{ MEDICATION_LOGS : records
    MEDICATIONS ||--o{ MEDICATION_LOGS : logged
    USERS ||--o{ THERAPY_PLANS : follows
    USERS ||--o{ APPOINTMENTS : books
    USERS ||--o{ CRISIS_ALERTS : may_trigger
    USERS ||--o{ CHAT_MESSAGES : sends
    USERS ||--o{ WELLNESS_LOGS : records
    USERS ||--o{ STUDENT_ENROLLMENT_TOKENS : invited
```

## Component responsibilities and interaction summary

1. Flask/Express HTTP components authenticate or scope the request, validate payloads, and preserve legacy route/response contracts.
2. `TriageOrchestrator` coordinates domain analyzers and exposes the legacy inference functions as compatible entrypoints.
3. Each modality analyzer delegates to existing backend inference modules using artifacts located through `ModelPaths`.
4. `CrisisGuard` applies the shared multilingual safety detector; `MultimodalFusionEngine` combines available evidence with reliability; neither is a diagnostic classifier.
5. `ClinicalRAGRetriever` delegates to `RAGEngine` for local, cited material.
6. API/service use cases persist only into their configured store and return descriptive, human-review-oriented outputs.
