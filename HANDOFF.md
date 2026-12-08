# MindCare Architecture Reference

#### 1. Project Identity, Hardware & Hard Constraints

* **Project:** MindCare — Multimodal Behavioral, Affective & Temporal Student Mental Health Platform (FAST-NUCES FYP, Islamabad, Pakistan).
* **Authors:** Muhammad Tauseef Ahmad · Ahyan Ali Khan · Hamza Khurram | **Supervisor:** Mr. Majid Hussain.
* **Hardware & Runtime:** Local NVIDIA RTX 3060 Laptop GPU (**6 GB VRAM**). Always invoke Python via e:\mindcare\.venv\Scripts\python.exe (never system python). Offline-first (HF_HUB_OFFLINE=1); **zero paid APIs**; **zero new pip or npm packages** unless explicitly authorized.
* **Clinical & Safety Guardrail:** All outputs must be framed as **descriptive behavioral, vocal, facial, and physiological proxy indicators** for counsellor triage—**never** medical or psychiatric diagnoses.
* **Repository Branches:** The current release snapshot is prepared on `v2`.

#### 2. Complete Repository Map (Exact Active Paths)

E:\mindcare\
├── HANDOFF.md                                  # THIS FILE (Single architectural context)
├── PROJECT_STATE.md                            # Auto-generated module/route summary
├── README.md                                   # Public documentation & setup guide
├── seed_clinical_rag.py                        # Offline .npy clinical RAG seeder (10 docs indexed)
├── seed_longitudinal_data.py                   # 14-day student telemetry seeder for accounts.db
├── accounts.db                                 # Local SQLite database (users, reports, telemetry, appointments)
├── backend/
│   ├── app.py                                  # Main Flask REST server (/api/* and /api/v1/*)
│   ├── inference.py                            # Text emotion & 9-pattern clinical ensemble orchestrator
│   ├── api/schemas.py                          # Request/response validation & envelope schemas
│   └── modules/
│       ├── text/_mindcare_core.py              # SBERT + BiLSTM text risk & cognitive distortion model
│       ├── audio_emotion/
│       │   ├── config.py                       # Urdu/English SER routing & thresholds
│       │   ├── model.py                        # Wav2Vec2 loader (normalizes "ur" -> "urdu")
│       │   ├── predictor.py                    # Public predict(), _classify_with_urdu_probe(), compute_audio_clinical_indicators()
│       │   ├── train_urdu_ser.py               # Zero-leakage Wav2Vec2 top-4 layer + acoustic probe trainer
│       │   └── waveform_tone.py                # Librosa F0, RMS, ZCR, spectral centroid & 350 Hz/s vocal strain
│       ├── image_emotion/
│       │   ├── config.py                       # ENHANCE_ENABLED=True (CLAHE), MIN_PREDICTION_CONFIDENCE=0.22
│       │   ├── detector.py                     # MediaPipe / Haar face detector
│       │   ├── enhance.py                      # CLAHE low-light preprocessing
│       │   ├── au_detector.py                  # py-feat Action Units (AU1, AU4, AU6, AU12, AU15, AU24) + MediaPipe 6DoF head pose
│       │   ├── predictor.py                    # ViT + AU/Pose + process_video() calling rppg.estimate_rppg_hrv()
│       │   └── rppg.py                         # CPU-only forehead green-channel bandpass (0.75-3.0 Hz) BPM & RMSSD HRV
│       ├── fusion/
│       │   ├── clinical_report.py              # 5-modality fusion, cross-modal congruence, rPPG & RAG correlates
│       │   ├── forecaster.py                   # Personal calm-baseline delta & weighted 7-day risk trajectory forecast
│       │   ├── labels.py                       # Canonical 6-class & 8-level severity mapping
│       │   └── runtime.py                      # Runtime modality fusion & crisis-first override
│       ├── rag/
│       │   ├── rag.py                          # NumPy cosine-similarity vector store (./vector_store)
│       │   └── pipeline.py                     # get_rag_pipeline() singleton (query, add_document, chunking)
│       ├── safety/
│       │   ├── crisis.py                       # Hybrid regex + multilingual semantic crisis detector (threshold=0.62)
│       │   └── crisis_testset.csv              # 150-item bilingual explicit/indirect/negative benchmark
│       └── portal_db.py                        # SQLite persistence for Student, Counsellor, Admin & patient_telemetry
├── mindcarewebapp/src/
│   ├── App.js                                  # Router & Role Switcher (Student, Counsellor, Admin)
│   ├── api.js                                  # Centralized fetch client targeting /api/v1/*
│   ├── pages/
│   │   ├── AnalysisViewPage.js                 # Multimodal Check-In (text, keystrokes, 8-trial Stroop, image/audio, 10s webcam rPPG)
│   │   ├── AssessmentPage.js                   # Interactive PHQ-9, GAD-7, and PSS-10 clinical questionnaires
│   │   ├── ChatPage.js                         # Cited WHO mhGAP/CBT/PHQ-9 Stepped-Care chat + Pakistani crisis helplines
│   │   ├── StudentPortalPage.js                # Student dashboard (trajectory charts, radar, goals, appointments, peer feed)
│   │   ├── CounsellorPortalPage.js             # Counsellor triage queue, XAI report viewer, interventions, session notes
│   │   └── AdminPortalPage.js                  # Institutional cohort analytics, counsellor assignment (UC-A04), audit logs
│   └── components/
│       ├── ClinicalDashboard.js & .css         # Page-1 printable Clinical Observation Report (Stepped Care, rPPG, 4-bar cards, RAG)
│       └── ClinicalCharts.js & .css            # Zero-dependency SVG charts (BiomarkerRadarChart, LongitudinalMultiLineChart, CohortDistributionBarChart)
├── eval/
│   ├── harness.py                              # Unified CLI evaluator (text, vision, audio)
│   ├── crisis_eval.py                          # Crisis recall & FPR evaluator
│   ├── build_manifests.py                      # Local dataset manifest generator
│   └── results/runs.csv                        # Master benchmark log
├── models/
│   ├── audio/urdu_ser_probe.joblib             # Trained offline Urdu SER probe (120 KB; tracked in Git)
│   └── face/, text/                            # Local model checkpoints (gitignored)
└── vector_store/
    ├── vectors.npy                             # Offline BGE/MiniLM embeddings (10 docs, 61 chunks)
    └── chunks_metadata.json                    # Chunk text, source filename, SHA-256 hash & category

#### 3. Active API Contracts & Data Schemas (backend/app.py)

## Architecture and Implementation Overview

1. Project Identity, Hardware & Hard Constraints

• Project: MindCare — Multimodal Behavioral, Affective & Temporal Student Mental Health Intelligence Platform (FAST-NUCES FYP, Islamabad, Pakistan).
• Authors: Muhammad Tauseef Ahmad · Ahyan Ali Khan · Hamza Khurram | Supervisor: Mr. Majid Hussain.
• Hardware & Runtime: Local NVIDIA RTX 3060 Laptop GPU (6 GB VRAM). Always invoke Python via e:\mindcare\.venv\Scripts\python.exe (never global python). Offline-first (HF_HUB_OFFLINE=1); zero paid APIs; zero new pip or npm packages unless explicitly authorized.
• Clinical & Ethical Guardrail: All outputs must be framed strictly as descriptive behavioral, vocal, facial, and physiological proxy indicators for counsellor triage—never medical or psychiatric diagnoses.
• Git Branching:
	• main: Protected stable baseline (github.com/TauseefAhmad-072/MindCare).
	• feature/clinical-expansions: Active development branch (git reset --hard main reverts cleanly).

2. Complete File-by-File System Inventory (What Every File Does)


A. Root Entrypoints, Seeders & Databases (E:\mindcare\)

• HANDOFF.md: This complete architectural blueprint.
• README.md: Setup guide, 8-level classification schema, multimodal fusion weights, and SRS benchmark tables.
• accounts.db: Local SQLite database storing seeded users (student, counsellor, admin), longitudinal patient_telemetry, saved clinical reports, appointments, wellness interventions, notifications, and peer-support posts.
• seed_clinical_rag.py: Indexes 10 clinical & peer-reviewed literature documents (PHQ-9, GAD-7, DSM-5, WHO mhGAP, CBT Behavioral Activation, Pakistani student wellness, study_modma_vocal_biomarkers.txt, study_facs_masked_affect.txt, study_psycholinguistics_pronouns_absolutism.txt, study_prevention_cbt_behavioral_activation.txt) into ./vector_store with SHA-256 deduplication.
• ingest_docs.py: CLI recursive folder uploader (os.walk over .pdf, .txt, .md, .docx, .csv) posting files to POST http://127.0.0.1:5000/api/rag/upload.
• finetune_emotion.py: Standalone FP16 training script fine-tuning a 4-class (angry, happy, neutral, surprise) ViT head (dima806/facial_emotions_image_detection) with frozen backbone weights into ./models/face_finetuned.
• recommendations.py: 3-tier non-diagnostic guidance router: (1) Crisis override (CRISIS_HELP with Pakistani helplines 0311-7786264 & Rozan (051) 2890505), (2) Confident disorder pattern tips (top_disorder >= 0.75 across 9 patterns), (3) Emotion-based coping fallback (EMOTION_TIPS).

B. Backend API Gateway & Orchestrator (backend/)

• backend/app.py: Unified Flask REST server (port 5000) registering all routes under both /api/* and /api/v1/* via per-method alias registration. Implements X-Request-ID headers, optional X-API-Key auth, sliding-window rate limiting (MINDCARE_RATE_LIMIT), MINDCARE_RETENTION (dev | consent | off), category-tagged RAG uploads (POST /api/v1/rag/upload & GET /api/v1/rag/documents), Stepped-Care cited /api/chat, and all /api/v1/portal/* endpoints.
• backend/inference.py: Multimodal orchestrator & persistent UploadRegistry (uploads/registry.json, never auto-deletes files). Hosts the legacy Keras dual-head text model (expanded_9disorder_model.h5 with TokenLevelAttention), spatial vision ensemble, Whisper Urdu ASR, Librosa 93-dim acoustic feature extractor, and MultimodalFusionNet. (Refactoring goal B1: progressively delegate legacy vision/audio classes to backend/modules/*.)
• backend/api/schemas.py: Input validation & standardized JSON error/success envelopes.

C. Module 1 — Audio & Urdu Speech Emotion (backend/modules/audio_emotion/)

• config.py: Audio settings (16 kHz target SR, 80–7600 Hz bandpass, -20 dBFS target loudness, 3.0s windows / 1.5s stride, quality gate thresholds).
• preprocessing.py: soundfile + ffmpeg pipe loader (handles browser .webm/.m4a), 4th-order Butterworth bandpass filter, optional noisereduce, active-frame RMS normalization producing parallel raw (true volume) and proc (cleaned) waveforms, plus 40 × T fixed MFCCs.
• language.py: Whisper language router merging South Asian family probabilities (ur + hi + pa + sd) so Pakistani Urdu accents are accurately routed to Urdu pipelines.
• waveform_tone.py: Physics-based Librosa DSP analyzer extracting 14 acoustic features (F0 mean/std/range, pitch contour, RMS energy, dynamic range dB, spectral centroid brightness, zero-crossing rate, voiced ratio, pause ratio) + softmax rule probabilities.
• train_urdu_ser.py: Zero-leakage offline trainer for models/audio/urdu_ser_probe.joblib. Extracts 3,121-dim vectors (3,072 mean+std+max pooled top-4 Wav2Vec2 transformer layers + 49 acoustic prosody/MFCC/delta-MFCC features) with waveform noise/time-masking augmentation, StandardScaler, class-weighted Logistic Regression, and NLL temperature scaling.
• model.py: Dynamic PyTorch Wav2Vec2ForSequenceClassification loader (ur normalized to urdu) with strict label-alias remapping (happy, neutral, sad, angry).
• urdu_asr.py: 3-pass Whisper (medium) Urdu ASR retry loop (with VAD → without VAD → denoised), NFKC Unicode & Urdu character canonicalization (ي→ی, ك→ک), n-gram repetition-loop removal, and spelling repair.
• urdu_linguistic.py: Urdu grammar & lexicon analyzer with context-aware pronoun disambiguation (میں = "I" vs "in"), 3-word negation flipping (خوش نہیں), 11 grammar ratios, 9 clinical correlate scores, and crisis routing.
• urdu.py: 89-dim Librosa STFT/pyin prosody extractor + 70% transcript / 30% SER probability fusion.
• predictor.py: Public predict() / predict_bytes() orchestrator checking urdu_ser_probe.joblib first for Urdu, enforcing crisis overrides, and computing 4 non-diagnostic vocal indicators (0–1): vocal_monotony, psychomotor_speech_retardation, vocal_strain_arousal (350 Hz/s pitch-slope normalized), and articulatory_rigidity.

D. Module 2 — Vision, FACS Action Units & Physiological rPPG (backend/modules/image_emotion/)

• config.py: Canonical 7-class mapping (anger, disgust, fear, happy, neutral, sad, surprise), ENHANCE_ENABLED=True, MIN_PREDICTION_CONFIDENCE=0.22, +15% crop padding.
• enhance.py: Bilateral denoising + LAB-space CLAHE (clipLimit=2.0) illumination normalization for dim webcam rooms.
• mp_compat.py & detector.py: MediaPipe Full-Range BlazeFace + OpenCV Haar cascade fallback, IoU NMS (<0.4), and +15% padded cropping (crop_face_padded).
• quality.py: Rejects blurry (Laplacian variance < 15.0) or poorly exposed frames before inference.
• model.py: Label-safe ViT classifier with horizontal-flip Test-Time Augmentation (TTA) and temperature scaling.
• au_detector.py: py-feat (RetinaFace + XGBoost) extractor measuring 18 FACS Action Units (AU01–AU45).
• pose.py & tracker.py: MediaPipe 33-point Pose kinematics (torso_flexion_deg, shoulder_symmetry_deg, min_wrist_to_face_dist_norm, movement_speed_px_per_sec, pacing_index) + IoU/EMA (α=0.35) multi-frame PersonTracker.
• clinical_metrics.py & clinical_report.py: Fuses ViT probabilities, FACS AUs, and Pose geometry into 4 visual behavioral indicators (0–1): affective_flatness, psychomotor_slumping, masked_affect (non-Duchenne AU12 smile without AU06 cheek raiser), and upper_face_tension (AU04 + AU07).
• rppg.py: CPU-only Remote Photoplethysmography estimator extracting forehead green-channel spatial means across video frames, filtering via 3rd-order zero-phase Butterworth bandpass (0.75–3.0 Hz = 45–180 BPM), and computing bpm, rmssd_ms (HRV), and stress_autonomic_index (0–1).
• train_ensemble.py: Cross-dataset Domain-Adversarial Neural Network (DANN) trainer (Gradient Reversal Layer + Mixup + Focal Loss) balancing AffectNet and FER2013.
• predictor.py: Public predict(), predict_frame(), and process_video() (combining ViT, AUs, Pose, and rppg).

E. Module 3 — Text Emotion & Cognitive Risk (backend/modules/text/)

• __init__.py, config.py, preprocessing.py, model.py, predictor.py: PEP 562 lazy-loaded, thread-safe REST adapter enforcing 8,000-char / 64-batch limits and outputting standardized non-diagnostic probabilities.
• _mindcare_core.py: 3-layer English hybrid engine: (1) 1–3 n-gram clinical keyword & playful-idiom negation layer, (2) 768-dim Sigmoid Gated Ensemble fusing a 2-layer BiLSTM + Self-Attention (512-dim) with all-MiniLM-L6-v2 SBERT (256-dim), BiLSTMAttention, and sbert_lr (T=1.5), (3) word-level risk attribution highlights.
• urdu_sentiment.py: Bilingual Urdu script & Roman Urdu analyzer using Unicode normalization, Roman Urdu marker detection, 3-token negation/intensifier windows, and Pakistani crisis helpline routing.

F. Module 4 — Safety-First Multimodal Fusion & Longitudinal Forecaster (backend/modules/fusion/)

• labels.py: Maps heterogeneous modality outputs into the shared 6-class vocabulary ["normal", "happy", "sad", "angry", "frustrated", "anxious"] (dropping surprise and renormalizing).
• runtime.py: Priority-ordered LateFusion: (1) Crisis override (state="crisis", urgent=True), (2) Empty-input abstention, (3) stacker.joblib meta-classifier or prior-weighted averaging (Text 1.0 : Audio 0.9 : Vision 0.7), (4) Confidence abstention (<0.40), (5) Disagreement flagging, (6) Cross-modal affective-masking synthesis.
• clinical_report.py: Aggregates 16 modality indicators (excluding passive keystroke/circadian/Stroop context from inflating severity), computes cross_modal_congruence, attaches top-3 RAG scale correlates (PHQ-9, GAD-7, DSM-5) with sentence-boundary previews and physiological_rppg, and assigns 1 of 4 Stepped-Care Tiers (LOW_ROUTINE, MODERATE_MONITOR, HIGH_CLINICAL_REFERRAL, CRISIS_IMMEDIATE).
• forecaster.py: Computes personal calm baseline (mean of calmest 50% of initial 40% sessions), fits a recency-weighted linear regression (weights 0.5→1.5), and forecasts predicted_risk_7d (1.0–8.0), trend_direction (DETERIORATING / STABLE / IMPROVING), and early_warning_flag.

G. Module 5 — Offline Clinical RAG & Chat Agent (backend/modules/rag/ & chat_agent.py)

• modules/rag/__init__.py & modules/rag/rag.py: SHA-256 deduplicated .pdf/.docx/.txt/.csv chunker (500 chars / 75 overlap), BAAI/bge-small-en-v1.5 (384-dim) L2-normalized embeddings stored in ./vector_store/vectors.npy + chunks_metadata.json, and cosine-similarity search (MIN_RELEVANCE_SCORE = 0.20).
• modules/chat_agent.py: Document-first chat orchestrator (_query_rag filtering at >= 0.35, deduplicating, capping at 5 chunks / 4,000 chars) with LRU response cache (128 entries) and 3-tier fallback: Gemini chain → Groq (llama-3.3-70b-versatile) → Offline raw RAG excerpts, enforcing strict English/Urdu/Roman Urdu mirroring and [Source N] citations.

H. Module 6 — Multilingual Crisis Safety (backend/modules/safety/)

• crisis.py: Auditable 6-stage detector across English, Urdu script, and Roman Urdu: (1) Unicode/script normalization, (2) Harmless idiom & protective statement blanking (_blank), (3) Explicit high/medium regex rules, (4) 3-word negation guard (NEG_GUARD), (5) Third-person concern detection, (6) paraphrase-multilingual-MiniLM-L12-v2 semantic prototype similarity (threshold=0.62–0.72) with neutral-fatigue guards.
• crisis_testset.csv: 150-item bilingual explicit/indirect/third-person/idiom/negated benchmark.

I. Module 7 — Role-Based Portal Database (backend/modules/portal_db.py)

• Manages 12 SQLite tables in accounts.db (users [student/counsellor/admin], assignments, clinical_reports, patient_telemetry, appointments, interventions, peer_posts with flagged_crisis lock, notifications, plus legacy portal_users compatibility tables). Auto-seeds FAST-NUCES demo accounts and 6-day longitudinal trajectories.

J. Frontend React Platform (mindcarewebapp/src/)

• api.js, App.js, index.js: Centralized /api & /api/v1 fetch wrapper, localStorage role switcher (Student, Counsellor, Admin), and 15s notification polling.
• components/Navbar.js & Footer.js: Role-adaptive navigation bar, account switcher dropdown, unread notification popover, and Pakistani crisis helpline footer.
• components/ClinicalCharts.js & .css: Zero-dependency inline-SVG visualizations: LongitudinalMultiLineChart (shared 1–8 scale for Risk, PHQ-9, and Biomarkers + shaded 7-day forecast band + hover tooltips), BiomarkerRadarChart (6-axis Personal Baseline vs. Current Session polygon), and CohortDistributionBarChart (institutional Levels 1–8 stacked by Stepped-Care tier).
• components/ClinicalDashboard.js & .css (+ .test.js): Printable Page-1 Clinical Observation Report with Stepped-Care triage badge, Pakistani crisis links, Cross-Modal Congruence bar, Physiological Pulse & HRV (rPPG Proxy) card, Visual/Vocal/Text 4-bar indicator cards, matched RAG scale snippets, and "Save & Send to Counsellor".
• pages/AnalysisViewPage.js (+ .test.js): Multimodal Check-In capturing journal text, passive keystroke cadence (WPM, backspaces, pauses), local circadian hour, 8-trial 30s Stroop Color-Word test, image/audio files, and 10s Live Webcam rPPG capture (POST /api/v1/analyze).
• pages/StudentPortalPage.js (+ .test.js): Longitudinal trend & radar charts, personal baseline table, 7-day forecast narrative, counsellor wellness goal check-offs, appointment booking, and UC-S05 crisis-screened Peer Support.
• pages/CounsellorPortalPage.js (+ .test.js): Severity-sorted student queue (L1–L8), DETERIORATING/STABLE/IMPROVING 7-day trajectory badges & early warnings, embedded <ClinicalDashboard />, goal assignment, and session notes.
• pages/AdminPortalPage.js: Anonymized cohort risk distribution stacked chart, counsellor caseloads, student-to-counsellor assignment (UC-A04), and audit logs.
• pages/AssessmentPage.js (+ .test.js): AI text assessment (with 24 negation/mixed-sentiment stress tests) + interactive PHQ-9, GAD-7, and PSS-10 clinical scales.
• pages/ChatPage.js (+ .test.js): Bilingual companion chat with inline RAG source pills (PHQ-9, GAD-7, DSM-5, Pakistan Wellness), Pakistani crisis helpline cards, and live sidebar mood/pattern bars.
• Legacy/Secondary Pages: LandingPage.js, SessionPage.js, ImagePage.js, SocialScraperPage.jsx, TwitterScraperPage.js, UserPortalPage.js, CounselorPortalPage.js, components/TrajectoryChart.js.

3. Verified Benchmark Metrics (eval/results/ & tests/)


Module / Pipeline	Model / Method	Benchmark Dataset	Coverage	Accuracy (Answered)	Macro-F1 / Recall	Latency (p₅₀) / VRAM
Urdu Speech SER	Wav2Vec2 Top-4 Layers + Delta-MFCC/Prosody Probe (urdu_ser_probe.joblib)	UrduSER Manifest Test (n=32) / Speaker-Disjoint Val (n=1,968)	100.0%	93.75% (Val: 65.32%)	0.9374 (Val: 0.6566)	48.9 ms / 1.23 GiB
Facial Expression	ViT + CLAHE (ENHANCE_ENABLED=True, conf>=0.22) + AUs/Pose	AffectNet / FER2013 Test (n=37)	29.73% (90.9% abstention-tuned)	81.82%	0.8364	2.1 ms (cached)
Text Risk & Affect	SBERT + BiLSTM Ensemble	Bilingual EN / Roman-UR Test (n=12)	100.0%	75.00%	0.7200	~45 ms
Hybrid Crisis Safety	Regex + Multilingual Semantic Prototypes	Bilingual Crisis Suite (n=150: 81 pos, 69 neg)	100.0%	100.0% (0% FPR)	100% Explicit / 100% Indirect (7/7)	<15 ms
Physiological rPPG	Forehead Green-Channel Butterworth (0.75–3.0 Hz) + HRV	72 BPM Synthetic Video	100.0%	99.28% (71.48 vs 72 BPM)	—	CPU Real-Time


4. Known Bugs Spotted & Pending Engineering Roadmap


Immediate Fixes (High Priority, 5 Minutes)

1. backend/modules/rag/rag.py (line ~581): def retrieve(...) is currently indented at module top-level (0 spaces) instead of inside class RAGPipeline (4 spaces)—indent it by 4 spaces so rag_pipeline.retrieve() resolves properly.
2. backend/app.py (uploads_scan): Initialize added = 0 before if os.environ.get("MINDCARE_SCAN_UPLOADS", "0") == "1": so calling POST /api/uploads/scan when scanning is disabled does not raise UnboundLocalError.
3. Frontend Study Uploader UI: Backend POST /api/v1/rag/upload (with category) and GET /api/v1/rag/documents are already implemented in backend/app.py; wire the "Clinical RAG Knowledge Base & Study Uploader" card into AdminPortalPage.js and CounsellorPortalPage.js.

Next Scientific & Architectural Upgrades

1. Add 6 Literature-Backed Biomarkers + rPPG Signal Quality Index (SQI):
	• Text (clinical_report.py): first_person_pronoun_ratio (EN + UR/Roman UR) and absolutist_word_density (always/never/nothing/hamesha/kabhi nahi).
	• Audio (audio_emotion/predictor.py): hnr_breathiness_index (librosa.effects.harmonic harmonic-to-residual ratio) and hesitation_pause_density (mid-utterance pauses 300–1500ms).
	• Vision & rPPG (au_detector.py, rppg.py): non_duchenne_mask_score (AU12 without AU06), downward_gaze_pitch_score (negative head pitch), and cardiac-band spectral SQI abstention in rppg.py.
2. Unified Multilingual Text Backbone (ml/text/train_xlmr.py): Fine-tune XLM-RoBERTa-base on combined English + Roman Urdu/Urdu mental health datasets to handle Pakistani code-switching natively and retire the legacy TensorFlow .h5 runtime (B1).
3. External Clinical Validation & Repo Cleanup:
	• Benchmark prosody indicators on Lanzhou MODMA speech and 7-day trajectory forecasting on Dartmouth StudentLife longitudinal data.
	• Archive redundant legacy files (UserPortalPage.js, CounselorPortalPage.js, TrajectoryChart.js, TwitterScraperPage.js, ImagePage.js, SessionPage.js) once verified unused.

---

#### 7. `backend/app.py` Functions, Routes & Notes (Auto-Extracted)

* `L100` **`_optional`**
* `L114` **`_load_scrapers`**
* `L121` **`_load_smart_room`**
* `L127` **`_load_chat_agent`**
* `L215` **`_warmup_multimodal_models`** ? Preload vision, Urdu ASR, fusion, text-embedder, and audio-emotion weights into module singletons.
* `L260` **`get_rag_pipeline`**
* `L288` **`calculate_clinical_indicators`** ? Turns model probabilities and face measurements into descriptive behavior indicators.
* `L420` **`format_result`** ? Adds friendly labels and next-step guidance to one text-model result.
* `L447` **`_consented`**
* `L458` **`_finalize_retention`** ? Apply the retention policy after analysis. Returns True if the file was kept.
* `L478` **`error_response`**
* `L486` **`require_json`**
* `L501` **`require_model`**
* `L517` **`unavailable`**
* `L525` **`_first_file`**
* `L537` **`_persist`** ? Persist the multipart file under the first matching key.
* `L577` **`_guard`** ? Maps module errors to clean JSON responses (never an HTML 500).
* `L613` **`_start_timer`** (@app.before_request)
* `L619` **`_add_timing`** (@app.after_request)
* `L634` **`_too_large`** (@app.errorhandler(413))
* `L643` **`_nf`** (@app.errorhandler(404))
* `L652` **`_mna`** (@app.errorhandler(405))
* `L662` **`_modules`**
* `L673` **`root`** (@app.route('/', methods=['GET']))
* `L683` **`health`** (@app.route('/api/health', methods=['GET']))
* `L723` **`predict`** (@app.route('/api/predict', methods=['POST']), @require_json, @require_model)
* `L765` **`predict_batch_route`** (@app.route('/api/predict/batch', methods=['POST']), @require_json, @require_model)
* `L815` **`explain`** (@app.route('/api/explain', methods=['POST']), @require_json, @require_model)
* `L871` **`score_assessment`** (@app.route('/api/assessment', methods=['POST']), @require_json)
* `L983` **`image_predict`** (@app.route('/api/image/predict', methods=['POST']), @_guard)
* `L1027` **`video_predict`** (@app.route('/api/video/predict', methods=['POST']), @_guard)
* `L1112` **`video_frame`** (@app.route('/api/video/frame', methods=['POST']), @_guard)
* `L1182` **`audio_analyze`** (@app.route('/api/audio/analyze', methods=['POST']), @app.route('/api/audio/predict', methods=['POST']), @_guard)
* `L1223` **`uploads_list`** (@app.route('/api/uploads', methods=['GET']))
* `L1240` **`uploads_get`** (@app.route('/api/uploads/<asset_id>', methods=['GET']))
* `L1255` **`uploads_delete`** (@app.route('/api/uploads/<asset_id>', methods=['DELETE']))
* `L1268` **`uploads_scan`** (@app.route('/api/uploads/scan', methods=['POST']))
* `L1286` **`uploads_label`** (@app.route('/api/uploads/label', methods=['POST']), @require_json)
* `L1334` **`_summarise`**
* `L1352` **`_has_text`**
* `L1362` **`scrape_reddit`** (@app.route('/api/scrape/reddit', methods=['POST']), @require_json, @require_model)
* `L1447` **`scrape_twitter`** (@app.route('/api/scrape/twitter', methods=['POST']), @require_json, @require_model)
* `L1550` **`companion_fallback`**
* `L1593` **`chat`** (@app.route('/api/chat', methods=['POST']), @require_json)
* `L1964` **`chat_reset`** (@app.route('/api/chat/reset', methods=['POST']), @require_json)
* `L1988` **`rag_upload`** (@app.route('/api/rag/upload', methods=['POST']), @app.route('/api/v1/rag/upload', methods=['POST']))
* `L2082` **`rag_documents`** (@app.route('/api/rag/documents', methods=['GET']), @app.route('/api/v1/rag/documents', methods=['GET']))
* `L2131` **`rag_query`** (@app.route('/api/rag/query', methods=['POST']), @require_json)
* `L2202` **`_guard_request`** (@app.before_request)
* `L2271` **`_finish_request`** (@app.after_request)
* `L2334` **`_text_reliability`** ? min(1, tokens / 4): very short inputs carry little emotional evidence.
* `L2339` **`_vision_reliability`** ? Reliability of verified face detections; unscored or poor-quality faces contribute nothing.
* `L2378` **`_audio_reliability`** ? Voiced-speech ratio (rescaled, see AUDIO_NOMINAL_VOICED_RATIO). Unknown -> 1.0 (neutral).
* `L2394` **`_annotated_face_uri`** ? XAI: annotated landmark / region-boundary map for the primary face as a data: URI (or None).
* `L2414` **`_audio_heatmap_uri`** ? XAI: mel-spectrogram + voiced-F0 + pause-marker heatmap as a data: URI (or None).
* `L2426` **`generate_clinical_report`** ? Thin wrapper: builds the clinical report, then attaches this request's XAI overlays
* `L2441` **`_recognized_audio_transcript`** ? Return recognized speech text from the supported ASR response shapes.
* `L2459` **`_extract_audio_from_video`** ? Demux audio stream from a video container into a 16kHz mono WAV using PyAV (bundled with faster-whisper).
* `L2492` **`_normalized_emotion_probabilities`**
* `L2517` **`_baseline_face_quality_error`**
* `L2576` **`_compare_to_neutral_baseline`**
* `L2626` **`baseline_status`** (@app.route('/api/baseline/status', methods=['GET']), @_guard)
* `L2640` **`enroll_neutral_baseline`** (@app.route('/api/baseline/enroll', methods=['POST']), @_guard)
* `L2741` **`portal_mood_checkin`** (@app.route('/api/v1/portal/mood-checkin', methods=['POST']), @_guard)
* `L2845` **`analyze_multimodal`** (@app.route('/api/analyze', methods=['POST']), @_guard) ? Analyze the text and media a person chooses to share in one request.
* `L3662` **`_portal_user_exists`**
* `L3671` **`_portal_int`**
* `L3685` **`_portal_row`**
* `L3691` **`portal_users`** (@app.route('/api/portal/users', methods=['GET']), @_guard)
* `L3705` **`portal_counselors`** (@app.route('/api/portal/counselors', methods=['GET']), @_guard)
* `L3745` **`portal_connections`** (@app.route('/api/portal/connections', methods=['GET']), @_guard)
* `L3777` **`portal_connect`** (@app.route('/api/portal/connect', methods=['POST']), @require_json, @_guard)
* `L3848` **`portal_save_report`** (@app.route('/api/portal/reports', methods=['POST']), @require_json, @_guard)
* `L3912` **`portal_reports`** (@app.route('/api/portal/reports', methods=['GET']), @_guard)
* `L4022` **`portal_create_meeting`** (@app.route('/api/portal/meetings', methods=['POST']), @require_json, @_guard)
* `L4082` **`portal_list_meetings`** (@app.route('/api/portal/meetings', methods=['GET']), @_guard)
* `L4125` **`portal_update_meeting`** (@app.route('/api/portal/meetings/<int:meeting_id>', methods=['PATCH']), @require_json, @_guard)
* `L4188` **`_portal_new_user_exists`**
* `L4197` **`_portal_is_assigned`**
* `L4208` **`_portal_report_payload`**
* `L4213` **`_portal_risk_level`**
* `L4293` **`_save_clinical_report`**
* `L4398` **`_list_clinical_reports`**
* `L4492` **`portal_bootstrap`** (@app.route('/api/portal/bootstrap', methods=['GET']), @_guard)
* `L4573` **`portal_student_trajectory`** (@app.route('/api/portal/trajectory/<int:student_id>', methods=['GET']), @_guard)
* `L4589` **`portal_create_appointment`** (@app.route('/api/portal/appointments', methods=['POST']), @require_json, @_guard)
* `L4638` **`portal_list_appointments`** (@app.route('/api/portal/appointments', methods=['GET']), @_guard)
* `L4673` **`portal_update_appointment`** (@app.route('/api/portal/appointments', methods=['PATCH']), @app.route('/api/portal/appointments/<int:appointment_id>', methods=['PATCH']), @require_json, @_guard)
* `L4736` **`portal_create_intervention`** (@app.route('/api/portal/interventions', methods=['POST']), @require_json, @_guard)
* `L4790` **`portal_list_interventions`** (@app.route('/api/portal/interventions', methods=['GET']), @_guard)
* `L4825` **`portal_update_intervention`** (@app.route('/api/portal/interventions', methods=['PATCH']), @app.route('/api/portal/interventions/<int:intervention_id>', methods=['PATCH']), @require_json, @_guard)
* `L4880` **`portal_create_peer_post`** (@app.route('/api/portal/peer-posts', methods=['POST']), @require_json, @_guard)
* `L4948` **`portal_list_peer_posts`** (@app.route('/api/portal/peer-posts', methods=['GET']), @_guard)
* `L4974` **`portal_assign_counsellor`** (@app.route('/api/portal/assign', methods=['POST']), @require_json, @_guard)
* `L5056` **`api_v1_verify_exercise`** (@app.route('/api/v1/verify-exercise', methods=['POST']))
