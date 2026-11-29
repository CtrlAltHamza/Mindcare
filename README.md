#### MindCare — Multimodal Clinical & Student Mental Health Intelligence Platform

**Multimodal Behavioral, Affective & Temporal Analysis for Student Mental Health Assessment**
FAST-NUCES FYP | Muhammad Tauseef Ahmad · Ahyan Ali Khan · Hamza Khurram
Supervised by Mr. Majid Hussain 

**Clinical Disclaimer:** MindCare provides descriptive behavioral, vocal, facial, and physiological proxy indicators to support university counselling triage. It does **not** issue medical or psychiatric diagnoses. 

#### Project Structure

mindcare/
├── backend/
│   ├── app.py                        ← Unified Flask REST API (/api/* & /api/v1/*)
│   ├── inference.py                  ← Text emotion & clinical pattern ensemble
│   └── modules/
│       ├── text/                     ← SBERT + BiLSTM text risk & cognitive distortion pipeline
│       ├── audio_emotion/            ← Offline Wav2Vec2 Urdu SER probe + acoustic prosody (350 Hz/s vocal strain)
│       ├── image_emotion/            ← ViT + CLAHE + py-feat Action Units + MediaPipe Pose + rPPG BPM/HRV
│       ├── fusion/                   ← Multimodal clinical report generator + 7-day trajectory forecaster
│       ├── rag/                      ← Offline NumPy clinical vector store (PHQ-9, GAD-7, DSM-5, WHO mhGAP, CBT, studies)
│       ├── safety/                   ← Hybrid regex + multilingual semantic crisis detector (EN / UR / Roman UR)
│       └── portal_db.py              ← Role-based SQLite store (Student, Counsellor, Admin & patient telemetry)
├── mindcarewebapp/                   ← Full-stack React portal (Student, Counsellor, Admin, Multimodal Check-In, Chat)
├── eval/                             ← Reproducible benchmark harness (harness.py, crisis_eval.py, results/)
├── models/                           ← Saved artefacts (SBERT-BiLSTM, ViT, Urdu SER probe)
├── vector_store/                     ← Offline .npy clinical RAG embeddings & metadata
├── notebooks/
│   └── mindcare_train.ipynb          ← Full training pipeline
├── seed_clinical_rag.py              ← Offline clinical & medical literature RAG indexer
├── requirements.txt
├── Dockerfile
└── README.md

#### Step 1 — Train & Calibrate Models

#### A. Text Models (notebooks/mindcare_train.ipynb)

Open notebooks/mindcare_train.ipynb in **Jupyter** or **Google Colab** (or run locally on your NVIDIA RTX 6GB GPU): 

1. Clean and preprocess text
2. Map labels to MindCare's 8-level severity framework
3. Train **4 models** in sequence: 

  * Model 1: SBERT + Logistic Regression (fast baseline)
  * Model 2: LSTM (learned embeddings)
  * Model 3: BiLSTM + Self-Attention
  * Model 4: **SBERT + BiLSTM Ensemble** (primary)
4. Generate SHAP/LIME explanations and save artefacts to models/

#### B. Offline Urdu Speech Emotion Recognition (UrduSER)

bash

python backend/modules/audio_emotion/train_urdu_ser.py
# → Saves calibrated probe to models/audio/urdu_ser_probe.joblib

#### C. Seed Offline Clinical & Medical Literature RAG

bash

python seed_clinical_rag.py
# → Indexes PHQ-9, GAD-7, DSM-5, WHO mhGAP, CBT, and peer-reviewed studies into ./vector_store

#### Step 2 — Run the Flask Backend & React Web App

#### Start Flask API (Port 5000)

bash

pip install -r requirements.txt
python backend/app.py
# → Running on http://127.0.0.1:5000

#### Start React Portal (Port 3000)

bash

cd mindcarewebapp
npm install
npm start
# → Opens http://localhost:3000

#### API Endpoints

#### Core & Multimodal Inference Endpoints

MethodEndpointDescription
**GET**
/api/healthBackend & model readiness health check
**GET**
/api/classesGet 8-level classification schema
**POST**
/api/predictPredict risk level from text
**POST**
/api/predict/batchBatch predict (up to 50 texts)
**POST**
/api/v1/analyze5-modality fusion (Text, Audio/Urdu SER, Vision/AUs/Pose, 10s Webcam rPPG HRV, Keystroke & Stroop)
**POST**
/api/assessmentClinical scale scoring (**PHQ-9**, **GAD-7**, **PSS-10**) + longitudinal telemetry logging
**POST**
/api/chatCitation-grounded Stepped-Care companion chat (WHO mhGAP / CBT / PHQ-9 + crisis guardrails)
**POST**
/api/rag/uploadUpload .pdf, .txt, or .md clinical studies into offline ./vector_store

#### Role-Based Portal & Trajectory Endpoints (/api/v1/portal/*)

MethodEndpointDescription
**GET**
/api/v1/portal/bootstrapLoad seeded Student, Counsellor, and Admin accounts + roster forecasts
**GET**
/api/v1/portal/trajectory/<id>Fetch longitudinal biomarker time-series & 7-day risk trajectory forecast
**POST**
/api/v1/portal/reportsSave Clinical Observation Report & trigger high-risk counsellor alert
**GET/POST**
/api/v1/portal/appointmentsBook, confirm, reschedule, or add notes to counselling sessions
**GET/POST/PATCH**
/api/v1/portal/interventionsAssign and track student wellness milestones
**GET/POST**
/api/v1/portal/peer-postsCommunity peer support feed with UC-S05 crisis screening lock

#### Example — Text Predict

bash

curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I feel so overwhelmed I cannot sleep and everything is falling apart"}'

#### Example — Clinical Scales (PHQ-9 / GAD-7 / PSS-10)

bash

curl -X POST http://localhost:5000/api/assessment \
  -H "Content-Type: application/json" \
  -d '{"type": "PHQ9", "responses": [2,3,2,3,1,2,2,1,0]}'

#### Web App & Role-Based Clinical Portals (mindcarewebapp/)

Switch seamlessly between **Student**, **Counsellor**, and **Admin** roles in the top navigation bar: 

* **Multimodal Check-In (/analysis-view):** Combines free-form text, passive keystroke dynamics (WPM, backspaces, pauses), an 8-trial 30-second Stroop cognitive interference task, image/audio uploads, and a **10-second Live Webcam rPPG Pulse & HRV Capture**, outputting a printable Page-1 **Clinical Observation Report**.
* **Clinical Assessments (/assessment):** Interactive **PHQ-9**, **GAD-7**, and **PSS-10** clinical questionnaires.
* **Student Portal (/portal/student):** Displays 14-day longitudinal SVG trend charts, 6-axis Personal Baseline Radar comparison, 7-day risk forecast, wellness goal tracking, appointment booking, and crisis-screened Peer Support.
* **Counsellor Portal (/portal/counsellor):** Risk-prioritized student queue, baseline drift radar charts, full XAI clinical report viewer, intervention planner, appointment scheduler, and session notes.
* **Admin Portal (/portal/admin):** Institutional risk distribution stacked bar chart, counsellor caseload ratios, student-to-counsellor assignment (UC-A04), and system audit logs.
* **Cited Companion Chat (/chat):** Bilingual (English / Roman Urdu) Stepped-Care guidance grounded in offline clinical citations with Pakistani emergency helpline cards.

#### Docker Deployment

bash

docker build -t mindcare-api .
docker run -p 5000:5000 -v $(pwd)/models:/app/models mindcare-api

#### Multi-Modal Fusion Formula

text

Final_Score = 0.40 × Social_Score + 0.35 × Assessment_Score + 0.25 × Activity_Score

Adaptive weights when a source is unavailable: 

* No social media → 0% / 58% / 42%
* No activity data → 50% / 20% / 30%

#### 8-Level Classification Schema

LevelNameIntervention
**0**
NormalNone required
**1**
Mild StressSelf-help resources
**2**
Moderate StressWellness workshop
**3**
Severe StressCounselling referral
**4**
Mild AnxietyRelaxation + counselling
**5**
Moderate AnxietyImmediate counselling + CBT
**6**
Suicidal IdeationUrgent counselling referral
**7**
Depression Risk (Urgent)⚠️ Crisis intervention

#### Evaluation Benchmarks & SRS Targets (eval/results/)

#### Verified Module Benchmarks (Offline RTX 3060 6GB Evaluation)

ModuleDataset / BenchmarkCoverageAccuracy (Answered)Macro-F1Median Latency (p₅₀)
****Urdu Speech SER****
UrduSER (Test / Speaker-Disjoint Val)100.0%93.75% / 65.32%0.9374 / 0.656648.9–93.7 ms
****Facial Expression****
AffectNet / FER2013 (ViT + CLAHE)29.73% *(90.9% abstention-tuned)*81.82%0.83642.1 ms *(cached)*
****Text Emotion & Risk****
Bilingual EN / Roman-UR Suite100.0%75.00%0.7200~45 ms
****Hybrid Crisis Safety****
Bilingual Explicit + Indirect Suite (n=150)100.0%100.0% Recall (0% FPR)1.0000<15 ms

#### Target Performance (MindCare SRS)

MetricTarget
**Accuracy**
> 90%
**Precision**
> 88%
**Recall**
> 85%
**F1-Score**
> 87%
**Kappa**
> 0.75