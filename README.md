<div align="center">

# 🧠 MindCare

### Multimodal Clinical & Student Mental Health Intelligence Platform

**Multimodal Behavioral, Affective & Temporal Analysis for Student Mental Health Assessment**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-offline-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

**Final Year Project S26-032-D · FAST-NUCES Islamabad**

[Live Demo](https://mindcare-flame.vercel.app/) · [Final Report](FYP2-FinalReport-S26-032-D-MindCare.pdf) · [Final Presentation](S26-032-D-MindCare-i210882-i210525-i210735_FYP2-Final_Presentation.pptx)

</div>

---

> [!IMPORTANT]
> **Clinical Disclaimer:** MindCare provides descriptive behavioral, vocal, facial, and physiological proxy indicators to support university counselling triage. It does **not** issue medical or psychiatric diagnoses.

## 📑 Table of Contents

- [Overview](#-overview)
- [Team](#-team)
- [Key Features](#-key-features)
- [Tech Stack](#️-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [API Endpoints](#-api-endpoints)
- [Web App & Role-Based Portals](#️-web-app--role-based-portals)
- [Multimodal Fusion](#-multimodal-fusion)
- [8-Level Classification Schema](#-8-level-classification-schema)
- [Evaluation Benchmarks](#-evaluation-benchmarks)
- [Documents](#-documents)

---

## 📌 Overview

MindCare is an **offline-first, bilingual** (English · Urdu script · Roman Urdu) mental-health screening platform for university students. A student does a short check-in by **typing, speaking, and turning on the webcam**. MindCare analyses each signal, fuses them into one confidence-gated result, runs a crisis safety check, and gives counsellors a clear, **explainable Clinical Observation Report**.

| | |
|---|---|
| **Languages** | English, Urdu script, Roman Urdu |
| **Inputs** | Text, voice, face (image/video), webcam heart rate (rPPG), typing dynamics, Stroop task |
| **Emotions detected** | 6: normal, happy, sad, angry, frustrated, anxious |
| **User roles** | Student, Counsellor, Admin |
| **Runs offline** | Yes: models, databases, and the clinical knowledge base are all local |
| **Tests** | 324 / 324 pytest tests passing |

## 👥 Team

| Name | Roll No. | Role |
|---|---|---|
| Muhammad Tauseef Ahmad | 21i-0882 | Developer |
| Ahyan Ali Khan | 21i-0525 | Developer |
| Hamza Khurram | 21i-0735 | Developer |
| **Mr. Majid Hussain** | — | **Supervisor** |

Department of Computer Science, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad.

## ✨ Key Features

| Module | What it does | Location |
|---|---|---|
| 📝 **Text** | SBERT + BiLSTM (self-attention) for English; fine-tuned XLM-RoBERTa for Urdu / Roman Urdu; cognitive-distortion & worry indicators | `backend/modules/text/` |
| 🎙️ **Voice** | Whisper speech-to-text + offline Wav2Vec2 Urdu SER probe + acoustic prosody (pitch, energy, vocal strain) | `backend/modules/audio_emotion/` |
| 📷 **Face & Body** | ViT + CLAHE expression model, py-feat Action Units, MediaPipe pose | `backend/modules/image_emotion/` |
| ❤️ **Heart Rate (rPPG)** | 10-second webcam pulse & HRV estimate from the forehead green channel | `backend/modules/image_emotion/` |
| 🔗 **Fusion** | Confidence-gated late fusion + 7-day risk trajectory forecaster | `backend/modules/fusion/` |
| 🛡️ **Safety** | Hybrid regex + multilingual semantic crisis detector (EN / UR / Roman UR) with helpline escalation | `backend/modules/safety/` |
| 💬 **Companion Chat (RAG)** | Answers grounded in offline clinical documents (PHQ-9, GAD-7, DSM-5, WHO mhGAP, CBT) with citations | `backend/modules/rag/` |
| 🗂️ **Portals** | Role-based Student, Counsellor & Admin portals on SQLite | `backend/modules/portal_db.py`, `mindcarewebapp/` |

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, React Router, Framer Motion, Lucide icons, Vite + Tailwind (`Mindcare_Frontend/`), Capacitor (Android) |
| **Backend** | Python, Flask, Flask-CORS, Waitress / Gunicorn |
| **Database & Security** | SQLite, HMAC bearer tokens (12-hour expiry), scrypt password hashing, role-based access |
| **AI Frameworks** | PyTorch, TensorFlow / Keras, Hugging Face Transformers, Sentence-Transformers, ONNX Runtime, scikit-learn |
| **Models** | XLM-RoBERTa, SBERT (all-MiniLM-L6-v2) + BiLSTM, Wav2Vec2, Whisper (faster-whisper), ViT, ConvNeXt |
| **Signal & Vision** | MediaPipe, py-feat, librosa, soundfile, ffmpeg |
| **RAG** | bge-small embeddings (384-dim), NumPy vector store, cosine + BM25 hybrid search |
| **Testing & Deployment** | pytest, Docker, docker-compose, Vercel |

## 📁 Project Structure

```text
mindcare/
├── backend/
│   ├── app.py                ← Unified Flask REST API (/api/* & /api/v1/*)
│   ├── inference.py          ← Text emotion & clinical pattern ensemble
│   └── modules/
│       ├── text/             ← SBERT + BiLSTM text risk & cognitive distortion pipeline
│       ├── audio_emotion/    ← Offline Wav2Vec2 Urdu SER probe + acoustic prosody
│       ├── image_emotion/    ← ViT + CLAHE + py-feat Action Units + MediaPipe Pose + rPPG BPM/HRV
│       ├── fusion/           ← Multimodal clinical report generator + 7-day trajectory forecaster
│       ├── rag/              ← Offline NumPy clinical vector store
│       ├── safety/           ← Hybrid regex + multilingual semantic crisis detector
│       └── portal_db.py      ← Role-based SQLite store (Student, Counsellor, Admin)
├── mindcarewebapp/           ← React portal (Student, Counsellor, Admin, Check-In, Chat)
├── Mindcare_Frontend/        ← Vite + Tailwind frontend (deployed on Vercel)
├── eval/                     ← Reproducible benchmark harness (harness.py, crisis_eval.py, results/)
├── evaluation_plots/         ← Dataset, training, ablation and XAI figures
├── models/                   ← Saved artefacts (SBERT-BiLSTM, ViT, Urdu SER probe)
├── vector_store/             ← Offline .npy clinical RAG embeddings & metadata
├── tests/                    ← pytest suite
├── mindcare_train.ipynb      ← Full training pipeline
├── seed_clinical_rag.py      ← Offline clinical literature RAG indexer
├── requirements.txt
├── Dockerfile
└── README.md
```

## 🚀 Getting Started

### Prerequisites

| Tool | Version |
|---|---|
| Python | 3.10+ |
| Node.js | 18+ |
| GPU (optional) | NVIDIA, 6 GB VRAM (e.g. RTX 3060) for training |

### Step 1: Train & Calibrate Models

**A. Text models** (`mindcare_train.ipynb`). Open it in Jupyter or Google Colab, or run it locally on a GPU. The notebook:

1. Cleans and preprocesses text
2. Maps labels to MindCare's 8-level severity framework
3. Trains 4 models in sequence:

   | # | Model | Purpose |
   |---|---|---|
   | 1 | SBERT + Logistic Regression | Fast baseline |
   | 2 | LSTM (learned embeddings) | Sequence baseline |
   | 3 | BiLSTM + Self-Attention | Attention model |
   | 4 | **SBERT + BiLSTM Ensemble** | **Primary model** |

4. Generates SHAP / LIME explanations and saves artefacts to `models/`

**B. Offline Urdu Speech Emotion Recognition (UrduSER)**

```bash
python backend/modules/audio_emotion/train_urdu_ser.py
# → Saves calibrated probe to models/audio/urdu_ser_probe.joblib
```

**C. Seed the offline clinical RAG knowledge base**

```bash
python seed_clinical_rag.py
# → Indexes PHQ-9, GAD-7, DSM-5, WHO mhGAP, CBT and peer-reviewed studies into ./vector_store
```

### Step 2: Run the Backend & Web App

**Flask API (port 5000)**

```bash
pip install -r requirements.txt
python backend/app.py
# → Running on http://127.0.0.1:5000
```

**React portal (port 3000)**

```bash
cd mindcarewebapp
npm install
npm start
# → Opens http://localhost:3000
```

### Docker Deployment

```bash
docker build -t mindcare-api .
docker run -p 5000:5000 -v $(pwd)/models:/app/models mindcare-api
```

### Run the Tests

```bash
pytest
```

## 🔌 API Endpoints

### Core & Multimodal Inference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Backend & model readiness health check |
| `GET` | `/api/classes` | Get the 8-level classification schema |
| `POST` | `/api/predict` | Predict risk level from text |
| `POST` | `/api/predict/batch` | Batch predict (up to 50 texts) |
| `POST` | `/api/v1/analyze` | Multimodal fusion (text, audio / Urdu SER, vision / AUs / pose, 10 s webcam rPPG HRV, keystroke & Stroop) |
| `POST` | `/api/assessment` | Clinical scale scoring (**PHQ-9**, **GAD-7**, **PSS-10**) + longitudinal telemetry logging |
| `POST` | `/api/chat` | Citation-grounded stepped-care companion chat with crisis guardrails |
| `POST` | `/api/rag/upload` | Upload `.pdf`, `.txt` or `.md` clinical studies into the offline `./vector_store` |

### Role-Based Portal & Trajectory (`/api/v1/portal/*`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/portal/bootstrap` | Load seeded Student, Counsellor and Admin accounts + roster forecasts |
| `GET` | `/api/v1/portal/trajectory/<id>` | Longitudinal biomarker time-series & 7-day risk trajectory forecast |
| `POST` | `/api/v1/portal/reports` | Save Clinical Observation Report & trigger high-risk counsellor alert |
| `GET` `POST` | `/api/v1/portal/appointments` | Book, confirm, reschedule, or add notes to counselling sessions |
| `GET` `POST` `PATCH` | `/api/v1/portal/interventions` | Assign and track student wellness milestones |
| `GET` `POST` | `/api/v1/portal/peer-posts` | Community peer-support feed with crisis screening lock |

### Examples

**Text prediction**

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I feel so overwhelmed I cannot sleep and everything is falling apart"}'
```

**Clinical scales (PHQ-9 / GAD-7 / PSS-10)**

```bash
curl -X POST http://localhost:5000/api/assessment \
  -H "Content-Type: application/json" \
  -d '{"type": "PHQ9", "responses": [2,3,2,3,1,2,2,1,0]}'
```

## 🖥️ Web App & Role-Based Portals

Switch between **Student**, **Counsellor** and **Admin** roles from the top navigation bar.

| Page | Route | Highlights |
|---|---|---|
| **Multimodal Check-In** | `/analysis-view` | Free text, passive keystroke dynamics (WPM, backspaces, pauses), 8-trial 30-second Stroop task, image/audio uploads, 10-second live webcam rPPG pulse & HRV capture, printable Clinical Observation Report |
| **Clinical Assessments** | `/assessment` | Interactive PHQ-9, GAD-7 and PSS-10 questionnaires |
| **Student Portal** | `/portal/student` | 14-day trend charts, personal baseline radar, 7-day risk forecast, wellness goals, appointment booking, crisis-screened peer support |
| **Counsellor Portal** | `/portal/counsellor` | Risk-prioritised student queue, baseline drift radar, XAI clinical report viewer, intervention planner, appointments, session notes |
| **Admin Portal** | `/portal/admin` | Institutional risk distribution, counsellor caseloads, student-to-counsellor assignment, audit logs |
| **Companion Chat** | `/chat` | Bilingual (English / Roman Urdu) stepped-care guidance with offline clinical citations and Pakistani helpline cards |

## 🔗 Multimodal Fusion

MindCare uses **confidence-gated late fusion** (`backend/modules/fusion/runtime.py`). Each modality produces its own emotion probabilities. They are combined with a weighted log-opinion pool, where each modality's weight is:

```text
weight = prior weight × input reliability × prediction confidence
```

| Modality | Prior Weight | Reason |
|---|:---:|---|
| Text | **1.0** | Most direct evidence of inner state |
| Audio | **0.9** | Strong signal from tone and prosody |
| Vision | **0.7** | Facial expression is weaker evidence of inner state |

| Rule | Behaviour |
|---|---|
| **Crisis override** | If the safety module detects a crisis, it overrides fusion and escalates immediately |
| **Abstain** | If fused confidence is below **0.40**, the result is marked *uncertain* instead of guessing |
| **Unreliable input** | Inputs with no usable signal (no face found, no voiced speech) get zero weight and do not affect the result |

## 📊 8-Level Classification Schema

| Level | Name | Intervention |
|:---:|---|---|
| **0** | Normal | None required |
| **1** | Mild Stress | Self-help resources |
| **2** | Moderate Stress | Wellness workshop |
| **3** | Severe Stress | Counselling referral |
| **4** | Mild Anxiety | Relaxation + counselling |
| **5** | Moderate Anxiety | Immediate counselling + CBT |
| **6** | Suicidal Ideation | Urgent counselling referral |
| **7** | Depression Risk (Urgent) | ⚠️ Crisis intervention |

## 📈 Evaluation Benchmarks

Results are produced by the harness in `eval/` (outputs in `eval/results/`).

### Verified Module Benchmarks (offline, RTX 3060 6 GB)

| Module | Dataset / Benchmark | Coverage | Accuracy (Answered) | Macro-F1 | Median Latency (p50) |
|---|---|:---:|:---:|:---:|:---:|
| **Urdu Speech SER** | UrduSER (Test / Speaker-Disjoint Val) | 100.0% | 93.75% / 65.32% | 0.9374 / 0.6566 | 48.9–93.7 ms |
| **Facial Expression** | AffectNet / FER2013 (ViT + CLAHE) | 29.73% | 81.82% | 0.8364 | 2.1 ms (cached) |
| **Text Emotion & Risk** | Bilingual EN / Roman-UR Suite | 100.0% | 75.00% | 0.7200 | ~45 ms |
| **Hybrid Crisis Safety** | Bilingual Explicit + Indirect Suite (n = 150) | 100.0% | 100% Recall (0% FPR) | 1.0000 | < 15 ms |

### Target Performance (MindCare SRS)

| Metric | Target |
|---|:---:|
| Accuracy | > 90% |
| Precision | > 88% |
| Recall | > 85% |
| F1-Score | > 87% |
| Cohen's Kappa | > 0.75 |

## 📚 Documents

| Document | Description |
|---|---|
| [FYP2 Final Report](FYP2-FinalReport-S26-032-D-MindCare.pdf) | Complete FYP2 report with design, implementation and evaluation |
| [FYP2 Final Presentation](S26-032-D-MindCare-i210882-i210525-i210735_FYP2-Final_Presentation.pptx) | Final evaluation slides |
| [FYP1 Final Report](FYP1-FinalReport-S26-32-D-MindCare.pdf) | FYP1 report (requirements & initial design) |
| [Architecture Diagrams](ARCHITECTURE_DIAGRAMS.md) | System architecture and data-flow diagrams |
| [Report Source (LaTeX)](Revised___Final_Report_Development___FYP2/) | LaTeX source of the final report |

---

<div align="center">

**MindCare:** insight across language, voice, and vision.

FAST-NUCES Islamabad · Final Year Project 2026

</div>
