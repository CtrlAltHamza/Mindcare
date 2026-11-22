# MindCare (S26-032-D) — One-Month Recovery & Completion Plan

**Plan window:** Fri 16 Oct 2026 (Day 1) → Sun 15 Nov 2026 (Day 31). Final-evaluation date is not known to me — confirm it and compress Week 4 if it is earlier.
**Team (names taken from your notebook — swap owners if wrong):** Member A = Muhammad Tauseef Ahmad · Member B = Ahyan Ali Khan · Member C = Hamza Khurram.
**Status of this document:** a plan, not a result. It contains **no measured training results** because none exist yet. Every number marked **TARGET** is a goal to be verified; every table marked **FILL** is to be completed from real runs.

---

## 0. How to use this document (you and any other AI tool)

1. **Backlog IDs are the unit of work** (Section 8). Give one ID at a time to any AI tool together with the *Context Pack* (Section 12) and the task's acceptance criteria.
2. After every working session, update `HANDOFF.md` (template in Section 12) so the next tool/person knows exactly what is done, what is half-done, and what is blocked.
3. Never trust a result that is not in `eval/results/*.json` (Section 5). If it is not logged, it did not happen.
4. If a target is missed, follow the **fallback rule** written in that module's section — do not hide it; report it honestly. Panels reward honest analysis of limits far more than inflated numbers.

---

## 1. What the panel said → what we will do (traceability matrix)

Score 23/40. Every comment below maps to concrete actions and to *evidence you can show*.

| # | Panel comment | Root cause (honest) | Action | Evidence to show at final | Owner | Due |
|---|---|---|---|---|---|---|
| 1 | "Progress not up to mark; meet supervisor regularly" | No fixed meeting rhythm | Weekly fixed supervisor slot + written minutes + Friday progress note (G4) | 4 signed minutes, progress notes in `docs/meetings/` | C (secretary), all attend | weekly |
| 2 | "Team lacks understanding of implementation and models; merely integrated built-in models" | Pretrained models used as black boxes; no baselines/ablations | Each module owner **trains/fine-tunes, compares against baselines, runs ablations, writes a model card, and passes a viva drill** (P1, P6). Rule: *you present only what you can explain with a whiteboard.* | Model cards, ablation tables, confusion matrices, failure-case gallery | each owner | W2–W4 |
| 3 | "Teamwork poor; only one student working; others on documentation" | Work concentrated in one person | **Single owner per module + reviewer** (Section 3); documentation is written *by the module owner about their own module*; CODEOWNERS enforces review | GitHub contribution graph, PRs reviewed by a different member, per-member module demo | all | Day 1 |
| 4 | "Only two commits, the night before" | Late, bulk commits | Commit policy: feature branches, ≥1 commit per working day per member, PR + review, weekly tag (G5) | `git shortlog -sn`, commit graph per week | all | Day 1 |
| 5 | "Presentation weak: low energy, poor formatting/fonts/colours" | No rehearsal, no design system | One slide template (2 colours, 1 font family, ≥24 pt), storyline, role-based speaking, **4 timed rehearsals** (P3–P5) | Rehearsal log with timings, supervisor mock-panel | B (design), A (content), C (flow) | W4 |
| 6 | "Present proper evaluation case studies (e.g. Trump's tweets)" | Only toy examples shown | 3 case studies with protocol, gold annotation and agreement (X1–X3). **Framed as language/emotional-tone analysis, never a diagnosis of a named person** (Section 7.1) | Case-study report with figures and limits | A (X1,X3), C (X2) | W3 |
| 7 | "Focus on completing the Android app" | Only web UI | Capacitor-wrapped Android app, 6 screens, signed APK tested on 3 devices (N1–N9) | Installed APK demo, usability (SUS) score | B lead, C screens | W4 |
| 8 | "2–3 feedback sessions with a psychiatrist" | None held | Three scheduled sessions with preparation packs and a change-log (X4–X5) | Session minutes + "feedback → change" table | C lead | W1/W3/W4 |

---

## 2. Definition of "finished" (final-evaluation checklist)

The project is *done* only if **all** are true:

- [ ] **One command starts everything** (`docker compose up` or `scripts/run_all.ps1`) and a new user can complete a check-in in ≤ 3 taps.
- [ ] **Android APK** installs on 3 different phones; text, voice and camera check-ins work end-to-end against the backend.
- [ ] Each of the 3 modalities has: baseline → fine-tuned model → ablation table → calibration (ECE) → abstention policy → model card → failure analysis.
- [ ] Evaluation on **unseen data at levels L1–L4** (Section 5.3), not just a random split.
- [ ] **3 case studies** completed with human gold labels and inter-annotator agreement.
- [ ] **3 psychiatrist sessions** held, minutes + change-log present.
- [ ] Repo: daily commits by all three, CI green, README reproduces results.
- [ ] Each member can explain their module (viva drill passed, Section 9).
- [ ] Slides + 7-minute live demo + backup demo video; 4 rehearsals logged.
- [ ] UI claims match reality (Section 4.6 *truth-in-labelling*).

---

## 3. Team structure, ownership and working rules

### 3.1 Module ownership (one owner, one reviewer)

| Module / area | Owner | Reviewer | Why this split |
|---|---|---|---|
| **Text** (emotion + mental-health language, crisis detector, Urdu text handling) · **Backend/API, fusion, deployment** · Case studies A & C | **A** | B | Already knows backend; carries the integration risk |
| **Vision** (image/video emotion, pose/blur robustness) · **Android app** (shell, camera, text/chat, permissions, APK) | **B** | C | Visual pipeline + the UI that captures it |
| **Audio/Urdu** (ASR, Urdu SER, Urdu grammar markers, language detection) · Android voice + results screens · **Expert sessions, ethics/consent, usability test, case study B, meeting minutes** | **C** | A | Largest ML research item + people-facing work |

Rules: nobody owns documentation *instead of* a module. Documentation is "write up what you built". A person who cannot show code, runs and metrics for their module has not completed their share.

### 3.2 Git workflow (starts Day 1)

- Monorepo layout (Section 4.4). `main` is protected: merge only by PR with ≥1 review from a *different* member and green CI.
- Branches: `feat/<module>-<task-id>` e.g. `feat/vision-V2`. Commits reference the task ID: `V2: derive CLASS_TO_IDX from checkpoint labels`.
- **Minimum: 1 commit per working day per member** (≈ 40+ commits each by the end). Push every day, never only at night.
- Weekly tag (`w1`, `w2`, `w3`, `w4`, `v1.0`). Friday: screenshot `git shortlog -sn` and the contributor graph into `docs/progress/`.
- Large files (weights, datasets) are **not** committed: weights go to Hugging Face Hub (private) or a shared drive, referenced by `models/README.md` with SHA256 + download script.

### 3.3 Meetings

| Meeting | When | Who | Output |
|---|---|---|---|
| Supervisor | Fixed weekly slot (propose Mon) | all + supervisor | minutes (template in Appendix E) |
| Team stand-up | daily, 15 min (voice call) | all | updated board, blockers |
| Pair/explain-back | 2×/week, 45 min | owner explains to another member | viva-drill log |
| Psychiatrist | Day 5, Day 19, Day 27 | C leads, all attend S2/S3 | minutes + change-log |

---

## 4. Target architecture

### 4.1 Diagram

```mermaid
flowchart LR
  subgraph Clients
    AND["Android app (Capacitor + React)"]
    WEB["React web app"]
  end
  AND --> API
  WEB --> API
  subgraph Backend["Flask API  /api/v1  (one process, one model registry)"]
    API["API layer: validation, auth, rate limit, logging"]
    ORCH["Orchestrator"]
    TXT["Text module"]
    VIS["Vision module"]
    AUD["Audio / Urdu module"]
    FUS["Fusion + calibration + abstention"]
    SAFE["Safety layer (crisis rules + override)"]
    REC["Recommendations + chat agent + RAG"]
    STORE[("Consent-gated store + registry")]
    API --> ORCH
    ORCH --> TXT
    ORCH --> VIS
    ORCH --> AUD
    TXT --> FUS
    VIS --> FUS
    AUD --> FUS
    FUS --> SAFE
    SAFE --> REC
    ORCH --> STORE
  end
  subgraph ML["ML workspace (separate from runtime)"]
    DATA["data/ + manifests"]
    TRAIN["training scripts (per module)"]
    EVAL["eval/ harness -> results/*.json"]
    CARDS["model cards"]
  end
  TRAIN --> |"weights via HF Hub"| Backend
  EVAL --> CARDS
```

### 4.2 Component responsibilities and contracts

| Component | Responsibility | Input → Output (contract) |
|---|---|---|
| Text | emotion (6 classes), mental-health language indicators, crisis flag, Urdu/Roman-Urdu normalisation | `{text}` → `{emotion, probs, indicators, crisis, lang, abstain}` |
| Vision | face detect → padded crop → expression probs + pose/blur flags | image/video/frame → `{faces[], emotion, probs, pose, quality, abstain}` |
| Audio/Urdu | decode → clean → language → ASR → Urdu grammar markers → SER | audio → `{language, transcript, urdu_linguistic, emotion, probs, mental_state, abstain}` |
| Fusion | calibrated late fusion of available modalities; handles missing ones | per-modality `{probs, quality}` → `{state, confidence, abstain, explanation}` |
| Safety | rule-based crisis detection + override; never suppressed by fusion | any text/transcript → `{crisis, notice}` |
| Recommendations / chat / RAG | supportive advice; document Q&A | state → steps / reply |
| Registry / store | asset ids, consent flag, labels for retraining | see 4.5 |

**Rule:** modules communicate only through these JSON contracts. This is what makes "implement module-wise later" possible.

### 4.3 Technology decisions (with reasons — you must be able to defend these)

| Decision | Choice | Why | Fallback |
|---|---|---|---|
| Android | **Capacitor** wrapping the existing React app | You already have React; fastest path to a real APK; camera/mic via WebView + permissions | PWA installed from Chrome (zero native work) |
| Text model | **XLM-RoBERTa-base** fine-tune (multilingual, covers Urdu script) | One model for English + Urdu; strong baseline; fine-tunes on free GPU | keep current Keras model + TF-IDF/LR baseline |
| Vision | **ViT-B/16 face-expression** (current) fine-tuned with label-safe training | already in repo; patch fixes label order | CNN (ResNet-18) baseline for comparison |
| Urdu ASR | **faster-whisper** `medium` (`large-v3` on GPU) | best available Urdu ASR without training data | `small` for latency |
| Urdu SER | **XLS-R 300M** fine-tune on Urdu emotional speech | multilingual self-supervised speech model; works on small labelled sets | MFCC + SVM / LightGBM baseline |
| Fusion | calibrated **late fusion + stacking** (logistic regression on validation outputs) | tiny labelled multimodal data → avoid training a big joint network | rule-based weighting |
| Serving | Flask, one worker, model registry, Docker | already built; simple to demo | — |
| Compute | **Kaggle / Colab free GPU** for training; laptop CPU for inference | no GPU in your team (notebook indicates CPU) | verify current free-tier limits before relying on them |
| Experiment log | `eval/runs.csv` + JSON per run (MLflow optional) | simple, auditable | — |

### 4.4 Repository layout (target)

```
mindcare/
  README.md  HANDOFF.md  CONTRIBUTING.md  CODEOWNERS  docker-compose.yml  Makefile
  backend/            app.py, api/, orchestrator/, safety/, fusion/, modules/{text,image_emotion,audio_emotion,rag,chat_agent}
  ml/                 text/ vision/ audio/ fusion/   (training scripts, configs, notebooks)
  eval/               harness.py, datasets/manifests/, results/*.json, reports/*.md
  web/                React app          android/   Capacitor project
  docs/               architecture.md, model_cards/, meetings/, progress/, ethics/, case_studies/
  tests/              unit + contract tests
  scripts/            setup.ps1, run_all.ps1, download_data.py
```

**Consolidation task (B1):** during our earlier work two code paths exist — the top-level `inference.py` monolith (vision, Urdu audio, fusion) and the `modules/*` packages. Decide in Week 1: **`modules/*` is the single source of truth**; `inference.py` becomes a thin orchestrator that imports them. Duplicated vision/audio code is deleted. This also matches how the panel expects modularity to be explained.

### 4.5 API v1 contract (summary)

Existing routes (keep, move under `/api/v1`, keep old paths as aliases for one week): `POST /predict`, `/predict/batch`, `/explain`, `/assessment`, `/chat`, `/chat/reset`, `/image/predict`, `/video/predict`, `/video/frame`, `/audio/analyze` (+`/audio/predict`), `/scrape/*`, `/rag/*`, `GET /health`, `GET/POST /uploads*`.
New in v1: `POST /analyze` (multimodal in one call: any of text/audio/image), consistent envelope `{status, result, abstain, warnings[], request_id}`, `GET /models` (versions + hashes), `POST /consent`, `DELETE /data/{id}`.

### 4.6 Privacy, ethics and "truth-in-labelling" (must fix before the demo)

- Current UI text says analysis is "100% private… nothing stored or sent to external servers", and the landing page describes "SBERT + BiLSTM" and "never stored". **Backend actually persists uploads (debug mode) and the chat agent uses an external LLM API.** Fix: (a) wording that matches reality, (b) **retention OFF by default for end users; ON only for consenting volunteers/dev**, (c) delete-my-data endpoint, (d) a visible "not a diagnosis" banner. Owner C (G6). A panel member will test this.
- Volunteers (for test sets, usability, expert review) sign a consent form; images/audio are anonymised (ID only).
- No analysis claims about real individuals' mental health. See 7.1.

---

## 5. Data and evaluation framework (the part that makes "accurate on unseen input" honest)

### 5.1 What "accurate on any unseen input" can and cannot mean

No model is accurate on *every* input. What we can truthfully deliver: (1) measured performance on **increasingly unseen data** (5.3), (2) **calibrated confidence**, (3) an **abstain** option ("not sure — please give more input") that trades coverage for reliability, (4) honest limits in the model cards. This is stronger in front of a panel than a single accuracy number.

### 5.2 Datasets (verify licence/availability before use; keep a `docs/datasets.md` with link, licence, size, our use)

| Modality | Public data to consider | Notes / risks |
|---|---|---|
| Text emotion (EN) | GoEmotions (≈58k Reddit comments, 27 emotions → map to our 6) | label mapping must be documented |
| Text stress/mental-health (EN) | Dreaddit (Reddit stress), your Reddit-derived `processed_data.csv` | **labels from subreddit = weak supervision, not clinical truth** — disclose in model card |
| Text (Urdu/Roman-Urdu) | very limited public labelled data → **own gold set (D3)** + machine-translated augmentation | translation noise; mark as augmented |
| Face | FER2013 (≈35.9k, 48×48, 7 classes), RAF-DB / AffectNet (request-based licences) | cross-dataset test = train on FER2013(+AffectNet subset), test on RAF-DB or own set |
| Speech emotion (EN) | RAVDESS, CREMA-D, TESS, SAVEE | acted speech; not Urdu |
| Speech emotion (UR) | URDU-Dataset (Latif et al.; ≈400 utterances, 4 emotions) + your UrduSER clips | tiny → speaker-independent split is mandatory |
| Urdu ASR eval | **own 50–100 clips with manual transcripts** | WER/CER measured on *our* mic conditions |
| Case studies | public tweet archives (use a downloadable archive, not live scraping), Urdu public text | see 7.1 |

### 5.3 The generalisation ladder (report every level)

| Level | Test set | Purpose | Pass rule |
|---|---|---|---|
| L0 | random held-out split | sanity only (do **not** headline this) | reported |
| L1 | **subject/speaker/author-independent** split | no identity leakage | primary in-domain number |
| L2 | **cross-dataset** (train A → test B) | domain shift | reported + discussed |
| L3 | **own in-the-wild set** (consenting volunteers, our phones/mics, Urdu + English) | what the demo will see | primary "real-world" number |
| L4 | **perturbation suite** (noise, blur, side pose, low light, code-switching, short input) | robustness | degradation curves |
| L5 | live user study (≥10 users) + psychiatrist review of 40–50 outputs | usefulness/plausibility | SUS score, Likert ratings |

### 5.4 Metrics (all modules)

Macro-F1 (headline), per-class precision/recall, confusion matrix, **ECE** (calibration), **risk–coverage curve** (accuracy vs abstain rate), latency (p50/p95), model size. Audio extras: WER, CER. Text/safety extras: **crisis recall** (priority over precision). Human extras: Cohen/Fleiss κ for annotators.

### 5.5 Evaluation harness (task D5)

`eval/harness.py --module {text|vision|audio} --split {l1|l2|l3|l4} --model <path>` writes `eval/results/<module>_<split>_<date>.json` containing: git commit, data manifest hash, seed, metrics, confusion matrix, ECE, latency. `eval/report.py` turns JSON into Markdown tables for the report/slides. **All numbers in slides must come from these files.**

### 5.6 Experiment run log (FILL as you train)

| Run ID | Module | Task ID | Data manifest hash | Model / base | Key hyper-params | Seed | Split | Macro-F1 | Acc | ECE | Train time | Hardware | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | | | |

---

## 6. Module plans

Each module: **current state → problems → plan → training recipe → time → targets → acceptance → fallback.** Hour estimates are person-hours, ±25 %. Training-time estimates assume a free Kaggle/Colab T4-class GPU and must be re-measured.

### 6.1 TEXT MODULE (Owner A, reviewer B)

**Current state:** Keras token-attention dual-head model (emotion 6 classes + 9 independent disorder-pattern heads, some heads untrained), 8-level scale in UI text, simple tokenizer; English-centric; Urdu now mapped to `<UNK>`; Urdu grammar-marker layer exists in `urdu_linguistic.py`.

**Problems the panel can find:** (1) "simplistic"; (2) labels from subreddits ≠ clinical states; (3) Urdu not truly modelled; (4) no baselines/ablations; (5) disorder heads with no data.

**Plan**
1. **T1 baselines (6 h):** TF-IDF + Logistic Regression and the current Keras model, evaluated on the same gold test set. This tells you whether anything fancier is needed.
2. **T2 emotion model (12 h):** fine-tune **xlm-roberta-base** for the 6-class emotion task (GoEmotions mapped + own Urdu/Roman-Urdu data).
   - Recipe: max_len 128, batch 32, lr 2e-5, warm-up 10 %, weight-decay 0.01, 3–4 epochs, label-smoothing 0.1, class-weighted loss, early stop on val macro-F1, 3 seeds.
   - Compare: TF-IDF+LR, current Keras, XLM-R (frozen encoder + linear head), XLM-R (full fine-tune).
   - **Time:** ≈ 40–60 min per run on a T4 for ~50k samples; budget 6–8 runs (≈ 6 h GPU).
3. **T3 mental-health language model (10 h):** re-define the task honestly as *"language patterns associated with stress / anxiety / low mood"*, not diagnosis. Use Dreaddit + curated data; keep only heads that have data (drop untrained heads from the UI).
4. **T4 Urdu & Roman-Urdu handling (8 h):** normalisation (script variants), Roman-Urdu spelling variants, translated augmentation (flagged), and **fuse the grammar-marker scores** (`urdu_linguistic.py`) as extra features / sanity check. Validate markers against the Urdu gold set (also AU6).
5. **T5 crisis detector (6 h):** 200+ curated phrases (EN, UR, Roman-UR) incl. negations and non-literal uses ("dying of laughter"); rule layer stays authoritative.
6. **T6 explainability (4 h):** token-level highlights (attention/SHAP) shown in UI.

**TARGETS (to verify, not results):** emotion macro-F1 ≥ 0.70 (6 classes) at L1; Urdu gold set macro-F1 ≥ 0.60 at L3; **crisis recall ≥ 0.95** on the curated set; ECE ≤ 0.08 after temperature scaling.
**Acceptance:** model card, baselines table, 3-seed mean±std, confusion matrix, 20 failure cases explained, API contract test passes.
**Fallback:** if XLM-R does not beat the current model on Urdu, keep the current model for English, use the rule/markers layer for Urdu, and *say so*.

### 6.2 VISION MODULE (Owner B, reviewer C)

**Current state:** ViT face-expression model (7 classes) + MediaPipe/Haar detector + (my v4) label-safe loader, padded crop, debug tools; `train_ensemble.py` (focal loss, mixup, domain-adversarial, multi-dataset) patched to derive class indices from the checkpoint.

**Problems:** wrong labels (index order), unpadded crops, wrong model path, over/under-confident outputs, no cross-dataset test, pose.py import bug.

**Plan**
1. **V1 baseline (4 h):** current model on FER2013 test + own set; record confusion matrix (use `tests/test_emotion_modules.py --image-labels` — it flags permuted label order).
2. **V2 retrain with label-safe script (12 h):** apply `patches/train_ensemble.py`; train on FER2013 (+ AffectNet subset if licence granted). Start: frozen backbone + head (1–2 epochs) → unfreeze last blocks → full fine-tune.
   - Recipe: input 224, AdamW lr 2e-5 (backbone) / 1e-3 (head), cosine schedule, batch 32–64, AMP, 8–12 epochs, label-smoothing 0.1, augment (flip, rotate ≤15°, colour jitter, blur, random-erase).
   - **Time:** ≈ 5–8 min/epoch on T4 for ~35k images → ≈ 1–1.5 h per full run; budget 4 runs.
3. **V3 ablations (8 h):** plain CE vs label-smoothing vs focal vs mixup vs domain-adversarial; each with one table row — this is how you prove you understand the model.
4. **V4 generalisation + robustness (8 h):** L2 cross-dataset, L3 own set (≥300 images, ≥10 volunteers), L4 blur/side-pose/low-light suite.
5. **V5 calibration + abstain (4 h):** temperature scaling on validation, threshold chosen for ≥ 90 % precision at maximum coverage.
6. **V6 video/webcam sanity (6 h):** temporal smoothing (EMA) effect; frame-rate/latency; fix `pose.py` import.

**TARGETS:** FER2013 test macro-F1 ≈ 0.65–0.70 at L1 (literature for ViT-class models on FER2013 is roughly in the 70s accuracy range); cross-dataset macro-F1 ≥ 0.50; own webcam set macro-F1 ≥ 0.55; ECE ≤ 0.08. Facial-expression recognition is hard in the wild — report honestly.
**Acceptance:** confusion matrix + permutation check passes, calibration plot, risk–coverage plot, robustness table, model card, demo on 3 unseen faces.
**Fallback:** if 7-class results are poor, additionally publish a **3-class (positive/neutral/negative)** head and use it for fusion.
**Disclosure for the panel:** facial expression ≠ internal mental state (stated in model card and UI).

### 6.3 AUDIO / URDU MODULE (Owner C, reviewer A)

**Current state:** v4 package: decode (soundfile/ffmpeg) → 16 kHz mono → band-pass/denoise/normalise → language detection (Whisper) → language-routed SER (never English model for Urdu; otherwise `language_not_supported`) → Urdu ASR (`urdu_asr.py`, medium, multi-pass, text cleanup) → grammar-based mental-state markers → fused `mental_state`.

**Problems:** no trained Urdu SER checkpoint verified; ASR accuracy never measured; markers unvalidated; hub model id unverified; `train_urdu_ser.py` not yet in the repo.

**Plan**
1. **AU1 ASR evaluation (8 h):** record/collect 50–100 Urdu clips (≥ 10 speakers, laptop + phone mics), transcribe manually, compute **WER/CER (`jiwer`)** for Whisper small / medium / large-v3 (large on GPU/Colab), with and without our pre-processing. Pick the model by *measured* WER vs latency.
2. **AU2 baseline SER (5 h):** MFCC (n_mfcc 40) + prosody features → SVM / LightGBM. The deep model must beat this to be justified.
3. **AU3 fine-tune XLS-R 300M (14 h):** `ml/audio/train_urdu_ser.py`; 4-class (angry/happy/neutral/sad) on Urdu data; **speaker-independent split**.
   - Recipe: 16 kHz, crop/pad 4 s, batch 8 (grad-accum 2), lr 3e-5, warm-up 10 %, freeze feature encoder first 2 epochs, 10–20 epochs, early stop on val macro-F1, 3 seeds.
   - **Time:** ≈ 5–10 min/epoch on T4 for ~2k clips ⇒ ≈ 1–2 h per run; budget 4 runs.
4. **AU4 augmentation + noise robustness (6 h):** additive noise (SNR 5–30 dB), room impulse response, speed ±10 %, pitch ±2 semitones; L4 test with phone-mic noise.
5. **AU5 language-detection validation (3 h):** 40 Urdu + 40 English + 20 code-switched clips; report accuracy and the "default assumed" rate.
6. **AU6 grammar-marker validation (6 h):** compare marker-based states with 100 manually annotated Urdu utterances and with psychiatrist ratings; report where rules fail (negation, sarcasm, dialect).
7. **AU7 calibration + abstain (3 h).**

**TARGETS:** Urdu ASR WER measured and reported (no prior number promised; target = ≥ 20 % relative WER reduction from the old `tiny` setup to the chosen configuration); Urdu SER macro-F1 ≥ 0.60 speaker-independent (L1), ≥ 0.50 on own mic set (L3); language-ID accuracy ≥ 0.90 on Urdu/English clips.
**Acceptance:** WER table, SER confusion matrix, markers-vs-human table, model card, demo with a *new* speaker.
**Fallback:** if SER fails the target, present **prosody + transcript-wording** as the Urdu mental-state signal and label SER "experimental"; the system still works because modalities are independent.

### 6.4 FUSION + SAFETY LAYER (Owner A, reviewer C)

1. **F1 (10 h):** per-modality calibrated probabilities (temperature scaling) → **stacking** (logistic regression on validation outputs; handles missing modalities by masking). Ablation: text only / vision only / audio only / each pair / all three.
2. **F2 (5 h):** abstain policy ("not sure") and **crisis override** (rule hit always surfaces helpline text; fusion can never downgrade it). Tests for all crisis phrases.
3. **F3 (3 h):** consistency tests (e.g., contradictory modalities → show disagreement instead of a false consensus).

**TARGET:** fusion macro-F1 ≥ best single modality on the multi-modal test set (paired bootstrap CI reported); if not, report that fusion did not help and why.
**Honest limit:** there is little true multimodal labelled data; fusion is evaluated on a small set we collect (≥ 60 consenting multimodal recordings). Say so.

### 6.5 BACKEND / DEVOPS (Owner A)

| ID | Task | Hours | Acceptance |
|---|---|---|---|
| B1 | Consolidate `inference.py` vs `modules/*`; delete duplicates | 8 | one implementation per feature; tests green |
| B2 | API v1 schemas (pydantic/jsonschema), envelope, versioning | 6 | contract tests pass for every route |
| B3 | Auth (API key/JWT), rate-limit, CORS, structured logs, request ids | 4 | unauthenticated calls rejected |
| B4 | Docker + compose, `.env.example`, one-command start | 6 | fresh machine runs in ≤ 15 min |
| B5 | Demo deployment (LAN laptop primary; optional cloud VM) | 6 | reachable from phone on same Wi-Fi + hotspot |
| B6 | pytest suite + CI (GitHub Actions) | 6 | CI green on every PR |

Latency budgets (TARGET): text < 1 s; image < 2 s; 10 s Urdu audio < 20 s on CPU (use `small` ASR if needed); webcam frame < 1 s.
Demo-safety: the **primary demo runs on a laptop on a phone hotspot** (no dependency on venue Wi-Fi); keep a recorded backup video.

### 6.6 ANDROID APP (Owner B lead; C voice/results screens)

**Approach:** Capacitor wraps the existing React build into an Android app. Camera/mic are used through the WebView (permissions declared in `AndroidManifest.xml`); browser `MediaRecorder` produces webm/opus which the backend already decodes via ffmpeg.

| ID | Task | Owner | Hours | Acceptance |
|---|---|---|---|---|
| N1 | Capacitor shell, API base-URL setting, build APK | B | 6 | app opens, `/health` OK on a phone |
| N2 | Onboarding + consent + language toggle (English/Urdu, RTL layout) | B | 6 | Urdu renders right-to-left, consent stored |
| N3 | Text check-in + chat screens | B | 8 | message → result card in < 3 taps |
| N4 | Voice recording screen (record, level meter, upload, progress) | C | 8 | 10 s Urdu clip → transcript + state |
| N5 | Camera capture screen (front camera, face guide, retake) | B | 8 | photo → expression result |
| N6 | Results / history / helpline / "not a diagnosis" screens | C | 8 | traffic-light summary + explanation + helpline |
| N7 | Permission, offline and error states | B | 4 | clear messages, no crashes |
| N8 | Signed APK, install on 3 devices, smoke tests | B | 4 | checklist signed |
| N9 | Usability test: 10 users, **SUS questionnaire**, task success | C | 6 | SUS ≥ 68 (TARGET: the usual "average" benchmark) |

**UX principles (easy to use):** 3-step flow (choose input → record/type/capture → result); one primary action per screen; big buttons; Urdu and English; results as colour + one-line meaning + "what you can do"; crisis button always visible. **Fallback:** PWA from the same React code.

---

## 7. Case studies and expert validation

### 7.1 Case studies (Owner in brackets)

Ethical framing (put this on the slide): *"We analyse the emotional tone and language patterns of public text. We do not diagnose any person."* Studying a named public figure's mental health from tweets is ethically and professionally problematic; the panel's suggestion is best satisfied by an **emotional-tone / language-pattern analysis**, validated against human annotation.

| ID | Case study | Data | Protocol | Output |
|---|---|---|---|---|
| X1 (A) | **Public figure's tweets** (e.g. a downloadable archive of a public figure's tweets) | 300–500 tweets sampled across time | 3 annotators label emotion (our 6 classes); compute Fleiss κ; compare model vs majority label; plot emotional-tone timeline vs dated public events | accuracy/F1 vs humans, timeline figure, error analysis |
| X2 (C) | **Urdu public speech/text** (public, non-sensitive material) | 40–60 utterances | ASR WER on a subset + markers vs human tone labels | WER, marker validation, failure cases |
| X3 (A) | **Student-stress posts** | Dreaddit subset | model vs given labels + human spot-check of 100 | stress-detection precision/recall, limits |

Avoid live scraping (terms-of-service and reliability); use archived datasets and cite them.

### 7.2 Psychiatrist sessions (Owner C)

| Session | Day | Goal | Bring | Output |
|---|---|---|---|---|
| S1 | 5 (Tue 20 Oct) | validate **taxonomy**, wording, safety plan, what the app must *not* say | 1-page scope, UI mock, crisis flow | agreed labels, red-lines, language review |
| S2 | 19 (Tue 3 Nov) | review **40–50 real outputs** (text/audio/image) for clinical plausibility | printed cases + model outputs, Likert sheet (1–5) | plausibility scores, rule fixes |
| S3 | 27 (Wed 11 Nov) | final demo feedback, disclaimer wording, referral flow | demo APK, results summary | sign-off comments, last changes |

Prepare a 1-page consent/confidentiality note; no real patient data. After each session update `docs/expert_feedback.md` as **feedback → change → commit link** (X5). If no psychiatrist is available, use a clinical psychologist or university counselling centre; ask the supervisor to arrange it **this week** (highest-risk dependency).

---

## 8. Backlog (task IDs for any AI tool or teammate)

Legend: Owner A/B/C · H = hours · Dep = dependency.

### Governance / data / evaluation
| ID | Task | Owner | H | Dep | Acceptance |
|---|---|---|---|---|---|
| G1 | Repo restructure, README, CODEOWNERS, branch protection | A | 3 | — | layout in 4.4 on `main` |
| G2 | CI (lint + selftests) | A | 3 | G1 | green badge |
| G3 | Project board + issues from this backlog | B | 2 | G1 | all IDs as issues |
| G4 | Supervisor meeting template, minutes, Friday notes | C | 4 (+meetings) | — | 4 minutes filed |
| G5 | Commit/PR policy + pre-commit hooks | A | 1 | G1 | documented, enforced |
| G6 | Ethics/consent pack + fix UI privacy claims + delete-data endpoint | C | 6 | — | wording matches reality |
| D1 | Dataset inventory, licences, download scripts | A,B,C | 6 | — | `docs/datasets.md` |
| D2 | Subject/speaker/author-independent splits + manifest hashes | A,B,C | 12 | D1 | `eval/datasets/manifests/` |
| D3 | Own test sets: images (B ≥300, ≥10 people), Urdu audio (C ≥100, ≥10 speakers, transcripts+labels), text gold (A 600 items) | A,B,C | 28 | G6 | files + datasheets |
| D4 | Annotation protocol + κ | A | 4 | D3 | κ reported |
| D5 | Evaluation harness + report generator | A | 8 | D2 | JSON + Markdown output |

### Text (A)
T1 baselines 6 · T2 XLM-R emotion 12 · T3 mental-health language model 10 · T4 Urdu/Roman-Urdu handling 8 · T5 crisis detector tests 6 · T6 explainability 4.

### Vision (B)
V1 baseline 4 · V2 label-safe retrain 12 · V3 ablations 8 · V4 generalisation+robustness 8 · V5 calibration+abstain 6→4 · V6 video/webcam sanity 6.

### Audio/Urdu (C)
AU1 ASR eval 8 · AU2 baseline SER 5 · AU3 XLS-R fine-tune 14 · AU4 augmentation+noise 6 · AU5 language-ID validation 3 · AU6 marker validation 6 · AU7 calibration+abstain 3.

### Fusion / backend / app / validation / docs
F1 10 · F2 5 · F3 3 (A) · B1–B6 36 (A) · N1–N9 58 (B≈32, C≈22, B+C test 4) · X1 10 · X2 6 · X3 4 · X4 9 · X5 3 · P1 12 (3 per owner + fusion) · P2 report chapters 12 · P3 slides 10 · P4 demo script + backup video 6 · P5 rehearsals 4 × 2 h × 3 people = 24 · P6 Q&A bank 6.

### Approximate load per member (±25 %)

| Member | Main work (H) | Approx. total over 31 days |
|---|---|---|
| A | text 46 + fusion 18 + backend 36 + data/eval 22 + case studies 14 + gov/docs 14 | ≈ 150 h *(too high — see rebalance below)* |
| B | vision 42 + Android 32 + data 22 + docs/slides 14 | ≈ 110 h |
| C | audio 45 + Android 22 + expert/ethics/usability/case study 38 + data 20 + docs 8 | ≈ 133 h |

**Rebalance (apply on Day 1):** move **D3 text gold-set annotation (10 h)**, **X3 (4 h)**, **B5 deployment (6 h)** and **half of B6 tests (3 h)** to B; move **T6 explainability UI (4 h)** to C. Result ≈ A 120 h · B 133 h · C 129 h (≈ 4 h/day each — realistic alongside other courses). If anyone's availability is lower, cut **T3 (reduce to a documented limitation)** and **V3 ablations to 3 variants** first — never cut evaluation, safety, or the Android demo path.

---

## 9. 30-day schedule

`✔M` = milestone check. Weekends are lighter (study/explain-back/rehearsal). Friday = progress note + tag.

### Week 1 — Foundations and baselines (16–22 Oct) ✔M1 on Thu 22 Oct
| Date | A | B | C |
|---|---|---|---|
| Fri 16 | Kickoff (all, 2 h); G1, G5; repo + CODEOWNERS | G3 board; set up Kaggle/Colab, download FER2013 (D1) | G4 schedule supervisor slot; request psychiatrist via supervisor (S1) |
| Sat 17 | G2 CI; B1 plan (which code is source of truth) | V1 baseline eval of current ViT | AU1: record Urdu clips (start D3) |
| Sun 18 | **Model-understanding day:** read your model's paper/card; draft model-card skeleton (P1) — all | same | same |
| Mon 19 | D2 text splits; T1 baselines | D2 image splits; write robustness scripts (V4 prep) | D2 audio splits; AU2 baseline SER |
| Tue 20 | **S1 psychiatrist session**; T2 data prep | N1 Capacitor shell + APK on phone | S1 lead; G6 ethics/consent draft |
| Wed 21 | D5 eval harness; T1 results | V2 apply label-safe patch, first training run on Kaggle | AU1 manual transcripts; AU5 test clips |
| Thu 22 | **✔M1:** repo+CI, harness, baselines for all 3 modules with numbers, APK shell runs, S1 minutes, supervisor meeting #1 | | |

### Week 2 — Fine-tuning v1 and app screens (23–29 Oct) ✔M2 on Thu 29 Oct
| Date | A | B | C |
|---|---|---|---|
| Fri 23 | T2 XLM-R run 1–2; progress note | V2 full fine-tune run | AU1 WER for small/medium (CPU) |
| Sat 24 | T2 runs 3–4; B1 consolidation start | N2 onboarding/consent/Urdu RTL | AU3 build `train_urdu_ser.py`, first run |
| Sun 25 | explain-back sessions; model-card drafts | same | same |
| Mon 26 | T3 mental-health model; D4 annotation κ | V3 ablations (2 variants) | AU3 runs 2–3 (speaker-independent) |
| Tue 27 | T4 Urdu/Roman-Urdu handling; B2 API v1 schemas | N3 text/chat screens | N4 voice recording screen |
| Wed 28 | T5 crisis tests; B3 auth/rate-limit | V3 ablations (remaining) | AU4 augmentation + noise test |
| Thu 29 | **✔M2:** v1 models for all modules with L1 results in `eval/results`; API v1 contract tests; text+voice screens working in APK; supervisor meeting #2 | | |

### Week 3 — Generalisation, fusion, case studies (30 Oct–5 Nov) ✔M3 on Thu 5 Nov
| Date | A | B | C |
|---|---|---|---|
| Fri 30 | F1 fusion design + data collection (≥60 multimodal clips with B, C) | V4 L2/L3 evaluation | AU5 language-ID results; AU6 marker validation |
| Sat 31 | F1 stacking + ablations | N5 camera capture screen | N6 results/history/helpline |
| Sun 1 Nov | rehearsal 0 (read-through of storyline) — all | | |
| Mon 2 | F2 abstain + crisis override tests; X1 tweets protocol | V5 calibration + abstain | AU7 calibration + abstain |
| Tue 3 | **S2 psychiatrist session** (40–50 outputs); X1 annotation | S2 | S2 lead; X2 Urdu case study |
| Wed 4 | X1 analysis; X3; B4 Docker | V6 video/webcam; N7 error states | X2 analysis; apply S2 rule fixes (X5) |
| Thu 5 | **✔M3:** fusion + abstain live; 3 case studies drafted; L1–L4 tables complete; camera + results screens in APK; supervisor meeting #3 | | |
| **Fri 6** | **FEATURE FREEZE** — from here only fixes, evaluation, documentation | | |

### Week 4 — Hardening, validation, presentation (6–12 Nov) ✔M4 on Thu 12 Nov
| Date | A | B | C |
|---|---|---|---|
| Fri 6 | final training runs (3 seeds) text; B6 tests | final vision runs (3 seeds) | final audio runs (3 seeds) |
| Sat 7 | B5 deployment (LAN + hotspot); latency measurements | N8 signed APK; install on 3 phones | N9 usability test (5 users) |
| Sun 8 | slides storyline (P3), model cards (P1) | slide design system (P3) | N9 usability (5 more users) |
| Mon 9 | F3 consistency; report chapters (P2) | model cards, report chapters | model cards, report chapters |
| Tue 10 | **Rehearsal 1** (timed, internal) — all | | |
| Wed 11 | **S3 psychiatrist session**; demo script (P4) | S3 | S3 lead; record backup demo video |
| Thu 12 | **✔M4:** all acceptance criteria in Section 2 checked; supervisor meeting #4 + **mock panel (rehearsal 2)** | | |

### Buffer and polish (13–15 Nov)
| Date | Work |
|---|---|
| Fri 13 | apply S3 + mock-panel feedback; Q&A bank (P6); rehearsal 3 |
| Sat 14 | tag `v1.0`; clean repo; README reproduces results on a clean machine; rehearsal 4 (full, timed, standing, with demo) |
| Sun 15 | rest + equipment check (laptop, charger, hotspot, phone, backup video on USB and phone) |

---

## 10. Presentation and documentation plan

**Slide system:** 16:9; one font family (e.g. Calibri/Inter); body ≥ 24 pt; two brand colours (the app's teal + dark slate) plus one alert colour; max 6 lines/slide; every claim has a figure or a number from `eval/results`.
**Storyline (≈ 7 min talk + 3 min demo):** 1 problem and users → 2 architecture (one diagram) → 3 each module: data → model → result → limit (≈ 1 min each, presented by its owner) → 4 fusion + safety → 5 case studies → 6 expert validation → 7 Android demo → 8 limits, ethics, future work.
**Delivery:** each member speaks for their own module; stand while presenting; practise a strong first sentence; 4 timed rehearsals logged in `docs/rehearsals.md` (time, issues, fixes). Supervisor acts as mock panel in rehearsal 2.
**Demo script (fixed, 3 min):** (1) open app → Urdu voice check-in (pre-tested speaker) → transcript + state; (2) camera check-in; (3) text with crisis wording → helpline screen. Keep the backup video ready; never improvise a new input in the live demo without testing it first.
**Report chapters (owner writes own module):** Introduction/related work (A) · Text (A) · Vision (B) · Audio/Urdu (C) · Fusion/safety (A) · System/Android (B) · Evaluation + case studies (A,C) · Ethics + expert validation (C) · Conclusion (all).

### Viva drill (each member must pass before the final)
Per module answer, without notes: what is the input/output tensor shape; what loss and why; how were the labels created and what is wrong with them; what baseline did you beat and by how much; what did your ablation show; what does ECE mean in your result; show three failures and explain them; what would you do with more data. (Appendix D has a question bank to extend.)

---

## 11. Risk register

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Psychiatrist unavailable | M | H | ask supervisor now; fallback clinical psychologist/counselling centre; online session | C |
| No GPU / quota exhausted | M | H | Kaggle + Colab + second account; shorter runs; smaller models (`small` ASR, ViT frozen) | all |
| Urdu SER data too small → poor/unstable | H | M | speaker-independent splits, augmentation, baselines, honest "experimental" label, prosody+wording fallback | C |
| Android build problems (Gradle/JDK/Android Studio) | M | H | start N1 on Day 2; PWA fallback; one machine configured as "build box" | B |
| Demo fails (network/model load) | M | H | LAN+hotspot, models warmed at start, backup video, rehearsal in the real setup | A |
| Work concentrates in one person again | M | H | CODEOWNERS + reviewer rule + daily commits + weekly graph shown to supervisor | all |
| Label noise / weak supervision criticised | H | M | disclose in model cards; gold sets; human-validated case studies | A |
| Licence/ethics issue (datasets, tweets, consent) | M | M | archived datasets only, consent forms, no claims about real individuals | C |
| Scope creep | H | M | feature freeze Day 22; cut order: T3 → V3 variants → extra screens | all |
| Sick days/exams | M | M | 3-day buffer (Nov 13–15); each module has a documented fallback | all |

---

## 12. Handoff protocol for other AI tools

### 12.1 Context pack (paste or attach with every task)
1. This file (or Sections 4, 5, 6 + the task row).
2. `HANDOFF.md` (below).
3. API contract (4.5) and the module's JSON contract (4.2).
4. The exact files the task will change (+ their tests).
5. Environment: Windows, Python 3.10–3.12 venv, CPU laptop, free GPU on Kaggle/Colab.

### 12.2 `HANDOFF.md` template (update after every session)
```
# HANDOFF — last updated <date> by <person/tool>
## Current milestone: M<k>   Day: <n>/31
## Done since last handoff (with commit hashes / eval JSON paths)
## In progress (exact file + function, what remains)
## Blocked (what is needed, from whom)
## Decisions made (and why)
## Next 3 tasks (backlog IDs)
## How to run / test right now (commands)
## Known issues (id, symptom, suspected cause)
```

### 12.3 Standard prompt header for any AI tool
```
You are helping finish "MindCare", a final-year project (Flask backend, React web app, Android via Capacitor;
modules: text, image_emotion, audio_emotion (Urdu), fusion, safety). Work ONLY on task <ID>: <description>.
Constraints: keep existing file names/structure; Python 3.10+, type hints; every behaviour change gets a test;
do not invent results — write metrics to eval/results/*.json from real runs; add a short comment explaining WHY
for every bug fix; mental-health outputs are screening support, never a diagnosis.
Context: <paste Context Pack>. Acceptance criteria: <paste>. Return full files (no snippets) and the commands to test.
```

### 12.4 What an AI tool can and cannot do for you
It can write training scripts, tests, UI screens, configs, analysis code and drafts. It **cannot** run your GPU jobs, collect your volunteers, talk to the psychiatrist, or know your results — those inputs must be pasted back. Always paste *real error messages and real metric files* when asking for the next step.

---

## Appendix A — Current system inventory (as of 15 Oct 2026)

- **Backend:** Flask `app.py` v7 with routes in 4.5; `inference.py` (text Keras model, vision ensemble, Urdu audio, fusion runtime), `train.py` (fusion trainer, needs labelled uploads), `requirements.txt`.
- **Packages (`modules/`):** `image_emotion` v4 (config with label source-of-truth, detector with padded crop, model with label remap + debug, predictor), `audio_emotion` v4 (config, preprocessing, model, predictor, language, urdu_asr, urdu_linguistic, waveform_tone, existing urdu.py), `rag`, `chat_agent`, `smart_room` (legacy), scrapers.
- **Training scripts present:** `train_ensemble.py` (image; patched copy in `patches/`), notebook for the old text model. **Missing:** `train_urdu_ser.py`, text fine-tune script, `ml/` folder.
- **Frontend:** React pages (Landing, Assessment, Chat, Image, Reddit/Twitter scrapers, Analysis view). **No Android app yet.**
- **Tests:** `tests/test_emotion_modules.py` (11 offline self-tests passed in a sandbox; no real-model or real-media runs yet).

## Appendix B — Known issues to fix (from earlier sessions)

| ID | Issue | Where | Fix task |
|---|---|---|---|
| K1 | `pose.py` uses `mp_compat` without importing the module → pose silently disabled | image_emotion/pose.py | V6 (`from . import mp_compat`) |
| K2 | Old `urdu.py` creates Whisper with `size="tiny"` | audio_emotion/urdu.py | superseded by `urdu_asr.py`; remove dead path (B1) |
| K3 | Hub Urdu SER model id unverified; labels unknown | audio config | AU3 (train own), AU1/AU7 |
| K4 | Two code paths (monolith vs packages) | repo | B1 |
| K5 | UI privacy claims inaccurate | web/ChatPage, LandingPage | G6 |
| K6 | Fusion network untrained; emotion head hidden until labels exist | inference.py/train.py | F1 (replace by stacking) |
| K7 | Image `predictor.py` replaced without seeing the original | image_emotion/predictor.py | V1 (diff against your version) |
| K8 | `torch` not exercised in sandbox → no real-model run verified | all | M1 smoke tests on your machine |

## Appendix C — Results templates (FILL; do not pre-fill)

**Text**
| Model | L1 macro-F1 | L3 (Urdu gold) macro-F1 | Crisis recall | ECE | Params | Latency |
|---|---|---|---|---|---|---|
| TF-IDF + LR | | | | | | |
| Current Keras | | | | | | |
| XLM-R (frozen) | | | | | | |
| XLM-R (fine-tuned) | | | | | | |

**Vision**
| Variant | FER2013 macro-F1 | Cross-dataset | Own set | ECE | Notes |
|---|---|---|---|---|---|
| baseline (current) | | | | | |
| + label-safe retrain | | | | | |
| + smoothing/mixup/focal/DANN (each row) | | | | | |

**Audio**
| System | Urdu ASR WER / CER | SER macro-F1 L1 | SER macro-F1 L3 | ECE | RTF (CPU) |
|---|---|---|---|---|---|
| Whisper small | | – | – | – | |
| Whisper medium | | – | – | – | |
| MFCC+SVM | – | | | | |
| XLS-R fine-tuned | – | | | | |

**Fusion**: rows = text / vision / audio / T+V / T+A / V+A / all; columns = macro-F1, ECE, abstain rate, paired-bootstrap CI.

## Appendix D — Viva question bank (extend to 30 each)

- *Text:* Why XLM-R instead of the Keras model? What is a subword tokenizer and why does Urdu need it? What does label smoothing do? Why is subreddit membership weak supervision?
- *Vision:* What does a ViT patch embedding do? Why is the input 224×224 and normalised with that mean/std? What is the label-order bug and how do you detect it? What is ECE?
- *Audio:* Why 16 kHz mono? What does wav2vec2/XLS-R learn without labels? What is WER? Why speaker-independent splits? Why is an English SER model wrong for Urdu?
- *Fusion/safety:* Why late fusion? What happens when a modality is missing? Why can fusion never override a crisis flag?
- *Team-wide:* What are the limits and ethical risks? What would you do with 6 more months?

## Appendix E — Templates and checklists

**Supervisor minutes:** date · attendees · progress since last meeting (task IDs) · problems · decisions · actions with owner and date · supervisor remarks.
**Daily stand-up (15 min):** yesterday / today / blocked — per person.
**Weekly Friday note (1 page):** milestones met, task IDs done, commits per member (screenshot), risks, next week.
**Psychiatrist session sheet:** case id · input (text/audio/image) · model output · plausibility 1–5 · clinically unsafe wording? y/n · suggested change.
**SUS questionnaire:** the standard 10 items scored 0–100; report mean ± std and the task success rate.
**Pre-demo checklist:** laptop charged + charger · hotspot tested · backend started and models warmed · APK installed on 2 phones · pre-tested Urdu speaker · backup video on USB + phone · slides exported to PDF · crisis example tested.
