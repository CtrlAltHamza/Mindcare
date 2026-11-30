# MindCare API v1 (B2) — base `http(s)://<host>:5000/api/v1` (every old `/api/...` path still works)
**Headers** — `X-API-Key` (required when the server sets `MINDCARE_API_KEY`; `/health` stays open) · `X-MindCare-Consent: 1` (keep uploads when server `MINDCARE_RETENTION=consent`) · `X-Request-ID` (optional; echoed back).
**Envelope** — success `{status:"success", result:{...}, request_id}` · error `{status:"error", error:"message", request_id}`. Codes: 400 bad input · 401 API key · 413 too large · 415 file type · 422 unusable media · 429 rate limit (`Retry-After`) · 503 module/model missing.
**Limits** — `MINDCARE_RATE_LIMIT="60/60"` = 60 requests per 60 s per client IP (off by default).

| Method & path | Body | Result |
|---|---|---|
| `POST /analyze` | multipart/JSON: any of `text`, `audio` file, `image` file; optional `keystroke_metrics` (`wpm`, `backspace_count`, `backspace_rate`, `mean_pause_ms`), `local_hour`, and `stroop_interference_ms` | `{fusion:{state,confidence,abstain,urgent,probabilities,per_modality,disagreement,notes,method}, per_modality, assets[], warnings[], safety_notice}` |
| `POST /baseline/enroll` | multipart: `user_id` or `student_id`, `image` file | Enrolls only a quality-checked neutral face at `NEUTRAL_BASELINE_MIN_CONFIDENCE` (default `0.60`); replaces that account's baseline |
| `POST /portal/mood-checkin` | multipart: `student_id`, `image` file; requires `X-MindCare-Consent: 1` | Stores a quality-gated `login_checkin` with optional neutral-baseline deltas; raw image follows retention policy |
| `GET /portal/students/<student_id>/mood-history` | counsellor bearer/HMAC token | Requires an active counsellor-student assignment; returns longitudinal observations, baseline shifts and divergence flags |
| `POST /assessment` | `{type, responses, student_id?}` | scale score; records telemetry when a valid student ID is supplied |
| `POST /predict` | `{text}` | text model result |
| `POST /chat`, `/chat/reset` | `{message, session_id}` | reply + analysis, stepped-care guidance and up to 3 offline-store citations |
| `POST /audio/analyze` | multipart `audio` | Urdu ASR + prosody + (fusion) |
| `POST /audio/ser` | multipart `audio`; optional `language` (defaults to `urdu`) | Urdu-aware SER, prosody, transcript and behavioral indicators |
| `POST /image/predict` | multipart `image` | expression + pose + quality |
| `POST /video/predict`, `/video/frame` | multipart `video` / `frame`+`session_id` | video / live-webcam analysis |
| `POST /video/analyze` | multipart `video`; optional `audio` override and `asr=0` | evenly sampled visual indicators, Urdu SER, semantic-first transcript/audio fusion, `transcript_en_translation` when ASR is enabled, and cross-modal similarity |
| `POST /video/av-similarity` | multipart `video`; optional `audio` override | audio-visual similarity only; similarity is `null` when no valid visual frames or acoustic evidence are available |
| `GET /uploads`, `GET /uploads/<id>`, `DELETE /uploads/<id>` | | registry / user-initiated deletion |
| `GET /health` | | models, retention mode, multimodal status |
| `GET /portal/users`, `GET /portal/counselors[?user_id=...]` | | role-switching users / counselor directory and connection status |
| `GET /portal/connections?counselor_id=...` | | that counselor's pending and active user connections |
| `POST /portal/connect` | `{user_id, counselor_id, action:"request"|"approve"}` | creates a pending connection or approves it (`status:"active"` also approves) |
| `POST /portal/reports` | `{user_id, report_json|report|result, summary_text?, triage_level?, shared_with_counselor?}` | saves an `/analyze` report; sharing defaults to enabled |
| `GET /portal/reports?user_id=...&counselor_id=...` | | user's reports, or shared reports for an actively connected counselor |
| `GET /portal/trajectory/<student_id>` | | dated behavioral-indicator history and personalized 7-day forecast |
| `GET /portal/bootstrap?user_id=<student_id>` | | includes `trajectory_forecast` for student accounts |
| `POST /portal/meetings` | `{user_id, counselor_id, scheduled_for, duration_min?, mode, topic?, meeting_room_url?}` | requests a meeting; requires an active connection |
| `GET /portal/meetings?user_id=...&counselor_id=...` | | scheduled meetings for either or both participants |
| `PATCH /portal/meetings/<id>` | `{status?, scheduled_for?, duration_min?, counselor_notes?, meeting_room_url?}` | confirms, reschedules or updates meeting details and counselor notes |

**`fusion.state`** ∈ `normal | happy | sad | angry | frustrated | anxious | uncertain | crisis`. `crisis` ALWAYS comes from the safety rules and can never be downgraded by a model. `uncertain` means the system abstains (`abstain:true`): show "not sure", never a guess.
**Label mapping** (approximate; expert review pending): face `disgust→frustrated`, `fear→anxious`, `surprise` dropped; speech `calm→normal`.

When `/analyze` receives an image and an enrolled `user_id` or `student_id` baseline, its response and clinical report include `baseline_comparison`: per-emotion probability differences (`current - baseline`), the current dominant expression label, and a concise non-diagnostic summary. Student image sessions also append a `session` record to mood history. The full result can be saved through `/portal/reports` to retain the comparison with its `report_id`. Cross-upload identity matching is disabled by default (`IDENTITY_MATCH_ENABLED=false`); during testing, different pictures may be uploaded from the same account.

Audio analysis skips clips that fail the voiced-speech or SNR quality gates (`MINDCARE_AUDIO_MIN_VOICED_SEC`, `MINDCARE_AUDIO_MIN_VOICED_RATIO`, and `MINDCARE_AUDIO_MIN_SNR_DB`). Low-confidence Urdu ASR text is excluded from semantic emotion fusion; the arousal/valence guard remains active. Video fusion and cross-modal congruence require at least one accepted face frame with positive `visual_reliability`.
