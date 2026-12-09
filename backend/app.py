"""
The Flask app receives check-ins and media, then returns clear behavioral summaries.
It also keeps the existing routes, saves uploads, and passes urgent safety signals through.

app.py — MindCare Flask API (v8: persistent uploads + vision ensemble + Urdu speech engine + fusion + clinical reporting).

Endpoints (port 5000, all JSON)
  Text      POST /api/predict · /api/predict/batch · /api/explain · /api/assessment · /api/chat · /api/chat/reset
  Image     POST /api/image/predict   multipart: image
  Video     POST /api/video/predict   multipart: video [+ audio]   (?engine=legacy -> old SmartRoomSession)
            POST /api/video/frame     multipart: frame, session_id (live webcam, stateful rolling tracking)
  Audio     POST /api/audio/analyze   multipart: audio  (alias: /api/audio/predict) — Urdu ASR + prosody + fusion
  Uploads   GET  /api/uploads[?kind=] · GET /api/uploads/<asset_id> · POST /api/uploads/label · POST /api/uploads/scan
  Other     /api/scrape/reddit · /api/scrape/twitter · /api/rag/upload · /api/rag/query · /api/health

Upload policy: every multipart asset is stored as <uuid8>_<secure_filename(original)> inside MINDCARE_UPLOAD_DIR
(default ./uploads) and tracked in uploads/registry.json. NOTHING is ever deleted by this server.

Dev        : python app.py
Production : gunicorn -w 1 --threads 4 -b 0.0.0.0:5000 --timeout 600 app:app
             waitress-serve --listen=0.0.0.0:5000 --threads=4 app:app
Env        : MINDCARE_MODEL_DIR · MINDCARE_UPLOAD_DIR · CORS_ORIGINS · MINDCARE_MAX_UPLOAD_MB (500)
             MINDCARE_PERSIST_WEBCAM_FRAMES (1) · MINDCARE_WARMUP_MULTIMODAL (0) · PORT · FLASK_DEBUG
"""
import os

os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MINDCARE_WHISPER_SIZE", "small")

from modules.image_emotion.au_detector import detect_au as _detect_au
import logging
import math
import re
import sys
import time
import traceback
import uuid



from datetime import datetime, timezone
from functools import wraps

from dotenv import load_dotenv

_backend_env = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=_backend_env if os.path.isfile(_backend_env) else None)

from flask import Flask, g, jsonify, request
from flask_cors import CORS

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger("mindcare.api")

import inference

from inference import predict_batch, predict_pipeline
from api.schemas import (
    ValidationError,
    validate_analyze_text,
    validate_label,
    validate_predict
)

from modules.fusion.labels import COMMON, to_common
from modules.fusion.clinical_report import generate_clinical_report as _generate_clinical_report
from modules.safety.crisis import detect as detect_crisis
from modules.image_emotion import config as image_emotion_config
from modules.image_emotion.predictor import process_video
from modules import portal_db


try:
    from recommendations import recommendations_for

except Exception as _exc:
    # Keep the API alive if the module is missing.
    logger.warning(
        "recommendations module unavailable (%s); using a minimal fallback.",
        _exc
    )

    def recommendations_for(result):
        if result.get("urgent"):
            return {
                "title": "Please reach out for support",
                "urgent": True,
                "consolation": "You don't have to face this alone.",
                "steps": [
                    "Contact your local emergency number or a crisis line (Pakistan: 0311-7786264).",
                    "Tell someone you trust how you feel right now."
                ]
            }

        return None


def _optional(label, loader):
    try:
        return loader()

    except Exception as exc:
        logger.warning(
            "Optional module '%s' unavailable: %s",
            label,
            exc
        )

        return None


def _load_scrapers():
    from scrappers.reddit import fetch_user_text_posts
    from scrappers.twitter import fetch_tweets

    return fetch_user_text_posts, fetch_tweets


def _load_smart_room():
    from modules.smart_room import SmartRoomError, SmartRoomSession

    return SmartRoomSession, SmartRoomError


def _load_chat_agent():
    from modules.chat_agent import MindCareGeminiAgent, reset_session

    return MindCareGeminiAgent(), reset_session


_scrapers = _optional("scrapers", _load_scrapers)
_smart_room = _optional("smart_room (legacy video engine)", _load_smart_room)
_chat = _optional("chat_agent", _load_chat_agent)


# ── App & config ──────────────────────────────────────────────────────────────

app = Flask(__name__)


from workspace_routes import workspace_bp
app.register_blueprint(workspace_bp)

from api.media_routes import media_bp
app.register_blueprint(media_bp)

app.config["MAX_CONTENT_LENGTH"] = (
    int(os.environ.get("MINDCARE_MAX_UPLOAD_MB", "500")) * 1024 * 1024
)

app.config["JSON_AS_ASCII"] = False

try:
    app.json.ensure_ascii = False

except Exception:
    pass


_origins = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "*").split(",")
    if o.strip()
]

_local_dev_origin = re.compile(r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$")
CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                *_origins,
                "https://mindcare-flame.vercel.app",
                _local_dev_origin,
            ]
        }
    },
    allow_headers=["Authorization", "Content-Type", "X-MindCare-Consent", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)

UPLOAD_FOLDER = inference.UPLOAD_DIR

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

REGISTRY = inference.get_registry()
TRIAGE = inference.get_orchestrator()

PERSIST_WEBCAM_FRAMES = (
    os.environ.get("MINDCARE_PERSIST_WEBCAM_FRAMES", "1") == "1"
)

# G6 — data retention.
# dev: keep every upload (debugging)
# consent: keep ONLY if the client sent consent
# off: delete each upload right after analysis.

RETENTION = os.environ.get("MINDCARE_RETENTION", "dev").lower()

banner_fields = {
    "uploads_dir": UPLOAD_FOLDER,
    "registered_assets": len(REGISTRY.list()),
    "auto_cleanup": "DISABLED — no file is ever deleted"
}

inference.banner("UPLOAD PERSISTENCE ACTIVE", **banner_fields)

try:

    if os.environ.get("MINDCARE_SCAN_UPLOADS", "0") == "1":
      REGISTRY.scan()

except Exception as exc:
    logger.warning("Initial uploads scan failed: %s", exc)


MODEL_ERROR = None
TEXT_MODEL_INFO = None

try:
    TEXT_MODEL_INFO = inference.warm_up()
    logger.info("Six-class text emotion model ready.")

except Exception as exc:
    MODEL_ERROR = str(exc)
    logger.error("Text model failed to load: %s", exc)


def _warmup_multimodal_models() -> None:
    """Preload vision, Urdu ASR, fusion, text-embedder, and audio-emotion weights into module singletons."""
    import numpy as np

    def _warm_audio_emotion():
        if hasattr(inference, "_ser") and hasattr(inference._ser, "_load"):
            inference._ser._load()
        try:
            from modules.audio_emotion import predict_waveform
            predict_waveform(np.zeros(16000, dtype="float32"), 16000, language="urdu")
        except Exception:
            pass

    tasks = (
        ("vision", lambda: inference.get_vision().detector.detect(np.zeros((64, 64, 3), "uint8"))),
        ("urdu-asr", lambda: inference.get_asr().available()),
        ("fusion", lambda: inference.get_fusion().load()),
        ("text-embedder", lambda: inference._embedder.encode(["warmup"])),
        ("audio-emotion", _warm_audio_emotion),
    )
    for _label, _fn in tasks:
        try:
            _fn()
            logger.info("Warm-up of %s complete.", _label)
        except Exception as exc:
            logger.warning("Warm-up of %s failed: %s", _label, exc)


_should_warmup = os.environ.get("MINDCARE_WARMUP_MULTIMODAL", "1") == "1"
_is_reloader_worker = (
    os.environ.get("FLASK_DEBUG", "0") != "1"
    or os.environ.get("WERKZEUG_RUN_MAIN") == "true"
)
if _should_warmup and _is_reloader_worker:
    import threading
    threading.Thread(
        target=_warmup_multimodal_models,
        name="mindcare-model-warmup",
        daemon=True,
    ).start()


_rag_pipeline = None


def get_rag_pipeline():
    global _rag_pipeline

    if _rag_pipeline is None:

        try:
            from modules.rag.pipeline import RAGPipeline

        except ImportError:
            from modules.rag.rag import RAGPipeline

        _rag_pipeline = RAGPipeline()
        indexed_chunks = _rag_pipeline.store.size()
        if indexed_chunks:
            logger.info(
                "Clinical RAG index loaded: %d chunks from %s",
                indexed_chunks,
                _rag_pipeline.store.store_dir,
            )
        else:
            logger.warning(
                "Clinical RAG index is empty at %s; grounded answers require indexed documents.",
                _rag_pipeline.store.store_dir,
            )

    return _rag_pipeline


# ── Helpers & Clinical Scoring Optimization ───────────────────────────────────

EMOTION_STYLE = {
    "normal": {"icon": "😐", "color": "#64748B"},
    "happy": {"icon": "😊", "color": "#22C55E"},
    "sad": {"icon": "😢", "color": "#3B82F6"},
    "angry": {"icon": "😠", "color": "#EF4444"},
    "frustrated": {"icon": "😤", "color": "#F97316"},
    "anxious": {"icon": "😰", "color": "#A78BFA"},
}


def calculate_clinical_indicators(
    text_probs=None,
    image_probs=None,
    audio_probs=None,
    au_result=None,
    pose_features=None,
):
    """
    Turns model probabilities and face measurements into descriptive behavior indicators.
    These numbers are screening observations, not diagnoses or clinical risk scores.

    When au_result is provided and available, AU activity (AU04, AU06, AU07,
    AU12, AU15) is fused into the indicator computation alongside emotion
    probabilities. When AU is unavailable, the function falls back to the
    probability-only heuristic so existing callers do not break.
    """

    indicators = {
        "affective_flatness": 0.0,
        "psychomotor_retardation": 0.0,
        "cognitive_distortion_rate": 0.0,
        "anxiety_hyperarousal": 0.0,
    }

    au_avail = bool(au_result and au_result.get("available"))
    calibrated = bool(au_result and au_result.get("calibrated"))
    aus = (au_result or {}).get("aus") or {}
    geometric = (au_result or {}).get("geometric_proxies") or {}

    def _get_au(name):
        if au_avail and calibrated:
            v = aus.get(name)
            if v is not None:
                return float(v)
        if geometric:
            v = geometric.get(name)
            if v is not None:
                return float(v)
        return None

    au04 = _get_au("AU04")
    au06 = _get_au("AU06")
    au07 = _get_au("AU07")
    au12 = _get_au("AU12")
    au15 = _get_au("AU15")

    if image_probs and isinstance(image_probs, dict):

        normal_val = float(image_probs.get("normal", 0.0))
        sad_val = float(image_probs.get("sad", 0.0))

        flat_components = [normal_val]
        if au12 is not None and au06 is not None:
            flat_components.append(1.0 - max(au12, au06))
        indicators["affective_flatness"] = round(
            float(sum(flat_components) / len(flat_components)), 2
        )

        retard = sad_val * 0.4
        if au04 is not None or au15 is not None:
            au_vals = [v for v in (au04, au15) if v is not None]
            retard += float(sum(au_vals) / len(au_vals)) * 0.3
        if pose_features and isinstance(pose_features, dict):
            pitch = pose_features.get("pitch")
            if isinstance(pitch, (int, float)) and float(pitch) > 15:
                retard += min(0.2, (float(pitch) - 15.0) / 30.0 * 0.2)
        indicators["psychomotor_retardation"] += round(min(0.9, retard), 2)

        if au04 is not None or au07 is not None:
            au_vals = [v for v in (au04, au07) if v is not None]
            tension = float(sum(au_vals) / len(au_vals))
            indicators["anxiety_hyperarousal"] = round(
                max(indicators["anxiety_hyperarousal"], tension * 0.6), 2
            )

    if audio_probs and isinstance(audio_probs, dict):
        sad_val = float(audio_probs.get("sad", 0.0))
        anx_val = float(audio_probs.get("anxious", 0.0))
        frust_val = float(audio_probs.get("frustrated", 0.0))
        indicators["psychomotor_retardation"] += round(sad_val * 0.6, 2)
        indicators["anxiety_hyperarousal"] += round((anx_val + frust_val) * 0.5, 2)

    if text_probs and isinstance(text_probs, dict):
        sad_val = float(text_probs.get("sad", 0.0))
        anx_val = float(text_probs.get("anxious", 0.0))
        indicators["cognitive_distortion_rate"] = round(sad_val, 2)
        indicators["anxiety_hyperarousal"] = round(
            max(indicators["anxiety_hyperarousal"], anx_val), 2
        )

    for key in indicators:
        indicators[key] = min(1.0, max(0.0, round(indicators[key], 2)))

    return indicators

# def calculate_clinical_indicators(
#     text_probs=None,
#     image_probs=None,
#     audio_probs=None
# ):
#     """
#     Translates raw distribution probabilities into DSM-5 clinical indicators
#     without introducing third-party dependencies or altering pre-trained weights.
#     """

#     indicators = {
#         "affective_flatness": 0.0,
#         "psychomotor_retardation": 0.0,
#         "cognitive_distortion_rate": 0.0,
#         "anxiety_hyperarousal": 0.0
#     }

#     # 1. Map Visual Markers (Image probabilities)

#     if image_probs and isinstance(image_probs, dict):

#         normal_val = float(image_probs.get("normal", 0.0))
#         sad_val = float(image_probs.get("sad", 0.0))

#         # High confidence baseline expression signifies standard flattening features
#         indicators["affective_flatness"] = round(normal_val, 2)

#         indicators["psychomotor_retardation"] += round(
#             sad_val * 0.4,
#             2
#         )

#     # 2. Map Vocal Acoustic Markers (Audio probabilities)

#     if audio_probs and isinstance(audio_probs, dict):

#         sad_val = float(audio_probs.get("sad", 0.0))
def format_result(trace: dict) -> dict:
    """Adds friendly labels and next-step guidance to one text-model result.
    The original model fields are kept so existing API responses stay compatible.
    """
    emo = trace["selected_emotion"]

    style = EMOTION_STYLE.get(
        emo,
        {"icon": "🙂", "color": "#94A3B8"}
    )

    out = dict(trace)

    out.update({
        "emotion": emo,
        "confidence": trace["emotion_confidence"],
        "icon": style["icon"],
        "color": style["color"],
        "urgent": bool(trace["safety_notice"]),
        "model_used": trace.get("model_used", "six-class multilingual emotion model")
    })

    out["recommendations"] = recommendations_for(out)

    return out


def _consented() -> bool:

    v = (
        request.headers.get("X-MindCare-Consent")
        or request.form.get("consent")
        or ""
    )

    return str(v).lower() in ("1", "true", "yes")


def _finalize_retention(rec) -> bool:
    """Apply the retention policy after analysis. Returns True if the file was kept."""

    if rec is None:
        return False

    if RETENTION == "off" or (
        RETENTION == "consent" and not _consented()
    ):

        REGISTRY.remove(
            rec["asset_id"],
            delete_file=True
        )

        return False

    return True


def error_response(msg, code=400):

    return jsonify({
        "error": msg,
        "status": "error"
    }), code


def require_json(f):

    @wraps(f)
    def decorated(*args, **kwargs):

        if not request.is_json:
            return error_response(
                "Content-Type must be application/json"
            )

        return f(*args, **kwargs)

    return decorated


def require_model(f):

    @wraps(f)
    def decorated(*args, **kwargs):

        if MODEL_ERROR:
            return error_response(
                f"Text model is not loaded: {MODEL_ERROR}",
                503
            )

        return f(*args, **kwargs)

    return decorated


def unavailable(label):

    return error_response(
        f"The '{label}' module is not installed on this server.",
        503
    )


def _first_file(*keys):

    for k in keys:

        f = request.files.get(k)

        if f is not None and f.filename not in (None, ""):
            return k, f

    return None, None


def _persist(kind, keys, subdir=""):
    """
    Persist the multipart file under the first matching key.
    Returns (record, abs_path, None) or an error tuple.
    """

    key, f = _first_file(*keys)

    if f is None:
        return (
            None,
            None,
            error_response(
                f'No {kind} file found in multipart keys {list(keys)}.'
            )
        )

    if not os.path.splitext(f.filename)[1]:
        # Browser blobs arrive without an extension.
        f.filename = {
            "image": "frame.jpg",
            "video": "clip.webm",
            "audio": "clip.webm"
        }[kind]

    try:
        rec = inference.save_upload(
            f,
            kind,
            source="api",
            subdir=subdir,
            route=request.path
        )

    except ValueError as exc:
        return None, None, error_response(str(exc), 415)

    return rec, REGISTRY.abs_path(rec), None


def _guard(fn):
    """Maps module errors to clean JSON responses (never an HTML 500)."""

    @wraps(fn)
    def wrapper(*a, **kw):

        try:
            return fn(*a, **kw)

        except (
            inference.VisionError,
            inference.AudioError
        ) as exc:

            return error_response(str(exc), 422)

        except ImportError as exc:

            return error_response(
                f"A required library is missing on the server: {exc}",
                503
            )

        except Exception as exc:

            traceback.print_exc()

            return error_response(
                f"{type(exc).__name__}: {exc}",
                500
            )

    return wrapper


@app.before_request
def _start_timer():

    g.start = time.perf_counter()


@app.after_request
def _add_timing(response):

    if hasattr(g, "start"):

        response.headers["X-Response-Time-Ms"] = str(
            round(
                (time.perf_counter() - g.start) * 1000,
                2
            )
        )

    return response


@app.errorhandler(413)
def _too_large(_e):

    return error_response(
        f"Upload too large (limit {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB).",
        413
    )


@app.errorhandler(404)
def _nf(_e):

    return error_response(
        "Route not found.",
        404
    )


@app.errorhandler(405)
def _mna(_e):

    return error_response(
        "Method not allowed.",
        405
    )


# ── Core ──────────────────────────────────────────────────────────────────────

def _modules():

    return {
        "scrapers": bool(_scrapers),
        "legacy_smart_room": bool(_smart_room),
        "chat_agent": bool(_chat),
        "image_video_audio": True
    }


@app.route("/", methods=["GET"])
def root():

    return jsonify({
        "name": "MindCare API v8 (persistent uploads · vision ensemble · Urdu speech · clinical analytics)",
        "status": "healthy" if not MODEL_ERROR else "degraded",
        "optional_modules": _modules()
    })


@app.route("/api/health", methods=["GET"])
def health():

    info = {
        "status": "healthy" if not MODEL_ERROR else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": MODEL_ERROR is None,
        "model_error": MODEL_ERROR
    }

    if MODEL_ERROR is None:

        st = inference.load_artifacts()

        info.update({
            "emotions": st["emotions"],
            "disorders": st["disorders"],
            "trained_disorders": st["trained_disorders"],
            "untrained_disorders": st["untrained_disorders"],
            "artefact_dir": st["folder"]
        })

    info["optional_modules"] = _modules()
    info["retention"] = RETENTION

    try:
        info["multimodal"] = inference.status()

    except Exception as exc:
        info["multimodal"] = {"error": str(exc)}

    return jsonify(info), (
        200 if MODEL_ERROR is None else 503
    )


# ── Text ──────────────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
@require_json
@require_model
def predict():

    try:
        text = validate_predict(
            request.get_json(silent=True)
        )

    except ValidationError as exc:
        return error_response(str(exc), 400)

    try:
        pipeline_res = TRIAGE.analyze_text(text, predict_fn=predict_pipeline)

        formatted = format_result(pipeline_res)

        # Inject structural metrics for dashboard reporting
        formatted["clinical_indicators"] = calculate_clinical_indicators(
            text_probs=pipeline_res.get("emotion_probabilities")
        )

        formatted["clinical_triage_level"] = (
            "ROUTINE_MONITORING"
            if not formatted["urgent"]
            else "CRISIS_TREATMENT_REQUISITION"
        )

        return jsonify({
            "status": "success",
            "result": formatted
        })

    except ValueError as exc:
        return error_response(str(exc), 422)

    except Exception as exc:
        traceback.print_exc()
        return error_response(str(exc), 500)


@app.route("/api/predict/batch", methods=["POST"])
@require_json
@require_model
def predict_batch_route():

    texts = (
        request.get_json(silent=True) or {}
    ).get("texts", [])

    if not isinstance(texts, list) or not texts:
        return error_response(
            '"texts" must be a non-empty list.'
        )

    if len(texts) > 64:
        return error_response(
            "Batch size limit is 64."
        )

    try:
        raw_batch_results = TRIAGE.predict_text_batch([
            str(t) for t in texts
        ], predict_fn=predict_batch)

        results = []

        for r in raw_batch_results:

            fmt = format_result(r)

            fmt["clinical_indicators"] = calculate_clinical_indicators(
                text_probs=r.get("emotion_probabilities")
            )

            results.append(fmt)

        return jsonify({
            "status": "success",
            "count": len(results),
            "results": results
        })

    except ValueError as exc:
        return error_response(str(exc), 422)

    except Exception as exc:
        traceback.print_exc()
        return error_response(str(exc), 500)


@app.route("/api/explain", methods=["POST"])
@require_json
@require_model
def explain():

    text = (
        (request.get_json(silent=True) or {}).get("text") or ""
    ).strip()

    if not text:
        return error_response('"text" is required.')

    try:
        r = TRIAGE.analyze_text(text, predict_fn=predict_pipeline)

        formatted_res = format_result(r)

        formatted_res["clinical_indicators"] = calculate_clinical_indicators(
            text_probs=r.get("emotion_probabilities")
        )

    except ValueError as exc:
        return error_response(str(exc), 422)

    lines = [
        f'Clean text : "{r["clean_text"]}"',
        f'Tokens     : {r["clean_tokens"][:30]}',
        f'Token ids  : {r["token_ids"][:30]}',
        f'Emotion    : {r["emotion"].upper()} ({formatted_res["confidence"]:.1%})'
    ]

    lines += [
        f'  {k:<12} {v:.1%}'
        for k, v in r["emotion_probabilities"].items()
    ]

    lines.append(
        "Clinical-pattern probabilities (independent):"
    )

    lines += [
        f'  {k:<18} {"not trained" if k in r["untrained_disorders"] else format(v, ".1%")}'
        for k, v in r["disorder_probabilities"].items()
    ]

    if not r.get("language_supported", True):
        lines.append(
            f'NOTE: {r.get("script_note")}'
        )

    return jsonify({
        "status": "success",
        "explanation": "\n".join(lines),
        "result": formatted_res
    })


@app.route("/api/assessment", methods=["POST"])
@require_json
def score_assessment():

    data = request.get_json(silent=True) or {}
    student_id = data.get("student_id")

    atype = str(data.get("type", "")).upper()
    responses = data.get("responses", [])

    if atype not in ("PHQ9", "GAD7", "PSS"):
        return error_response(
            '"type" must be "PHQ9", "GAD7", or "PSS".'
        )

    expected = {"PHQ9": 9, "GAD7": 7, "PSS": 10}[atype]
    max_item_score = 4 if atype == "PSS" else 3

    if not isinstance(responses, list) or len(responses) != expected:
        return error_response(
            f"{atype} requires {expected} responses (0–{max_item_score})."
        )

    if not all(
        isinstance(r, int)
        and not isinstance(r, bool)
        and 0 <= r <= max_item_score
        for r in responses
    ):
        return error_response(
            f"All responses must be integers 0–{max_item_score}."
        )

    raw_total = sum(responses)
    total = (
        sum(4 - responses[index] if index in (3, 4, 6, 7) else score
            for index, score in enumerate(responses))
        if atype == "PSS"
        else raw_total
    )

    if atype == "PHQ9":

        severity, level = (
            ("Minimal", 0)
            if total <= 4
            else ("Mild", 1)
            if total <= 9
            else ("Moderate", 2)
            if total <= 14
            else ("Moderately Severe", 3)
            if total <= 19
            else ("Severe", 4)
        )

        max_s = 27

    elif atype == "GAD7":

        severity, level = (
            ("Minimal", 0)
            if total <= 4
            else ("Mild", 1)
            if total <= 9
            else ("Moderate", 2)
            if total <= 14
            else ("Severe", 3)
        )

        max_s = 21

    else:
        severity, level = (
            ("Low perceived stress", 0)
            if total <= 13
            else ("Moderate perceived stress", 1)
            if total <= 26
            else ("High perceived stress", 2)
        )
        max_s = 40

    response = {
        "status": "success",
        "type": atype,
        "total_score": total,
        "severity": severity,
        "severity_level": level,
        "max_score": max_s,
        "percentage": round(total / max_s * 100, 1),
        "recommend_referral": level >= 2
    }
    if atype == "PSS":
        response["raw_total_score"] = raw_total
    if student_id is not None:
        try:
            student_id = _portal_int(student_id, "student_id")
        except ValueError as exc:
            return error_response(str(exc), 400)
        with portal_db.get_connection() as connection:
            if not _portal_new_user_exists(connection, student_id, "student"):
                return error_response("Student not found.", 404)
        risk_score = max(1, min(8, round(total / max_s * 7) + 1))
        portal_db.record_telemetry(
            student_id,
            risk_score,
            "assessment",
            {"type": atype, "total_score": total, "max_score": max_s},
        )
    return jsonify(response)

    # ── IMAGE ─────────────────────────────────────────────────────────────────────

@app.route("/api/image/predict", methods=["POST"])
@_guard
def image_predict():

    rec, path, err = _persist(
        "image",
        ("image", "file")
    )

    if err:
        return err

    result, recs = TRIAGE.analyze_image(path)
    result["annotated_face_b64_uri"] = _annotated_face_uri(path, result)

    # Inject multi-dimensional indicators into vision telemetry response
    result["clinical_indicators"] = calculate_clinical_indicators(
        image_probs=result.get("probabilities")
    )

    result["asset"] = {
        "asset_id": rec["asset_id"],
        "stored_as": rec["relpath"],
        "retained": _finalize_retention(rec)
    }

    REGISTRY.update(
        rec["asset_id"],
        status="analyzed",
        analysis={
            "kind": "image",
            "face_detected": result["face_detected"],
            "at": inference._utc()
        }
    )

    return jsonify({
        "status": "success",
        "result": result
    })


# ── VIDEO (batch file + live webcam frames) ───────────────────────────────────

@app.route("/api/video/predict", methods=["POST"])
@_guard
def video_predict():

    rec, path, err = _persist(
        "video",
        ("video", "file")
    )

    if err:
        return err

    audio_path = None
    arec = None

    if request.files.get("audio") and request.files["audio"].filename:

        arec, audio_path, aerr = _persist(
            "audio",
            ("audio",)
        )

        if aerr:
            return aerr

    if request.args.get("engine") == "legacy":

        if not _smart_room:
            return unavailable("smart_room")

        SmartRoomSession, SmartRoomError = _smart_room

        try:
            runner = SmartRoomSession(
                video_path=path,
                scene_change_hamming_threshold=6,
                keep_alive_interval_sec=2.0,
                keep_workspace_files=True
            )

            return jsonify(runner.run())

        except SmartRoomError as exc:
            return error_response(
                f"SmartRoom layout processing error: {exc}",
                422
            )

    asr = request.form.get("asr", "1") != "0"

    result = TRIAGE.analyze_video(
        path,
        audio_path=audio_path,
        asset_id=rec["asset_id"],
        asr=asr
    )

    # Process multi-modal subcomponent indicator tracks
    vis_prob = result.get(
        "fusion", {}
    ).get("probabilities")

    # Fallback to common fusion map if missing lower blocks
    result["clinical_indicators"] = calculate_clinical_indicators(
        image_probs=vis_prob,
        audio_probs=vis_prob
    )

    # Audio for videos without a separate audio upload is demuxed inside
    # inference.analyze_video_multimodal (modules.smart_room.extract_audio_track).
    if arec is not None:
        _finalize_retention(arec)

    result["asset"] = {
        "asset_id": rec["asset_id"],
        "stored_as": rec["relpath"],
        "retained": _finalize_retention(rec)
    }

    return jsonify({
        "status": "success",
        "result": result
    })


@app.route("/api/video/frame", methods=["POST"])
@_guard
def video_frame():

    key, f = _first_file(
        "frame",
        "image",
        "file"
    )

    if f is None:
        return error_response(
            'No frame found in multipart keys ["frame","image","file"].'
        )

    sid = str(
        request.form.get("session_id")
        or request.args.get("session_id")
        or "default_webcam"
    )[:64]

    raw = f.read()
    f.stream.seek(0)

    asset = None

    if PERSIST_WEBCAM_FRAMES:

        if not os.path.splitext(f.filename)[1]:
            f.filename = "frame.jpg"

        asset = inference.save_upload(
            f,
            "image",
            source="webcam",
            subdir="webcam_frames",
            route=request.path
        )

    frame = inference.decode_image_bytes(raw)

    result = TRIAGE.analyze_stream_frame(
        inference.SESSIONS.get(sid),
        frame
    )

    # Handle real-time rolling tracking calculations
    result["clinical_indicators"] = calculate_clinical_indicators(
        image_probs=result.get("probabilities")
    )

    result["session_id"] = sid

    if asset:

        result["asset"] = {
            "asset_id": asset["asset_id"],
            "stored_as": asset["relpath"],
            "retained": _finalize_retention(asset)
        }

    return jsonify({
        "status": "success",
        "result": result
    })


# ── AUDIO (Urdu) ──────────────────────────────────────────────────────────────

@app.route("/api/audio/analyze", methods=["POST"])
@app.route("/api/audio/predict", methods=["POST"])
@_guard
def audio_analyze():

    rec, path, err = _persist(
        "audio",
        ("audio", "file")
    )

    if err:
        return err

    result = TRIAGE.analyze_audio(
        path,
        asset_id=rec["asset_id"],
        asr=request.form.get("asr", "1") != "0",
        include_windows=request.form.get("windows", "1") != "0"
    )

    # Process speech acoustics
    result["audio_heatmap_b64_uri"] = result.get("audio_heatmap_b64_uri") or _audio_heatmap_uri(path)
    # Merge (don't overwrite): keep the Urdu-baseline vocal indicators from analyze_audio_path and add the legacy ones.
    _legacy_ci = calculate_clinical_indicators(audio_probs=result.get("probabilities"))
    result["clinical_indicators"] = {
        **(result.get("clinical_indicators") or {}),
        **(_legacy_ci if isinstance(_legacy_ci, dict) else {}),
    }

    result["asset"] = {
        "asset_id": rec["asset_id"],
        "stored_as": rec["relpath"],
        "retained": _finalize_retention(rec)
    }

    return jsonify({
        "status": "success",
        "result": result
    })


# ── Upload registry ───────────────────────────────────────────────────────────

@app.route("/api/uploads", methods=["GET"])
def uploads_list():

    kind = request.args.get("kind")

    items = REGISTRY.list(
        kind if kind in inference.ALLOWED_EXTENSIONS else None
    )

    return jsonify({
        "status": "success",
        "dir": UPLOAD_FOLDER,
        "count": len(items),
        "assets": items
    })


@app.route("/api/uploads/<asset_id>", methods=["GET"])
def uploads_get(asset_id):

    rec = REGISTRY.get(asset_id)

    return (
        jsonify({
            "status": "success",
            "asset": rec
        })
        if rec
        else error_response("Unknown asset_id.", 404)
    )


@app.route("/api/uploads/<asset_id>", methods=["DELETE"])
def uploads_delete(asset_id):

    return (
        jsonify({
            "status": "success",
            "deleted": True
        })
        if REGISTRY.remove(asset_id, delete_file=True)
        else error_response("Unknown asset_id.", 404)
    )


@app.route("/api/uploads/scan", methods=["POST"])
def uploads_scan():


    
    
    added = 0
    if os.environ.get("MINDCARE_SCAN_UPLOADS", "0") == "1":
      added = REGISTRY.scan()

    return jsonify({
        "status": "success",
        "newly_registered": added,
        "total": len(REGISTRY.list())
    })


@app.route("/api/uploads/label", methods=["POST"])
@require_json
def uploads_label():

    d = request.get_json(silent=True) or {}

    emo = d.get("emotion")

    if emo is not None and str(emo).lower() not in inference.FUSION_EMOTIONS:

        return error_response(
            f'"emotion" must be one of {inference.FUSION_EMOTIONS}.'
        )

    ds = d.get("distress")

    if ds is not None:

        try:
            ds = float(ds)

        except (TypeError, ValueError):
            return error_response(
                '"distress" must be a number in [0,1].'
            )

        if not 0.0 <= ds <= 1.0:
            return error_response(
                '"distress" must be in [0,1].'
            )

    rec = REGISTRY.set_label(
        str(d.get("asset_id", "")),
        emotion=emo,
        distress=ds,
        note=d.get("note")
    )

    return (
        jsonify({
            "status": "success",
            "asset": rec
        })
        if rec
        else error_response("Unknown asset_id.", 404)
    )


# ── Social phenotyping (Urdu text now flows through the -safe path) ───────────

def _summarise(predictions):

    counts = {}

    for p in predictions:
        counts[p["emotion"]] = counts.get(
            p["emotion"],
            0
        ) + 1

    return {
        "emotion_counts": counts,
        "urgent_count": sum(
            1 for p in predictions if p["urgent"]
        )
    }


def _has_text(s):

    return bool(
        re.search(r"\w", str(s or ""))
    )


@app.route("/api/scrape/reddit", methods=["POST"])
@require_json
@require_model
def scrape_reddit():

    if not _scrapers:
        return unavailable("reddit scraper")

    data = request.get_json(silent=True) or {}

    target = str(data.get("target", "")).strip()

    limit = max(
        1,
        min(int(data.get("limit", 10) or 10), 50)
    )

    if not target:
        return error_response(
            '"target" username is required.'
        )

    try:
        posts = _scrapers[0](target, limit)

        if not posts:

            return jsonify({
                "status": "success",
                "target": target,
                "count": 0,
                "results": [],
                "message": "No text posts found."
            })

        usable = [
            p for p in posts
            if _has_text(p.get("body"))
        ]

        preds = []

        if usable:

            raw_batch = TRIAGE.predict_text_batch([
                str(p["body"]) for p in usable
            ], predict_fn=predict_batch)

            for r in raw_batch:

                fmt = format_result(r)

                fmt["clinical_indicators"] = calculate_clinical_indicators(
                    text_probs=r.get("emotion_probabilities")
                )

                preds.append(fmt)

        results = [
            {
                "source_id": p["id"],
                "text": p["body"],
                "url": p["url"],
                "created_utc": p["created_utc"],
                "score": p.get("score"),
                "prediction": pr
            }
            for p, pr in zip(usable, preds)
        ]

        return jsonify({
            "status": "success",
            "target": target,
            "count": len(results),
            "results": results,
            "summary": _summarise(preds)
        })

    except Exception as exc:

        traceback.print_exc()

        return error_response(str(exc), 500)


@app.route("/api/scrape/twitter", methods=["POST"])
@require_json
@require_model
def scrape_twitter():

    if not _scrapers:
        return unavailable("twitter scraper")

    data = request.get_json(silent=True) or {}

    target = str(
        data.get("target", "")
    ).strip().lstrip("@")

    limit = max(
        1,
        min(int(data.get("limit", 10) or 10), 50)
    )

    if not target:
        return error_response(
            '"target" username is required.'
        )

    try:
        tweets = _scrapers[1](target, limit)

        if not tweets:

            return jsonify({
                "status": "success",
                "target": target,
                "count": 0,
                "results": [],
                "message": "No tweets found."
            })

        usable = [
            t for t in tweets
            if _has_text(t.get("body"))
        ]

        preds = []

        if usable:

            raw_batch = TRIAGE.predict_text_batch([
                str(t["body"]) for t in usable
            ], predict_fn=predict_batch)

            for r in raw_batch:

                fmt = format_result(r)

                fmt["clinical_indicators"] = calculate_clinical_indicators(
                    text_probs=r.get("emotion_probabilities")
                )

                preds.append(fmt)

        results = [
            {
                "source_id": t["id"],
                "text": t["body"],
                "url": t["url"],
                "created_utc": t["created_utc"],
                "prediction": pr
            }
            for t, pr in zip(usable, preds)
        ]

        return jsonify({
            "status": "success",
            "target": target,
            "count": len(results),
            "results": results,
            "summary": _summarise(preds)
        })

    except Exception as exc:

        traceback.print_exc()

        return error_response(str(exc), 500)


# ── Companion chat ────────────────────────────────────────────────────────────

ADVICE_RE = re.compile(
    r"\b(what should i do|what can i do|how (can|do|should) i "
    r"(feel better|cope|manage|deal|handle|fix)|"
    r"any (advice|tips|suggestions)|give me (advice|tips)|help me|suggest)\b",
    re.I
)
COUNSELLOR_REQUEST_RE = re.compile(
    r"\b(counsell?or|therapist|connect me|talk to someone|book a session|appointment)\b",
    re.I,
)


FALLBACK_REPLIES = {
    "normal": "Thanks for sharing. I'm here to listen — what's on your mind today?",
    "happy": "That's lovely to hear! What's been going well for you?",
    "sad": "I'm sorry you're feeling this way, and thank you for telling me. You don't have to carry it alone. What has been weighing on you the most?",
    "angry": "That sounds really frustrating, and it makes sense to feel upset. Do you want to tell me what happened?",
    "frustrated": "That sounds exhausting. Feeling stuck is hard. What part of it feels most difficult right now?",
    "anxious": "That sounds stressful, and I'm glad you said it out loud. Let's take it one step at a time — what is worrying you most right now?"
}


def companion_fallback(analysis):

    if analysis is None:

        return {
            "reply": "I'm here and listening. Tell me a bit more about how you're feeling.",
            "recommendations": None
        }

    if analysis["urgent"]:

        reply = (
            "I'm really glad you told me, and I'm concerned about your safety. "
            "You matter, and you don't have to face this alone — "
            "please look at the support options below."
        )

    elif not analysis.get("language_supported", True):

        reply = (
            "Thank you for sharing that with me. "
            "I'm here and listening — tell me more about how you're feeling."
        )

    else:

        reply = FALLBACK_REPLIES.get(
            analysis["emotion"],
            FALLBACK_REPLIES["normal"]
        )

    return {
        "reply": reply,
        "recommendations": (
            analysis["recommendations"]
            if analysis["urgent"]
            else None
        )
    }


@app.route("/api/chat", methods=["POST"])
@require_json
def chat():

    data = request.get_json(silent=True) or {}
    import workspace_routes as _wr
    claims = _wr._extract_user_claims()

    if data.get("patientId") is not None or data.get("mode") == "clinical_rag":
        if not claims:
            return jsonify({"error": "Sign in is required.", "status": "error"}), 401
        msg_text = str(data.get("message") or "").strip()
        patient_id = str(data.get("patientId") or "").strip()
        mode = data.get("mode")
        if mode == "clinical_rag":
            if claims.get("role") != "counsellor":
                return jsonify({"error": "Counsellor access is required for Clinical Reference Assistant.", "status": "error"}), 403
            if not msg_text:
                return jsonify({"error": "Query message is required.", "status": "error"}), 400
            try:
                rag_res = get_rag_pipeline().query(msg_text, top_k=4)
                if isinstance(rag_res, dict) and (
                    rag_res.get("sources")
                    or (
                        rag_res.get("answer")
                        and "information not found" not in str(rag_res["answer"]).lower()
                    )
                ):
                    return jsonify(rag_res)
                logger.warning("Clinical RAG returned no matching vector-store content; trying the local corpus.")
            except Exception:
                logger.exception("Clinical RAG vector retrieval failed; trying the local corpus.")

            try:
                from services.rag_engine import RAGEngine

                passages = RAGEngine().retrieve(msg_text, top_k=4)
                sources = [
                    {
                        "id": passage["id"],
                        "title": passage["title"],
                        "marker": passage["citation"]["source"],
                        "score": passage["relevance"],
                        "summary": passage["text"],
                        "clinicalAction": passage["text"],
                    }
                    for passage in passages
                ]
                answer = (
                    "\n\n".join(f"{index}. {source['summary']}" for index, source in enumerate(sources, 1))
                    if sources
                    else "No matching material was found in the local reference corpus. Try a broader search term."
                )
                return jsonify({
                    "answer": answer,
                    "sources": sources,
                    "provider": "offline-local-corpus",
                })
            except Exception:
                logger.exception("Clinical RAG local-corpus fallback failed.")
                return jsonify({
                    "error": "The local reference service is temporarily unavailable. Please try again.",
                    "answer": "The local reference service is temporarily unavailable. Please try again.",
                    "sources": [],
                }), 503

        if claims.get("role") != "patient" or claims.get("sub") != patient_id:
            return jsonify({"error": "You can only access your own support chat.", "status": "error"}), 403
        if not patient_id or not msg_text:
            return jsonify({"error": "patientId and message are required", "status": "error"}), 400

        with portal_db.get_connection() as conn:
            _wr._ensure_workspace_tables(conn)
            p_row = _wr._ensure_patient_workspace_profile(conn, claims)
            if not p_row:
                return jsonify({"error": "Patient not found", "status": "error"}), 404

            recent_rows = conn.execute(
                """
                SELECT sender, message FROM workspace_chat_messages
                WHERE patient_id = ?
                ORDER BY created_at DESC LIMIT 10
                """,
                (patient_id,),
            ).fetchall()
            recent_turns = [
                {
                    "role": "user" if row["sender"] == "patient" else "assistant",
                    "content": row["message"],
                }
                for row in reversed(recent_rows)
            ]
            now_p = _wr._now_iso()
            conn.execute(
                """
                INSERT INTO workspace_chat_messages
                    (id, patient_id, sender, message, action_type, action_label, suggested_counsellor_id, crisis_flagged, created_at)
                VALUES (?, ?, 'patient', ?, 'none', NULL, NULL, 0, ?)
                """,
                (f"chat-u-{uuid.uuid4().hex[:8]}", patient_id, msg_text, now_p),
            )
            try:
                crisis_hit = TRIAGE.check_crisis(msg_text)
            except Exception:
                logger.exception("Support chat safety check failed; using the non-crisis fallback.")
                crisis_hit = None
            is_crisis = bool(isinstance(crisis_hit, dict) and crisis_hit.get("hit"))
            counsellor_requested = bool(COUNSELLOR_REQUEST_RE.search(msg_text))
            reply_text = ""
            if is_crisis:
                reply_text = (
                    "Main aapki fikrmand hoon. Apni hifazat ko pehle rakhein — kisi bharosemand shakhs ke saath rahen aur foran local emergency ya Umang (0317-4288665) se rabta karein."
                )
            elif _chat:
                agent = _chat[0]
                rag_pipeline = None
                try:
                    rag_pipeline = get_rag_pipeline()
                except Exception:
                    logger.exception("Support chat RAG pipeline is unavailable; using local corpus fallback.")
                try:
                    set_history = getattr(agent, "set_session_history", None)
                    if callable(set_history):
                        set_history(session_id=patient_id, turns=recent_turns)
                    _res = agent.execute_turn(
                        session_id=patient_id,
                        user_message=msg_text,
                        rag_pipeline=rag_pipeline,
                    )
                    if isinstance(_res, dict) and _res.get("status") != "error" and _res.get("reply"):
                        reply_text = _res["reply"]
                    else:
                        logger.warning("Support chat agent returned no reply; using its local companion response.")
                        offline_reply = getattr(agent, "offline_reply", None)
                        if callable(offline_reply):
                            reply_text = offline_reply(msg_text, rag_pipeline=rag_pipeline)
                except Exception:
                    logger.exception("Support chat engine failed; using its local companion response.")
                    offline_reply = getattr(agent, "offline_reply", None)
                    if callable(offline_reply):
                        reply_text = offline_reply(msg_text, rag_pipeline=rag_pipeline)
            if not reply_text:
                return jsonify({
                    "error": "The support companion is temporarily unavailable. Please try again.",
                    "status": "error",
                }), 503

            now_a = _wr._now_iso()
            should_offer_booking = bool(p_row["assigned_counsellor_id"] or counsellor_requested)
            conn.execute(
                """
                INSERT INTO workspace_chat_messages
                    (id, patient_id, sender, message, action_type, action_label, suggested_counsellor_id, crisis_flagged, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"chat-a-{uuid.uuid4().hex[:8]}",
                    patient_id,
                    reply_text,
                    "book_session" if should_offer_booking else "none",
                    (
                        "Book Session with Linked Counsellor"
                        if p_row["assigned_counsellor_id"]
                        else "View Counsellor Booking Options"
                    ) if should_offer_booking else None,
                    p_row["assigned_counsellor_id"],
                    1 if is_crisis else 0,
                    now_a,
                ),
            )
            if is_crisis:
                matches = [m.get("phrase", "") for m in crisis_hit.get("matches", [])[:5]]
                crisis_counsellor_row = conn.execute(
                    "SELECT id FROM workspace_users WHERE LOWER(email) = 'mindcare@support' LIMIT 1"
                ).fetchone()
                crisis_counsellor_id = (
                    crisis_counsellor_row["id"]
                    if crisis_counsellor_row
                    else p_row["assigned_counsellor_id"]
                )
                if crisis_counsellor_id:
                    conn.execute(
                        "UPDATE workspace_users SET assigned_counsellor_id = ? WHERE id = ?",
                        (crisis_counsellor_id, patient_id),
                    )
                conn.execute(
                    """
                    INSERT INTO workspace_alerts
                        (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel,
                         similarity_score, matched_markers_json, status, created_at)
                    VALUES (?, ?, ?, NULL, 8, 'support_chat_safety_gate', 1.0, ?, 'open', ?)
                    """,
                    (
                        f"alert-{uuid.uuid4().hex[:8]}",
                        patient_id,
                        crisis_counsellor_id,
                        _json.dumps(matches),
                        now_a,
                    ),
                )
            rows = conn.execute(
                "SELECT * FROM workspace_chat_messages WHERE patient_id = ? ORDER BY created_at ASC",
                (patient_id,),
            ).fetchall()
            messages = [
                {
                    "id": c["id"],
                    "patientId": c["patient_id"],
                    "sender": c["sender"],
                    "message": c["message"],
                    "actionType": c["action_type"],
                    "actionLabel": c["action_label"],
                    "suggestedCounsellorId": c["suggested_counsellor_id"],
                    "crisisFlagged": bool(c["crisis_flagged"]),
                    "createdAt": c["created_at"],
                }
                for c in rows
            ]
            return jsonify({
                "messages": messages,
                "crisisTriggered": is_crisis,
                "crisisMatches": [m.get("phrase", "") for m in (crisis_hit.get("matches", []) if isinstance(crisis_hit, dict) else [])],
            })

    message = str(
        data.get("message", "")
    ).strip()

    session_id = str(
        data.get("session_id") or "global_companion_session"
    )

    if not message:
        return error_response(
            '"message" is required.'
        )

    if len(message) > 4000:
        return error_response(
            "Message too long (max 4,000 characters)."
        )

    analysis = None

    if not MODEL_ERROR:

        try:
            r = TRIAGE.analyze_text(message, predict_fn=predict_pipeline)

            analysis = format_result(r)

            analysis["clinical_indicators"] = calculate_clinical_indicators(
                text_probs=r.get("emotion_probabilities")
            )

        except ValueError:
            analysis = None

        except Exception:
            traceback.print_exc()

    payload = None
    citations = []
    rag = None
    try:
        rag = get_rag_pipeline()
        # Local retrieval only: citations never need (or trigger) hosted generation.
        _retrieve = getattr(rag, "retrieve", None)
        if callable(_retrieve):
            sources = _retrieve(message, top_k=3)
        else:
            rag_result = rag.query(message, top_k=3)
            sources = rag_result.get("sources") if isinstance(rag_result, dict) else None
        if isinstance(sources, list):
            citations = [
                {
                    "document_name": source.get("document_name"),
                    "chunk_id": source.get("chunk_id"),
                    "score": source.get("score"),
                    "excerpt": source.get("text", "")[:500],
                }
                for source in sources[:3]
                if isinstance(source, dict)
            ]
    except Exception as exc:
        logger.warning("Chat RAG lookup unavailable: %s", exc)

    if _chat:
        try:
            payload = _chat[0].execute_turn(
                session_id=session_id,
                user_message=message,
                rag_pipeline=rag
            )

        except Exception as exc:

            logger.warning(
                "Chat agent failed, using rule-based fallback: %s",
                exc
            )

        if not isinstance(payload, dict) or not payload.get("reply"):

            payload = companion_fallback(analysis)

            payload["agent"] = "fallback"

        else:
            payload.setdefault("agent", "gemini")

    else:

        payload = companion_fallback(analysis)

        payload["agent"] = "fallback"

    wants_advice = (
        bool(ADVICE_RE.search(message))
        or (analysis and analysis["urgent"])
    )

    if analysis and wants_advice and not payload.get("recommendations"):

        payload["recommendations"] = analysis["recommendations"]

    if analysis and analysis["urgent"]:
        payload["safety_notice"] = analysis["safety_notice"]

    # ── Stepped Care tier via crisis detection ────────────────────────────
    crisis_chat = TRIAGE.check_crisis(message)
    crisis_hit = bool(crisis_chat.get("hit")) if isinstance(crisis_chat, dict) else False
    crisis_severity = crisis_chat.get("severity") if isinstance(crisis_chat, dict) else None

    if crisis_hit and crisis_severity == "high":
        tier = "CRISIS"
    elif crisis_hit and crisis_severity == "medium":
        tier = "HIGH"
    elif analysis and analysis.get("urgent"):
        tier = "HIGH"
    elif analysis and analysis.get("emotion") in ("sad", "anxious", "frustrated", "angry"):
        tier = "MODERATE"
    else:
        tier = "LOW"

    try:
        from modules.text.urdu_sentiment import is_urdu_text
        roman_urdu = is_urdu_text(message)
    except ImportError:
        roman_urdu = False

    stepped_care = {
        "step": 0 if tier == "CRISIS" else (1 if tier == "HIGH" else (2 if tier == "MODERATE" else 3)),
        "tier": tier,
        "summary": (
            ("Abhi apni safety ko pehle rakhein. Kisi bharosemand shakhs ke saath rahen "
             "aur local emergency ya crisis support se rabta karein."
             if roman_urdu else
             "Prioritize immediate safety. Stay with someone you trust and contact local emergency or crisis support.")
            if tier == "CRISIS" else
            ("Umeed ka saath lein aur kisi qabil counsellor se mulaqaat ka intezaam karein."
             if roman_urdu else
             "Seek supportive care and arrange follow-up with a qualified counsellor or clinician.")
            if tier == "HIGH" else
            ("Chhota sa break lein aur kisi bharosemand se baat karein. Agar pareshani barqarar rahe to counsellor se check-in karein."
             if roman_urdu else
             "Take a short break and check in with someone you trust. If concerns persist, speak with a counsellor.")
            if tier == "MODERATE" else
            ("Routine supportive check-ins, aaram, aur apne support network se rabta rakhein."
             if roman_urdu else
             "Routine supportive check-ins, rest, and staying connected with your support network.")
        ),
        "actions": (
            ["Kisi bharosemand shakhs ko abhi batayein.", "Agar foran khatra ho to emergency madad lein."]
            if roman_urdu else
            ["Tell someone you trust now.", "Seek emergency help if there is immediate danger."]
        ) if tier == "CRISIS" else (
            ["Kisi qabil counsellor se rabta karein.", "Apne support network se judayein."]
            if roman_urdu else
            ["Contact a qualified counsellor.", "Connect with your support network."]
        ) if tier == "HIGH" else (
            ["Thori der araam ya breathing exercise karein.", "Apne support network se rabta karein."]
            if roman_urdu else
            ["Try a brief rest or breathing exercise.", "Connect with your support network."]
        ) if tier == "MODERATE" else [
            ("Thori der araam lein aur apne jazbaat ka journal likhein."
             if roman_urdu else
             "Take a short rest and write down how you're feeling."),
            ("Kisi bharosemand dost ya rishtedar se baat karein."
             if roman_urdu else
             "Talk to a trusted friend or family member."),
        ],
    }
    stepped_care["language"] = "Roman Urdu" if roman_urdu else "English"
    stepped_care["not_a_diagnosis"] = True
    stepped_care["crisis_hit"] = crisis_hit
    stepped_care["crisis_severity"] = crisis_severity

    # ── RAG-grounded structured guidance ─────────────────────────────────
    rag_guidance_parts = []
    if citations:
        for cit in citations:
            label = str(cit.get("document_name", "reference") or "reference")
            normalized = label.lower()
            if "phq9" in normalized:
                label = "PHQ-9"
            elif "gad7" in normalized:
                label = "GAD-7"
            elif "dsm5" in normalized:
                label = "DSM-5"
            elif "mhgap" in normalized or "who" in normalized:
                label = "WHO mhGAP"
            elif "pakistan" in normalized or "wellness" in normalized:
                label = "Pakistan Wellness"
            excerpt = (cit.get("excerpt") or "").strip()
            if excerpt:
                rag_guidance_parts.append(f"• {label}: {excerpt[:220]}")

    # ── Warm, structured, culturally aware reply ─────────────────────────
    base_reply = payload.get("reply", "") or ""
    reply_lines = [base_reply] if base_reply else []

    if tier == "CRISIS":
        reply_lines.insert(
            0,
            ("Main aapki fikrmand hoon. Apni hifazat ko pehle rakhein — kisi bharosemand shakhs ke saath rahen "
             "aur foran local emergency ya crisis support se rabta karein. "
             "I'm really concerned about your safety. Please stay with someone you trust and contact "
             "local emergency or crisis support right away.")
        )
    elif tier == "HIGH":
        reply_lines.insert(
            0,
            ("Aap jo mehsoos kar rahe hain usse nipatna mushkil ho sakta hai, lekin aap akela nahi hain. "
             "It can be hard to cope with what you're going through, but you don't have to face it alone.")
        )

    if rag_guidance_parts:
        reply_lines.append("")
        reply_lines.append(
            "Guidance from WHO mhGAP / CBT / PHQ-9 / Pakistan wellness references:"
            if not roman_urdu else
            "WHO mhGAP / CBT / PHQ-9 / Pakistan wellness hawale se rehnumayi:"
        )
        reply_lines.extend(rag_guidance_parts)

    if tier in ("MODERATE", "LOW"):
        reply_lines.append("")
        reply_lines.append(
            "Small steps can help: take a short break, try slow breathing, and check in with someone you trust. "
            "Chhota sa break lein, dheere-dheere saans lein, aur kisi bharosemand dost ya ghar walay se baat karein. "
            "If concerns persist, consider speaking with a counsellor."
        )

    payload["reply"] = "\n".join(reply_lines).strip()

    payload["citations"] = citations
    payload["stepped_care"] = stepped_care
    payload["status"] = "success"
    payload["analysis"] = analysis

    return jsonify(payload)


@app.route("/api/chat/reset", methods=["POST"])
@require_json
def chat_reset():

    session_id = (
        request.get_json(silent=True) or {}
    ).get("session_id", "global_companion_session")

    if _chat:

        try:
            _chat[1](session_id)

        except Exception:
            logger.exception("reset_session failed")

    return jsonify({
        "status": "success",
        "session_id": session_id
    })


# ── RAG ───────────────────────────────────────────────────────────────────────

@app.route("/api/rag/upload", methods=["POST"])
@app.route("/api/v1/rag/upload", methods=["POST"])
def rag_upload():

    if "file" not in request.files:
        return error_response("No file uploaded.")

    file = request.files["file"]

    if file.filename == "":
        return error_response("Empty filename provided.")

    category = (request.form.get("category") or "Medical Study").strip()

    try:
        raw = file.read()
        file.stream.seek(0)

        ext = os.path.splitext(file.filename)[1].lower()

        from werkzeug.utils import secure_filename
        import uuid
        import json

        keep = os.path.join(
            UPLOAD_FOLDER,
            "rag_documents"
        )

        os.makedirs(keep, exist_ok=True)

        stored = (
            f"{uuid.uuid4().hex[:8]}_"
            f"{secure_filename(file.filename) or 'document' + ext}"
        )

        with open(os.path.join(keep, stored), "wb") as fh:
            fh.write(raw)

        inference.banner(
            "RAG DOCUMENT HIT UPLOADS DIRECTORY",
            stored_as=f"rag_documents/{stored}",
            size_bytes=len(raw)
        )

        res = get_rag_pipeline().upload_document(
            raw,
            file.filename
        )

        if isinstance(res, dict) and res.get("status") == "success":
            doc_id = res.get("document_id")
            meta_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "vector_store",
                "chunks_metadata.json"
            )
            if not os.path.exists(meta_path):
                meta_path = os.path.join("vector_store", "chunks_metadata.json")

            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as fh:
                        chunks_metadata = json.load(fh)

                    updated = False
                    for chunk_data in chunks_metadata.values():
                        if isinstance(chunk_data, dict):
                            if (
                                (doc_id and chunk_data.get("document_id") == doc_id)
                                or chunk_data.get("document_name") == file.filename
                                or chunk_data.get("source") == file.filename
                            ):
                                chunk_data["category"] = category
                                updated = True

                    if updated:
                        with open(meta_path, "w", encoding="utf-8") as fh:
                            json.dump(chunks_metadata, fh, indent=2, ensure_ascii=False)
                except Exception as meta_exc:
                    logger.warning("Failed to persist category to chunks_metadata.json: %s", meta_exc)

        return jsonify(res)

    except ImportError:
        return unavailable("rag")

    except Exception as exc:

        traceback.print_exc()

        return error_response(str(exc), 500)


@app.route("/api/rag/documents", methods=["GET"])
@app.route("/api/v1/rag/documents", methods=["GET"])
def rag_documents():

    try:
        import json

        meta_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "vector_store",
            "chunks_metadata.json"
        )
        if not os.path.exists(meta_path):
            meta_path = os.path.join("vector_store", "chunks_metadata.json")

        chunks_metadata = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fh:
                chunks_metadata = json.load(fh)

        counts = {}
        for chunk in chunks_metadata.values():
            if isinstance(chunk, dict):
                src = chunk.get("source") or chunk.get("document_name") or chunk.get("filename") or "Unknown"
                cat = chunk.get("category") or "Medical Study"
                key = (src, cat)
                counts[key] = counts.get(key, 0) + 1

        documents = [
            {
                "source": src,
                "category": cat,
                "chunk_count": count
            }
            for (src, cat), count in counts.items()
        ]

        return jsonify({
            "status": "ok",
            "documents": documents
        })

    except Exception as exc:

        traceback.print_exc()

        return error_response(str(exc), 500)


@app.route("/api/rag/query", methods=["POST"])
@require_json
def rag_query():

    data = request.get_json(silent=True) or {}

    question = str(
        data.get("question", "")
    ).strip()

    if not question:
        return error_response(
            '"question" field is required.'
        )

    try:
        return jsonify(
            get_rag_pipeline().query(
                question,
                document_ids=data.get("document_ids")
            )
        )

    except ImportError:
        return unavailable("rag")

    except Exception as exc:

        traceback.print_exc()

        return error_response(str(exc), 500)


# ── Fusion Routing Core ───────────────────────────────────────────────────────

import collections as _collections
import hmac as _hmac
import json as _json
import threading as _threading
import uuid as _uuid


API_KEY = os.environ.get("MINDCARE_API_KEY", "")
RATE_LIMIT = os.environ.get("MINDCARE_RATE_LIMIT", "")

_access = logging.getLogger("mindcare.access")

_hits = _collections.defaultdict(
    _collections.deque
)

_hits_lock = _threading.Lock()

LATE = TRIAGE.configure_late_fusion()

_OPEN_PATHS = {
    "/api/health",
    "/api/v1/health"
}


@app.before_request
def _guard_request():

    g.request_id = (
        request.headers.get("X-Request-ID")
        or _uuid.uuid4().hex[:12]
    )

    if (
        request.method == "OPTIONS"
        or not request.path.startswith("/api/")
        or request.path in _OPEN_PATHS
    ):
        return None

    if API_KEY and not _hmac.compare_digest(
        request.headers.get("X-API-Key", ""),
        API_KEY
    ):

        return error_response(
            "Missing or invalid API key (header X-API-Key).",
            401
        )

    if RATE_LIMIT:

        try:
            limit, window = (
                int(x)
                for x in RATE_LIMIT.split("/")
            )

        except ValueError:
            return None

        ip = (
            request.headers.get("X-Forwarded-For")
            or request.remote_addr
            or "?"
        ).split(",")[0].strip()

        now = time.time()

        with _hits_lock:

            q = _hits[ip]

            while q and now - q[0] > window:
                q.popleft()

            if len(q) >= limit:

                resp = jsonify({
                    "status": "error",
                    "error": f"Rate limit exceeded ({limit} requests per {window}s)."
                })

                resp.status_code = 429

                resp.headers["Retry-After"] = str(window)

                return resp

            q.append(now)

    return None


@app.after_request
def _finish_request(resp):

    rid = getattr(
        g,
        "request_id",
        None
    )

    if rid:
        resp.headers["X-Request-ID"] = rid

    try:

        if (
            resp.mimetype == "application/json"
            and not resp.direct_passthrough
        ):

            data = resp.get_json(silent=True)

            if isinstance(data, dict) and "request_id" not in data:

                data["request_id"] = rid

                resp.set_data(
                    _json.dumps(
                        data,
                        ensure_ascii=False
                    )
                )

    except Exception:
        pass

    ms = (
        round(
            (time.perf_counter() - g.start) * 1000,
            1
        )
        if hasattr(g, "start")
        else None
    )

    _access.info(
        _json.dumps({
            "id": rid,
            "method": request.method,
            "path": request.path,
            "status": resp.status_code,
            "ms": ms
        })
    )

    return resp


# Nominal fraction of frames that are voiced in connected speech (pYIN/YIN). Raw voiced
# fraction of normal speech is ~0.3-0.5 because of pauses and unvoiced consonants, so it is
# rescaled by this constant before being used as a 0..1 reliability gate. Set to 1.0 to use
# the raw ratio.
AUDIO_NOMINAL_VOICED_RATIO = float(os.environ.get("MINDCARE_AUDIO_NOMINAL_VOICED_RATIO", "0.35"))


def _text_reliability(text) -> float:
    """min(1, tokens / 4): very short inputs carry little emotional evidence."""
    return min(1.0, len(re.findall(r"\w+", str(text or ""))) / 4.0)


def _vision_reliability(res: dict) -> float:
    """Reliability of verified face detections; unscored or poor-quality faces contribute nothing."""
    if not isinstance(res, dict) or not res.get("face_detected"):
        return 0.0
    if "frames_checked" in res:
        try:
            if int(res["frames_checked"]) <= 0:
                return 0.0
        except (TypeError, ValueError):
            return 0.0
    quality = res.get("quality")
    if isinstance(quality, dict) and quality.get("is_acceptable") is False:
        return 0.0
    confidences = []
    faces = res.get("faces")
    if isinstance(faces, list):
        for face in faces:
            if not isinstance(face, dict):
                continue
            face_quality = face.get("quality")
            if not isinstance(face_quality, dict) or face_quality.get("is_acceptable") is not True:
                continue
            confidence = face.get("detector_confidence", face.get("det_score"))
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                continue
            if math.isfinite(confidence):
                confidences.append(min(1.0, max(0.0, confidence)))
        return max(confidences) if confidences else 0.0

    confidence = res.get("face_confidence", res.get("visual_reliability"))
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, confidence)) if math.isfinite(confidence) else 0.0


def _audio_reliability(res: dict) -> float:
    """Voiced-speech ratio (rescaled, see AUDIO_NOMINAL_VOICED_RATIO). Unknown -> 1.0 (neutral)."""
    if not isinstance(res, dict):
        return 0.0
    voiced = (res.get("acoustic_features") or {}).get("f0_voiced_frac")
    if voiced is None:
        voiced = (res.get("prosody") or {}).get("voiced_fraction")
    try:
        voiced = float(voiced)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(voiced):
        return 1.0
    return min(1.0, max(0.0, voiced / max(AUDIO_NOMINAL_VOICED_RATIO, 1e-6)))


def _annotated_face_uri(image_path, res):
    """XAI: annotated landmark / region-boundary map for the primary face as a data: URI (or None)."""
    if not isinstance(res, dict) or not res.get("face_detected"):
        return None
    try:
        import cv2
        from modules.image_emotion.detector import render_annotated_face
        bgr = cv2.imread(image_path)
        if bgr is None:
            return None
        return render_annotated_face(
            bgr,
            emotion=res.get("dominant_emotion") or res.get("emotion"),
            confidence=res.get("confidence"),
        )
    except Exception as exc:
        logger.info("Annotated face overlay unavailable: %s", exc)
        return None


def _audio_heatmap_uri(audio_path):
    """XAI: mel-spectrogram + voiced-F0 + pause-marker heatmap as a data: URI (or None)."""
    try:
        from modules.audio_emotion.predictor import render_audio_heatmap
        from modules.audio_emotion.preprocessing import load_audio_from_path
        wave, sr, _ = load_audio_from_path(audio_path)
        return render_audio_heatmap(wave, sr)
    except Exception as exc:
        logger.info("Audio heatmap unavailable: %s", exc)
        return None


def generate_clinical_report(*args, **kwargs):
    """Thin wrapper: builds the clinical report, then attaches this request's XAI overlays
    (annotated_face_b64_uri / audio_heatmap_b64_uri) onto it."""
    report = _generate_clinical_report(*args, **kwargs)
    try:
        if isinstance(report, dict):
            for key in ("annotated_face_b64_uri", "audio_heatmap_b64_uri"):
                uri = g.get(key)
                if uri:
                    report[key] = uri
    except RuntimeError:      # called outside a request/app context
        pass
    return report


def _recognized_audio_transcript(audio: dict) -> str:
    """Return recognized speech text from the supported ASR response shapes."""
    for key in ("transcript", "transcription", "urdu_transcript"):
        value = audio.get(key)
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str) and value.strip():
            return value

    asr = audio.get("asr")
    if isinstance(asr, dict):
        for key in ("text", "transcript"):
            value = asr.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def _extract_audio_from_video(video_path: str) -> str | None:
    """Demux audio stream from a video container into a 16kHz mono WAV using PyAV (bundled with faster-whisper)."""
    try:
        import av
        import soundfile as sf
        import numpy as np
        container = av.open(video_path)
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            container.close()
            return None
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                chunks.append(arr.astype(np.float32))
        container.close()
        if not chunks:
            return None
        wav_arr = np.concatenate(chunks)
        if wav_arr.size < 4000:
            return None
        tmp_wav = os.path.splitext(video_path)[0] + "_extracted.wav"
        sf.write(tmp_wav, wav_arr, 16000)
        return tmp_wav
    except Exception as exc:
        logger.warning("Video audio demux skipped: %s", exc)
        return None


def _normalized_emotion_probabilities(probabilities):
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    aliases = {"anger": "angry"}
    values = {}
    for label, probability in probabilities.items():
        if not isinstance(label, str) or not label.strip():
            return None
        if isinstance(probability, bool):
            return None
        try:
            value = float(probability)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        key = label.strip().lower()
        key = aliases.get(key, key)
        values[key] = values.get(key, 0.0) + value
    total = sum(values.values())
    if total <= 0:
        return None
    return {label: value / total for label, value in values.items()}


def _baseline_face_quality_error(result):
    if result.get("face_detected") is not True:
        return "No face was detected. Please retry with a clear, front-facing neutral photo."

    faces = result.get("faces")
    quality = result.get("quality")
    if isinstance(faces, list) and faces:
        face = faces[0]
        quality = face.get("quality") if isinstance(face, dict) else None
        bbox = face.get("bbox") if isinstance(face, dict) else None
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."
        try:
            face_width, face_height = float(bbox[2]), float(bbox[3])
            if not math.isfinite(face_width) or not math.isfinite(face_height):
                raise ValueError("Invalid face bounds.")
            if min(face_width, face_height) < image_emotion_config.MIN_FACE_SIZE_PX:
                return "Face quality is too low because the face is too small. Please retry with a closer, clearer photo."
        except (TypeError, ValueError):
            return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."
        if not isinstance(quality, dict):
            return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."
        detector_confidence = face.get(
            "detector_confidence", face.get("det_score")
        )
        if detector_confidence is not None:
            try:
                detector_confidence = float(detector_confidence)
                if (
                    not math.isfinite(detector_confidence)
                    or detector_confidence
                    < image_emotion_config.FACE_DETECTOR_CONFIDENCE_THRESHOLD
                ):
                    return "Face quality is too low because face detection confidence is insufficient. Please retry with a clearer photo."
            except (TypeError, ValueError):
                return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."
    elif not isinstance(quality, dict):
        return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."

    if isinstance(quality, dict):
        if quality.get("is_acceptable") is False:
            return "Face quality is too low for baseline enrollment. Please retry with a clearer, well-lit photo."
        if quality.get("blurred") is True or quality.get("interpolated") is True:
            return "Face quality is too low for baseline enrollment. Please retry with a clearer, well-lit photo."
        brightness = quality.get("brightness")
        if brightness is not None:
            try:
                brightness = float(brightness)
            except (TypeError, ValueError):
                return "Face quality could not be verified. Please retry with a clear, front-facing neutral photo."
            if not math.isfinite(brightness) or not (
                image_emotion_config.MIN_BRIGHTNESS / 255.0
                <= brightness
                <= image_emotion_config.MAX_BRIGHTNESS / 255.0
            ):
                return "Face quality is too low because the image is poorly lit. Please retry with a clearer, well-lit photo."
    return None


def _compare_to_neutral_baseline(result, baseline):
    current_probabilities = _normalized_emotion_probabilities(
        result.get("probabilities")
    )
    baseline_probabilities = _normalized_emotion_probabilities(
        baseline.get("emotion_probabilities")
    )
    if not current_probabilities or not baseline_probabilities:
        return None

    current_label = result.get("emotion") or result.get("dominant_emotion")
    if not isinstance(current_label, str) or not current_label.strip():
        current_label = max(current_probabilities, key=current_probabilities.get)
    current_label = current_label.strip().lower()
    current_label = {"anger": "angry"}.get(current_label, current_label)
    emotions = sorted(set(current_probabilities) | set(baseline_probabilities))
    deltas = {
        emotion: round(
            current_probabilities.get(emotion, 0.0)
            - baseline_probabilities.get(emotion, 0.0),
            4,
        )
        for emotion in emotions
    }
    if current_label == "neutral":
        summary = (
            "The dominant facial-expression label remains neutral; probability "
            "deltas show changes from the neutral enrollment baseline."
        )
    else:
        summary = (
            "Compared with the initial neutral baseline, the current dominant "
            f"facial-expression label is {current_label}; its probability changed "
            f"by {deltas.get(current_label, 0.0):+.2f} and neutral changed by "
            f"{deltas.get('neutral', 0.0):+.2f}."
        )
    return {
        "baseline_label": baseline["label"],
        "baseline_enrolled_at": baseline["enrolled_at"],
        "baseline_probabilities": baseline_probabilities,
        "current_label": current_label,
        "current_probabilities": current_probabilities,
        "probability_deltas": deltas,
        "summary": summary,
        "not_a_diagnosis": True,
    }


@app.route("/api/baseline/status", methods=["GET"])
@_guard
def baseline_status():
    raw_student_id = request.args.get("student_id")
    if raw_student_id in (None, ""):
        return error_response("student_id is required.", 400)
    try:
        student_id = _portal_int(raw_student_id, "student_id")
    except ValueError as exc:
        return error_response(str(exc), 400)
    baseline = portal_db.get_student_neutral_baseline(student_id)
    return jsonify({"has_baseline": baseline is not None, "baseline": baseline}), 200


@app.route("/api/baseline/enroll", methods=["POST"])
@_guard
def enroll_neutral_baseline():
    body = request.get_json(silent=True) or {} if request.is_json else {}
    raw_student_id = body.get("student_id") if request.is_json else request.form.get("student_id")
    raw_user_id = body.get("user_id") if request.is_json else request.form.get("user_id")
    student_id = None
    student_baseline = raw_student_id not in (None, "")
    try:
        if student_baseline:
            student_id = _portal_int(raw_student_id, "student_id")
        else:
            user_id = _portal_int(raw_user_id, "user_id")
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        if student_baseline:
            student_name = f"Student {student_id}"
            connection.execute(
                """
                INSERT OR IGNORE INTO users (id, role, name, email)
                VALUES (?, 'student', ?, ?)
                """,
                (student_id, student_name, f"{student_id}@mindcare.local"),
            )
            exists = connection.execute(
                "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
                (student_id,),
            ).fetchone()
            if not exists:
                return error_response("Student not found.", 404)
        elif not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)

    record, path, err = _persist("image", ("image", "file"))
    if err:
        return err
    if student_baseline:
        from modules.image_emotion.predictor import predict as predict_visual

        result = predict_visual(path)
    else:
        result, _faces = TRIAGE.analyze_image(path)

    quality_error = _baseline_face_quality_error(result)
    if quality_error:
        _finalize_retention(record)
        return error_response(quality_error, 422)

    probabilities = _normalized_emotion_probabilities(result.get("probabilities"))
    if not probabilities:
        _finalize_retention(record)
        return error_response(
            "A reliable facial-expression prediction was unavailable. Please retry with a clear neutral photo.",
            422,
        )
    neutral_confidence = probabilities.get("neutral", 0.0)
    threshold = image_emotion_config.NEUTRAL_BASELINE_MIN_CONFIDENCE
    top_prob = max(probabilities.values()) if probabilities else 0.0
    label = result.get("emotion") or result.get("dominant_emotion")
    is_neutral_label = isinstance(label, str) and label.strip().lower() == "neutral"
    is_near_neutral = neutral_confidence >= threshold and (top_prob - neutral_confidence) <= 0.10
    if not is_neutral_label and not is_near_neutral:
        _finalize_retention(record)
        return error_response(
            "Please retry with a neutral-expression photo for baseline enrollment.",
            422,
        )

    if neutral_confidence < threshold:
        _finalize_retention(record)
        return error_response(
            "The neutral-expression confidence is below "
            f"{threshold:.2f}. Please retry with a clearer neutral photo.",
            422,
        )

    if student_baseline:
        reliability = result.get("visual_reliability")
        try:
            reliability = float(reliability)
            if not math.isfinite(reliability) or reliability <= 0.0:
                _finalize_retention(record)
                return error_response(
                    "Face quality is too low for baseline enrollment. Please retry with a clearer photo.",
                    422,
                )
        except (TypeError, ValueError):
            _finalize_retention(record)
            return error_response(
                "Face quality could not be verified. Please retry with a clearer neutral photo.",
                422,
            )
        baseline = portal_db.save_student_neutral_baseline(student_id, probabilities)
    else:
        baseline = portal_db.save_neutral_baseline(user_id, probabilities)
    _finalize_retention(record)
    return jsonify({"status": "success", "baseline": baseline}), 201


@app.route("/api/v1/portal/mood-checkin", methods=["POST"])
@_guard
def portal_mood_checkin():
    if not _consented():
        return error_response("Explicit consent is required before submitting a photo.", 400)
    raw_student_id = request.form.get("student_id")
    if raw_student_id is not None and str(raw_student_id).strip() != "":
        try:
            student_id = _portal_int(raw_student_id, "student_id")
        except ValueError as exc:
            return error_response(str(exc), 400)
        with portal_db.get_connection() as connection:
            student = connection.execute(
                "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
                (student_id,),
            ).fetchone()
    else:
        import workspace_routes as _wr
        claims = _wr._extract_user_claims()
        if not claims or claims.get("role") != "patient":
            return error_response("Student sign-in is required.", 401)
        with portal_db.get_connection() as connection:
            _wr._ensure_workspace_tables(connection)
            ws_row = connection.execute(
                "SELECT * FROM workspace_users WHERE id = ? AND role = 'patient'",
                (claims["sub"],),
            ).fetchone()
            student_id = _wr._ensure_portal_student_row(connection, ws_row) if ws_row else None
            student = (
                connection.execute(
                    "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
                    (student_id,),
                ).fetchone()
                if student_id is not None else None
            )
    if student is None:
        return error_response("Student not found.", 404)

    record, path, err = _persist("image", ("image", "file"))
    if err:
        return err

    try:
        from modules.image_emotion.predictor import predict as predict_visual

        result = predict_visual(path)
        quality_error = _baseline_face_quality_error(result)
        if quality_error:
            return error_response(
                "Mood check-in could not verify an acceptable face: " + quality_error,
                422,
            )
        probabilities = _normalized_emotion_probabilities(result.get("probabilities"))
        if not probabilities:
            return error_response(
                "A reliable facial-expression estimate was unavailable. Please retry with a clearer photo.",
                422,
            )
        try:
            visual_reliability = float(result.get("visual_reliability", 0.0))
        except (TypeError, ValueError):
            visual_reliability = 0.0
        if not math.isfinite(visual_reliability) or visual_reliability <= 0.0:
            return error_response(
                "The photo did not meet visual quality checks. Please retry with a clearer, well-lit photo.",
                422,
            )

        label = result.get("emotion") or result.get("dominant_emotion")
        if not isinstance(label, str) or not label.strip():
            label = max(probabilities, key=probabilities.get)
        baseline = portal_db.get_student_neutral_baseline(student_id)
        comparison = _compare_to_neutral_baseline(result, baseline) if baseline else None
        indicators = result.get("clinical_indicators")
        indicators = indicators if isinstance(indicators, dict) else {}
        masked_affect = indicators.get("masked_affect")
        try:
            masked_affect_flag = masked_affect is not None and float(masked_affect) >= 0.6
        except (TypeError, ValueError):
            masked_affect_flag = False
        history_id = portal_db.record_mood_history(
            student_id,
            "login_checkin",
            label,
            probabilities,
            comparison,
            visual_reliability,
            masked_affect_flag,
        )
        return jsonify({
            "status": "success",
            "mood_history_id": history_id,
            "dominant_emotion": label,
            "probabilities": probabilities,
            "baseline_comparison": comparison,
            "visual_reliability": visual_reliability,
            "masked_affect_flag": bool(masked_affect_flag),
            "disclaimer": inference.DIAGNOSTIC_DISCLAIMER,
            "is_diagnosis": False,
        }), 201
    finally:
        _finalize_retention(record)


@app.route("/api/analyze", methods=["POST"])
@_guard
def analyze_multimodal():
    """Analyze the text and media a person chooses to share in one request.
    Return the same structured behavioral summary whether one or several inputs are present.
    """

    body = (
        request.get_json(silent=True) or {}
        if request.is_json
        else {}
    )

    try:
        text = validate_analyze_text(
            body.get("text")
            if request.is_json
            else request.form.get("text")
        )
        transcript_context = validate_analyze_text(
            body.get("transcript")
            if request.is_json
            else request.form.get("transcript")
        )
    except ValidationError as exc:
        return error_response(str(exc), 400)
    analysis_text = " ".join(
        part for part in (text, transcript_context) if part
    )
    language_hint = (
        body.get("language_hint")
        if request.is_json
        else request.form.get("language_hint")
    )

    keystroke_metrics = body.get("keystroke_metrics")
    local_hour = body.get("local_hour")
    stroop_interference_ms = body.get("stroop_interference_ms")
    if not request.is_json:
        raw_metrics = request.form.get("keystroke_metrics")
        if raw_metrics:
            try:
                keystroke_metrics = _json.loads(raw_metrics)
            except ValueError:
                return error_response("keystroke_metrics must be valid JSON.", 400)
        local_hour = request.form.get("local_hour", local_hour)
        stroop_interference_ms = request.form.get(
            "stroop_interference_ms", stroop_interference_ms
        )
    if keystroke_metrics is not None:
        if not isinstance(keystroke_metrics, dict):
            return error_response("keystroke_metrics must be an object.", 400)
        parsed_metrics = {}
        metric_limits = {
            "wpm": (0.0, 300.0),
            "backspace_count": (0.0, 8000.0),
            "backspace_rate": (0.0, 1.0),
            "mean_pause_ms": (0.0, 60000.0),
            "pause_count": (0.0, 10000.0),
            "keystroke_count": (0.0, 50000.0),
            "cadence_load": (0.0, 1.0),
            "typing_duration_ms": (0.0, 3600000.0),
        }
        for key, value in keystroke_metrics.items():
            if key not in metric_limits:
                app.logger.warning("Ignoring unknown keystroke metric: %s", key)
                continue
            if isinstance(value, bool):
                return error_response(f"keystroke_metrics.{key} must be numeric.", 400)
            try:
                number = float(value)
            except (TypeError, ValueError):
                return error_response(f"keystroke_metrics.{key} must be numeric.", 400)
            low, high = metric_limits[key]
            if not math.isfinite(number) or not low <= number <= high:
                return error_response(
                    f"keystroke_metrics.{key} must be between {low:g} and {high:g}.",
                    400,
                )
            if key in ("backspace_count", "pause_count", "keystroke_count") and not number.is_integer():
                return error_response(f"keystroke_metrics.{key} must be an integer.", 400)
            parsed_metrics[key] = (
                int(number)
                if key in ("backspace_count", "pause_count", "keystroke_count")
                else number
            )
        keystroke_metrics = parsed_metrics
    if stroop_interference_ms not in (None, ""):
        if isinstance(stroop_interference_ms, bool):
            return error_response("stroop_interference_ms must be numeric.", 400)
        try:
            stroop_interference_ms = float(stroop_interference_ms)
        except (TypeError, ValueError):
            return error_response("stroop_interference_ms must be numeric.", 400)
        if not math.isfinite(stroop_interference_ms) or not -30000 <= stroop_interference_ms <= 30000:
            return error_response("stroop_interference_ms must be between -30000 and 30000.", 400)
    if local_hour not in (None, ""):
        if isinstance(local_hour, bool):
            return error_response("local_hour must be an integer from 0 to 23.", 400)
        try:
            parsed_hour = int(local_hour)
        except (TypeError, ValueError):
            return error_response("local_hour must be an integer from 0 to 23.", 400)
        if str(parsed_hour) != str(local_hour).strip():
            return error_response("local_hour must be an integer from 0 to 23.", 400)
        if not 0 <= parsed_hour <= 23:
            return error_response("local_hour must be an integer from 0 to 23.", 400)
        local_hour = parsed_hour

    has_audio = bool(
        request.files.get("audio")
        and request.files["audio"].filename
    )
    has_image = bool(
        request.files.get("image")
        and request.files["image"].filename
    )
    has_video = bool(
        request.files.get("video")
        and request.files["video"].filename
    ) or bool(
        request.files.get("media")
        and request.files["media"].filename
    )

    user_id = None
    student_id = None
    baseline = None
    if has_image:
        raw_student_id = body.get("student_id") if request.is_json else request.form.get("student_id")
        raw_user_id = body.get("user_id") if request.is_json else request.form.get("user_id")
        if raw_student_id not in (None, ""):
            try:
                student_id = _portal_int(raw_student_id, "student_id")
            except ValueError as exc:
                return error_response(str(exc), 400)
            with portal_db.get_connection() as connection:
                student_exists = connection.execute(
                    "SELECT 1 FROM users WHERE id = ? AND role = 'student'",
                    (student_id,),
                ).fetchone()
            if not student_exists:
                return error_response("Student not found.", 404)
            baseline = portal_db.get_student_neutral_baseline(student_id)
        elif raw_user_id not in (None, ""):
            try:
                user_id = _portal_int(raw_user_id, "user_id")
            except ValueError as exc:
                return error_response(str(exc), 400)
            with portal_db.get_connection() as connection:
                if not _portal_user_exists(connection, user_id, "user"):
                    return error_response("User not found.", 404)
            baseline = portal_db.get_neutral_baseline(user_id)

    if not (text or transcript_context or has_audio or has_image or has_video):
        return error_response(
            "Send at least one of: text, audio, image, video.",
            400
        )

    per, modal, warnings, assets, crisis = {}, {}, [], [], None
    reliabilities = {}
    rppg_data = None

    # ── TEXT ──────────────────────────────────────────────────────────────
    if analysis_text:
        crisis = TRIAGE.check_crisis(analysis_text)
        per["text"] = {"input_text": text, "context_text": analysis_text}
        if isinstance(crisis.get("trace"), dict):
            per["text"]["safety_trace"] = crisis["trace"]

        urdu_trace = None
        urdu_selected = False
        try:
            from modules.text.urdu_sentiment import analyze_urdu_sentiment, is_urdu_text
            urdu_selected = is_urdu_text(analysis_text) or language_hint in ("ur", "roman_ur")
            if urdu_selected:
                urdu_trace = analyze_urdu_sentiment(analysis_text)
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning("Urdu text model unavailable: %s", exc)
            warnings.append(f"Urdu text model unavailable: {exc}")

        trace = None
        if urdu_trace is not None:
            trace = urdu_trace
        elif MODEL_ERROR:
            warnings.append(
                "Text model is not loaded; text was only checked by the safety rules."
            )
        else:
            try:
                trace = TRIAGE.analyze_text(analysis_text, predict_fn=predict_pipeline)
            except ValueError as exc:
                warnings.append(f"Text not usable: {exc}")
                trace = None

        if trace is not None:
            per["text"].update({
                key: trace[key]
                for key in (
                    "selected_emotion",
                    "emotion_confidence",
                    "emotion_probabilities",
                    "detected_emotions",
                    "multi_label",
                    "language_supported",
                    "script_note",
                    "language",
                    "language_name",
                    "language_confidence",
                    "language_source",
                    "model_used",
                    "urdu_model_used",
                )
                if key in trace
            })
            explainability = trace.get("explainability")
            if not isinstance(explainability, dict):
                highlights = trace.get("word_highlights") or trace.get("highlights") or []
                attended_words = []
                if isinstance(highlights, list):
                    for item in highlights:
                        if not isinstance(item, dict) or not item.get("word"):
                            continue
                        try:
                            weight = float(item.get("weight", item.get("score", 0.0)))
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(weight):
                            continue
                        attended_words.append({
                            "word": str(item["word"]),
                            "weight": round(weight, 4),
                            "role": item.get("role", "amplifies" if weight >= 0 else "opposes"),
                        })
                probabilities = trace.get("emotion_probabilities")
                explainability = {
                    "attended_words": attended_words[:6],
                    "discarded_words": trace.get("discarded_words", []),
                    "confidence_trace": {
                        "raw_xlmr_probs": None,
                        "temperature": None,
                        "rule_probs": None,
                        "fusion_branch": "english_word_highlights",
                        "final_probs": probabilities if isinstance(probabilities, dict) else {},
                        "final_confidence": trace.get("emotion_confidence"),
                    },
                }
            per["text"]["explainability"] = explainability
            per["text"]["clinical_indicators"] = calculate_clinical_indicators(
                text_probs=trace.get("emotion_probabilities")
            )

            trace_probabilities = trace.get("emotion_probabilities")
            if isinstance(trace_probabilities, dict):
                modal["text"] = to_common(trace_probabilities)
                reliabilities["text"] = _text_reliability(analysis_text)

    # ── AUDIO ─────────────────────────────────────────────────────────────
    if has_audio:
        rec, path, err = _persist("audio", ("audio",))
        if err:
            return err

        audio_language = request.form.get("language") or None
        if audio_language and audio_language.strip().lower() == "ur":
            audio_language = "urdu"

        res = TRIAGE.analyze_audio(
            path,
            asset_id=rec["asset_id"],
            asr=request.form.get("asr", "1") != "0",
            include_windows=False,
            language=audio_language,
        )

        tx = _recognized_audio_transcript(res)

        per["audio"] = {
            "emotion": res.get("emotion"),
            "confidence": res.get("confidence"),
            "probabilities": res.get("probabilities"),
            "transcript": tx,
            "prosody": res.get("prosody"),
            "text_analysis": res.get("text_analysis"),
            "audio_heatmap_b64_uri": res.get("audio_heatmap_b64_uri") or _audio_heatmap_uri(path),
        }
        g.audio_heatmap_b64_uri = per["audio"]["audio_heatmap_b64_uri"]
        from modules.audio_emotion.predictor import compute_audio_clinical_indicators
        per["audio"]["clinical_indicators"] = compute_audio_clinical_indicators({
            "probabilities": res.get("probabilities"),
            "prosody_features": res.get("acoustic_features"),
        })

        modal["audio"] = to_common(res.get("probabilities"))
        reliabilities["audio"] = _audio_reliability(res)

        if tx:
            crisis = TRIAGE.check_crisis(text or "", extra_texts=[tx])
            if isinstance(per.get("text"), dict):
                per["text"]["safety_trace"] = crisis.get("trace", {})

        assets.append({
            "asset_id": rec["asset_id"],
            "kind": "audio",
            "retained": _finalize_retention(rec),
        })

    # ── IMAGE (with AU integration) ───────────────────────────────────────
    if has_image:
        rec, path, err = _persist("image", ("image",))
        if err:
            return err

        # Identity matching is intentionally disabled by default because during
        # testing many different pictures will be uploaded from the same account.
        # Any future identity verification must be gated by
        # image_emotion_config.IDENTITY_MATCH_ENABLED.
        res, _recs = TRIAGE.analyze_image(path)
        res["annotated_face_b64_uri"] = _annotated_face_uri(path, res)
        g.annotated_face_b64_uri = res["annotated_face_b64_uri"]

        # AU branch: try py-feat first, fall back to MediaPipe geometric proxies.
        _au_result = {"available": False, "reason": "not_attempted"}
        if res.get("face_detected"):
            try:
                import cv2 as _cv2
                _bgr = _cv2.imread(path)
                if _bgr is not None:
                    _au_result = _detect_au(_bgr)
            except Exception as _au_exc:
                logger.warning("AU detection failed for /api/analyze image: %s", _au_exc)
                _au_result = {"available": False, "reason": f"exception: {_au_exc}"}

        per["vision"] = {
            k: res.get(k)
            for k in (
                "face_detected",
                "num_faces",
                "emotion",
                "dominant_emotion",
                "confidence",
                "probabilities",
                "pose",
                "reason",
                "attention_regions",
                "annotated_face_b64_uri",
            )
        }
        per["vision"]["au"] = _au_result

        image_reliability = _vision_reliability(res)
        # Recompute clinical indicators with AU fused in only for verified face crops.
        per["vision"]["clinical_indicators"] = calculate_clinical_indicators(
            image_probs=res.get("probabilities") if image_reliability > 0.0 else None,
            au_result=_au_result if image_reliability > 0.0 else None,
            pose_features=res.get("pose") if image_reliability > 0.0 else None,
        )
        if baseline:
            comparison = _compare_to_neutral_baseline(res, baseline)
            if comparison:
                per["vision"]["baseline_comparison"] = comparison

        if student_id is not None and image_reliability > 0.0:
            observed_label = res.get("emotion") or res.get("dominant_emotion")
            if not isinstance(observed_label, str) or not observed_label.strip():
                observed_label = max(res.get("probabilities") or {}, key=(res.get("probabilities") or {}).get, default=None)
            session_probabilities = _normalized_emotion_probabilities(res.get("probabilities"))
            if observed_label:
                indicators = per["vision"].get("clinical_indicators")
                indicators = indicators if isinstance(indicators, dict) else {}
                masked_affect = indicators.get("masked_affect")
                try:
                    masked_affect_flag = masked_affect is not None and float(masked_affect) >= 0.6
                except (TypeError, ValueError):
                    masked_affect_flag = False
                if session_probabilities:
                    per["vision"]["mood_history_id"] = portal_db.record_mood_history(
                        student_id,
                        "session",
                        observed_label,
                        session_probabilities,
                        per["vision"].get("baseline_comparison"),
                        image_reliability,
                        masked_affect_flag,
                    )

        modal["vision"] = to_common(res.get("probabilities"))
        reliabilities["vision"] = image_reliability

        assets.append({
            "asset_id": rec["asset_id"],
            "kind": "image",
            "retained": _finalize_retention(rec),
        })

    # ── VIDEO ─────────────────────────────────────────────────────────────
    _video_diagnostics = []
    _video_agent_trace = []

    if has_video:
        vkey, vfile = _first_file("video", "media")
        if vfile is not None:
            vrec, vpath, verr = _persist("video", (vkey,))
            if verr:
                return verr

            try:
                video_result = process_video(vpath)
            except Exception as _exc:
                logger.exception("Video processing failed: %s", _exc)
                video_result = {"status": "failed", "error": str(_exc), "rppg": {"available": False}}

            rppg_data = video_result.get("rppg") if isinstance(video_result, dict) else None
            if not isinstance(rppg_data, dict):
                rppg_data = {"available": False}

            try:
                _vm_result = TRIAGE.analyze_video(
                    vpath,
                    audio_path=None,
                    asset_id=vrec["asset_id"],
                    asr=request.form.get("asr", "1") != "0",
                )
                _video_diagnostics = _vm_result.get("diagnostics", [])
                _video_agent_trace = _vm_result.get("agent_trace", [])

                _vm_vision = _vm_result.get("summary") or {}
                if isinstance(_vm_vision, dict) and _vm_vision.get("tracked_people", 0) > 0:
                    _vm_tracks = _vm_vision.get("tracks")
                    _vm_primary_id = _vm_vision.get("primary_track")
                    _vm_primary = (
                        _vm_tracks.get(str(_vm_primary_id))
                        if isinstance(_vm_tracks, dict) and _vm_primary_id is not None
                        else None
                    )
                    _vm_probs = (
                        _vm_primary.get("emotion_distribution")
                        if isinstance(_vm_primary, dict)
                        else None
                    )
                    if isinstance(_vm_probs, dict) and not per.get("vision"):
                        per["vision"] = {
                            "face_detected": True,
                            "num_faces": _vm_vision.get("tracked_people", 1),
                            "emotion": _vm_vision.get("dominant_emotion"),
                            "dominant_emotion": _vm_vision.get("dominant_emotion"),
                            "confidence": _vm_vision.get("confidence"),
                            "face_confidence": _vm_vision.get("visual_reliability"),
                            "frames_checked": _vm_vision.get("frames_checked", 0),
                            "probabilities": _vm_probs,
                            "clinical_indicators": _vm_result.get("clinical_indicators", {}),
                            "au": _vm_result.get("au", {"available": False, "reason": "video_au_not_integrated"}),
                        }
                        modal["vision"] = to_common(_vm_probs)
                        reliabilities["vision"] = _vision_reliability(per["vision"])
                        if reliabilities["vision"] <= 0.0:
                            per["vision"]["clinical_indicators"] = {}

                _vm_tx = ""
                _vm_transcript = _vm_result.get("transcript")
                if isinstance(_vm_transcript, dict):
                    _vm_tx = _vm_transcript.get("text", "")
                elif isinstance(_vm_transcript, str):
                    _vm_tx = _vm_transcript
                if _vm_tx and not per.get("audio"):
                    _vm_audio = _vm_result.get("audio_analysis") or {}
                    per["audio"] = {
                        "emotion": _vm_audio.get("emotion"),
                        "confidence": _vm_audio.get("confidence"),
                        "probabilities": _vm_audio.get("probabilities"),
                        "transcript": _vm_tx,
                        "prosody": _vm_audio.get("prosody") or _vm_result.get("prosody"),
                        "text_analysis": _vm_result.get("text_analysis"),
                    }
                    _vm_audio_probs = to_common(_vm_audio.get("probabilities"))
                    if _vm_audio_probs is not None:
                        modal["audio"] = _vm_audio_probs
                        reliabilities["audio"] = _audio_reliability(_vm_audio)

            except Exception as _vm_exc:
                logger.warning("Multimodal video triage agent failed (non-fatal): %s", _vm_exc)
                _video_diagnostics.append(f"Multimodal triage agent unavailable: {_vm_exc}")

            if isinstance(video_result, dict):
                if video_result.get("status") == "failed":
                    _video_diagnostics.append(f"Video rPPG processing failed: {video_result.get('error', 'unknown')}")
                if video_result.get("frames_processed", 0) == 0 and video_result.get("status") != "failed":
                    _video_diagnostics.append("Video too short or no processable frames")

            per["video"] = {
                "status": video_result.get("status") if isinstance(video_result, dict) else "failed",
                "duration_sec": video_result.get("duration_sec") if isinstance(video_result, dict) else None,
                "frames_processed": video_result.get("frames_processed") if isinstance(video_result, dict) else None,
                "rppg": rppg_data,
                "disclaimer": video_result.get("disclaimer") if isinstance(video_result, dict) else None,
                "diagnostics": _video_diagnostics,
                "agent_trace": _video_agent_trace,
            }

            assets.append({
                "asset_id": vrec["asset_id"],
                "kind": "video",
                "retained": _finalize_retention(vrec),
            })

    # ── Urdu spoken text fallback ─────────────────────────────────────────
    if not analysis_text and isinstance(per.get("audio"), dict):
        spoken_text = _recognized_audio_transcript(per["audio"])
        if spoken_text:
            try:
                from modules.text.urdu_sentiment import analyze_urdu_sentiment

                urdu_result = analyze_urdu_sentiment(spoken_text)
                emotion_probabilities = urdu_result.get("emotion_probabilities", {})
                if not isinstance(emotion_probabilities, dict):
                    emotion_probabilities = {}
                per["text"] = {
                    "selected_emotion": urdu_result.get("selected_emotion", "normal"),
                    "emotion_confidence": urdu_result.get("emotion_confidence", 0.5),
                    "emotion_probabilities": emotion_probabilities,
                    "probabilities": emotion_probabilities,
                    "detected_emotions": urdu_result.get("detected_emotions", []),
                    "multi_label": urdu_result.get("multi_label", False),
                    "explainability": urdu_result.get("explainability"),
                    "language": urdu_result.get("language"),
                    "language_name": urdu_result.get("language_name"),
                    "language_confidence": urdu_result.get("language_confidence"),
                    "language_source": urdu_result.get("language_source"),
                    "transcribed_from_audio": True,
                    "input_text": spoken_text,
                    "clinical_indicators": {
                        **calculate_clinical_indicators(
                            text_probs=emotion_probabilities
                        ),
                        "anhedonia_language_score": float(
                            emotion_probabilities.get("sad", 0.0)
                        ),
                        "cognitive_distortion_rate": float(
                            emotion_probabilities.get("sad", 0.0)
                        ),
                        "linguistic_worry_index": float(
                            emotion_probabilities.get("anxious", 0.0)
                        ),
                    },
                }
                modal["text"] = to_common(emotion_probabilities)
                reliabilities["text"] = _text_reliability(spoken_text)
            except Exception as exc:
                logger.warning("Spoken Urdu text analysis skipped: %s", exc)

    # ── Fusion ────────────────────────────────────────────────────────────
    fused = TRIAGE.fuse_behavioral_signals(
        modal,
        crisis,
        visual_obs=per.get("vision"),
        reliabilities=reliabilities,
    )

    vision_is_reliable = (
        isinstance(per.get("vision"), dict)
        and _vision_reliability(per["vision"]) > 0.0
    )
    fused["clinical_indicators"] = calculate_clinical_indicators(
        text_probs=per.get("text", {}).get("emotion_probabilities"),
        image_probs=(
            per.get("vision", {}).get("probabilities")
            if vision_is_reliable else None
        ),
        audio_probs=per.get("audio", {}).get("probabilities"),
        au_result=per.get("vision", {}).get("au") if vision_is_reliable else None,
        pose_features=per.get("vision", {}).get("pose") if vision_is_reliable else None,
    )

    fused["clinical_triage_level"] = (
        "ROUTINE_MONITORING"
        if not fused.get("urgent")
        else "CRISIS_TREATMENT_REQUISITION"
    )

    # ── RAG query assembly ────────────────────────────────────────────────
    query_parts = []
    if isinstance(text, str) and text.strip():
        query_parts.append(f"Self-report: {text[:500]}")
    transcript = per.get("audio", {}).get("transcript")
    if isinstance(transcript, str) and transcript.strip() and transcript != text:
        query_parts.append(f"Audio transcript: {transcript[:500]}")

    active_indicators = []
    for modality_name, modality_result in per.items():
        indicators = modality_result.get("clinical_indicators", {})
        if not isinstance(indicators, dict):
            continue
        for key, value in indicators.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                active_indicators.append(f"{modality_name}.{key}={value:.2f}")

    fused_indicators = fused.get("clinical_indicators", {})
    if isinstance(fused_indicators, dict):
        for key, value in fused_indicators.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                active_indicators.append(f"fused.{key}={value:.2f}")
    query_parts.append(
        "Active clinical indicators: "
        + (", ".join(active_indicators) if active_indicators else "none available")
    )
    clinical_query = " | ".join(query_parts)[:1200]

    rag_matches = None
    try:
        rag_result = get_rag_pipeline().query(clinical_query, top_k=3)
        sources = rag_result.get("sources") if isinstance(rag_result, dict) else None
        if isinstance(sources, list) and sources:
            rag_matches = sources[:3]
    except Exception as exc:
        logger.warning("Clinical RAG lookup unavailable: %s", exc)

    # ── Behavioral context ────────────────────────────────────────────────
    behavioral_context = {}
    if keystroke_metrics:
        agitation_scores = []
        retardation_scores = []
        if "backspace_rate" in keystroke_metrics:
            agitation_scores.append(min(1.0, keystroke_metrics["backspace_rate"] / 0.25))
        if "mean_pause_ms" in keystroke_metrics:
            agitation_scores.append(max(0.0, min(1.0, (500.0 - keystroke_metrics["mean_pause_ms"]) / 400.0)))
            retardation_scores.append(max(0.0, min(1.0, (keystroke_metrics["mean_pause_ms"] - 1500.0) / 3500.0)))
        if "wpm" in keystroke_metrics:
            retardation_scores.append(max(0.0, min(1.0, (35.0 - keystroke_metrics["wpm"]) / 35.0)))
        if "backspace_count" in keystroke_metrics:
            behavioral_context["backspace_count"] = keystroke_metrics["backspace_count"]
        if agitation_scores:
            behavioral_context["typing_agitation"] = round(max(agitation_scores), 3)
        if retardation_scores:
            behavioral_context["typing_retardation"] = round(max(retardation_scores), 3)
    if stroop_interference_ms is not None:
        behavioral_context["stroop_interference_ms"] = round(stroop_interference_ms, 2)
    if local_hour is not None:
        behavioral_context["circadian_disruption"] = float(0 <= local_hour <= 5)
    if behavioral_context:
        per["behavioral_context"] = {
            "clinical_indicators": behavioral_context,
        }

    if isinstance(per.get("video"), dict) and isinstance(per.get("vision"), dict):
        if per["video"].get("clinical_indicators") and not per["vision"].get("clinical_indicators"):
            per["vision"]["clinical_indicators"] = per["video"]["clinical_indicators"]
        if per["video"].get("annotated_face_b64_uri") and not per["vision"].get("annotated_face_b64_uri"):
            per["vision"]["annotated_face_b64_uri"] = per["video"]["annotated_face_b64_uri"]
    if isinstance(per.get("vision"), dict) and per["vision"].get("annotated_face_b64_uri"):
        g.annotated_face_b64_uri = per["vision"]["annotated_face_b64_uri"]
    # ── Report assembly ───────────────────────────────────────────────────
    report_modalities = dict(per)
    if isinstance(per.get("audio"), dict):
        audio_report = dict(per["audio"])
        common_probabilities = to_common(audio_report.get("probabilities"))
        if common_probabilities is not None:
            audio_report["probabilities"] = {
                emotion: float(probability)
                for emotion, probability in zip(COMMON, common_probabilities)
            }
        report_modalities["audio"] = audio_report

    _v = report_modalities.get("vision") or {}
    _a = report_modalities.get("audio") or {}
    _vis_parts = []
    if _v:
        _face_detected = _v.get("face_detected")
        _face_count = _v.get("num_faces")
        if isinstance(_face_count, int) and _face_count > 0:
            _vis_parts.append(
                f"{_face_count} {'face' if _face_count == 1 else 'faces'} detected"
            )
        elif _face_detected:
            _vis_parts.append("1 face detected")
        elif _face_detected is False:
            _vis_parts.append("No clear face detected")

        _pose = _v.get("pose") if isinstance(_v.get("pose"), dict) else {}
        _indicators = (
            _v.get("clinical_indicators")
            if isinstance(_v.get("clinical_indicators"), dict)
            else {}
        )
        _slumping = _indicators.get("psychomotor_slumping")
        _torso_flexion = _pose.get("torso_flexion_deg")
        if (
            isinstance(_slumping, (int, float))
            and _slumping >= 0.35
        ) or (
            isinstance(_torso_flexion, (int, float))
            and _torso_flexion >= 20
        ):
            _vis_parts.append("downward or low-energy posture observed")

        _emotion = _v.get("emotion") or _v.get("dominant_emotion")
        if isinstance(_emotion, str) and _emotion.strip():
            _confidence = _v.get("confidence")
            if not isinstance(_confidence, (int, float)):
                _confidence = _v.get("emotion_confidence")
            if isinstance(_confidence, (int, float)):
                _vis_parts.append(
                    f"primary facial expression: {_emotion.strip()} "
                    f"({float(_confidence) * 100:.0f}%)"
                )
            else:
                _vis_parts.append(f"primary facial expression: {_emotion.strip()}")

        _attention_regions = _v.get("attention_regions")
        if isinstance(_attention_regions, dict):
            _region_labels = {
                "brows_forehead": "brows & forehead region",
                "eyes": "eyes & brow region",
                "mouth_jaw": "mouth & jaw region",
            }
            _valid_regions = {
                key: float(value)
                for key, value in _attention_regions.items()
                if key in _region_labels
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            }
            if _valid_regions:
                _dominant_region = max(_valid_regions, key=_valid_regions.get)
                _vis_parts.append(
                    f"primary visual focus: {_region_labels[_dominant_region]}"
                )

    _visual_desc = " · ".join(_vis_parts) if _vis_parts else ""
    _audio_tx = _recognized_audio_transcript(_a)
    if isinstance(report_modalities.get("vision"), dict):
        report_modalities["vision"] = dict(report_modalities["vision"], visual_description=_visual_desc)
    if isinstance(report_modalities.get("audio"), dict):
        report_modalities["audio"] = dict(report_modalities["audio"], audio_transcript=_audio_tx)

    # ── Spoken crisis re-check ────────────────────────────────────────────
    if _audio_tx and not (crisis and crisis.get("hit")):
        crisis = TRIAGE.check_crisis(text or "", extra_texts=[_audio_tx])
        if crisis and crisis.get("hit"):
            fused = TRIAGE.fuse_behavioral_signals(
                modal,
                crisis,
                visual_obs=per.get("vision"),
                reliabilities=reliabilities,
            )
            fused["clinical_indicators"] = calculate_clinical_indicators(
                text_probs=per.get("text", {}).get("emotion_probabilities"),
                image_probs=(
                    per.get("vision", {}).get("probabilities")
                    if vision_is_reliable else None
                ),
                audio_probs=per.get("audio", {}).get("probabilities"),
                au_result=per.get("vision", {}).get("au") if vision_is_reliable else None,
                pose_features=per.get("vision", {}).get("pose") if vision_is_reliable else None,
            )
            fused["clinical_triage_level"] = "CRISIS_TREATMENT_REQUISITION"

    # ── Diagnostics collection ────────────────────────────────────────────
    _all_diagnostics = list(_video_diagnostics)
    if has_video and not per.get("vision", {}).get("face_detected", bool(per.get("vision"))):
        _all_diagnostics.append("No face detected in video")
    elif not has_video and isinstance(per.get("vision"), dict) and per["vision"].get("face_detected") is False:
        _all_diagnostics.append("No face detected in image")
    if isinstance(per.get("video"), dict):
        _vd = per["video"].get("duration_sec")
        if isinstance(_vd, (int, float)) and _vd < 1.0:
            _all_diagnostics.append("Video too short")
    if isinstance(per.get("audio"), dict):
        _a_probs = per["audio"].get("probabilities")
        if not _a_probs or (isinstance(_a_probs, dict) and not any(_a_probs.values())):
            _all_diagnostics.append("Audio silent")
    _all_diagnostics = list(dict.fromkeys(_all_diagnostics))

    try:
        _a_p = None
        if isinstance(per.get('audio'), dict):
            _a_p = per['audio'].get('audio_path') or per['audio'].get('path')
        if not _a_p and isinstance(assets, list):
            for _item in assets:
                if isinstance(_item, dict) and _item.get('kind') in ('audio', 'video') and _item.get('asset_id'):
                    _aid = str(_item['asset_id'])
                    for _fn in os.listdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'uploads')):
                        if _fn.startswith(_aid + '_'):
                            _a_p = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'uploads'), _fn)
                            break
                    if _a_p:
                        break
        if _a_p and os.path.exists(_a_p) and isinstance(per.get('audio'), dict):
            per['audio']['audio_heatmap_b64_uri'] = _audio_heatmap_uri(_a_p)
            g.audio_heatmap_b64_uri = per['audio']['audio_heatmap_b64_uri']
    except Exception as _hm_e:
        logger.info('v1 audio heatmap skipped: %s', _hm_e)
    if isinstance(per.get("video"), dict):
        if isinstance(per.get("vision"), dict):
            if per["video"].get("clinical_indicators") and not per["vision"].get("clinical_indicators"):
                per["vision"]["clinical_indicators"] = per["video"]["clinical_indicators"]
            if per["video"].get("annotated_face_b64_uri") and not per["vision"].get("annotated_face_b64_uri"):
                per["vision"]["annotated_face_b64_uri"] = per["video"]["annotated_face_b64_uri"]
    if isinstance(per.get("vision"), dict) and per["vision"].get("annotated_face_b64_uri"):
        g.annotated_face_b64_uri = per["vision"]["annotated_face_b64_uri"]
    elif isinstance(per.get("video"), dict) and per["video"].get("annotated_face_b64_uri"):
        g.annotated_face_b64_uri = per["video"]["annotated_face_b64_uri"]
    clinical_report = generate_clinical_report(
        report_modalities,
        fused,
        crisis,
        rag_matches=rag_matches,
        rppg=rppg_data,
    )
    clinical_report["diagnostics"] = _all_diagnostics
    clinical_report["agent_trace"] = _video_agent_trace
    baseline_comparison = (
        per.get("vision", {}).get("baseline_comparison")
        if isinstance(per.get("vision"), dict)
        else None
    )
    if baseline_comparison:
        clinical_report["baseline_comparison"] = baseline_comparison

    response_result = {
        "fusion": fused,
        "per_modality": per,
        "assets": assets,
        "warnings": warnings,
        "diagnostics": _all_diagnostics,
        "agent_trace": _video_agent_trace,
        "safety_notice": (
            inference.SAFETY_NOTICE
            if fused.get("urgent")
            else None
        ),
        "clinical_report": clinical_report,
        "disclaimer": inference.DISAGREEMENT_NOTICE if False else inference.DIAGNOSTIC_DISCLAIMER,
    }
    if baseline_comparison:
        response_result["baseline_comparison"] = baseline_comparison

    return jsonify({
        "status": "success",
        "result": response_result
    })

def _portal_user_exists(connection, user_id, role=None):
    query = "SELECT 1 FROM portal_users WHERE id = ?"
    values = [user_id]
    if role:
        query += " AND role = ?"
        values.append(role)
    return connection.execute(query, values).fetchone() is not None


def _portal_int(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.isdecimal():
        parsed = int(value)
    else:
        raise ValueError(f"{field} must be an integer.")
    if parsed < 1:
        raise ValueError(f"{field} must be a positive integer.")
    return parsed


def _portal_row(row):
    return dict(row)


@app.route("/api/portal/users", methods=["GET"])
@_guard
def portal_users():
    with portal_db.get_connection() as connection:
        users = connection.execute(
            """
            SELECT id, name, email, role, specialization, city, created_at
            FROM portal_users
            ORDER BY role, name
            """
        ).fetchall()
    return jsonify({"status": "success", "users": [_portal_row(row) for row in users]})


@app.route("/api/portal/counselors", methods=["GET"])
@_guard
def portal_counselors():
    user_id = request.args.get("user_id")
    with portal_db.get_connection() as connection:
        if user_id is not None:
            try:
                user_id = _portal_int(user_id, "user_id")
            except ValueError as exc:
                return error_response(str(exc), 400)
            if not _portal_user_exists(connection, user_id, "user"):
                return error_response("User not found.", 404)

            counselors = connection.execute(
                """
                SELECT p.id, p.name, p.email, p.specialization, p.city,
                       c.status AS connection_status
                FROM portal_users AS p
                LEFT JOIN counselor_connections AS c
                    ON c.counselor_id = p.id AND c.user_id = ?
                WHERE p.role = 'counselor'
                ORDER BY p.city, p.name
                """,
                (user_id,),
            ).fetchall()
        else:
            counselors = connection.execute(
                """
                SELECT id, name, email, specialization, city
                FROM portal_users
                WHERE role = 'counselor'
                ORDER BY city, name
                """
            ).fetchall()
    return jsonify({
        "status": "success",
        "counselors": [_portal_row(row) for row in counselors],
    })


@app.route("/api/portal/connections", methods=["GET"])
@_guard
def portal_connections():
    raw_counselor_id = request.args.get("counselor_id")
    if raw_counselor_id is None:
        return error_response("Provide counselor_id.", 400)
    try:
        counselor_id = _portal_int(raw_counselor_id, "counselor_id")
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        if not _portal_user_exists(connection, counselor_id, "counselor"):
            return error_response("Counselor not found.", 404)
        rows = connection.execute(
            """
            SELECT c.id, c.user_id, c.counselor_id, c.status, c.created_at,
                   u.name, u.email, u.city
            FROM counselor_connections AS c
            JOIN portal_users AS u ON u.id = c.user_id
            WHERE c.counselor_id = ?
            ORDER BY CASE c.status WHEN 'pending' THEN 0 ELSE 1 END, u.name
            """,
            (counselor_id,),
        ).fetchall()
    return jsonify({
        "status": "success",
        "connections": [_portal_row(row) for row in rows],
    })


@app.route("/api/portal/connect", methods=["POST"])
@require_json
@_guard
def portal_connect():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        user_id = _portal_int(body.get("user_id"), "user_id")
        counselor_id = _portal_int(body.get("counselor_id"), "counselor_id")
    except ValueError as exc:
        return error_response(str(exc), 400)

    action = body.get("action")
    if action is None:
        requested_status = body.get("status")
        if requested_status not in (None, "pending", "active"):
            return error_response("status must be 'pending' or 'active'.", 400)
        action = "approve" if requested_status == "active" else "request"
    if action not in ("request", "approve"):
        return error_response("action must be 'request' or 'approve'.", 400)

    with portal_db.get_connection() as connection:
        if not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)
        if not _portal_user_exists(connection, counselor_id, "counselor"):
            return error_response("Counselor not found.", 404)

        existing = connection.execute(
            """
            SELECT id, status, created_at FROM counselor_connections
            WHERE user_id = ? AND counselor_id = ?
            """,
            (user_id, counselor_id),
        ).fetchone()
        if action == "request":
            if existing is None:
                cursor = connection.execute(
                    """
                    INSERT INTO counselor_connections (user_id, counselor_id, status)
                    VALUES (?, ?, 'pending')
                    """,
                    (user_id, counselor_id),
                )
                connection_id = cursor.lastrowid
                status = "pending"
            else:
                connection_id = existing["id"]
                status = existing["status"]
        else:
            if existing is None:
                return error_response("No connection request exists.", 404)
            if existing["status"] == "pending":
                connection.execute(
                    "UPDATE counselor_connections SET status = 'active' WHERE id = ?",
                    (existing["id"],),
                )
            connection_id = existing["id"]
            status = "active"

    return jsonify({
        "status": "success",
        "connection": {
            "id": connection_id,
            "user_id": user_id,
            "counselor_id": counselor_id,
            "status": status,
        },
    })


@app.route("/api/portal/reports", methods=["POST"])
@require_json
@_guard
def portal_save_report():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    if "student_id" in body:
        return _save_clinical_report(body)
    try:
        user_id = _portal_int(body.get("user_id"), "user_id")
    except ValueError as exc:
        return error_response(str(exc), 400)

    report = body.get("report_json", body.get("report", body.get("result")))
    if isinstance(report, str):
        try:
            report = _json.loads(report)
        except ValueError:
            return error_response("report_json must contain valid JSON.", 400)
    if not isinstance(report, dict):
        return error_response("report_json must be a JSON object.", 400)

    clinical_report = report.get("clinical_report", {})
    fusion = report.get("fusion", {})
    summary = body.get("summary_text")
    if summary is None and isinstance(clinical_report, dict):
        summary = clinical_report.get("clinician_summary_text")
    if summary is not None and not isinstance(summary, str):
        return error_response("summary_text must be a string.", 400)
    triage_level = body.get("triage_level")
    if triage_level is None and isinstance(fusion, dict):
        triage_level = fusion.get("clinical_triage_level")
    if triage_level is not None and not isinstance(triage_level, str):
        return error_response("triage_level must be a string.", 400)
    shared = body.get("shared_with_counselor", 1)
    if type(shared) not in (int, bool) or shared not in (0, 1):
        return error_response("shared_with_counselor must be 0 or 1.", 400)

    with portal_db.get_connection() as connection:
        if not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)
        cursor = connection.execute(
            """
            INSERT INTO saved_reports (
                report_id, user_id, triage_level, summary_text, report_json,
                shared_with_counselor
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                user_id,
                triage_level,
                summary,
                _json.dumps(report, ensure_ascii=False),
                int(shared),
            ),
        )
        numeric_id = cursor.lastrowid
        report_id = connection.execute(
            "SELECT report_id FROM saved_reports WHERE id = ?", (numeric_id,)
        ).fetchone()["report_id"]
    return jsonify({"status": "success", "report_id": report_id, "id": numeric_id}), 201


@app.route("/api/portal/reports", methods=["GET"])
@_guard
def portal_reports():
    if (
        request.args.get("student_id") is not None
        or request.args.get("counsellor_id") is not None
        or (
            request.args.get("user_id") is None
            and request.args.get("counselor_id") is None
        )
    ):
        return _list_clinical_reports()

    raw_user_id = request.args.get("user_id")
    raw_counselor_id = request.args.get("counselor_id")
    report_id = request.args.get("report_id")
    raw_requester_id = (
        request.args.get("requester_id")
        or request.args.get("acting_user_id")
        or request.args.get("current_user_id")
    )
    if raw_user_id is None and raw_counselor_id is None:
        return error_response("Provide user_id or counselor_id.", 400)
    try:
        user_id = (
            _portal_int(raw_user_id, "user_id")
            if raw_user_id is not None else None
        )
        counselor_id = (
            _portal_int(raw_counselor_id, "counselor_id")
            if raw_counselor_id is not None else None
        )
        requester_id = (
            _portal_int(raw_requester_id, "requester_id")
            if raw_requester_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        if user_id is not None and not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)
        if counselor_id is not None and not _portal_user_exists(
            connection, counselor_id, "counselor"
        ):
            return error_response("Counselor not found.", 404)
        if requester_id is not None:
            requester = connection.execute(
                "SELECT id, role FROM portal_users WHERE id = ?", (requester_id,)
            ).fetchone()
            if requester is None:
                return error_response("Requester not found.", 404)
            if requester["role"] == "user":
                if user_id is not None and requester_id != user_id:
                    return error_response("Students may only retrieve their own reports.", 403)
                if counselor_id is not None:
                    return error_response("Students may not retrieve counsellor-scoped reports.", 403)
            elif requester["role"] == "counselor":
                if counselor_id is not None and requester_id != counselor_id:
                    return error_response("Counsellors may only retrieve their own reports.", 403)
                if user_id is not None:
                    linked = connection.execute(
                        """
                        SELECT 1 FROM counselor_connections
                        WHERE user_id = ? AND counselor_id = ? AND status = 'active'
                        """,
                        (user_id, requester_id),
                    ).fetchone()
                    if linked is None:
                        return error_response("An active counselor connection is required.", 403)
        if counselor_id is not None:
            if user_id is not None and connection.execute(
                """
                SELECT 1 FROM counselor_connections
                WHERE user_id = ? AND counselor_id = ? AND status = 'active'
                """,
                (user_id, counselor_id),
            ).fetchone() is None:
                return error_response("An active counselor connection is required.", 403)
            query = """
                SELECT r.* FROM saved_reports AS r
                JOIN counselor_connections AS c ON c.user_id = r.user_id
                WHERE c.counselor_id = ? AND c.status = 'active'
                  AND r.shared_with_counselor = 1
            """
            values = [counselor_id]
            if user_id is not None:
                query += " AND r.user_id = ?"
                values.append(user_id)
            query += " ORDER BY r.created_at DESC, r.id DESC"
        else:
            query = """
                SELECT * FROM saved_reports
                WHERE user_id = ? ORDER BY created_at DESC, id DESC
            """
            values = [user_id]
        if report_id is not None:
            query = query.replace(" ORDER BY", " AND report_id = ? ORDER BY")
            values.append(report_id)
        reports = connection.execute(query, values).fetchall()

    response_reports = []
    for row in reports:
        item = _portal_row(row)
        item["report_json"] = _json.loads(item["report_json"])
        response_reports.append(item)
    return jsonify({"status": "success", "reports": response_reports})


@app.route("/api/portal/meetings", methods=["POST"])
@require_json
@_guard
def portal_create_meeting():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        user_id = _portal_int(body.get("user_id"), "user_id")
        counselor_id = _portal_int(body.get("counselor_id"), "counselor_id")
        duration_min = _portal_int(body.get("duration_min", 30), "duration_min")
    except ValueError as exc:
        return error_response(str(exc), 400)
    scheduled_for = body.get("scheduled_for")
    mode = body.get("mode")
    topic = body.get("topic", "")
    meeting_room_url = body.get("meeting_room_url")
    if not isinstance(scheduled_for, str) or not scheduled_for.strip():
        return error_response("scheduled_for is required.", 400)
    if not isinstance(mode, str) or not mode.strip():
        return error_response("mode is required.", 400)
    if not isinstance(topic, str):
        return error_response("topic must be a string.", 400)
    if meeting_room_url is not None and not isinstance(meeting_room_url, str):
        return error_response("meeting_room_url must be a string.", 400)

    with portal_db.get_connection() as connection:
        if not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)
        if not _portal_user_exists(connection, counselor_id, "counselor"):
            return error_response("Counselor not found.", 404)
        connected = connection.execute(
            """
            SELECT 1 FROM counselor_connections
            WHERE user_id = ? AND counselor_id = ? AND status = 'active'
            """,
            (user_id, counselor_id),
        ).fetchone()
        if connected is None:
            return error_response("An active counselor connection is required.", 403)
        cursor = connection.execute(
            """
            INSERT INTO counseling_meetings (
                user_id, counselor_id, scheduled_for, duration_min,
                mode, topic, status, meeting_room_url
            ) VALUES (?, ?, ?, ?, ?, ?, 'requested', ?)
            """,
            (
                user_id,
                counselor_id,
                scheduled_for.strip(),
                duration_min,
                mode.strip(),
                topic.strip(),
                meeting_room_url.strip() if meeting_room_url else None,
            ),
        )
        meeting_id = cursor.lastrowid
    return jsonify({"status": "success", "meeting_id": meeting_id}), 201


@app.route("/api/portal/meetings", methods=["GET"])
@_guard
def portal_list_meetings():
    raw_user_id = request.args.get("user_id")
    raw_counselor_id = request.args.get("counselor_id")
    if raw_user_id is None and raw_counselor_id is None:
        return error_response("Provide user_id or counselor_id.", 400)
    try:
        user_id = (
            _portal_int(raw_user_id, "user_id")
            if raw_user_id is not None else None
        )
        counselor_id = (
            _portal_int(raw_counselor_id, "counselor_id")
            if raw_counselor_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        if user_id is not None and not _portal_user_exists(connection, user_id, "user"):
            return error_response("User not found.", 404)
        if counselor_id is not None and not _portal_user_exists(
            connection, counselor_id, "counselor"
        ):
            return error_response("Counselor not found.", 404)
        query = "SELECT * FROM counseling_meetings WHERE 1 = 1"
        values = []
        if user_id is not None:
            query += " AND user_id = ?"
            values.append(user_id)
        if counselor_id is not None:
            query += " AND counselor_id = ?"
            values.append(counselor_id)
        query += " ORDER BY scheduled_for, id"
        meetings = connection.execute(query, values).fetchall()
    return jsonify({
        "status": "success",
        "meetings": [_portal_row(row) for row in meetings],
    })


@app.route("/api/portal/meetings/<int:meeting_id>", methods=["PATCH"])
@require_json
@_guard
def portal_update_meeting(meeting_id):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    updates = []
    values = []
    if "status" in body:
        status = body["status"]
        if status not in ("confirmed", "completed", "cancelled"):
            return error_response(
                "status must be 'confirmed', 'completed', or 'cancelled'.", 400
            )
        updates.append("status = ?")
        values.append(status)
    if "counselor_notes" in body:
        notes = body["counselor_notes"]
        if not isinstance(notes, str):
            return error_response("counselor_notes must be a string.", 400)
        updates.append("counselor_notes = ?")
        values.append(notes)
    if "meeting_room_url" in body:
        meeting_room_url = body["meeting_room_url"]
        if not isinstance(meeting_room_url, str):
            return error_response("meeting_room_url must be a string.", 400)
        updates.append("meeting_room_url = ?")
        values.append(meeting_room_url)
    if "scheduled_for" in body:
        scheduled_for = body["scheduled_for"]
        if not isinstance(scheduled_for, str) or not scheduled_for.strip():
            return error_response("scheduled_for must be a non-empty string.", 400)
        updates.append("scheduled_for = ?")
        values.append(scheduled_for.strip())
    if "duration_min" in body:
        try:
            duration_min = _portal_int(body["duration_min"], "duration_min")
        except ValueError as exc:
            return error_response(str(exc), 400)
        updates.append("duration_min = ?")
        values.append(duration_min)
    if not updates:
        return error_response(
            "Provide status, counselor_notes, meeting_room_url, or a new schedule.",
            400,
        )

    with portal_db.get_connection() as connection:
        if connection.execute(
            "SELECT 1 FROM counseling_meetings WHERE id = ?", (meeting_id,)
        ).fetchone() is None:
            return error_response("Meeting not found.", 404)
        values.append(meeting_id)
        connection.execute(
            "UPDATE counseling_meetings SET "
            + ", ".join(updates)
            + " WHERE id = ?",
            values,
        )
        meeting = connection.execute(
            "SELECT * FROM counseling_meetings WHERE id = ?", (meeting_id,)
        ).fetchone()
    return jsonify({"status": "success", "meeting": _portal_row(meeting)})


def _portal_new_user_exists(connection, user_id, role=None):
    query = "SELECT 1 FROM users WHERE id = ?"
    values = [user_id]
    if role:
        query += " AND role = ?"
        values.append(role)
    return connection.execute(query, values).fetchone() is not None


def _portal_is_assigned(connection, student_id, counsellor_id):
    return connection.execute(
        """
        SELECT 1 FROM assignments
        WHERE student_id = ? AND counsellor_id = ? AND status = 'active'
        ORDER BY id DESC LIMIT 1
        """,
        (student_id, counsellor_id),
    ).fetchone() is not None


def _portal_report_payload(report):
    payload = report.get("result", report)
    return payload if isinstance(payload, dict) else report


def _portal_risk_level(report):
    payload = _portal_report_payload(report)
    clinical = payload.get("clinical_report", report.get("clinical_report", {}))
    if not isinstance(clinical, dict):
        clinical = {}
    fusion = payload.get("fusion", report.get("fusion", {}))
    if not isinstance(fusion, dict):
        fusion = {}
    stepped_care = clinical.get("stepped_care", {})
    if not isinstance(stepped_care, dict):
        stepped_care = {}

    crisis = payload.get("crisis", report.get("crisis", {}))
    crisis_hit = (
        isinstance(crisis, dict) and bool(crisis.get("hit"))
    ) or bool(fusion.get("urgent")) or str(
        stepped_care.get("tier", fusion.get("clinical_triage_level", ""))
    ).upper() == "CRISIS_IMMEDIATE"
    if crisis_hit:
        return 8

    score = None
    indicators = clinical.get("clinical_indicators", {})
    if isinstance(indicators, dict):
        score = indicators.get("severity_score")
    if score is None:
        score = clinical.get(
            "severity_score",
            payload.get("severity_score", report.get("severity_score")),
        )
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("severity_score must be a number from 0 to 1.")
        score = float(score)
        if 1 < score <= 100:
            score /= 100
        if not 0 <= score <= 1:
            raise ValueError("severity_score must be a number from 0 to 1.")
        return min(8, int(score * 8) + 1)

    tier = str(
        stepped_care.get("tier", fusion.get("clinical_triage_level", ""))
    ).upper()
    tier_levels = {
        "HIGH_CLINICAL_REFERRAL": 6,
        "MODERATE_MONITOR": 4,
        "LOW_ROUTINE": 1,
        "ROUTINE_MONITORING": 1,
    }
    if tier in tier_levels:
        return tier_levels[tier]

    severity = str(
        payload.get("severity", report.get("severity", ""))
    ).strip().lower()
    severity_levels = {
        "minimal": 1,
        "low": 1,
        "mild": 3,
        "moderate": 4,
        "elevated": 5,
        "moderately severe": 6,
        "severe": 7,
        "crisis": 8,
    }
    if severity in severity_levels:
        return severity_levels[severity]

    supplied_level = payload.get("risk_level", report.get("risk_level"))
    if supplied_level is not None:
        if (
            isinstance(supplied_level, bool)
            or not isinstance(supplied_level, int)
            or not 1 <= supplied_level <= 8
        ):
            raise ValueError("risk_level must be an integer from 1 to 8.")
        return supplied_level
    return 1


def _save_clinical_report(body):
    try:
        student_id = _portal_int(body.get("student_id"), "student_id")
    except ValueError as exc:
        return error_response(str(exc), 400)

    report = body.get("report_json", body.get("report", body.get("result")))
    if isinstance(report, str):
        try:
            report = _json.loads(report)
        except ValueError:
            return error_response("report_json must contain valid JSON.", 400)
    if not isinstance(report, dict):
        return error_response("report_json must be a JSON object.", 400)

    try:
        risk_level = _portal_risk_level(report)
    except ValueError as exc:
        return error_response(str(exc), 400)
    payload = _portal_report_payload(report)
    clinical = payload.get("clinical_report", report.get("clinical_report", {}))
    if not isinstance(clinical, dict):
        clinical = {}
    summary = body.get(
        "summary_text", clinical.get("clinician_summary_text", "")
    )
    if not isinstance(summary, str):
        return error_response("summary_text must be a string.", 400)
    stepped_care = body.get(
        "stepped_care",
        clinical.get("stepped_care", payload.get("stepped_care", {})),
    )
    if isinstance(stepped_care, str):
        stepped_care_text = stepped_care
    else:
        try:
            stepped_care_text = _json.dumps(
                stepped_care, ensure_ascii=False
            )
        except (TypeError, ValueError):
            return error_response("stepped_care must be JSON serializable.", 400)

    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
        cursor = connection.execute(
            """
            INSERT INTO clinical_reports (
                report_id, student_id, risk_level, stepped_care, summary_text, report_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                student_id,
                risk_level,
                stepped_care_text,
                summary,
                _json.dumps(report, ensure_ascii=False),
            ),
        )
        numeric_id = cursor.lastrowid
        report_id = connection.execute(
            "SELECT report_id FROM clinical_reports WHERE id = ?", (numeric_id,)
        ).fetchone()["report_id"]
        if risk_level >= 5:
            counsellors = connection.execute(
                """
                SELECT DISTINCT counsellor_id FROM assignments
                WHERE student_id = ? AND status = 'active'
                """,
                (student_id,),
            ).fetchall()
            recipient_ids = {row["counsellor_id"] for row in counsellors}
            base_counsellor_id = portal_db.get_default_counsellor_id(connection)
            if base_counsellor_id is not None:
                recipient_ids.add(base_counsellor_id)
            report_json_text = _json.dumps(report, ensure_ascii=False)
            connection.executemany(
                """
                INSERT INTO notifications (recipient_id, severity, message, report_json)
                VALUES (?, 'high', ?, ?)
                """,
                [
                    (
                        recipient_id,
                        f"Student {student_id} has a clinical-indicator report at risk level {risk_level}.",
                        report_json_text,
                    )
                    for recipient_id in recipient_ids
                ],
            )
    portal_db.record_telemetry(
        student_id,
        risk_level,
        "portal_report",
        {"report_id": report_id, "numeric_id": numeric_id, "stepped_care": stepped_care},
    )
    return jsonify({
        "status": "success",
        "report_id": report_id,
        "id": numeric_id,
        "risk_level": risk_level,
    }), 201


def _list_clinical_reports():
    raw_student_id = request.args.get("student_id")
    raw_counsellor_id = request.args.get("counsellor_id")
    report_id = request.args.get("report_id")
    raw_requester_id = (
        request.args.get("requester_id")
        or request.args.get("acting_user_id")
        or request.args.get("current_user_id")
    )
    try:
        student_id = (
            _portal_int(raw_student_id, "student_id")
            if raw_student_id is not None else None
        )
        counsellor_id = (
            _portal_int(raw_counsellor_id, "counsellor_id")
            if raw_counsellor_id is not None else None
        )
        requester_id = (
            _portal_int(raw_requester_id, "requester_id")
            if raw_requester_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        if student_id is not None and not _portal_new_user_exists(
            connection, student_id, "student"
        ):
            return error_response("Student not found.", 404)
        if counsellor_id is not None and not _portal_new_user_exists(
            connection, counsellor_id, "counsellor"
        ):
            return error_response("Counsellor not found.", 404)
        if requester_id is not None:
            requester = connection.execute(
                "SELECT id, role FROM users WHERE id = ?", (requester_id,)
            ).fetchone()
            if requester is None:
                return error_response("Requester not found.", 404)
            if requester["role"] == "student":
                if student_id is not None and requester_id != student_id:
                    return error_response("Students may only retrieve their own reports.", 403)
                if counsellor_id is not None:
                    return error_response("Students may not retrieve counsellor-scoped reports.", 403)
            elif requester["role"] == "counsellor":
                if counsellor_id is not None and requester_id != counsellor_id:
                    return error_response("Counsellors may only retrieve their own reports.", 403)
                if student_id is not None:
                    assigned = connection.execute(
                        """
                        SELECT 1 FROM assignments
                        WHERE student_id = ? AND counsellor_id = ?
                          AND status = 'active'
                        """,
                        (student_id, requester_id),
                    ).fetchone()
                    if assigned is None:
                        return error_response("The counsellor is not assigned to this student.", 403)
        query = "SELECT r.* FROM clinical_reports AS r WHERE 1 = 1"
        values = []
        if student_id is not None:
            query += " AND r.student_id = ?"
            values.append(student_id)
        if counsellor_id is not None:
            query += """
                AND EXISTS (
                    SELECT 1 FROM assignments AS a
                    WHERE a.student_id = r.student_id
                      AND a.counsellor_id = ? AND a.status = 'active'
                )
            """
            values.append(counsellor_id)
        if report_id is not None:
            query += " AND r.report_id = ?"
            values.append(report_id)
        query += " ORDER BY r.created_at DESC, r.id DESC"
        rows = connection.execute(query, values).fetchall()

    reports = []
    for row in rows:
        item = _portal_row(row)
        item["report_json"] = _json.loads(item["report_json"])
        if item["stepped_care"]:
            try:
                item["stepped_care"] = _json.loads(item["stepped_care"])
            except ValueError:
                pass
        reports.append(item)
    return jsonify({"status": "success", "reports": reports})


@app.route("/api/portal/bootstrap", methods=["GET"])
@_guard
def portal_bootstrap():
    raw_user_id = request.args.get("user_id")
    try:
        user_id = (
            _portal_int(raw_user_id, "user_id")
            if raw_user_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)

    with portal_db.get_connection() as connection:
        user = None
        if user_id is not None:
            user = connection.execute(
                "SELECT id, role FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if user is None:
                return error_response("User not found.", 404)
        users = connection.execute(
            "SELECT * FROM users ORDER BY role, name"
        ).fetchall()
        assignments = connection.execute(
            """
            SELECT a.*, s.name AS student_name, c.name AS counsellor_name
            FROM assignments AS a
            JOIN users AS s ON s.id = a.student_id
            JOIN users AS c ON c.id = a.counsellor_id
            WHERE a.status = 'active'
            ORDER BY a.created_at DESC, a.id DESC
            """
        ).fetchall()
        notification_query = "SELECT * FROM notifications"
        notification_values = []
        if user_id is not None:
            notification_query += " WHERE recipient_id = ?"
            notification_values.append(user_id)
        notification_query += " ORDER BY created_at DESC, id DESC"
        notifications = connection.execute(
            notification_query, notification_values
        ).fetchall()

        cohort_risk_counts = None
        if user is not None and user["role"] == "admin":
            latest_reports = connection.execute(
                """
                SELECT risk_level, COUNT(*) AS student_count
                FROM clinical_reports
                WHERE id IN (
                    SELECT MAX(id) FROM clinical_reports GROUP BY student_id
                )
                GROUP BY risk_level
                """
            ).fetchall()
            counts = {str(level): 0 for level in range(1, 9)}
            for row in latest_reports:
                counts[str(row["risk_level"])] = row["student_count"]
            cohort_risk_counts = {
                "by_risk_level": counts,
                "students_with_reports": sum(counts.values()),
                "students_at_or_above_level_5": sum(
                    count for level, count in counts.items() if int(level) >= 5
                ),
            }

    trajectory_forecast = None
    if user is not None and user["role"] == "student":
        trajectory_forecast = portal_db.get_student_trajectory(
            user_id
        )["forecast"]
    return jsonify({
        "status": "success",
        "users": [_portal_row(row) for row in users],
        "assignments": [_portal_row(row) for row in assignments],
        "notifications": [_portal_row(row) for row in notifications],
        "cohort_risk_counts": cohort_risk_counts,
        "trajectory_forecast": trajectory_forecast,
    })


@app.route("/api/portal/trajectory/<int:student_id>", methods=["GET"])
@_guard
def portal_student_trajectory(student_id):
    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
    trajectory = portal_db.get_student_trajectory(student_id)
    return jsonify({
        "status": "success",
        "student_id": student_id,
        "history": trajectory["history"],
        "trajectory_forecast": trajectory["forecast"],
    })


@app.route("/api/portal/appointments", methods=["POST"])
@require_json
@_guard
def portal_create_appointment():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        student_id = _portal_int(body.get("student_id"), "student_id")
        counsellor_id = _portal_int(
            body.get("counsellor_id", body.get("counselor_id")),
            "counsellor_id",
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    scheduled_for = body.get("scheduled_for")
    mode = body.get("mode")
    topic = body.get("topic", "")
    if not isinstance(scheduled_for, str) or not scheduled_for.strip():
        return error_response("scheduled_for is required.", 400)
    if not isinstance(mode, str) or not mode.strip():
        return error_response("mode is required.", 400)
    if not isinstance(topic, str):
        return error_response("topic must be a string.", 400)

    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
        if not _portal_new_user_exists(connection, counsellor_id, "counsellor"):
            return error_response("Counsellor not found.", 404)
        if not _portal_is_assigned(connection, student_id, counsellor_id):
            return error_response("An active counsellor assignment is required.", 403)
        cursor = connection.execute(
            """
            INSERT INTO appointments (
                student_id, counsellor_id, scheduled_for, mode, topic
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                student_id,
                counsellor_id,
                scheduled_for.strip(),
                mode.strip(),
                topic.strip(),
            ),
        )
        appointment_id = cursor.lastrowid
    return jsonify({"status": "success", "appointment_id": appointment_id}), 201


@app.route("/api/portal/appointments", methods=["GET"])
@_guard
def portal_list_appointments():
    raw_student_id = request.args.get("student_id")
    raw_counsellor_id = request.args.get("counsellor_id")
    try:
        student_id = (
            _portal_int(raw_student_id, "student_id")
            if raw_student_id is not None else None
        )
        counsellor_id = (
            _portal_int(raw_counsellor_id, "counsellor_id")
            if raw_counsellor_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    with portal_db.get_connection() as connection:
        query = "SELECT * FROM appointments WHERE 1 = 1"
        values = []
        if student_id is not None:
            query += " AND student_id = ?"
            values.append(student_id)
        if counsellor_id is not None:
            query += " AND counsellor_id = ?"
            values.append(counsellor_id)
        query += " ORDER BY scheduled_for, id"
        rows = connection.execute(query, values).fetchall()
    return jsonify({
        "status": "success",
        "appointments": [_portal_row(row) for row in rows],
    })


@app.route("/api/portal/appointments", methods=["PATCH"])
@app.route("/api/portal/appointments/<int:appointment_id>", methods=["PATCH"])
@require_json
@_guard
def portal_update_appointment(appointment_id=None):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    if appointment_id is None:
        try:
            appointment_id = _portal_int(
                body.get("appointment_id"), "appointment_id"
            )
        except ValueError as exc:
            return error_response(str(exc), 400)
    updates = []
    values = []
    if "status" in body:
        if body["status"] not in (
            "requested", "confirmed", "completed", "cancelled"
        ):
            return error_response(
                "status must be requested, confirmed, completed, or cancelled.",
                400,
            )
        updates.append("status = ?")
        values.append(body["status"])
    if "counselor_notes" in body:
        if not isinstance(body["counselor_notes"], str):
            return error_response("counselor_notes must be a string.", 400)
        updates.append("counselor_notes = ?")
        values.append(body["counselor_notes"])
    if "scheduled_for" in body:
        if not isinstance(body["scheduled_for"], str) or not body[
            "scheduled_for"
        ].strip():
            return error_response("scheduled_for must be a non-empty string.", 400)
        updates.append("scheduled_for = ?")
        values.append(body["scheduled_for"].strip())
    if not updates:
        return error_response(
            "Provide status, counselor_notes, or scheduled_for.", 400
        )
    with portal_db.get_connection() as connection:
        if connection.execute(
            "SELECT 1 FROM appointments WHERE id = ?", (appointment_id,)
        ).fetchone() is None:
            return error_response("Appointment not found.", 404)
        values.append(appointment_id)
        connection.execute(
            "UPDATE appointments SET "
            + ", ".join(updates)
            + " WHERE id = ?",
            values,
        )
        appointment = connection.execute(
            "SELECT * FROM appointments WHERE id = ?", (appointment_id,)
        ).fetchone()
    return jsonify({
        "status": "success",
        "appointment": _portal_row(appointment),
    })


@app.route("/api/portal/interventions", methods=["POST"])
@require_json
@_guard
def portal_create_intervention():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        student_id = _portal_int(body.get("student_id"), "student_id")
        counsellor_id = _portal_int(
            body.get("counsellor_id", body.get("counselor_id")),
            "counsellor_id",
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    title = body.get("title")
    goal_text = body.get("goal_text")
    due_date = body.get("due_date")
    milestone_status = body.get("milestone_status", "not_started")
    if not isinstance(title, str) or not title.strip():
        return error_response("title is required.", 400)
    if not isinstance(goal_text, str) or not goal_text.strip():
        return error_response("goal_text is required.", 400)
    if due_date is not None and not isinstance(due_date, str):
        return error_response("due_date must be a string.", 400)
    if milestone_status not in (
        "not_started", "in_progress", "completed", "needs_support"
    ):
        return error_response("Invalid milestone_status.", 400)
    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
        if not _portal_new_user_exists(connection, counsellor_id, "counsellor"):
            return error_response("Counsellor not found.", 404)
        if not _portal_is_assigned(connection, student_id, counsellor_id):
            return error_response("An active counsellor assignment is required.", 403)
        cursor = connection.execute(
            """
            INSERT INTO interventions (
                student_id, counsellor_id, title, goal_text,
                milestone_status, due_date
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                student_id, counsellor_id, title.strip(), goal_text.strip(),
                milestone_status, due_date,
            ),
        )
        intervention_id = cursor.lastrowid
    return jsonify({
        "status": "success",
        "intervention_id": intervention_id,
    }), 201


@app.route("/api/portal/interventions", methods=["GET"])
@_guard
def portal_list_interventions():
    raw_student_id = request.args.get("student_id")
    raw_counsellor_id = request.args.get("counsellor_id")
    try:
        student_id = (
            _portal_int(raw_student_id, "student_id")
            if raw_student_id is not None else None
        )
        counsellor_id = (
            _portal_int(raw_counsellor_id, "counsellor_id")
            if raw_counsellor_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    with portal_db.get_connection() as connection:
        query = "SELECT * FROM interventions WHERE 1 = 1"
        values = []
        if student_id is not None:
            query += " AND student_id = ?"
            values.append(student_id)
        if counsellor_id is not None:
            query += " AND counsellor_id = ?"
            values.append(counsellor_id)
        query += " ORDER BY created_at DESC, id DESC"
        rows = connection.execute(query, values).fetchall()
    return jsonify({
        "status": "success",
        "interventions": [_portal_row(row) for row in rows],
    })


@app.route("/api/portal/interventions", methods=["PATCH"])
@app.route("/api/portal/interventions/<int:intervention_id>", methods=["PATCH"])
@require_json
@_guard
def portal_update_intervention(intervention_id=None):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    if intervention_id is None:
        try:
            intervention_id = _portal_int(
                body.get("intervention_id"), "intervention_id"
            )
        except ValueError as exc:
            return error_response(str(exc), 400)
    updates = []
    values = []
    if "milestone_status" in body:
        if body["milestone_status"] not in (
            "not_started", "in_progress", "completed", "needs_support"
        ):
            return error_response("Invalid milestone_status.", 400)
        updates.append("milestone_status = ?")
        values.append(body["milestone_status"])
    if "due_date" in body:
        if body["due_date"] is not None and not isinstance(
            body["due_date"], str
        ):
            return error_response("due_date must be a string or null.", 400)
        updates.append("due_date = ?")
        values.append(body["due_date"])
    if not updates:
        return error_response(
            "Provide milestone_status or due_date.", 400
        )
    with portal_db.get_connection() as connection:
        if connection.execute(
            "SELECT 1 FROM interventions WHERE id = ?", (intervention_id,)
        ).fetchone() is None:
            return error_response("Intervention not found.", 404)
        values.append(intervention_id)
        connection.execute(
            "UPDATE interventions SET "
            + ", ".join(updates)
            + " WHERE id = ?",
            values,
        )
        intervention = connection.execute(
            "SELECT * FROM interventions WHERE id = ?", (intervention_id,)
        ).fetchone()
    return jsonify({
        "status": "success",
        "intervention": _portal_row(intervention),
    })


@app.route("/api/portal/peer-posts", methods=["POST"])
@require_json
@_guard
def portal_create_peer_post():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        student_id = _portal_int(body.get("student_id"), "student_id")
    except ValueError as exc:
        return error_response(str(exc), 400)
    content = body.get("content")
    if not isinstance(content, str) or not content.strip():
        return error_response("content is required.", 400)

    crisis = TRIAGE.check_crisis(content)
    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
        locked = connection.execute(
            "SELECT crisis_locked FROM users WHERE id = ?", (student_id,)
        ).fetchone()["crisis_locked"]
        if locked:
            return jsonify({
                "status": "error",
                "blocked": True,
                "error": "Peer posting is locked pending a supportive check-in.",
            }), 423
        if crisis.get("hit"):
            connection.execute(
                "UPDATE users SET crisis_locked = 1 WHERE id = ?",
                (student_id,),
            )
            recipients = connection.execute(
                """
                SELECT counsellor_id AS id FROM assignments
                WHERE student_id = ? AND status = 'active'
                UNION
                SELECT id FROM users WHERE role = 'admin'
                """,
                (student_id,),
            ).fetchall()
            connection.executemany(
                """
                INSERT INTO notifications (recipient_id, severity, message)
                VALUES (?, 'critical', ?)
                """,
                [
                    (
                        row["id"],
                        f"A student peer post was blocked after a crisis-safety signal (student {student_id}).",
                    )
                    for row in recipients
                ],
            )
            return jsonify({
                "status": "error",
                "blocked": True,
                "crisis_detected": True,
                "message": "Your post was not published. Please reach out to a trusted person or local support now.",
            }), 423
        cursor = connection.execute(
            "INSERT INTO peer_posts (student_id, content) VALUES (?, ?)",
            (student_id, content.strip()),
        )
        post_id = cursor.lastrowid
    return jsonify({"status": "success", "post_id": post_id}), 201


@app.route("/api/portal/peer-posts", methods=["GET"])
@_guard
def portal_list_peer_posts():
    raw_student_id = request.args.get("student_id")
    try:
        student_id = (
            _portal_int(raw_student_id, "student_id")
            if raw_student_id is not None else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    with portal_db.get_connection() as connection:
        query = "SELECT * FROM peer_posts"
        values = []
        if student_id is not None:
            query += " WHERE student_id = ?"
            values.append(student_id)
        query += " ORDER BY created_at DESC, id DESC"
        rows = connection.execute(query, values).fetchall()
    return jsonify({
        "status": "success",
        "posts": [_portal_row(row) for row in rows],
    })


@app.route("/api/portal/assign", methods=["POST"])
@require_json
@_guard
def portal_assign_counsellor():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error_response("JSON body must be an object.", 400)
    try:
        student_id = _portal_int(body.get("student_id"), "student_id")
        counsellor_id = _portal_int(
            body.get("counsellor_id", body.get("counselor_id")),
            "counsellor_id",
        )
        admin_id = (
            _portal_int(body["admin_id"], "admin_id")
            if "admin_id" in body else None
        )
    except ValueError as exc:
        return error_response(str(exc), 400)
    with portal_db.get_connection() as connection:
        if not _portal_new_user_exists(connection, student_id, "student"):
            return error_response("Student not found.", 404)
        if not _portal_new_user_exists(connection, counsellor_id, "counsellor"):
            return error_response("Counsellor not found.", 404)
        if admin_id is not None and not _portal_new_user_exists(
            connection, admin_id, "admin"
        ):
            return error_response("Admin not found.", 403)
        connection.execute(
            """
            UPDATE assignments SET status = 'inactive'
            WHERE student_id = ? AND status = 'active'
            """,
            (student_id,),
        )
        cursor = connection.execute(
            """
            INSERT INTO assignments (student_id, counsellor_id, status)
            VALUES (?, ?, 'active')
            """,
            (student_id, counsellor_id),
        )
        assignment_id = cursor.lastrowid
    return jsonify({
        "status": "success",
        "assignment_id": assignment_id,
        "student_id": student_id,
        "counsellor_id": counsellor_id,
        "assignment_status": "active",
    }), 201


# ── API v1 aliases for every /api/* route ─────────────────────────────────────
# The React app should call /api/v1; old paths keep working.

for _rule in list(app.url_map.iter_rules()):

    if (
        _rule.rule.startswith("/api/")
        and not _rule.rule.startswith("/api/v1/")
    ):

        _new = "/api/v1/" + _rule.rule[len("/api/"):]

        _registered_methods = set().union(
            *(
                r.methods
                for r in app.url_map.iter_rules()
                if r.rule == _new
            )
        )
        _missing_methods = (
            _rule.methods - {"HEAD", "OPTIONS"} - _registered_methods
        )

        if _missing_methods:
            app.add_url_rule(
                _new,
                endpoint="v1" + _rule.endpoint,
                view_func=app.view_functions[_rule.endpoint],
                methods=sorted(_missing_methods)
            )


@app.route("/api/v1/verify-exercise", methods=["POST"])
def api_v1_verify_exercise():
    from modules.exercise_verifier import verify_exercise_frame

    f = request.files.get("image") or request.files.get("frame")
    if f is None:
        return jsonify({
            "verified": False,
            "person_present": False,
            "progress_score": 0.0,
            "instruction": "No camera frame received.",
            "metrics": {},
        }), 400

    exercise = request.form.get("exercise") or request.args.get("exercise") or "drop_shoulders"
    res = verify_exercise_frame(f.read(), exercise=exercise)
    return jsonify(res), 200


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        threaded=True,
        use_reloader=False
    )
