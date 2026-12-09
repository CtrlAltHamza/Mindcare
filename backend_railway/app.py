"""Small Flask API for Render's constrained free web service."""

import logging
import os
from typing import Any, Dict, Optional, Tuple

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from backend_railway.config import settings
from backend_railway.modules.audio_lite import analyze_audio
from backend_railway.modules.clinical_summary import build_clinical_summary
from backend_railway.modules.text_triage import (
    MAX_CHAT_LENGTH,
    analyze_text,
    supportive_reflection,
)
from backend_railway.modules.vision_lite import analyze_image


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 2 * 1024 * 1024 + 65536
CORS(app)
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("mindcare_render")


def _json_error(message: str, status: int):
    return jsonify({"status": "error", "error": message, "detail": message}), status


def _request_data() -> Tuple[Dict[str, Any], bool]:
    if request.is_json:
        payload = request.get_json(silent=False)
        if not isinstance(payload, dict):
            raise ValueError("A JSON object is required.")
        return payload, True
    return request.form.to_dict(), False


def _get_text(payload: Dict[str, Any], *keys: str, required: bool = False) -> str:
    value = ""
    for key in keys:
        if key in payload:
            value = payload[key]
            break
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{keys[0]} must be a string.")
    value = value.strip()
    if len(value) > 8000:
        raise ValueError(f"{keys[0]} must be no more than 8000 characters.")
    if required and not value:
        raise ValueError(f"{keys[0]} is required.")
    return value


def _assessments(payload: Dict[str, Any]) -> Dict[str, Any]:
    aliases = {
        "phq9_responses": ("phq9_responses", "phq_9_responses"),
        "gad7_responses": ("gad7_responses", "gad_7_responses"),
    }
    parsed = {}
    for canonical, names in aliases.items():
        for name in names:
            if name in payload:
                parsed[canonical] = payload[name]
                break
    return parsed


def _uploaded_bytes(field_names, allowed_extensions=None):
    for field in field_names:
        upload = request.files.get(field)
        if upload is None:
            continue
        if not upload.filename:
            raise ValueError(f"{field} upload must have a filename.")
        if allowed_extensions is not None:
            import os

            extension = os.path.splitext(upload.filename)[1].lower()
            if extension not in allowed_extensions:
                allowed = ", ".join(sorted(allowed_extensions))
                raise ValueError(f"Unsupported {field} format. Allowed extensions: {allowed}.")
        data = upload.stream.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise ValueError(f"{field} exceeds the {settings.max_upload_mb} MB upload limit.")
        if not data:
            raise ValueError(f"{field} upload is empty.")
        return data, upload.filename
    return None, ""


def _unsupported_video() -> bool:
    return any(
        request.files.get(field) is not None and request.files[field].filename
        for field in ("video", "media")
    )


def _json_response_for_analysis(
    text: Optional[Dict[str, Any]] = None,
    vision: Optional[Dict[str, Any]] = None,
    audio: Optional[Dict[str, Any]] = None,
):
    return jsonify(build_clinical_summary(text=text, vision=vision, audio=audio))


@app.errorhandler(400)
def handle_bad_request(error):
    description = getattr(error, "description", "Invalid request payload.")
    return _json_error(str(description), 400)


@app.errorhandler(ValueError)
def handle_invalid_input(error):
    return _json_error(str(error), 400)


@app.errorhandler(404)
def handle_not_found(_error):
    return _json_error("Route not found.", 404)


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    return _json_error("HTTP method is not allowed for this route.", 405)


@app.errorhandler(413)
def handle_too_large(_error):
    return _json_error(
        f"Request exceeds the configured {settings.max_upload_mb} MB per-upload limit.",
        413,
    )


@app.errorhandler(500)
def handle_internal_error(error):
    original = getattr(error, "original_exception", None)
    if original:
        logger.exception("Unhandled backend error", exc_info=original)
    return _json_error("The lite analysis service encountered an internal error.", 500)


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return _json_error(error.description, error.code or 500)
    logger.exception("Unhandled backend error")
    return _json_error("The lite analysis service encountered an internal error.", 500)


@app.get("/")
def root():
    return jsonify({
        "service": "MindCare Lite API",
        "status": "ok",
        "lite_mode": settings.lite_mode,
        "disclaimer": "Descriptive behavioral indicators only; not a medical diagnosis.",
    })


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "MindCare Lite API",
        "lite_mode": settings.lite_mode,
        "model_loading": False,
    })


@app.post("/api/analyze/text")
def analyze_text_route():
    payload, _is_json = _request_data()
    text = _get_text(payload, "text", "input_text", required=True)
    result = analyze_text(text, assessments=_assessments(payload))
    return _json_response_for_analysis(text=result)


@app.post("/api/analyze/vision")
def analyze_vision_route():
    payload, _is_json = _request_data()
    if _unsupported_video():
        raise ValueError("Video analysis is not available in lite mode; send a still image.")
    image_bytes, filename = _uploaded_bytes(
        ("image", "frame", "file"),
        {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    )
    base64_data = payload.get("image_base64", payload.get("frame_base64"))
    if image_bytes is None and base64_data is None:
        raise ValueError("Provide an image upload or image_base64/frame_base64.")
    result = analyze_image(image_bytes, base64_data, filename)
    return _json_response_for_analysis(vision=result)


@app.post("/api/analyze/audio")
def analyze_audio_route():
    payload, _is_json = _request_data()
    if _unsupported_video():
        raise ValueError("Video analysis is not available in lite mode.")
    audio_bytes, filename = _uploaded_bytes(
        ("audio", "file"),
        {".wav", ".mp3", ".ogg", ".webm", ".m4a"},
    )
    transcript = _get_text(payload, "transcript")
    result = analyze_audio(
        audio_bytes=audio_bytes,
        filename=filename,
        transcript=transcript,
        assessments=_assessments(payload),
    )
    text_result = result.get("text_analysis")
    return _json_response_for_analysis(
        text=text_result,
        audio=result,
    )


def _analyze_combined():
    payload, _is_json = _request_data()
    if _unsupported_video():
        raise ValueError("Video analysis is not available in lite mode; send text, an image, or audio.")
    text = _get_text(payload, "text")
    transcript = _get_text(payload, "transcript")
    text_content = " ".join(value for value in (text, transcript) if value)
    image_bytes, image_filename = _uploaded_bytes(
        ("image", "frame"),
        {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    )
    audio_bytes, audio_filename = _uploaded_bytes(
        ("audio",),
        {".wav", ".mp3", ".ogg", ".webm", ".m4a"},
    )
    image_base64 = payload.get("image_base64", payload.get("frame_base64"))
    if not (text_content or image_bytes or image_base64 or audio_bytes):
        raise ValueError("Send at least one of: text, transcript, image, or audio.")
    assessments = _assessments(payload)
    text_result = (
        analyze_text(text_content, assessments=assessments)
        if text_content
        else None
    )
    vision_result = (
        analyze_image(image_bytes, filename=image_filename)
        if image_bytes is not None
        else (
            analyze_image(base64_data=image_base64)
            if image_base64 is not None
            else None
        )
    )
    audio_result = (
        analyze_audio(
            audio_bytes=audio_bytes,
            filename=audio_filename,
            transcript=transcript,
            assessments=assessments,
            allow_external=False,
        )
        if audio_bytes is not None
        else None
    )
    return _json_response_for_analysis(
        text=text_result,
        vision=vision_result,
        audio=audio_result,
    )


@app.post("/api/analyze")
@app.post("/api/v1/analyze")
def analyze_route():
    return _analyze_combined()


@app.post("/api/analyze/multimodal")
def analyze_multimodal_route():
    return _analyze_combined()


@app.post("/api/chat")
def chat_route():
    payload, _is_json = _request_data()
    message = _get_text(payload, "message", required=True)
    if len(message) > MAX_CHAT_LENGTH:
        raise ValueError(f"message must be no more than {MAX_CHAT_LENGTH} characters.")
    analysis = analyze_text(message, allow_external=False)
    reply = supportive_reflection(message, allow_external=True)
    crisis = analysis["risk"]["flagged"]
    matches = [analysis["risk"]["indicator"]] if crisis else []
    return jsonify({
        "status": "success",
        "reply": reply,
        "answer": reply,
        "sources": [],
        "messages": [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ],
        "crisisTriggered": crisis,
        "crisisMatches": matches,
        "analysis": analysis,
        "disclaimer": "Supportive reflection only; not a medical diagnosis.",
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=settings.port)

