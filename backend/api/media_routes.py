"""Dedicated API endpoints for video emotion analysis and Urdu speech SER."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

import inference

media_bp = Blueprint("media_analysis", __name__)


@contextmanager
def _temporary_uploads(uploads):
    paths = {}
    try:
        for field, upload, kind in uploads:
            if upload is None or not upload.filename:
                continue
            extension = Path(secure_filename(upload.filename)).suffix.lower()
            if extension not in inference.ALLOWED_EXTENSIONS[kind]:
                raise ValueError(f"Unsupported {kind} file extension: {extension or '(none)'}")
            suffix = extension or (".mp4" if kind == "video" else ".wav")
            with tempfile.NamedTemporaryFile(
                suffix=suffix, prefix="mindcare_api_", delete=False
            ) as temp_file:
                paths[field] = temp_file.name
            upload.save(paths[field])
        yield paths
    finally:
        for path in paths.values():
            if os.path.exists(path):
                os.unlink(path)


def _file(*keys):
    for key in keys:
        upload = request.files.get(key)
        if upload is not None and upload.filename:
            return upload
    return None


def _missing_upload():
    return jsonify({"status": "error", "error": "A media file is required."}), 400


@media_bp.route("/api/v1/audio/ser", methods=["POST"])
def audio_ser():
    upload = _file("audio", "file")
    if upload is None:
        return _missing_upload()
    try:
        with _temporary_uploads([("audio", upload, "audio")]) as paths:
            from modules.audio_emotion.predictor import predict_bytes

            result = predict_bytes(
                Path(paths["audio"]).read_bytes(),
                filename_hint=Path(paths["audio"]).name,
                language=request.form.get("language", "urdu"),
            )
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400

    if result.get("status") != "success":
        return jsonify({
            "status": "error",
            "error": result.get("reason") or result.get("status") or "Audio analysis failed.",
            "result": result,
        }), 422
    return jsonify({"status": "success", "result": result})


@media_bp.route("/api/v1/video/analyze", methods=["POST"])
def video_analyze():
    video = _file("video", "file")
    if video is None:
        return _missing_upload()
    audio = _file("audio")
    uploads = [("video", video, "video")]
    if audio is not None:
        uploads.append(("audio", audio, "audio"))
    try:
        with _temporary_uploads(uploads) as paths:
            from modules.video_emotion import analyze_video

            result = analyze_video(
                paths["video"],
                audio_path=paths.get("audio"),
                asr=request.form.get("asr", "1") != "0",
            )
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 422
    return jsonify({"status": "success", "result": result})


@media_bp.route("/api/v1/video/av-similarity", methods=["POST"])
def video_av_similarity():
    video = _file("video", "file")
    if video is None:
        return _missing_upload()
    audio = _file("audio")
    uploads = [("video", video, "video")]
    if audio is not None:
        uploads.append(("audio", audio, "audio"))
    try:
        with _temporary_uploads(uploads) as paths:
            from modules.video_emotion import analyze_video

            result = analyze_video(
                paths["video"],
                audio_path=paths.get("audio"),
                asr=False,
            )
    except ValueError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 422
    similarity_payload = {
        "audio_visual_similarity": result["audio_visual_similarity"],
        "frames_checked": result["vision"]["frames_checked"],
        "audio_available": result["audio_raw"].get("status") == "success",
        "diagnostics": result["diagnostics"],
    }
    fusion = result.get("audio_semantic_fusion")
    weights = fusion.get("weights") if isinstance(fusion, dict) else None
    if isinstance(weights, dict):
        if "semantic" in weights:
            similarity_payload["w_text"] = weights["semantic"]
        if "acoustic" in weights:
            similarity_payload["w_audio"] = weights["acoustic"]
    return jsonify({
        "status": "success",
        "result": similarity_payload,
    })
