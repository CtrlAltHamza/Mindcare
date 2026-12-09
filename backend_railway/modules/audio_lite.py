"""Audio upload validation and transcript-only text analysis."""

import os
from typing import Any, Dict, Optional

from backend_railway.config import settings
from backend_railway.modules.text_triage import analyze_text


ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".webm", ".m4a"}


def analyze_audio(
    audio_bytes: Optional[bytes] = None,
    filename: str = "",
    transcript: Optional[str] = None,
    assessments: Optional[Dict[str, Any]] = None,
    allow_external: bool = True,
) -> Dict[str, Any]:
    transcript_text = ""
    if transcript is not None:
        if not isinstance(transcript, str):
            raise ValueError("transcript must be a string.")
        transcript_text = transcript.strip()
        if len(transcript_text) > 8000:
            raise ValueError("transcript must be no more than 8000 characters.")
    if audio_bytes is not None:
        if not isinstance(audio_bytes, bytes) or not audio_bytes:
            raise ValueError("Audio upload is empty.")
        if len(audio_bytes) > settings.max_upload_mb * 1024 * 1024:
            raise ValueError(f"Audio exceeds the {settings.max_upload_mb} MB upload limit.")
        extension = os.path.splitext(filename)[1].lower()
        if extension not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError("Unsupported audio format. Use WAV, MP3, OGG, WebM, or M4A.")
        audio_status = "uploaded_untranscribed"
        message = (
            "Audio upload was size- and format-validated. Lite mode does not decode or "
            "transcribe audio; provide a transcript to receive text indicators."
        )
    elif transcript_text:
        audio_status = "transcript_only"
        message = "Transcript checked with deterministic lite text rules; no audio model was loaded."
    else:
        raise ValueError("Provide an audio file or a non-empty transcript.")
    text_result = (
        analyze_text(
            transcript_text,
            assessments=assessments,
            allow_external=allow_external,
        )
        if transcript_text
        else None
    )
    return {
        "status": audio_status,
        "lite_mode": True,
        "available": audio_bytes is not None,
        "inference_performed": False,
        "transcript": transcript_text,
        "text_analysis": text_result,
        "emotion": text_result.get("selected_emotion") if text_result else None,
        "probabilities": text_result.get("emotion_probabilities") if text_result else None,
        "clinical_indicators": text_result.get("clinical_indicators", {}) if text_result else {},
        "message": message,
    }

