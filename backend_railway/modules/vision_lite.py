"""Bounded image validation and quality checks without face or emotion inference."""

import base64
import binascii
import io
import warnings
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend_railway.config import settings


MAX_IMAGE_PIXELS = 8_000_000
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _decode_base64(value: str) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("image_base64 must be a non-empty base64 string.")
    encoded = value.strip()
    if encoded.lower().startswith("data:"):
        if "," not in encoded:
            raise ValueError("image_base64 data URI is malformed.")
        encoded = encoded.split(",", 1)[1]
    max_encoded = ((settings.max_upload_mb * 1024 * 1024 + 2) // 3) * 4 + 8
    if len(encoded) > max_encoded:
        raise ValueError(f"Image exceeds the {settings.max_upload_mb} MB upload limit.")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("image_base64 must contain valid base64 data.") from None


def analyze_image(
    image_bytes: Optional[bytes] = None,
    base64_data: Optional[str] = None,
    filename: str = "",
) -> Dict[str, Any]:
    if image_bytes is None and base64_data is not None:
        image_bytes = _decode_base64(base64_data)
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("An image file or image_base64 frame is required.")
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise ValueError(f"Image exceeds the {settings.max_upload_mb} MB upload limit.")
    if filename:
        import os

        extension = os.path.splitext(filename)[1].lower()
        if extension and extension not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(
                "Unsupported image format. Use PNG, JPEG, WebP, or BMP."
            )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as source:
                width, height = source.size
                if width <= 0 or height <= 0:
                    raise ValueError("Image dimensions must be positive.")
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image dimensions exceed the lite-mode limit.")
                if source.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
                    raise ValueError("Unsupported image format.")
                source.load()
                sample = source.convert("RGB")
                sample.thumbnail((256, 256))
                pixels = np.asarray(sample, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError("Uploaded data is not a valid supported image.") from None
    brightness = round(float(pixels.mean()) / 255.0, 4)
    aspect_ratio = round(width / height, 4)
    quality_notes = []
    if brightness < 0.12:
        quality_notes.append("Image is very dark; visual quality may be limited.")
    elif brightness > 0.92:
        quality_notes.append("Image is very bright; visual quality may be limited.")
    if aspect_ratio < 0.5 or aspect_ratio > 2.0:
        quality_notes.append("Unusual aspect ratio; check that the frame is correctly oriented.")
    return {
        "status": "validated",
        "lite_mode": True,
        "available": True,
        "width": int(width),
        "height": int(height),
        "aspect_ratio": aspect_ratio,
        "brightness": brightness,
        "face_detected": None,
        "emotion": None,
        "inference_performed": False,
        "quality_notes": quality_notes,
        "message": (
            "Image format, dimensions, brightness, and aspect were checked. "
            "This lite service does not infer faces, emotion, or clinical state from images."
        ),
    }

