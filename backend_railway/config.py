"""Environment-backed settings for the lightweight Render service."""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)


def _integer_setting(
    name: str, default: int, minimum: int = 1, maximum: Optional[int] = None
) -> int:
    try:
        value = max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default
    return min(value, maximum) if maximum is not None else value


def _timeout_setting() -> float:
    try:
        value = float(os.environ.get("INFERENCE_TIMEOUT_SEC", "10"))
    except (TypeError, ValueError):
        return 10.0
    return min(10.0, max(0.1, value))


@dataclass(frozen=True)
class Settings:
    port: int
    mistral_api_key: str
    groq_api_key: str
    gemini_api_key: str
    inference_timeout_sec: float
    max_upload_mb: int
    lite_mode: bool


settings = Settings(
    port=_integer_setting("PORT", 10000, maximum=65535),
    mistral_api_key=os.environ.get("MISTRAL_API_KEY", "").strip(),
    groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
    gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
    inference_timeout_sec=_timeout_setting(),
    max_upload_mb=_integer_setting("MAX_UPLOAD_MB", 5, maximum=5),
    lite_mode=os.environ.get("MINDCARE_LITE_MODE", "1").strip().lower()
    not in {"0", "false", "no"},
)

