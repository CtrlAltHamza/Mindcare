"""backend/api/schemas.py — request validation (B2). Dependency-free; raises ValidationError -> HTTP 400 with a readable message."""
from typing import Any, Optional, Tuple


class ValidationError(ValueError):
    pass


def clean_text(value: Any, *, field: str = "text", max_len: int = 8000, required: bool = False) -> str:
    if value is None:
        if required:
            raise ValidationError(f'"{field}" is required.')
        return ""
    if not isinstance(value, str):
        raise ValidationError(f'"{field}" must be a string.')
    v = value.strip()
    if required and not v:
        raise ValidationError(f'"{field}" is required.')
    if len(v) > max_len:
        raise ValidationError(f'"{field}" is too long (max {max_len} characters).')
    return v


def validate_predict(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise ValidationError("JSON object expected.")
    return clean_text(payload.get("text"), required=True)


def validate_analyze_text(value: Any) -> str:
    return clean_text(value, required=False)


def validate_chat(payload: Any) -> Tuple[str, str]:
    if not isinstance(payload, dict):
        raise ValidationError("JSON object expected.")
    msg = clean_text(payload.get("message"), field="message", max_len=4000, required=True)
    sid = str(payload.get("session_id") or "global_companion_session")[:64]
    return msg, sid


def validate_label(payload: Any, emotions) -> Tuple[str, Optional[str], Optional[float]]:
    if not isinstance(payload, dict):
        raise ValidationError("JSON object expected.")
    aid = clean_text(payload.get("asset_id"), field="asset_id", required=True, max_len=64)
    emo = payload.get("emotion")
    if emo is not None and str(emo).lower() not in emotions:
        raise ValidationError(f'"emotion" must be one of {list(emotions)}.')
    ds = payload.get("distress")
    if ds is not None:
        try:
            ds = float(ds)
        except (TypeError, ValueError):
            raise ValidationError('"distress" must be a number in [0,1].') from None
        if not 0.0 <= ds <= 1.0:
            raise ValidationError('"distress" must be in [0,1].')
    return aid, (str(emo).lower() if emo is not None else None), ds
