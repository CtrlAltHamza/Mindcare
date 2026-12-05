"""Framework-neutral API controller for the additive screening service."""


def create_screening_response(service, payload: dict, *, model_signal=None) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("request body must be an object")
    if "model_signal" in payload:
        raise ValueError("model_signal must be supplied by a trusted server-side adapter")
    return service.screen(
        payload.get("instrument", ""),
        payload.get("responses"),
        patient_id=payload.get("patient_id"),
        model_signal=model_signal,
        guidance_query=payload.get("guidance_query"),
    )
