"""Calibration status helpers; missing calibration is never presented as valid."""

import math


def build_model_signal(*, model_id: str, classes, trained: bool,
                       calibrated: bool, ece=None, probabilities=None) -> dict:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(trained, bool) or not isinstance(calibrated, bool):
        raise ValueError("trained and calibrated must be boolean values")
    if calibrated and not trained:
        raise ValueError("an untrained model cannot be marked calibrated")
    if not isinstance(classes, (list, tuple)) or any(
        not isinstance(label, str) or not label.strip() for label in classes
    ):
        raise ValueError("classes must contain non-empty strings")
    if ece is not None and (
        isinstance(ece, bool) or not isinstance(ece, (int, float))
        or not math.isfinite(float(ece)) or not 0.0 <= float(ece) <= 1.0
    ):
        raise ValueError("ECE must be a finite value between 0 and 1")
    if probabilities is not None:
        if not isinstance(probabilities, dict) or any(
            not isinstance(label, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
            for label, value in probabilities.items()
        ):
            raise ValueError("probabilities must map labels to finite values in [0, 1]")
    status = (
        "untrained" if not trained else
        "ready" if calibrated else "uncalibrated"
    )
    return {
        "model_id": model_id,
        "classes": list(classes),
        "trained": bool(trained),
        "calibrated": bool(calibrated),
        "ece": None if ece is None else float(ece),
        "probabilities": probabilities,
        "status": status,
        "interpretation": "behavioral model signal only; not a diagnosis",
    }
