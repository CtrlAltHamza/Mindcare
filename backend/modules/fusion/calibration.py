"""Bounded, dependency-light probability calibration shared by model outputs."""
import math
from typing import Mapping, Optional


MIN_TEMPERATURE = 0.25
MAX_TEMPERATURE = 5.0


def bounded_temperature(
    value,
    default: float = 1.0,
    minimum: float = MIN_TEMPERATURE,
    maximum: float = MAX_TEMPERATURE,
) -> float:
    """Return a finite positive temperature clipped to configured safe bounds."""
    low, high = float(minimum), float(maximum)
    if not math.isfinite(low) or not math.isfinite(high) or low <= 0.0 or high < low:
        raise ValueError("Temperature bounds must be finite, positive, and ordered.")
    try:
        fallback = float(default)
    except (TypeError, ValueError):
        fallback = 1.0
    if not math.isfinite(fallback) or fallback <= 0.0:
        fallback = 1.0
    fallback = min(high, max(low, fallback))
    try:
        candidate = float(value)
    except (TypeError, ValueError):
        candidate = fallback
    if not math.isfinite(candidate) or candidate <= 0.0:
        candidate = fallback
    return min(high, max(low, candidate))


def normalize_probabilities(probabilities: Optional[Mapping]) -> Optional[dict]:
    """Drop invalid entries and normalize the remaining nonnegative probability mass."""
    if not isinstance(probabilities, Mapping):
        return None
    values = {}
    for label, value in probabilities.items():
        if isinstance(value, bool):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric) and numeric >= 0.0:
            values[label] = numeric
    total = math.fsum(values.values())
    if not values or total <= 1e-12:
        return None
    return {label: value / total for label, value in values.items()}


def temperature_scale_probabilities(
    probabilities: Optional[Mapping],
    temperature,
    default: float = 1.0,
    minimum: float = MIN_TEMPERATURE,
    maximum: float = MAX_TEMPERATURE,
) -> Optional[dict]:
    """Normalize then temperature-scale a distribution with stable log-space arithmetic."""
    normalized = normalize_probabilities(probabilities)
    if normalized is None:
        return None
    temp = bounded_temperature(temperature, default, minimum, maximum)
    if temp == 1.0:
        return normalized

    log_values = {
        label: math.log(value) / temp
        for label, value in normalized.items()
        if value > 0.0
    }
    offset = max(log_values.values())
    scaled = {
        label: math.exp(log_values[label] - offset) if label in log_values else 0.0
        for label in normalized
    }
    total = math.fsum(scaled.values())
    if total <= 1e-12:
        return None
    return {label: value / total for label, value in scaled.items()}
