"""Personalized, non-diagnostic forecasts from behavioral-indicator history."""

from datetime import datetime, timezone
from math import ceil

import numpy as np


def _point_values(point):
    if isinstance(point, dict):
        value = next(
            (
                point[key]
                for key in ("risk_score", "risk_level", "value")
                if key in point
            ),
            None,
        )
        recorded_at = next(
            (
                point[key]
                for key in ("recorded_at", "created_at", "timestamp")
                if key in point
            ),
            None,
        )
    elif isinstance(point, (tuple, list)) and len(point) >= 2:
        recorded_at, value = point[0], point[1]
    else:
        return None

    try:
        score = float(value)
        if not np.isfinite(score):
            return None
        if isinstance(recorded_at, datetime):
            moment = recorded_at
        elif isinstance(recorded_at, str):
            moment = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
        else:
            return None
        if moment.tzinfo is not None:
            moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
        return moment, float(np.clip(score, 1.0, 8.0))
    except (TypeError, ValueError, OverflowError):
        return None


def forecast_patient_trajectory(history):
    """Forecast a bounded risk indicator from dated sessions, not a diagnosis."""
    points = []
    for item in history or []:
        parsed = _point_values(item)
        if parsed is not None:
            points.append(parsed)
    points.sort(key=lambda point: point[0])

    if not points:
        return {
            "personal_baseline": None,
            "current_risk": None,
            "current_baseline_delta": None,
            "slope_per_day": 0.0,
            "predicted_risk_7d": 1.0,
            "trend_direction": "STABLE",
            "early_warning_flag": False,
        }

    times = [point[0] for point in points]
    risks = np.asarray([point[1] for point in points], dtype=float)
    initial_count = min(len(points), max(2, int(ceil(len(points) * 0.4))))
    initial_risks = risks[:initial_count]
    calmest_count = max(1, int(ceil(initial_count * 0.5)))
    baseline = float(np.mean(np.sort(initial_risks)[:calmest_count]))

    days = np.asarray(
        [(moment - times[0]).total_seconds() / 86400.0 for moment in times],
        dtype=float,
    )
    weights = np.linspace(0.5, 1.5, len(points))
    centered_days = days - np.average(days, weights=weights)
    centered_risks = risks - np.average(risks, weights=weights)
    denominator = float(np.sum(weights * centered_days**2))
    slope = (
        float(np.sum(weights * centered_days * centered_risks) / denominator)
        if denominator > 0
        else 0.0
    )

    current = float(risks[-1])
    delta = current - baseline
    predicted = float(np.clip(current + slope * 7.0, 1.0, 8.0))
    trend = (
        "DETERIORATING"
        if slope > 0.05
        else "IMPROVING"
        if slope < -0.05
        else "STABLE"
    )
    return {
        "personal_baseline": round(baseline, 2),
        "current_risk": round(current, 2),
        "current_baseline_delta": round(delta, 2),
        "slope_per_day": round(slope, 4),
        "predicted_risk_7d": round(predicted, 2),
        "trend_direction": trend,
        "early_warning_flag": bool(
            predicted >= 5.0 or (delta >= 2.0 and slope > 0.0)
        ),
    }


__all__ = ["forecast_patient_trajectory"]
