import sys

sys.path.insert(0, "backend")

from modules.fusion.forecaster import forecast_patient_trajectory
from modules.fusion.clinical_report import generate_clinical_report


def _history(scores):
    return [
        {"risk_score": score, "recorded_at": f"2026-01-{day:02d}T00:00:00+00:00"}
        for day, score in enumerate(scores, start=1)
    ]


def test_forecast_uses_personal_baseline_and_detects_direction():
    worsening = forecast_patient_trajectory(_history([2, 2, 3, 4, 5]))
    improving = forecast_patient_trajectory(_history([6, 5, 4, 3, 2]))

    assert worsening["personal_baseline"] == 2
    assert worsening["current_baseline_delta"] == 3
    assert worsening["trend_direction"] == "DETERIORATING"
    assert worsening["early_warning_flag"] is True
    assert improving["trend_direction"] == "IMPROVING"
    assert 1 <= worsening["predicted_risk_7d"] <= 8


def test_forecast_handles_empty_history_and_context_is_not_diagnostic_severity():
    assert forecast_patient_trajectory([]) == {
        "personal_baseline": None,
        "current_risk": None,
        "current_baseline_delta": None,
        "slope_per_day": 0.0,
        "predicted_risk_7d": 1.0,
        "trend_direction": "STABLE",
        "early_warning_flag": False,
    }

    report = generate_clinical_report(
        {
            "behavioral_context": {
                "clinical_indicators": {
                    "typing_agitation": 0.8,
                    "circadian_disruption": 1.0,
                }
            }
        },
        {},
        None,
    )
    assert report["clinical_indicators"]["aggregate"]["typing_agitation"] == 0.8
    assert report["clinical_indicators"]["severity_score"] == 0.0
    assert any("late-night observation window" in item for item in report["observations"])
