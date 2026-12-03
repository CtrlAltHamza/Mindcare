"""Longitudinal summaries of patient-reported screening and check-in records."""

from dataclasses import dataclass
from typing import Optional

from ..core.screening import score_delta


@dataclass(frozen=True)
class ScoreTrend:
    instrument: str
    latest_score: int
    previous_score: Optional[int]
    delta: Optional[int]
    direction: str


class LongitudinalTracker:
    def summarize(self, screening_history: list, checkin_history: list = None) -> dict:
        checkin_history = checkin_history or []
        grouped = {}
        for item in screening_history:
            grouped.setdefault(item["instrument"], []).append(item)
        trends = []
        for instrument, records in sorted(grouped.items()):
            records.sort(key=lambda item: item["submitted_at"])
            current = records[-1]
            previous = records[-2] if len(records) > 1 else None
            delta = score_delta(current, previous) if previous else None
            trends.append(ScoreTrend(
                instrument=instrument,
                latest_score=current["total"],
                previous_score=previous["total"] if previous else None,
                delta=delta,
                direction=("no_prior_measurement" if delta is None else
                           "increased" if delta > 0 else
                           "decreased" if delta < 0 else "unchanged"),
            ).__dict__ | {
                "trajectory": [
                    {
                        "screening_id": item["screening_id"],
                        "total": item["total"],
                        "submitted_at": item["submitted_at"],
                    }
                    for item in records
                ],
            })
        return {
            "screening_trends": trends,
            "risk_flags": [
                {
                    "screening_id": item["screening_id"],
                    "instrument": item["instrument"],
                    "flag": item["review_flag"],
                    "submitted_at": item["submitted_at"],
                }
                for item in screening_history if item.get("review_flag")
            ],
            "checkin_count": len(checkin_history),
            "session_history": checkin_history,
            "interpretation": "self-reported trends are descriptive and not diagnostic",
        }
