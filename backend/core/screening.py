"""Non-diagnostic PHQ-9 and GAD-7 scoring and trend helpers."""

from .schemas import ScoreBand, ScreeningScore
from .validation import validate_responses


_BANDS = {
    "PHQ-9": (
        ScoreBand(0, 4, "minimal"),
        ScoreBand(5, 9, "mild"),
        ScoreBand(10, 14, "moderate"),
        ScoreBand(15, 19, "moderately_severe"),
        ScoreBand(20, 27, "severe"),
    ),
    "GAD-7": (
        ScoreBand(0, 4, "minimal"),
        ScoreBand(5, 9, "mild"),
        ScoreBand(10, 14, "moderate"),
        ScoreBand(15, 21, "severe"),
    ),
}


def score_screening(instrument: str, responses) -> ScreeningScore:
    canonical, values = validate_responses(instrument, responses)
    total = sum(values)
    band = next(item.label for item in _BANDS[canonical]
                if item.minimum <= total <= item.maximum)
    review_flag = None
    if canonical == "PHQ-9" and values[8] > 0:
        review_flag = "item_9_endorsed_requires_prompt_human_follow_up"
    elif band == "severe":
        review_flag = "severe_screening_band_requires_human_review"
    return ScreeningScore(
        instrument=canonical,
        total=total,
        maximum=len(values) * 3,
        band=band,
        responses=values,
        review_flag=review_flag,
    )


def score_delta(current: dict, previous: dict) -> int:
    if current.get("instrument") != previous.get("instrument"):
        raise ValueError("score deltas require the same screening instrument")
    return int(current["total"]) - int(previous["total"])
