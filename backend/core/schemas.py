"""Stable structured screening output shapes."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ScoreBand:
    minimum: int
    maximum: int
    label: str


@dataclass(frozen=True)
class ScreeningScore:
    instrument: str
    total: int
    maximum: int
    band: str
    responses: Tuple[int, ...]
    review_flag: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "instrument": self.instrument,
            "total": self.total,
            "maximum": self.maximum,
            "band": self.band,
            "responses": list(self.responses),
            "review_flag": self.review_flag,
            "interpretation": "screening indicator only; not a diagnosis",
        }
