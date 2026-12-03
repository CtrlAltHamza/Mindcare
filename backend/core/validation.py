"""Input validation shared by screening services."""

from .exceptions import CareValidationError


INSTRUMENT_LENGTHS = {"PHQ-9": 9, "GAD-7": 7}


def validate_responses(instrument: str, responses) -> tuple:
    canonical = str(instrument).strip().upper().replace("PHQ9", "PHQ-9").replace(
        "GAD7", "GAD-7"
    )
    if canonical not in INSTRUMENT_LENGTHS:
        raise CareValidationError("instrument must be PHQ-9 or GAD-7")
    if not isinstance(responses, (list, tuple)):
        raise CareValidationError("responses must be a list of integer values")
    if len(responses) != INSTRUMENT_LENGTHS[canonical]:
        raise CareValidationError(
            f"{canonical} requires exactly {INSTRUMENT_LENGTHS[canonical]} responses"
        )
    if any(isinstance(value, bool) or not isinstance(value, int) or value not in range(4)
           for value in responses):
        raise CareValidationError("each response must be an integer from 0 to 3")
    return canonical, tuple(responses)
