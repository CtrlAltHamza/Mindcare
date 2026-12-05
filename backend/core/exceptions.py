"""Exceptions shared by the additive backend services."""


class CareValidationError(ValueError):
    """Raised when a screening or repository input violates its contract."""


class ConsentRequiredError(PermissionError):
    """Raised when a data operation lacks the required recorded consent."""
