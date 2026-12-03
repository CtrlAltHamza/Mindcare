"""Service boundary for consented longitudinal record summaries."""

from ..modules.longitudinal_tracker import LongitudinalTracker


class LongitudinalService:
    def __init__(self, repository, tracker=None):
        self.repository = repository
        self.tracker = tracker or LongitudinalTracker()

    def patient_trends(self, patient_id: str) -> dict:
        patient = self.repository.get_patient(patient_id)
        if patient is None:
            raise ValueError("patient profile does not exist")
        if not patient["storage_consent"]:
            raise PermissionError("storage consent is required")
        return self.tracker.summarize(
            self.repository.get_screening_history(patient_id),
            self.repository.get_checkin_history(patient_id),
        )
