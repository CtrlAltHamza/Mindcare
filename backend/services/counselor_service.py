"""Counselor caseload, review, and follow-up coordination."""


class CounselorCoordinationService:
    def __init__(self, repository):
        self.repository = repository

    def caseload(self, counselor_id: str) -> list:
        if self.repository.get_counselor(counselor_id) is None:
            raise ValueError("counselor profile does not exist")
        return self.repository.list_caseload(counselor_id)

    def triage_queue(self, counselor_id: str) -> list:
        if self.repository.get_counselor(counselor_id) is None:
            raise ValueError("counselor profile does not exist")
        return self.repository.get_triage_queue(counselor_id)

    def submit_review(self, counselor_id: str, patient_id: str, note_text: str,
                      screening_id=None, follow_up_status="pending") -> dict:
        return self.repository.record_review(
            counselor_id,
            patient_id,
            note_text,
            screening_id=screening_id,
            follow_up_status=follow_up_status,
        )

    def update_follow_up(self, counselor_id: str, review_id: str,
                         status: str) -> dict:
        return self.repository.update_follow_up_status(
            counselor_id, review_id, status
        )

    def resolve_triage_item(self, counselor_id: str, screening_id: str,
                            status: str = "reviewed") -> None:
        self.repository.update_triage_status(counselor_id, screening_id, status)
