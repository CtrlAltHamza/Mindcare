import pytest

from backend.core.exceptions import ConsentRequiredError, CareValidationError
from backend.core.screening import score_delta, score_screening
from backend.api.screening import create_screening_response
from backend.repositories.sqlite_care_repository import SQLiteCareRepository
from backend.services.counselor_service import CounselorCoordinationService
from backend.services.longitudinal_service import LongitudinalService
from backend.services.rag_engine import RAGEngine
from backend.services.screening_service import ScreeningService


def test_phq9_gad7_bands_and_review_flags():
    phq = score_screening("PHQ9", [0, 1, 1, 1, 1, 1, 0, 0, 0])
    assert (phq.instrument, phq.total, phq.band) == ("PHQ-9", 5, "mild")
    assert phq.review_flag is None

    item_nine = score_screening("PHQ-9", [0, 0, 0, 0, 0, 0, 0, 0, 1])
    assert item_nine.review_flag == "item_9_endorsed_requires_prompt_human_follow_up"

    gad = score_screening("GAD-7", [3, 3, 3, 3, 3, 0, 0])
    assert (gad.total, gad.band) == (15, "severe")
    assert gad.review_flag == "severe_screening_band_requires_human_review"


def test_screening_validation_and_instrument_specific_delta():
    with pytest.raises(CareValidationError):
        score_screening("PHQ-9", [0] * 8)
    with pytest.raises(CareValidationError):
        score_screening("GAD-7", [0, 1, 2, 3, True, 0, 0])
    with pytest.raises(ValueError):
        score_delta({"instrument": "PHQ-9", "total": 4},
                    {"instrument": "GAD-7", "total": 2})


def test_rag_citations_and_service_separates_evidence():
    engine = RAGEngine()
    passages = engine.retrieve("WHO depression screening symptom")
    assert passages
    assert all(item["citation"]["url"].startswith("https://") for item in passages)
    assert engine.format_citations(passages)[0].startswith("[1] ")

    result = ScreeningService(rag_engine=engine).screen(
        "GAD-7", [0] * 7, guidance_query="anxiety GAD-7"
    )
    assert result["structured_screening"]["instrument"] == "GAD-7"
    assert result["ml_model_signal"]["status"] == "not_provided"
    assert result["ml_model_signal"]["ece"] is None
    assert result["grounded_guidance"]["citations"]
    assert "not a medical diagnosis" in result["disclaimer"]


def test_repository_consent_crud_triage_and_longitudinal_queries(tmp_path):
    repo = SQLiteCareRepository(tmp_path / "care.sqlite3")
    repo.create_patient(
        "pseudonymous-1", screening_consent=True, storage_consent=True,
        privacy_flags={"share_with_counselor": True},
    )
    repo.create_counselor("counselor-1", "Counselor", {"specialty": "wellbeing"})
    repo.assign_counselor("pseudonymous-1", "counselor-1")
    coordinator = CounselorCoordinationService(repo)
    assert coordinator.caseload("counselor-1")[0]["patient_id"] == "pseudonymous-1"
    assert repo.get_counselor("counselor-1")["profile"]["specialty"] == "wellbeing"

    service = ScreeningService(repository=repo)
    first = service.screen("PHQ-9", [0] * 9, patient_id="pseudonymous-1")
    second = service.screen(
        "PHQ-9", [0, 0, 0, 0, 0, 0, 0, 0, 1], patient_id="pseudonymous-1"
    )
    repo.record_checkin("pseudonymous-1", entry_type="checkin", mood_rating=3)
    assert len(repo.get_screening_history("pseudonymous-1")) == 2
    assert repo.get_triage_queue("counselor-1")[0]["screening_id"] == second[
        "structured_screening"
    ]["screening_id"]
    review = repo.record_review(
        "counselor-1", "pseudonymous-1", "Follow up", second["structured_screening"]["screening_id"]
    )
    assert review["follow_up_status"] == "pending"
    assert coordinator.update_follow_up(
        "counselor-1", review["review_id"], "scheduled"
    )[
        "follow_up_status"
    ] == "scheduled"
    assert repo.get_reviews("counselor-1", "pseudonymous-1")[0][
        "follow_up_status"
    ] == "scheduled"

    trends = LongitudinalService(repo).patient_trends("pseudonymous-1")
    assert trends["screening_trends"][0]["delta"] == 1
    assert [point["total"] for point in trends["screening_trends"][0]["trajectory"]] == [0, 1]
    assert trends["risk_flags"][0]["flag"].startswith("item_9_endorsed")
    assert trends["checkin_count"] == 1
    assert trends["session_history"][0]["entry_type"] == "checkin"
    assert first["structured_screening"]["total"] == 0

    repo.create_patient(
        "no-consent", screening_consent=False, storage_consent=False
    )
    with pytest.raises(ConsentRequiredError):
        service.screen("PHQ-9", [0] * 9, patient_id="no-consent")

    updated = repo.update_patient_consent(
        "no-consent", screening_consent=True, storage_consent=True
    )
    assert updated["screening_consent"] and updated["storage_consent"]
    coordinator.resolve_triage_item(
        "counselor-1", second["structured_screening"]["screening_id"]
    )
    assert coordinator.triage_queue("counselor-1") == []
    repo.set_assignment_status("pseudonymous-1", "counselor-1", False)
    with pytest.raises(CareValidationError):
        repo.record_review("counselor-1", "pseudonymous-1", "Not assigned")
    repo.update_patient_consent(
        "pseudonymous-1", screening_consent=True, storage_consent=False
    )
    with pytest.raises(ConsentRequiredError):
        repo.get_screening_history("pseudonymous-1")


def test_repository_supports_shared_in_memory_database():
    repo = SQLiteCareRepository(":memory:")
    repo.create_patient("memory-only", screening_consent=True, storage_consent=True)
    assert repo.get_patient("memory-only")["storage_consent"] is True
    repo.close()


def test_model_signal_does_not_invent_calibration():
    result = ScreeningService().screen(
        "PHQ-9", [0] * 9,
        model_signal={"trained": True, "calibrated": False, "ece": None},
    )
    assert result["ml_model_signal"]["trained"] is True
    assert result["ml_model_signal"]["calibrated"] is False
    assert result["ml_model_signal"]["ece"] is None
    assert result["ml_model_signal"]["status"] == "uncalibrated"
    with pytest.raises(ValueError):
        ScreeningService().screen(
            "PHQ-9", [0] * 9,
            model_signal={"trained": True, "calibrated": True, "ece": 2.0},
        )


def test_api_accepts_only_trusted_model_signals():
    service = ScreeningService()
    result = create_screening_response(
        service,
        {"instrument": "PHQ-9", "responses": [0] * 9},
        model_signal={"model_id": "cpu-test", "classes": ["calm"],
                      "trained": True, "calibrated": True, "ece": 0.02},
    )
    assert result["ml_model_signal"]["status"] == "ready"
    with pytest.raises(ValueError):
        create_screening_response(
            service,
            {"instrument": "PHQ-9", "responses": [0] * 9,
             "model_signal": {"trained": True}},
        )
