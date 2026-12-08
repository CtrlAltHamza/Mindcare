from __future__ import annotations

from _api_v1_cases import (
    test_api_key_protects_everything_except_health,
    test_rate_limit_returns_429_with_retry_after,
)
from _portal_api_cases import *
from _portal_report_cases import (
    test_clinical_report_forwards_full_payload_to_base_counsellor,
    test_counsellor_bootstrap_returns_caseload_shape,
    test_patient_chat_returns_grounded_reply,
    test_student_full_report_history_includes_structured_report,
)
from _retention_cases import *
from _workspace_auth_cases import *
from modules.safety.crisis import detect


def test_safety_triage_detects_urdu_and_roman_urdu_crisis_language():
    urdu = detect("میں خودکشی کرنا چاہتا ہوں")
    roman_urdu = detect("ab jeene ka koi maqsad nahi raha, khudkushi karne ka dil karta hai")

    assert urdu["hit"] is True
    assert roman_urdu["hit"] is True
