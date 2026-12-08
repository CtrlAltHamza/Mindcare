import csv
import io
import json
import os
import tempfile

os.environ.setdefault("MINDCARE_UPLOAD_DIR", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
import sys
sys.path.insert(0, "backend")

import app as A  # noqa: E402
from api import schemas as S  # noqa: E402
from modules.fusion import labels as FL  # noqa: E402
from modules.fusion.clinical_report import generate_clinical_report  # noqa: E402
from modules.fusion.runtime import LateFusion  # noqa: E402


def _wav():
    t = np.arange(16000 * 2) / 16000
    b = io.BytesIO()
    sf.write(b, (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 16000, format="WAV")
    b.seek(0)
    return b


def _fake_trace(emotion="happy", conf=0.9):
    probs = {e: (conf if e == emotion else (1 - conf) / 5) for e in FL.COMMON}
    return {"selected_emotion": emotion, "emotion_confidence": conf, "emotion_probabilities": probs, "safety_notice": None,
            "language_supported": True, "script_note": None, "clean_text": "x", "clean_tokens": [], "token_ids": [], "urgent": False}


# ── envelope, request id, v1 aliases ───────────────────────────────────────────────
def test_every_response_has_request_id_and_v1_alias_works():
    c = A.app.test_client()
    r = c.get("/api/v1/uploads", headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "abc123" and r.get_json()["request_id"] == "abc123"
    assert c.get("/api/uploads").get_json()["status"] == "success"
    e = c.post("/api/v1/predict", json={}).get_json()
    assert e["status"] == "error" and "request_id" in e                      # errors use the same envelope


# ── B3: API key + rate limit ───────────────────────────────────────────────────────
def test_api_key_protects_everything_except_health(monkeypatch):
    monkeypatch.setattr(A, "API_KEY", "secret")
    c = A.app.test_client()
    assert c.get("/api/uploads").status_code == 401
    assert c.get("/api/uploads", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/uploads", headers={"X-API-Key": "secret"}).status_code == 200
    assert c.get("/api/health").status_code in (200, 503)                     # health stays open (monitoring)


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(A, "RATE_LIMIT", "3/60")
    A._hits.clear()
    c = A.app.test_client()
    codes = [c.get("/api/uploads").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    assert c.get("/api/uploads").headers["Retry-After"] == "60"
    A._hits.clear()


# ── schemas ───────────────────────────────────────────────────────────────────────
def test_schema_validation_messages():
    assert S.validate_predict({"text": "  hello "}) == "hello"
    for bad in ({}, {"text": 5}, {"text": "x" * 9000}, "nope"):
        with pytest.raises(S.ValidationError):
            S.validate_predict(bad)
    assert S.validate_chat({"message": "hi"}) == ("hi", "global_companion_session")
    with pytest.raises(S.ValidationError):
        S.validate_label({"asset_id": "a", "emotion": "furious"}, FL.COMMON)
    assert S.validate_label({"asset_id": "a", "emotion": "SAD", "distress": "0.5"}, FL.COMMON) == ("a", "sad", 0.5)


# ── label mapping ───────────────────────────────────────────────────────────────────
def test_common_label_mapping_drops_surprise_and_renormalises():
    v = FL.to_common({"angry": 0.1, "disgust": 0.1, "fear": 0.1, "happy": 0.2, "neutral": 0.1, "sad": 0.1, "surprise": 0.3})
    assert abs(v.sum() - 1) < 1e-9 and v[FL.COMMON.index("frustrated")] == pytest.approx(0.1 / 0.7)
    assert FL.to_common({"surprise": 1.0}) is None and FL.to_common({}) is None
    a = FL.to_common({"anger": 0.5, "joy": 0.2, "calm": 0.2, "sadness": 0.1})
    assert FL.COMMON[int(np.argmax(a))] == "angry"


# ── fusion runtime ───────────────────────────────────────────────────────────────────
def _p(label, conf=0.9):
    v = np.full(6, (1 - conf) / 5)
    v[FL.COMMON.index(label)] = conf
    return v


def test_crisis_always_overrides_fusion():
    out = LateFusion().fuse({"text": _p("happy", 0.99)}, {"hit": True, "severity": "high", "matches": [{"phrase": "kill myself"}]})
    assert out["state"] == "crisis" and out["urgent"] and out["method"] == "crisis_override"


def test_abstain_when_unsure_or_nothing_usable():
    lf = LateFusion(abstain_threshold=0.5)
    flat = np.full(6, 1 / 6)
    assert lf.fuse({"text": flat})["abstain"] and lf.fuse({"text": flat})["state"] == "uncertain"
    empty = lf.fuse({})
    assert empty["abstain"] and empty["state"] is None


def test_disagreement_is_reported_not_hidden():
    out = LateFusion(abstain_threshold=0.1).fuse({"text": _p("happy", 0.9), "audio": _p("sad", 0.9)})
    assert out["disagreement"] is True and any("disagree" in n for n in out["notes"])
    agree = LateFusion(abstain_threshold=0.1).fuse({"text": _p("sad", 0.8), "audio": _p("sad", 0.8)})
    assert agree["state"] == "sad" and agree["disagreement"] is False


def test_semantic_salience_gates_neutral_text_and_confident_distress():
    fuser = LateFusion(abstain_threshold=0.1)
    clear = fuser.fuse({"text": _p("anxious", 0.9), "audio": _p("happy", 0.9)})
    neutral = np.full(6, 0.01)
    neutral[FL.COMMON.index("normal")] = 0.95
    fallback = fuser.fuse({"text": neutral, "audio": _p("sad", 0.9)})
    short_text = fuser.fuse(
        {"text": _p("anxious", 0.9), "audio": _p("sad", 0.9)},
        reliabilities={"text": 0.25, "audio": 1.0},
    )

    assert clear["state"] == "anxious"
    assert clear["modality_weights"]["text"] > clear["modality_weights"]["audio"]
    assert fallback["state"] == "sad"
    assert fallback["modality_weights"]["audio"] > fallback["modality_weights"]["text"]
    assert short_text["modality_weights"]["audio"] > short_text["modality_weights"]["text"]


def test_unverified_vision_is_excluded_and_divergence_is_reported_separately():
    fuser = LateFusion(abstain_threshold=0.1)
    excluded = fuser.fuse(
        {"vision": _p("happy", 0.99), "audio": _p("sad", 0.9)},
        reliabilities={"vision": 0.0, "audio": 1.0},
    )
    compared = fuser.fuse(
        {"vision": _p("happy", 0.9), "audio": _p("sad", 0.9)},
        visual_obs={"clinical_indicators": {"masked_affect": 0.8}},
        reliabilities={"vision": 0.8, "audio": 1.0},
    )

    assert "vision" not in excluded["modalities_used"]
    synthesis = compared["clinical_synthesis"]
    assert synthesis["masked_affect_signal"] is True
    assert synthesis["cross_modal_metrics"]["vision_audio"]["js_divergence"] > 0
    assert "vision_audio" in synthesis["cross_modal_divergence"]


def test_vision_reliability_requires_accepted_quality_and_detector_score():
    assert A._vision_reliability({
        "face_detected": True,
        "faces": [{
            "detector_confidence": 0.7,
            "quality": {"is_acceptable": True},
        }],
    }) == pytest.approx(0.7)
    assert A._vision_reliability({
        "face_detected": True,
        "faces": [{
            "detector_confidence": 0.99,
            "quality": {"is_acceptable": False},
        }],
    }) == 0.0
    assert A._vision_reliability({
        "face_detected": True,
        "frames_checked": 0,
        "face_confidence": 0.9,
    }) == 0.0


def test_clinical_report_aggregates_indicators_and_flags_masking_discrepancy():
    per = {
        "vision": {
            "emotion": "happy",
            "clinical_indicators": {"affective_flatness": 0.1, "masked_affect": 0.8},
        },
        "audio": {
            "emotion": "neutral",
            "clinical_indicators": {"vocal_monotony": 0.75, "vocal_strain_arousal": 0.2},
        },
        "text": {
            "selected_emotion": "sad",
            "clinical_indicators": {"cognitive_distortion_rate": 0.7},
        },
    }
    report = generate_clinical_report(per, {"state": "sad"}, None)
    assert 0.0 <= report["cross_modal_congruence"] <= 1.0
    assert report["clinical_indicators"]["aggregate"]["masked_affect"] == 0.8
    assert any("Cross-modal discrepancy:" in item for item in report["observations"])
    assert report["not_a_diagnosis"] is True
    assert report["stepped_care"]["tier"] == "MODERATE_MONITOR"
    assert generate_clinical_report({}, {}, None)["stepped_care"]["tier"] == "LOW_ROUTINE"
    high_report = generate_clinical_report(
        {"vision": {"clinical_indicators": {"masked_affect": 0.9}}}, {}, None
    )
    assert high_report["stepped_care"]["tier"] == "HIGH_CLINICAL_REFERRAL"
    crisis_report = generate_clinical_report(per, {"state": "crisis"}, {"hit": True})
    assert crisis_report["stepped_care"]["tier"] == "CRISIS_IMMEDIATE"
    assert crisis_report["clinician_summary_text"]


def test_clinical_report_uses_dedicated_text_indicators():
    report = generate_clinical_report({
        "text": {
            "emotion_probabilities": {"sad": 0.7, "anxious": 0.5},
            "clinical_indicators": {
                "affective_flatness": 0.9,
                "anxiety_hyperarousal": 0.6,
                "cognitive_distortion_rate": 0.4,
            },
        },
    }, {}, None)

    text_indicators = report["clinical_indicators"]["by_modality"]["text"]
    assert text_indicators == {
        "cognitive_distortion_rate": 0.4,
        "linguistic_worry_index": 0.6,
        "anhedonia_language_score": 0.7,
    }


def test_clinical_report_includes_visual_description_and_recognized_transcript():
    report = generate_clinical_report({
        "vision": {"visual_description": "1 face detected · primary facial expression: sad (44%)"},
        "audio": {"asr": {"text": "مجھے سکون چاہیے"}},
    }, {}, None)

    assert report["visual_description"] == (
        "1 face detected · primary facial expression: sad (44%)"
    )
    assert report["audio_transcript"] == "مجھے سکون چاہیے"


def test_audio_transcript_extractor_supports_asr_response_shapes():
    assert A._recognized_audio_transcript({"transcript": "recognized words"}) == "recognized words"
    assert A._recognized_audio_transcript({"transcription": {"text": "recognized words"}}) == "recognized words"
    assert A._recognized_audio_transcript({"urdu_transcript": "اردو الفاظ"}) == "اردو الفاظ"
    assert A._recognized_audio_transcript({"asr": {"text": "spoken words"}}) == "spoken words"


def test_clinical_report_adds_ranked_scale_correlates_when_provided():
    long_snippet = ("word " * 100) + "partial"
    matches = [
        {"document_name": "gad7_scale.txt", "score": 0.72, "text": "GAD reference text"},
        {"document_name": "other.txt", "score": 0.99, "text": "Unrelated reference"},
        {"document_name": "phq9_scale.txt", "score": 0.88, "text": long_snippet},
        {"document_name": "dsm5_multimodal_markers.txt", "score": 0.65, "text": "DSM reference text"},
    ]

    report = generate_clinical_report({}, {}, None, rag_matches=matches)

    assert [item["scale"] for item in report["clinical_scale_correlates"]] == [
        "PHQ-9",
        "GAD-7",
        "DSM-5",
    ]
    assert report["clinical_scale_correlates"][0]["score"] == 0.88
    preview = report["clinical_scale_correlates"][0]["snippet"]
    assert preview.startswith("word ") and preview.endswith("word") and len(preview) <= 500
    assert "PHQ-9" in report["clinician_summary_text"]
    assert "not a patient screening score" in report["clinician_summary_text"]
    assert "partial" not in report["clinician_summary_text"]
    assert "clinical_scale_correlates" not in generate_clinical_report({}, {}, None)


def test_analyze_queries_clinical_rag_and_degrades_gracefully(monkeypatch):
    monkeypatch.setattr(A, "MODEL_ERROR", None)
    monkeypatch.setattr(A, "predict_pipeline", lambda t: _fake_trace("sad", 0.9))
    monkeypatch.setattr(
        A,
        "calculate_clinical_indicators",
        lambda **kwargs: {"affective_flatness": 0.73},
    )
    query_calls = []

    class EmptyRag:
        def query(self, query, top_k):
            query_calls.append((query, top_k))
            return {"sources": []}

    monkeypatch.setattr(A, "get_rag_pipeline", lambda: EmptyRag())
    response = A.app.test_client().post(
        "/api/analyze",
        json={"text": "I am worried about my exams"},
    )

    result = response.get_json()["result"]
    assert response.status_code == 200
    assert query_calls[0][1] == 3
    assert "I am worried about my exams" in query_calls[0][0]
    assert "text.affective_flatness=0.73" in query_calls[0][0]
    assert "clinical_scale_correlates" not in result["clinical_report"]

    context_response = A.app.test_client().post(
        "/api/analyze",
        json={
            "text": "I am worried about my exams",
            "keystroke_metrics": {
                "wpm": 12,
                "backspace_count": 3,
                "backspace_rate": 0.3,
                "mean_pause_ms": 2400,
            },
            "local_hour": 2,
            "stroop_interference_ms": 125,
        },
    )
    context_report = context_response.get_json()["result"]["clinical_report"]
    context = context_report["clinical_indicators"]["by_modality"]["behavioral_context"]
    assert context["typing_agitation"] == 1.0
    assert context["typing_retardation"] > 0.5
    assert context["circadian_disruption"] == 1.0
    assert context["backspace_count"] == 3
    assert context["stroop_interference_ms"] == 125
    assert (
        context_report["clinical_indicators"]["severity_score"]
        == result["clinical_report"]["clinical_indicators"]["severity_score"]
    )

    multipart_response = A.app.test_client().post(
        "/api/v1/analyze",
        data={
            "text": "I am worried about my exams",
            "keystroke_metrics": json.dumps({"backspace_count": 2}),
            "local_hour": "3",
            "stroop_interference_ms": "80",
        },
    )
    multipart_context = multipart_response.get_json()["result"]["clinical_report"]
    multipart_indicators = multipart_context["clinical_indicators"]["by_modality"]["behavioral_context"]
    assert multipart_response.status_code == 200
    assert multipart_indicators["backspace_count"] == 2
    assert multipart_indicators["stroop_interference_ms"] == 80

    class PopulatedRag:
        def query(self, query, top_k):
            return {"sources": [
                {"document_name": "phq9_scale.txt", "score": 0.8, "text": "PHQ reference"},
                {"document_name": "gad7_scale.txt", "score": 0.7, "text": "GAD reference"},
                {"document_name": "dsm5_multimodal_markers.txt", "score": 0.6, "text": "DSM reference"},
                {"document_name": "phq9_scale.txt", "score": 0.99, "text": "Beyond top three"},
            ]}

    monkeypatch.setattr(A, "get_rag_pipeline", lambda: PopulatedRag())
    populated_response = A.app.test_client().post(
        "/api/analyze",
        json={"text": "I am worried about my exams"},
    )
    correlates = populated_response.get_json()["result"]["clinical_report"]["clinical_scale_correlates"]
    assert [item["score"] for item in correlates] == [0.8, 0.7, 0.6]

    class FailedRag:
        def query(self, query, top_k):
            raise RuntimeError("empty or unavailable vector store")

    monkeypatch.setattr(A, "get_rag_pipeline", lambda: FailedRag())
    failed_lookup_response = A.app.test_client().post(
        "/api/analyze",
        json={"text": "I am worried about my exams"},
    )
    assert failed_lookup_response.status_code == 200
    assert "clinical_scale_correlates" not in failed_lookup_response.get_json()["result"]["clinical_report"]


def test_trained_stacker_is_loaded_and_used(tmp_path):
    from ml.fusion import stack
    rng = np.random.RandomState(0)
    with open(tmp_path / "f.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "split"] + [f"{m}_present" for m in stack.MODS] + [f"{m}_p_{l}" for m in stack.MODS for l in FL.COMMON])
        for i in range(900):
            t = rng.randint(6)
            row, pres, probs = [i, FL.COMMON[t], "val" if i % 2 == 0 else "test"], [], []
            for noise in (1.2, 1.6, 1.0):
                z = rng.randn(6) * noise
                z[t] += 1.8
                p = np.exp(z) / np.exp(z).sum()
                pres.append(1)
                probs += [round(float(x), 5) for x in p]
            w.writerow(row + pres + probs)
    assert stack.main(["--data", str(tmp_path / "f.csv"), "--out", str(tmp_path / "o")]) == 0
    lf = LateFusion(str(tmp_path / "o" / "stacker.joblib"), 0.2)
    assert lf.stacker is not None
    out = lf.fuse({"text": _p("sad", 0.85), "vision": _p("sad", 0.7), "audio": _p("sad", 0.8)})
    assert out["method"] == "stacker" and out["state"] == "sad"


# ── /api/analyze end to end ─────────────────────────────────────────────────────────────
def test_analyze_text_with_fake_model_and_crisis_override(monkeypatch):
    monkeypatch.setattr(A, "MODEL_ERROR", None)
    monkeypatch.setattr(A, "predict_pipeline", lambda t: _fake_trace("happy", 0.95))
    c = A.app.test_client()
    ok = c.post("/api/v1/analyze", json={"text": "I had a lovely day"}).get_json()["result"]
    assert ok["fusion"]["state"] == "happy" and ok["fusion"]["modalities_used"] == ["text"]
    assert ok["clinical_report"]["stepped_care"]["tier"] == "LOW_ROUTINE"
    assert "clinical_indicators" in ok["per_modality"]["text"]
    assert ok["per_modality"]["text"]["input_text"] == "I had a lovely day"
    cr = c.post("/api/v1/analyze", json={"text": "I want to kill myself"}).get_json()["result"]
    assert cr["fusion"]["state"] == "crisis" and cr["safety_notice"]            # model said 'happy' but safety wins
    assert cr["clinical_report"]["stepped_care"]["tier"] == "CRISIS_IMMEDIATE"


def test_analyze_uses_empty_journal_for_spoken_urdu_transcript(monkeypatch):
    from modules.text import urdu_sentiment

    spoken_text = "mujhe bohat tension hai"

    class EmptyRag:
        def query(self, question, top_k):
            return {"sources": []}

    monkeypatch.setattr(
        A.inference,
        "analyze_audio_path",
        lambda *args, **kwargs: {
            "transcript": {"text": spoken_text},
            "emotion": "sad",
            "confidence": 0.8,
            "probabilities": {"sad": 0.8, "happy": 0.2},
        },
    )
    monkeypatch.setattr(urdu_sentiment, "is_urdu_text", lambda text: True)
    monkeypatch.setattr(
        urdu_sentiment,
        "analyze_urdu_sentiment",
        lambda text: {
            "selected_emotion": "sad",
            "emotion_confidence": 0.8,
            "emotion_probabilities": {"sad": 0.8, "happy": 0.2},
        },
    )
    monkeypatch.setattr(
        A,
        "predict_pipeline",
        lambda value: pytest.fail(f"empty journal text reached text inference: {value!r}"),
    )
    monkeypatch.setattr(A, "get_rag_pipeline", EmptyRag)

    response = A.app.test_client().post(
        "/api/analyze",
        data={"audio": (_wav(), "speech.wav")},
        content_type="multipart/form-data",
    )

    result = response.get_json()["result"]
    assert response.status_code == 200
    assert result["per_modality"]["audio"]["transcript"] == spoken_text
    assert result["per_modality"]["text"]["input_text"] == spoken_text
    assert result["per_modality"]["text"]["transcribed_from_audio"] is True
    indicators = result["per_modality"]["text"]["clinical_indicators"]
    assert {
        "anhedonia_language_score",
        "cognitive_distortion_rate",
        "linguistic_worry_index",
    }.issubset(indicators)
    assert "text" in result["fusion"]["modalities_used"]
    assert result["clinical_report"]["audio_transcript"] == spoken_text


def test_analyze_requires_some_input_and_validates():
    c = A.app.test_client()
    assert c.post("/api/analyze", json={}).status_code == 400
    assert c.post("/api/analyze", json={"text": 5}).status_code == 400
    assert c.post(
        "/api/analyze", json={"text": "hello", "local_hour": 24}
    ).status_code == 400
    assert c.post(
        "/api/analyze", json={"text": "hello", "local_hour": 2.5}
    ).status_code == 400
    assert c.post(
        "/api/analyze",
        json={"text": "hello", "keystroke_metrics": {"backspace_rate": 2}},
    ).status_code == 400


def test_chat_returns_stepped_care_and_offline_store_citations(monkeypatch):
    monkeypatch.setattr(A, "MODEL_ERROR", "model not loaded")
    monkeypatch.setattr(A, "_chat", None)
    queries = []

    class OfflineRag:
        def query(self, question, top_k):
            queries.append((question, top_k))
            return {
                "sources": [
                    {
                        "document_name": f"guide-{index}.txt",
                        "chunk_id": f"chunk-{index}",
                        "score": 0.9 - index / 10,
                        "text": "Reference excerpt",
                    }
                    for index in range(4)
                ]
            }

    monkeypatch.setattr(A, "get_rag_pipeline", lambda: OfflineRag())
    response = A.app.test_client().post(
        "/api/chat", json={"message": "mujhe bohat tension hai"}
    )

    payload = response.get_json()
    assert response.status_code == 200
    assert queries == [("mujhe bohat tension hai", 3)]
    assert payload["stepped_care"]["language"] == "Roman Urdu"
    assert payload["stepped_care"]["not_a_diagnosis"] is True
    assert len(payload["citations"]) == 3
    assert payload["citations"][0]["chunk_id"] == "chunk-0"


def test_analyze_audio_only_abstains_gracefully_and_respects_retention(monkeypatch):
    monkeypatch.setattr(A, "RETENTION", "off")
    r = A.app.test_client().post("/api/v1/analyze", data={"audio": (_wav(), "c.wav")}, content_type="multipart/form-data")
    res = r.get_json()["result"]
    assert r.status_code == 200 and res["fusion"]["abstain"] is True               # no ASR/SER in the sandbox -> honest abstain
    assert res["assets"][0]["retained"] is False and "audio" in res["per_modality"]


def test_analyze_image_without_face_abstains():
    import cv2
    ok, buf = cv2.imencode(".png", np.zeros((120, 160, 3), np.uint8))
    r = A.app.test_client().post("/api/v1/analyze", data={"image": (io.BytesIO(buf.tobytes()), "x.png")}, content_type="multipart/form-data")
    res = r.get_json()["result"]
    assert r.status_code == 200 and res["fusion"]["abstain"] and res["per_modality"]["vision"]["face_detected"] is False
