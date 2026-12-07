import os
import sys
import tempfile
import threading

os.environ.setdefault("MINDCARE_UPLOAD_DIR", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import demo_check as DC  # noqa: E402
import doctor as DR  # noqa: E402


def test_doctor_reports_levels_and_actionable_fixes():
    res = DR.run_checks()
    by = {r["name"]: r for r in res}
    assert by["python"]["level"] in ("PASS", "WARN") and by["numpy"]["level"] == "PASS"
    for r in res:
        assert r["level"] in ("PASS", "WARN", "FAIL")
        if r["level"] != "PASS":
            assert r["fix"], f"{r['name']} has no fix hint"
    assert DR.check_import("definitely_not_a_module_xyz", "pip install it", True)["level"] == "FAIL"
    assert DR.check_import("definitely_not_a_module_xyz", "pip install it", False)["level"] == "WARN"


def test_demo_check_against_a_live_server():
    import app as A
    from werkzeug.serving import make_server
    from _api_v1_cases import _fake_trace                     # reuse the fake text model
    A.MODEL_ERROR = None
    A.predict_pipeline = lambda t: _fake_trace("happy", 0.9)
    srv = make_server("127.0.0.1", 0, A.app, threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = DC.run_checks(f"http://127.0.0.1:{srv.server_port}/api/v1")
    finally:
        srv.shutdown()
    by = {r["name"]: r for r in res}
    assert by["health"]["level"] in ("PASS", "WARN")
    assert by["text-en"]["level"] in ("PASS", "WARN")
    assert by["text-ur"]["level"] in ("PASS", "WARN")
    assert by["safety-en"]["level"] == "PASS" and by["safety-ur"]["level"] == "PASS"       # crisis path verified over real HTTP
    assert by["audio"]["level"] in ("PASS", "WARN") and by["image"]["level"] in ("PASS", "WARN")
    assert not [r for r in res if r["level"] == "FAIL"], res


def test_demo_check_reports_unreachable_server_as_fail():
    res = DC.run_checks("http://127.0.0.1:9/api/v1")
    assert res[0]["name"] == "health" and res[0]["level"] == "FAIL"


def test_monolith_uses_label_safe_classifier_and_returns_canonical_fer_order(monkeypatch):
    import inference
    from modules.image_emotion import model as M
    probs = {"angry": 0.01, "disgust": 0.01, "fear": 0.01, "happy": 0.9, "neutral": 0.03, "sad": 0.02, "surprise": 0.02}
    monkeypatch.setattr(M, "classify_faces_batch", lambda crops: [{"emotion": "happy", "confidence": 0.9, "probabilities": probs, "top3": []} for _ in crops])
    out = inference.EmotionClassifier().classify([np.zeros((50, 50, 3), np.uint8)])
    assert inference.FER_LABELS[int(np.argmax(out[0]))] == "happy" and abs(float(out[0].sum()) - 1) < 1e-5
    assert inference.FACE_CROP_PAD == 0.15


def test_monolith_surfaces_label_errors_instead_of_guessing(monkeypatch):
    import inference
    from modules.image_emotion import model as M

    def boom(crops):
        raise RuntimeError("Checkpoint output 0 is named 'LABEL_0'")
    monkeypatch.setattr(M, "classify_faces_batch", boom)
    ec = inference.EmotionClassifier()
    out = ec.classify([np.zeros((50, 50, 3), np.uint8)])
    assert np.isnan(out[0]).all() and "LABEL_0" in ec.error
