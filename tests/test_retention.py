import io
import os
import sys
import tempfile

os.environ.setdefault("MINDCARE_UPLOAD_DIR", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

import app as A  # noqa: E402  (backend/app.py)


def _wav():
    t = np.arange(16000 * 2) / 16000
    b = io.BytesIO()
    sf.write(b, (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 16000, format="WAV")
    b.seek(0)
    return b


def _post(client, headers=None):
    r = client.post("/api/audio/analyze", data={"audio": (_wav(), "clip.wav")}, content_type="multipart/form-data", headers=headers or {})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["result"]["asset"]


def _exists(asset):
    return os.path.exists(os.path.join(A.REGISTRY.root, asset["stored_as"]))


def test_retention_off_deletes_after_analysis(monkeypatch):
    monkeypatch.setattr(A, "RETENTION", "off")
    a = _post(A.app.test_client())
    assert a["retained"] is False and not _exists(a) and A.REGISTRY.get(a["asset_id"]) is None


def test_consent_mode_keeps_only_with_consent(monkeypatch):
    monkeypatch.setattr(A, "RETENTION", "consent")
    c = A.app.test_client()
    no = _post(c)
    yes = _post(c, {"X-MindCare-Consent": "1"})
    assert no["retained"] is False and not _exists(no)
    assert yes["retained"] is True and _exists(yes)


def test_dev_mode_keeps_and_user_can_delete(monkeypatch):
    monkeypatch.setattr(A, "RETENTION", "dev")
    c = A.app.test_client()
    a = _post(c)
    assert a["retained"] is True and _exists(a)
    assert c.delete(f"/api/uploads/{a['asset_id']}").status_code == 200
    assert not _exists(a) and c.delete(f"/api/uploads/{a['asset_id']}").status_code == 404


def test_health_reports_retention_mode(monkeypatch):
    monkeypatch.setattr(A, "RETENTION", "consent")
    assert A.app.test_client().get("/api/health").get_json()["retention"] == "consent"
