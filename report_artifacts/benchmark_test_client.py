"""Measure Flask route overhead using isolated storage and deterministic adapters.

The script deliberately stubs model, fusion, and RAG inference. Results are
HTTP/orchestration latency, not end-to-end model inference performance.
"""

from __future__ import annotations

import ast
import io
import json
import logging
import os
import statistics
import sys
import tempfile
import time
import types
from contextlib import redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
SAMPLES = 30
WARMUPS = 3
PROBABILITIES = {
    "angry": 0.05,
    "anxious": 0.10,
    "happy": 0.10,
    "normal": 0.65,
    "sad": 0.10,
}


def _install_isolated_portal_db(database_path: Path) -> None:
    """Load portal_db without its import-time initialization against accounts.db."""
    sys.path.insert(0, str(BACKEND))
    import modules

    source_path = BACKEND / "modules" / "portal_db.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "initialize_db"
        )
    ]
    ast.fix_missing_locations(tree)
    module = types.ModuleType("modules.portal_db")
    module.__file__ = str(source_path)
    module.__package__ = "modules"
    sys.modules["modules.portal_db"] = module
    modules.portal_db = module
    exec(compile(tree, str(source_path), "exec"), module.__dict__)
    module.DB_PATH = database_path
    module.initialize_db()


def _text_prediction(text: str) -> dict:
    return {
        "selected_emotion": "normal",
        "emotion_confidence": PROBABILITIES["normal"],
        "emotion_probabilities": dict(PROBABILITIES),
        "disorder_probabilities": {},
        "untrained_disorders": [],
        "clean_text": text,
        "clean_tokens": text.split(),
        "token_ids": [],
        "language_supported": True,
        "script_note": None,
        "safety_notice": None,
        "is_diagnosis": False,
    }


def _audio_result(path: str, **_kwargs) -> dict:
    return {
        "status": "success",
        "emotion": "normal",
        "confidence": PROBABILITIES["normal"],
        "probabilities": dict(PROBABILITIES),
        "transcript": "",
        "acoustic_features": {},
        "prosody": {},
        "clinical_indicators": {},
        "audio_path": path,
        "is_diagnosis": False,
    }


def _image_result(path: str, **_kwargs) -> tuple[dict, list]:
    return (
        {
            "status": "success",
            "face_detected": True,
            "num_faces": 1,
            "emotion": "normal",
            "dominant_emotion": "normal",
            "confidence": PROBABILITIES["normal"],
            "probabilities": dict(PROBABILITIES),
            "pose": {},
            "attention_regions": {},
            "clinical_indicators": {},
            "annotated_face_b64_uri": None,
            "is_diagnosis": False,
        },
        [],
    )


class _DeterministicFusion:
    def fuse(self, modalities, **_kwargs):
        used = sorted(modalities)
        return {
            "state": "normal",
            "probabilities": dict(PROBABILITIES),
            "modalities_used": used,
            "confidence": PROBABILITIES["normal"],
            "urgent": False,
            "is_diagnosis": False,
        }


class _DeterministicRAG:
    def query(self, question, **_kwargs):
        return {
            "status": "success",
            "question": question,
            "answer": "",
            "sources": [],
            "is_diagnosis": False,
        }


def _install_deterministic_adapters():
    import inference

    inference.warm_up = lambda: None
    inference.load_artifacts = lambda: {
        "emotions": list(PROBABILITIES),
        "disorders": [],
        "trained_disorders": [],
        "untrained_disorders": [],
        "folder": "deterministic-benchmark-adapter",
    }
    inference.predict_pipeline = _text_prediction
    inference.predict_batch = lambda texts: [_text_prediction(text) for text in texts]
    inference.status = lambda: {"available": False, "initialized": False}
    inference.analyze_audio_path = _audio_result
    inference.analyze_video_multimodal = lambda *_args, **_kwargs: {}

    triage = inference.get_orchestrator()
    triage.analyze_audio = _audio_result
    triage.analyze_image = _image_result
    triage.check_crisis = lambda *_args, **_kwargs: {
        "hit": False,
        "severity": "none",
        "score": 0.0,
        "matches": [],
    }
    triage._late_fusion = _DeterministicFusion()
    triage.configure_late_fusion = lambda *_args, **_kwargs: triage._late_fusion

    sys.modules.pop("app", None)
    import app as flask_app

    flask_app.API_KEY = ""
    logging.getLogger("mindcare.access").setLevel(logging.WARNING)
    flask_app._annotated_face_uri = lambda *_args, **_kwargs: None
    flask_app._audio_heatmap_uri = lambda *_args, **_kwargs: None
    flask_app._detect_au = lambda *_args, **_kwargs: {"available": False}
    flask_app.get_rag_pipeline = lambda: _DeterministicRAG()
    return flask_app


def _payloads():
    return {
        "health": lambda client: client.get("/api/v1/health"),
        "text": lambda client: client.post(
            "/api/v1/predict", json={"text": "A short synthetic wellbeing check-in."}
        ),
        "audio": lambda client: client.post(
            "/api/v1/audio/analyze",
            data={"audio": (io.BytesIO(b"synthetic audio"), "sample.wav")},
            content_type="multipart/form-data",
        ),
        "vision": lambda client: client.post(
            "/api/v1/image/predict",
            data={"image": (io.BytesIO(b"synthetic image"), "sample.png")},
            content_type="multipart/form-data",
        ),
        "multimodal_triage": lambda client: client.post(
            "/api/v1/analyze",
            data={
                "text": "A short synthetic wellbeing check-in.",
                "audio": (io.BytesIO(b"synthetic audio"), "sample.wav"),
                "image": (io.BytesIO(b"synthetic image"), "sample.png"),
            },
            content_type="multipart/form-data",
        ),
        "rag_retrieval": lambda client: client.post(
            "/api/v1/rag/query", json={"question": "wellbeing support"}
        ),
        "portal_reports": lambda client: client.get("/api/v1/portal/reports"),
    }


def main() -> int:
    logging.disable(logging.CRITICAL)
    os.environ.update(
        {
            "MINDCARE_API_KEY": "",
            "MINDCARE_RATE_LIMIT": "",
            "MINDCARE_RETENTION": "off",
            "MINDCARE_WARMUP_MULTIMODAL": "0",
            "MINDCARE_REQUIRE_VERIFIED": "0",
        }
    )
    with tempfile.TemporaryDirectory(prefix="mindcare-report-benchmark-") as temp:
        temp_root = Path(temp)
        os.environ["MINDCARE_UPLOAD_DIR"] = str(temp_root / "uploads")
        os.environ["MINDCARE_CARE_DB"] = str(temp_root / "care.sqlite3")
        os.environ["MINDCARE_MODEL_ROOT"] = str(temp_root / "models")
        results = {}
        with open(os.devnull, "w", encoding="utf-8") as quiet_output:
            with redirect_stdout(quiet_output):
                _install_isolated_portal_db(temp_root / "accounts.sqlite3")
                flask_app = _install_deterministic_adapters()
                client = flask_app.app.test_client()

                for name, request_fn in _payloads().items():
                    for _ in range(WARMUPS):
                        response = request_fn(client)
                        if response.status_code >= 400:
                            raise RuntimeError(
                                f"{name} warmup returned HTTP {response.status_code}: "
                                f"{response.get_data(as_text=True)[:500]}"
                            )

                    elapsed_ms = []
                    for _ in range(SAMPLES):
                        started = time.perf_counter()
                        response = request_fn(client)
                        elapsed_ms.append((time.perf_counter() - started) * 1000)
                        if response.status_code >= 400:
                            raise RuntimeError(
                                f"{name} returned HTTP {response.status_code}: "
                                f"{response.get_data(as_text=True)[:500]}"
                            )
                    sorted_ms = sorted(elapsed_ms)
                    p95_index = max(0, int(0.95 * (len(sorted_ms) - 1)))
                    results[name] = {
                        "method": "GET" if name in {"health", "portal_reports"} else "POST",
                        "path": {
                            "health": "/api/v1/health",
                            "text": "/api/v1/predict",
                            "audio": "/api/v1/audio/analyze",
                            "vision": "/api/v1/image/predict",
                            "multimodal_triage": "/api/v1/analyze",
                            "rag_retrieval": "/api/v1/rag/query",
                            "portal_reports": "/api/v1/portal/reports",
                        }[name],
                        "samples": SAMPLES,
                        "warmup_requests": WARMUPS,
                        "status": "PASS",
                        "average_latency_ms": round(statistics.fmean(elapsed_ms), 3),
                        "p95_latency_ms": round(sorted_ms[p95_index], 3),
                    }

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
