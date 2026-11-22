"""
scripts/doctor.py — "why doesn't it run on my machine?"  Checks Python, packages, ffmpeg, model files, port; prints a fix for every problem.
  python scripts/doctor.py          # exit code 1 if a REQUIRED item fails
"""
import importlib
import os
import shutil
import socket
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REQUIRED = [("numpy", "pip install numpy"), ("flask", "pip install flask flask-cors python-dotenv"), ("cv2", "pip install opencv-python-headless (or: pip install mediapipe)"),
            ("librosa", "pip install librosa soundfile"), ("soundfile", "pip install soundfile"), ("PIL", "pip install pillow")]
OPTIONAL = [("torch", "pip install torch  (needed for face/speech models and training)"), ("transformers", "pip install transformers"),
            ("mediapipe", "pip install mediapipe  (best face detection; Haar fallback otherwise)"), ("faster_whisper", "pip install faster-whisper  (Urdu speech recognition)"),
            ("sentence_transformers", "pip install sentence-transformers (multilingual embeddings; hash fallback otherwise)"),
            ("tensorflow", "pip install tensorflow==<the version your .h5 was trained with>  (text model)"), ("sklearn", "pip install scikit-learn"), ("jiwer", "pip install jiwer")]


def _res(name, level, detail, fix=""):
    return {"name": name, "level": level, "detail": detail, "fix": fix}


def check_python():
    v = sys.version_info
    if v < (3, 10):
        return _res("python", "FAIL", f"{v.major}.{v.minor} is too old", "install Python 3.10-3.12")
    if v >= (3, 13):
        return _res("python", "WARN", f"{v.major}.{v.minor}: TensorFlow does not support it yet", "use Python 3.11 in a venv: py -3.11 -m venv .venv")
    return _res("python", "PASS", f"{v.major}.{v.minor}.{v.micro}")


def check_import(mod, fix, required):
    try:
        m = importlib.import_module(mod)
        return _res(mod, "PASS", getattr(m, "__version__", "ok"))
    except Exception as exc:
        return _res(mod, "FAIL" if required else "WARN", f"not importable ({type(exc).__name__})", fix)


def check_ffmpeg():
    p = shutil.which("ffmpeg")
    return _res("ffmpeg", "PASS", p) if p else _res("ffmpeg", "WARN", "not on PATH (webm/m4a/mp3 recordings from the phone will fail)",
                                                    "Windows: winget install Gyan.FFmpeg  | macOS: brew install ffmpeg | Linux: apt install ffmpeg")


def check_files(root):
    b = os.path.join(root, "backend")
    items = [("text model (.h5/.pkl)", [os.path.join(b, "models", f) for f in ("expanded_9disorder_model.h5", "expanded_tokenizer.pkl", "expanded_labels.pkl")], "WARN",
              "copy your trained text artefacts to backend/models/ (or set MINDCARE_MODEL_DIR)"),
             ("face model", [os.path.join(b, "models", "face_ensemble", "config.json")], "WARN",
              "optional: fine-tuned model in backend/models/face_ensemble; otherwise the Hub model downloads once"),
             ("Urdu SER model", [os.path.join(b, "models", "audio", "urdu_ser", "config.json")], "WARN",
              "train it (ml/audio/train_urdu_ser.py) — until then Urdu speech emotion answers 'language_not_supported' (this is deliberate)"),
             ("MediaPipe models", [os.path.join(b, "mp_models", "face_landmarker.task")], "WARN",
              "optional offline copy of face_landmarker.task / blaze_face_short_range.tflite in backend/mp_models")]
    out = []
    for name, paths, lvl, fix in items:
        missing = [os.path.relpath(p, root) for p in paths if not os.path.exists(p)]
        out.append(_res(name, "PASS" if not missing else lvl, "found" if not missing else "missing: " + ", ".join(missing), "" if not missing else fix))
    return out


def check_port(port=5000):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return _res(f"port {port}", "PASS", "free")
    except OSError:
        return _res(f"port {port}", "WARN", "already in use (is the server already running?)", "stop the other process or set PORT=5001")
    finally:
        s.close()


def run_checks(root=ROOT):
    r = [check_python()]
    r += [check_import(m, f, True) for m, f in REQUIRED] + [check_import(m, f, False) for m, f in OPTIONAL]
    r += [check_ffmpeg()] + check_files(root) + [check_port()]
    r.append(_res("retention mode", "PASS", os.environ.get("MINDCARE_RETENTION", "dev") + (" (use 'consent' for volunteers/demo)" if os.environ.get("MINDCARE_RETENTION", "dev") == "dev" else "")))
    r.append(_res("API key", "PASS" if os.environ.get("MINDCARE_API_KEY") else "WARN", "set" if os.environ.get("MINDCARE_API_KEY") else "not set (open API — fine on a private LAN demo only)", "set MINDCARE_API_KEY for any shared server"))
    return r


def main() -> int:
    res = run_checks()
    icon = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}
    for r in res:
        print(f"{icon[r['level']]} {r['name']:<26} {r['detail']}" + (f"\n         fix: {r['fix']}" if r["fix"] and r["level"] != "PASS" else ""))
    fails = [r for r in res if r["level"] == "FAIL"]
    print(f"\n{len(fails)} required problem(s), {sum(r['level'] == 'WARN' for r in res)} warning(s).")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
