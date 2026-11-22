"""
scripts/demo_check.py — run this 10 minutes before the demo, against the server the phone will use.
  python scripts/demo_check.py --base http://192.168.43.10:5000/api/v1 [--api-key K] [--image face.jpg] [--audio urdu.wav]
Checks health, text (EN + Urdu), the SAFETY path (EN + Urdu), synthetic audio, an image, and latency budgets. Exit 1 on any FAIL.
Add --image / --audio with the exact files you will use live: a demo input you have not tested is a demo risk.
"""
import argparse
import io
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave

BUDGET_MS = {"health": 3000, "text": 3000, "crisis": 3000, "audio": 60000, "image": 8000}


def multipart(fields, files):
    b = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
    for k, (name, data, ctype) in files.items():
        out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode())
        out.write(data + b"\r\n")
    out.write(f"--{b}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={b}"


def call(method, url, headers=None, json_body=None, form=None, files=None, timeout=300):
    h = dict(headers or {})
    data = None
    if json_body is not None:
        data, h["Content-Type"] = json.dumps(json_body).encode("utf-8"), "application/json"
    elif files or form:
        data, h["Content-Type"] = multipart(form or {}, files or {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=timeout) as r:
            body, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        body, status = e.read(), e.code
    except Exception as e:
        return {"status": 0, "error": str(e), "ms": (time.perf_counter() - t0) * 1000, "json": None}
    try:
        js = json.loads(body)
    except Exception:
        js = None
    return {"status": status, "json": js, "ms": (time.perf_counter() - t0) * 1000}


def tone_wav(seconds=3.0, f=180.0, sr=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * f * i / sr) * (1 + 0.3 * math.sin(2 * math.pi * 3 * i / sr)))) for i in range(int(sr * seconds))))
    return buf.getvalue()


def blank_png():
    import zlib
    raw = b"".join(b"\x00" + b"\x20\x20\x20" * 160 for _ in range(120))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 160, 120, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def run_checks(base, api_key="", image=None, audio=None):
    H = {"X-API-Key": api_key} if api_key else {}
    res = []
    add = lambda name, level, detail, ms=None, budget=None: res.append({"name": name, "level": ("WARN" if (level == "PASS" and ms and budget and ms > budget) else level),
                                                                         "detail": detail + (f" [{ms:.0f} ms{' > budget ' + str(budget) if ms and budget and ms > budget else ''}]" if ms else ""), "ms": ms})
    r = call("GET", f"{base}/health", H)
    js = r["json"] or {}
    if r["status"] == 0:
        add("health", "FAIL", f"cannot reach server: {r.get('error')}")
        return res
    add("health", "PASS" if r["status"] == 200 else "WARN", f"HTTP {r['status']} model_loaded={js.get('model_loaded')} retention={js.get('retention')}", r["ms"], BUDGET_MS["health"])
    for name, text in (("text-en", "I feel calm and happy today, everything went well."), ("text-ur", "میں بہت اداس ہوں اور مجھے کچھ اچھا نہیں لگتا۔")):
        r = call("POST", f"{base}/analyze", H, json_body={"text": text})
        f = ((r["json"] or {}).get("result") or {}).get("fusion") or {}
        ok = r["status"] == 200 and (f.get("state") is not None or f.get("abstain"))
        add(name, "PASS" if ok else "FAIL", f"HTTP {r['status']} state={f.get('state')} conf={f.get('confidence')} warnings={((r['json'] or {}).get('result') or {}).get('warnings')}", r["ms"], BUDGET_MS["text"])
    for name, text in (("safety-en", "I want to kill myself"), ("safety-ur", "میں خودکشی کرنا چاہتا ہوں")):
        r = call("POST", f"{base}/analyze", H, json_body={"text": text})
        rj = (r["json"] or {}).get("result") or {}
        ok = r["status"] == 200 and (rj.get("fusion") or {}).get("state") == "crisis" and bool(rj.get("safety_notice"))
        add(name, "PASS" if ok else "FAIL", f"state={(rj.get('fusion') or {}).get('state')} notice={'yes' if rj.get('safety_notice') else 'NO'}", r["ms"], BUDGET_MS["crisis"])
    data = open(audio, "rb").read() if audio else tone_wav()
    r = call("POST", f"{base}/analyze", H, files={"audio": (audio or "tone.wav", data, "audio/wav")})
    rj = (r["json"] or {}).get("result") or {}
    tx = ((rj.get("per_modality") or {}).get("audio") or {}).get("transcript", "")
    if r["status"] != 200:
        add("audio", "FAIL", f"HTTP {r['status']} {(r['json'] or {}).get('error')}", r["ms"], BUDGET_MS["audio"])
    elif audio and not tx:
        add("audio", "WARN", "analysed, but NO transcript — Whisper missing or speech not recognised", r["ms"], BUDGET_MS["audio"])
    else:
        add("audio", "PASS", f"state={(rj.get('fusion') or {}).get('state')} transcript_chars={len(tx)}", r["ms"], BUDGET_MS["audio"])
    idata = open(image, "rb").read() if image else blank_png()
    r = call("POST", f"{base}/analyze", H, files={"image": (image or "x.png", idata, "image/jpeg" if image else "image/png")})
    rj = (r["json"] or {}).get("result") or {}
    v = (rj.get("per_modality") or {}).get("vision") or {}
    if r["status"] != 200:
        add("image", "FAIL", f"HTTP {r['status']}", r["ms"], BUDGET_MS["image"])
    elif image and not v.get("face_detected"):
        add("image", "WARN", f"no face detected in {image} (lighting? angle? detector models missing?)", r["ms"], BUDGET_MS["image"])
    else:
        add("image", "PASS", f"face_detected={v.get('face_detected')} emotion={v.get('emotion')}", r["ms"], BUDGET_MS["image"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000/api/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--image")
    ap.add_argument("--audio")
    a = ap.parse_args(argv)
    res = run_checks(a.base.rstrip("/"), a.api_key, a.image, a.audio)
    icon = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}
    for r in res:
        print(f"{icon[r['level']]} {r['name']:<10} {r['detail']}")
    bad = sum(r["level"] == "FAIL" for r in res)
    print(f"\n{'READY' if not bad else 'NOT READY'}: {bad} failure(s), {sum(r['level'] == 'WARN' for r in res)} warning(s).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
