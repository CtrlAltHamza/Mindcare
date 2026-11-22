"""
ml/audio/asr_eval.py — AU1: measure Urdu ASR quality (WER / CER) on YOUR clips.

WHY: nobody can say "the ASR works" without a number from reference transcripts. Compare Whisper tiny/small/medium/large-v3
and with/without our pre-processing, then choose by measured WER vs latency.

Reference CSV : id,input,reference            (input = audio path; reference = manual Urdu transcript)
Option A      : --hyp hyp.csv  (id,hypothesis)  score transcripts produced by any tool
Option B      : --transcribe medium           run backend/modules/audio_emotion/urdu_asr.py (needs faster-whisper)

  python -m ml.audio.asr_eval --refs eval/datasets/urdu_asr_refs.csv --transcribe medium --name whisper_medium
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(ROOT, "eval", "results")


def normalize(text: str) -> str:
    """Score on a canonical form so spelling variants of the same word are not counted as errors."""
    t = unicodedata.normalize("NFKC", str(text))
    t = "".join({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ"}.get(c, c) for c in t)
    t = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f]", "", t)
    t = re.sub(r"[۔؟،؛!?.,;:\"'()\[\]«»\-–—]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def score(refs, hyps):
    import jiwer
    r = [normalize(x) for x in refs]
    h = [normalize(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]                       # jiwer cannot score empty references
    r, h = [r[i] for i in keep], [h[i] for i in keep]
    per = []
    for a, b in zip(r, h):
        per.append(jiwer.wer(a, b) if b else 1.0)
    return {"wer": float(jiwer.wer(r, h)), "cer": float(jiwer.cer(r, h)), "n": len(r),
            "per_utt_wer": per, "kept_idx": keep}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--hyp")
    ap.add_argument("--transcribe", help="Whisper size to run via urdu_asr.py (tiny/small/medium/large-v3)")
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    refs = list(csv.DictReader(open(a.refs, encoding="utf-8-sig", newline="")))
    hyps, lat = {}, []
    if a.hyp:
        hyps = {r["id"]: r["hypothesis"] for r in csv.DictReader(open(a.hyp, encoding="utf-8-sig", newline=""))}
    elif a.transcribe:
        sys.path.insert(0, os.path.join(ROOT, "backend"))
        import librosa
        from modules.audio_emotion.urdu_asr import UrduASR
        eng = UrduASR(size=a.transcribe)
        for r in refs:
            wave, _ = librosa.load(r["input"], sr=16000, mono=True)
            t0 = time.perf_counter()
            out = eng.transcribe(wave, 16000)
            lat.append((time.perf_counter() - t0) / max(len(wave) / 16000, 1e-3))        # real-time factor
            hyps[r["id"]] = out.get("text", "")
    else:
        print("give --hyp or --transcribe")
        return 2
    ids = [r["id"] for r in refs if r["id"] in hyps]
    res = score([r["reference"] for r in refs if r["id"] in hyps], [hyps[i] for i in ids])
    worst = sorted(zip(res["per_utt_wer"], [ids[i] for i in res["kept_idx"]]), reverse=True)[:10]
    out = {"module": "asr_urdu", "name": a.name, "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
           "n": res["n"], "wer": round(res["wer"], 4), "cer": round(res["cer"], 4),
           "rtf_mean": round(sum(lat) / len(lat), 3) if lat else None,
           "worst10_utterances": [{"id": i, "wer": round(w, 3)} for w, i in worst]}
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"asr_{a.name}_{out['timestamp_utc']}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("n", "wer", "cer", "rtf_mean")}), "\nsaved:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
