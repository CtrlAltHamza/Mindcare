"""
eval/harness.py — ONE evaluation entry point for text, vision and audio (task D5).

  # 1) score predictions produced by ANY tool (CSV: id,true,pred[,p_<label>...][,latency_ms])
  python -m eval.harness score --preds preds.csv --module vision --level L1 --name vit_v1 --labels angry,disgust,fear,happy,neutral,sad,surprise

  # 2) run a backend module over a manifest split and score it
  python -m eval.harness run --adapter vision --manifest eval/datasets/manifests/vision_v1.csv --split test --name vit_v1

Writes eval/results/<module>_<level>_<name>_<timestamp>.json (+ appends eval/results/runs.csv). EVERY number shown in the
report or slides must come from one of these files. Levels follow the generalisation ladder: L0 random, L1 subject-
independent, L2 cross-dataset, L3 own-in-the-wild, L4 perturbation.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from . import metrics as M

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def read_preds(path: str, labels: Optional[List[str]]):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("predictions file is empty")
    pcols = [c for c in rows[0] if c.startswith("p_")]
    if labels is None:
        labels = [c[2:] for c in pcols] if pcols else sorted({r["true"] for r in rows})
    return rows, pcols, labels


def evaluate(rows: List[Dict[str, str]], pcols: List[str], labels: List[str], target_precision: float = 0.9) -> Dict:
    y_true = [r["true"] for r in rows]
    y_pred = [r["pred"] if r["pred"] else M.ABSTAIN for r in rows]
    answered = [i for i, p in enumerate(y_pred) if p != M.ABSTAIN]
    n, na = len(rows), len(answered)
    cm_all = M.confusion_matrix(y_true, y_pred, labels)                       # abstain lands in the extra column
    res: Dict = {"n": n, "answered": na, "coverage": round(na / n, 4) if n else 0.0,
                 "macro_f1_strict": round(M.macro_f1_from_cm(cm_all, labels), 4),
                 "accuracy_strict": round(M.accuracy(y_true, y_pred), 4),
                 "per_class_strict": M.per_class(cm_all, labels),
                 "class_support": {label: int(cm_all[i].sum()) for i, label in enumerate(labels)},
                 "confusion_matrix_strict": cm_all.tolist(),
                 "confusion_labels_strict": list(labels) + [M.ABSTAIN]}
    if na:
        yt_a, yp_a = [y_true[i] for i in answered], [y_pred[i] for i in answered]
        cm = M.confusion_matrix(yt_a, yp_a, labels)
        res.update({"macro_f1_answered": round(M.macro_f1_from_cm(cm, labels), 4),
                    "accuracy_answered": round(M.accuracy(yt_a, yp_a), 4),
                    "per_class": M.per_class(cm, labels), "confusion_matrix": cm[:, :len(labels)].tolist(),
                    "confusion_labels": list(labels)})
        lo, hi = M.bootstrap_ci(lambda a, b: M.macro_f1_from_cm(M.confusion_matrix(a, b, labels), labels), yt_a, yp_a, n=500)
        res["macro_f1_answered_ci95"] = [round(lo, 4), round(hi, 4)]
    if pcols and na:
        order = [c[2:] for c in pcols]
        probs = np.array([[float(rows[i][c] or 0.0) for c in pcols] for i in answered])
        y_idx = np.array([order.index(y_true[i]) if y_true[i] in order else -1 for i in answered])
        ok = y_idx >= 0
        if ok.any():
            probs, y_idx = probs[ok], y_idx[ok]
            res["ece"] = round(M.ece(probs, y_idx), 4)
            res["abstention_policy"] = M.threshold_for_precision(probs, y_idx, target_precision)
    lat = [float(r["latency_ms"]) for r in rows if r.get("latency_ms")]
    if lat:
        res["latency"] = M.latency_stats(lat)
    return res


def save_result(module: str, level: str, name: str, result: Dict, meta: Dict) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    payload = {"module": module, "split": level, "name": name, "timestamp_utc": stamp, "git_commit": git_commit(),
               **meta, "metrics": result}
    path = os.path.join(RESULTS, f"{module}_{level}_{name}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    log = os.path.join(RESULTS, "runs.csv")
    new = not os.path.exists(log)
    with open(log, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "module", "level", "name", "git_commit", "n", "coverage", "macro_f1_answered",
                        "macro_f1_strict", "accuracy_answered", "ece", "manifest_hash", "seed", "file"])
        w.writerow([stamp, module, level, name, payload["git_commit"], result["n"], result["coverage"],
                    result.get("macro_f1_answered", ""), result["macro_f1_strict"], result.get("accuracy_answered", ""),
                    result.get("ece", ""), meta.get("manifest_hash", ""), meta.get("seed", ""), os.path.basename(path)])
    return path


# ── adapters: call the real backend modules over a manifest ─────────────────────
def _adapter_vision(row: Dict[str, str], labels: List[str]) -> Dict:
    if row.get("input_is_face_crop", "").strip().lower() in {"1", "true", "yes"}:
        import cv2
        from modules.image_emotion.model import classify_faces_batch

        image = cv2.imread(row["input"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode aligned face crop: {row['input']}")
        result = classify_faces_batch([image])[0]
        return {"pred": result["emotion"], "probs": result["probabilities"]}
    from modules.image_emotion.predictor import predict
    r = predict(row["input"])
    return {"pred": r.get("emotion") or "", "probs": r.get("probabilities", {})}


def _adapter_audio(row: Dict[str, str], labels: List[str]) -> Dict:
    from modules.audio_emotion.predictor import predict
    language = row.get("language") or None
    if language and language.strip().lower() == "ur":
        language = "urdu"
    r = predict(row["input"], language=language)
    if r.get("status") != "success" or not r.get("emotion"):
        return {"pred": "", "probs": {}}
    return {"pred": r["emotion"], "probs": r.get("probabilities", {})}


def _adapter_text(row: Dict[str, str], labels: List[str]) -> Dict:
    from inference import predict_pipeline
    r = predict_pipeline(row["input"])
    return {"pred": r["selected_emotion"], "probs": r["emotion_probabilities"]}


ADAPTERS = {"vision": _adapter_vision, "audio": _adapter_audio, "text": _adapter_text}


def _print_summary(res: Dict, path: str) -> None:
    print(json.dumps({k: res[k] for k in res if k in ("n", "coverage", "macro_f1_answered", "macro_f1_strict", "ece")}, indent=1))
    print("saved:", path)


def cmd_run(a) -> int:
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    with open(a.manifest, "r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not a.split or r.get("split") == a.split]
    labels = a.labels.split(",") if a.labels else sorted({r["label"] for r in rows})
    fn = ADAPTERS[a.adapter]
    out_rows = []
    for r in rows:
        t0 = time.perf_counter()
        try:
            o = fn(r, labels)
        except Exception as exc:                                  # one bad file must not abort the run
            print(f"  ! {r.get('id')}: {type(exc).__name__}: {exc}")
            o = {"pred": "", "probs": {}}
        row = {"id": r.get("id", ""), "true": r["label"], "pred": o["pred"],
               "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        for l in labels:
            row[f"p_{l}"] = o["probs"].get(l, 0.0)
        out_rows.append(row)
    res = evaluate(out_rows, [f"p_{l}" for l in labels], labels, a.target_precision)
    path = save_result(a.adapter, a.level, a.name, res, {"manifest": a.manifest, "manifest_hash": sha256_file(a.manifest),
                                                         "seed": a.seed, "data_split": a.split, "labels": labels})
    with open(path.replace(".json", ".preds.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    _print_summary(res, path)
    return 0


def cmd_score(a) -> int:
    rows, pcols, labels = read_preds(a.preds, a.labels.split(",") if a.labels else None)
    res = evaluate(rows, pcols, labels, a.target_precision)
    path = save_result(a.module, a.level, a.name, res, {"preds_file": a.preds, "manifest_hash": sha256_file(a.preds),
                                                        "seed": a.seed, "labels": labels})
    _print_summary(res, path)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--name", required=True, help="short run name, e.g. vit_v1")
    common.add_argument("--level", default="L1", help="generalisation level: L0..L5")
    common.add_argument("--labels", default="")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--target-precision", type=float, default=0.9)
    s = sub.add_parser("score", parents=[common])
    s.add_argument("--preds", required=True)
    s.add_argument("--module", required=True, choices=["text", "vision", "audio", "fusion"])
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--adapter", required=True, choices=sorted(ADAPTERS))
    r.add_argument("--manifest", required=True)
    r.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    return cmd_score(a) if a.cmd == "score" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
