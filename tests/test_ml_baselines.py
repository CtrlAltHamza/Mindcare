import csv
import glob
import json
import os

import numpy as np
import soundfile as sf
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.model_eval]

from eval import harness, make_splits
from ml.audio import asr_eval, baseline_ser
from ml.text import baseline_tfidf
from ml.vision import baseline_eval


def _write_manifest(path, rows):
    rows = make_splits.make_splits(rows, group_regex=rows[0].pop("_regex", ""))
    make_splits.check_no_leakage(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "input", "label", "group", "split"], extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            r["id"] = str(i)
            w.writerow(r)


def _last_json(tmp):
    return json.load(open(sorted(glob.glob(str(tmp / "*.json")))[-1], encoding="utf-8"))


def test_text_baseline_runs_end_to_end_on_urdu_and_english(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS", str(tmp_path))
    sad = ["میں بہت اداس ہوں", "مجھے بہت دکھ ہے", "i feel so sad and alone", "everything feels hopeless"]
    hap = ["میں بہت خوش ہوں", "آج کا دن بہت اچھا ہے", "i feel so happy today", "everything is wonderful"]
    rng = np.random.RandomState(0)
    rows = [{"input": (sad if k % 2 == 0 else hap)[rng.randint(4)] + f" w{rng.randint(50)}", "label": "sad" if k % 2 == 0 else "happy",
             "group": f"author{a}"} for a in range(14) for k in range(6)]
    m = tmp_path / "text.csv"
    _write_manifest(m, rows)
    assert baseline_tfidf.main(["--manifest", str(m), "--name", "t", "--out-dir", str(tmp_path / "run")]) == 0
    d = _last_json(tmp_path)
    assert d["module"] == "text" and d["metrics"]["macro_f1_answered"] >= 0.8 and "ece" in d["metrics"]


def test_audio_baseline_is_speaker_independent_and_learns_pitch(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS", str(tmp_path))
    rng = np.random.RandomState(1)
    rows = []
    for s in range(12):
        os.makedirs(tmp_path / f"spk{s}", exist_ok=True)
        for lab, f0 in (("low", 130.0), ("high", 320.0)):
            for k in range(3):
                t = np.arange(int(16000 * 1.2)) / 16000
                y = 0.3 * np.sin(2 * np.pi * (f0 * (1 + 0.05 * rng.randn())) * t) + 0.02 * rng.randn(len(t))
                p = str(tmp_path / f"spk{s}" / f"{lab}{k}.wav")
                sf.write(p, y.astype(np.float32), 16000)
                rows.append({"input": p, "label": lab})
    rows[0]["_regex"] = r"(spk\d+)"
    m = tmp_path / "audio.csv"
    _write_manifest(m, rows)
    assert baseline_ser.main(["--manifest", str(m), "--name", "svm", "--out-dir", str(tmp_path / "run")]) == 0
    assert _last_json(tmp_path)["metrics"]["macro_f1_answered"] >= 0.8


def test_asr_wer_is_computed_on_normalised_urdu(tmp_path, monkeypatch):
    monkeypatch.setattr(asr_eval, "RESULTS", str(tmp_path))
    refs = ["میں بہت خوش ہوں", "آج موسم اچھا ہے", "مجھے بہت دکھ ہے"]
    hyps = ["میں بہت خوش ہوں", "آج موسم برا ہے", "مجھے بہت دُکھ ہے۔"]                # 1 wrong word; diacritic + punctuation ignored
    r, h = tmp_path / "r.csv", tmp_path / "h.csv"
    csv.writer(open(r, "w", newline="", encoding="utf-8")).writerows([["id", "input", "reference"]] + [[i, "x.wav", t] for i, t in enumerate(refs)])
    csv.writer(open(h, "w", newline="", encoding="utf-8")).writerows([["id", "hypothesis"]] + [[i, t] for i, t in enumerate(hyps)])
    assert asr_eval.main(["--refs", str(r), "--hyp", str(h), "--name", "unit"]) == 0
    d = json.load(open(glob.glob(str(tmp_path / "asr_unit_*.json"))[0], encoding="utf-8"))
    assert abs(d["wer"] - 1 / 12) < 1e-3 and d["n"] == 3


def test_vision_label_order_diagnosis_flags_swapped_classes(tmp_path, capsys):
    p = tmp_path / "preds.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "pred"])
        for i in range(10):
            w.writerow([i, "happy", "sad"])
            w.writerow([i, "sad", "happy"])
            w.writerow([i, "angry", "angry"])
    baseline_eval.diagnose(str(p))
    assert "LABEL-ORDER WARNING" in capsys.readouterr().out
