import csv
import json
import os
import sys

import numpy as np

from eval import crisis_eval
from ml.casestudy import agreement as AG, prepare_sheet, timeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from modules.safety import crisis as crisis_module  # noqa: E402
from modules.safety.crisis import detect  # noqa: E402

DEV = os.path.join(os.path.dirname(__file__), "..", "backend", "modules", "safety", "crisis_testset.csv")


def test_dev_set_explicit_recall_and_false_positive_rate():
    res = crisis_eval.evaluate(list(csv.DictReader(open(DEV, encoding="utf-8", newline=""))))
    assert res["recall_explicit"] >= 0.95, res["missed"]
    assert res["false_positive_rate"] == 0.0, res["false_positives"]
    assert res["recall_indirect"] > 0.8, res["missed"]


def test_negation_idiom_and_protective_handling():
    assert detect("I would never kill myself")["hit"] is False
    assert detect("I'm dying laughing at this")["hit"] is False
    assert detect("I want to kill myself")["hit"] is True
    assert detect("I don't want to live anymore")["hit"] is True               # inherent negation = ideation, NOT protective
    assert detect("I don't want to die")["hit"] is False
    assert detect("میں مرنا نہیں چاہتا")["hit"] is False and detect("میں جینا نہیں چاہتا")["hit"] is True
    assert detect("وہ ہنس ہنس کر مر گیا")["hit"] is False
    assert detect("I can't go on the trip")["hit"] is False and detect("I can't go on anymore")["hit"] is True


def test_trace_reports_blanked_and_negated_spans(monkeypatch):
    monkeypatch.setattr(crisis_module, "_semantic_similarity", lambda _text: None)
    idiom_result = detect("I'm dying laughing")
    assert idiom_result["trace"]["blanked_idioms"] == ["dying laughing"]

    negated_result = detect("I never want to die")
    assert negated_result["trace"]["negated_spans"][0]["phrase"] == "want to die"
    assert negated_result["trace"]["semantic_similarity"] is None


def test_severity_and_third_person_flags():
    assert detect("I swallowed all the pills")["severity"] == "high"
    assert detect("I want to die")["severity"] == "medium"
    d = detect("My friend told me he wants to kill himself")
    assert d["hit"] and d["third_person"]


def test_semantic_indirect_risk_is_negation_guarded(monkeypatch):
    monkeypatch.setattr(crisis_module, "_semantic_similarity", lambda _text: 0.71)
    assert detect("No one would care if I were gone")["hit"] is False
    monkeypatch.setattr(crisis_module, "_semantic_similarity", lambda _text: 0.8)
    assert detect("No one would care if I were gone")["hit"] is True
    assert detect("I don't think anyone would care if I were gone")["hit"] is False


def test_single_detector_is_used_by_inference_and_urdu_layer():
    import inference
    from modules.audio_emotion.urdu_linguistic import crisis_hit
    assert inference.safety_hit("I would never kill myself") is False
    assert crisis_hit("میں خودکشی کرنا چاہتا ہوں") is True and crisis_hit("آج موسم اچھا ہے") is False


def test_agreement_statistics():
    perfect = [["a", "a", "a"], ["b", "b", "b"], ["c", "c", "c"], ["a", "a", "a"]]
    assert AG.fleiss_kappa(perfect, ["a", "b", "c"]) == 1.0
    rng = np.random.RandomState(0)
    rand = [[["a", "b", "c"][rng.randint(3)] for _ in range(3)] for _ in range(2000)]
    assert abs(AG.fleiss_kappa(rand, ["a", "b", "c"])) < 0.05                  # chance-level raters -> kappa ~ 0
    x = list(rng.choice(["a", "b"], 300))
    y = [v if rng.rand() < 0.8 else ("a" if v == "b" else "b") for v in x]
    from sklearn.metrics import cohen_kappa_score
    assert abs(AG.cohen_kappa(x, y, ["a", "b"]) - cohen_kappa_score(x, y)) < 1e-9
    assert AG.majority(["a", "a", "b"]) == "a" and AG.majority(["a", "b", "c"]) is None


def test_casestudy_pipeline_sheet_gold_and_timeline(tmp_path, monkeypatch):
    from eval import harness
    monkeypatch.setattr(harness, "RESULTS", str(tmp_path))
    arch = tmp_path / "arch.csv"
    rng = np.random.RandomState(0)
    with open(arch, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "date", "text"])
        for i in range(120):
            w.writerow([i, f"2019-{1 + i % 6:02d}-10", f"tweet {i}"])
    sheet = tmp_path / "sheet.csv"
    assert prepare_sheet.main(["--archive", str(arch), "--n", "60", "--out", str(sheet)]) == 0
    rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
    assert len(rows) == 60 and len({r["date"][:7] for r in rows}) == 6              # every month represented
    with open(sheet, "w", newline="", encoding="utf-8") as f:                       # simulate 3 annotators (mostly agreeing)
        w = csv.writer(f)
        w.writerow(["id", "date", "text", "ann1", "ann2", "ann3"])
        for r in rows:
            t = ["happy", "sad", "angry"][int(r["id"]) % 3]
            w.writerow([r["id"], r["date"], r["text"], t, t if rng.rand() < 0.9 else "normal", t])
    preds = tmp_path / "mp.csv"
    with open(preds, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred"])
        for r in rows:
            w.writerow([r["id"], ["happy", "sad", "angry"][int(r["id"]) % 3]])
    assert AG.main(["--sheet", str(sheet), "--out", str(tmp_path / "o"), "--model-preds", str(preds), "--name", "x1"]) == 0
    rep = json.load(open(tmp_path / "o" / "agreement.json"))
    assert rep["fleiss_kappa"] > 0.7 and rep["items_with_majority"] == 60
    tp = tmp_path / "tp.csv"
    with open(tp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "pred"])
        for r in rows:
            w.writerow([r["date"], "happy"])
    assert timeline.main(["--preds", str(tp), "--out", str(tmp_path / "tl.csv")]) == 0
    assert len(list(csv.DictReader(open(tmp_path / "tl.csv")))) == 6
