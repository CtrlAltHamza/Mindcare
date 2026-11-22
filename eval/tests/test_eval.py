import csv
import json
import os

import numpy as np
import pytest

from eval import harness, make_splits
from eval import metrics as M

L = ["a", "b", "c"]


def test_macro_f1_and_confusion_known_values():
    y_t = ["a", "a", "b", "b", "c", "c"]
    y_p = ["a", "b", "b", "b", "c", "a"]
    cm = M.confusion_matrix(y_t, y_p, L)
    assert cm[:, :3].tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    # a: P=1/2 R=1/2 F1=.5 | b: P=2/3 R=1 F1=.8 | c: P=1 R=1/2 F1=.6667
    assert M.macro_f1_from_cm(cm, L) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3, abs=1e-6)


def test_abstain_is_a_miss_in_strict_mode_but_excluded_from_answered():
    rows = [{"true": "a", "pred": "a"}, {"true": "a", "pred": ""}, {"true": "b", "pred": "b"}, {"true": "b", "pred": "b"}]
    res = harness.evaluate(rows, [], ["a", "b"])
    assert res["coverage"] == 0.75 and res["accuracy_answered"] == 1.0 and res["accuracy_strict"] == 0.75
    assert res["macro_f1_strict"] < res["macro_f1_answered"]


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    assert M.ece(perfect, y) == pytest.approx(0.0)
    wrong = np.array([[0.99, 0.01]] * 4)                       # always 99% sure of class 0, right half the time
    assert M.ece(wrong, y) == pytest.approx(0.49, abs=1e-6)


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 3, 600)
    logits = rng.randn(600, 3) * 4.0
    logits[np.arange(600), y] += np.where(rng.rand(600) < 0.6, 6.0, 0.0)      # 60% informative, but huge logits
    assert M.fit_temperature(logits, y) > 1.5                                 # must soften


def test_threshold_for_precision_gives_coverage_tradeoff():
    probs = np.array([[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([0, 0, 1, 1])
    y = np.array([0, 0, 1, 0])                                                # unsure ones: one right, one wrong
    t = M.threshold_for_precision(probs, y, 0.9)
    assert t["reachable"] and t["coverage"] == 0.5 and t["accuracy"] == 1.0


def _rows(n_groups=20, per=5, seed=0):
    rng = np.random.RandomState(seed)
    return [{"id": f"{g}_{k}", "input": f"spk{g}/clip{k}.wav", "label": ["a", "b", "c"][rng.randint(3)], "group": f"spk{g}"}
            for g in range(n_groups) for k in range(per)]


def test_split_has_no_group_leakage_and_respects_ratios():
    rows = make_splits.make_splits(_rows(), (0.7, 0.15, 0.15), seed=1)
    make_splits.check_no_leakage(rows)
    share = {s: sum(r["split"] == s for r in rows) / len(rows) for s in make_splits.SPLITS}
    assert abs(share["train"] - 0.7) < 0.1 and share["val"] > 0 and share["test"] > 0


def test_split_group_regex_extracts_speaker_from_path():
    rows = [{"id": str(i), "input": f"data/spk{i % 4}/f{i}.wav", "label": "a"} for i in range(40)]
    out = make_splits.make_splits(rows, group_regex=r"(spk\d+)")
    assert {r["group"] for r in out} == {"spk0", "spk1", "spk2", "spk3"}
    make_splits.check_no_leakage(out)


def test_split_is_deterministic_for_same_seed():
    assert [r["split"] for r in make_splits.make_splits(_rows(), seed=7)] == [r["split"] for r in make_splits.make_splits(_rows(), seed=7)]


def test_harness_score_writes_json_and_runs_log(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS", str(tmp_path))
    p = tmp_path / "preds.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "pred", "p_a", "p_b"])
        for i in range(20):
            t = "a" if i % 2 == 0 else "b"
            w.writerow([i, t, t if i % 5 else "", 0.8 if t == "a" else 0.2, 0.2 if t == "a" else 0.8])
    assert harness.main(["score", "--preds", str(p), "--module", "text", "--name", "unit", "--level", "L1"]) == 0
    files = [x for x in os.listdir(tmp_path) if x.endswith(".json")]
    d = json.load(open(tmp_path / files[0]))
    assert d["module"] == "text" and d["metrics"]["coverage"] == 0.8 and "ece" in d["metrics"]
    assert (tmp_path / "runs.csv").exists()
