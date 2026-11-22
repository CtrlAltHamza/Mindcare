import csv
import json
import os

import numpy as np

from ml.audio import train_urdu_ser as U
from ml.common import calibrate, trainutils as T
from ml.fusion import stack
from ml.text import train_xlmr as X


def test_class_weights_and_lr_schedule_and_early_stopping():
    w = T.class_weights([0, 0, 0, 1], 3)
    assert w[2] == 0 and w[1] > w[0] and abs(w[w > 0].mean() - 1) < 1e-9          # rare class up-weighted; absent class ignored
    ms = [T.lr_multiplier(s, 100) for s in range(100)]
    assert ms[0] < ms[9] <= 1.0 and ms[-1] < 0.01 and max(ms) <= 1.0              # warm-up then decay
    es = T.EarlyStopper(patience=2)
    assert es.step(0.5) and not es.step(0.4) and not es.should_stop and not es.step(0.45) and es.should_stop


def test_write_preds_has_logits_and_probs(tmp_path):
    Z = np.array([[2.0, 0.0], [0.0, 3.0]])
    p = tmp_path / "p.csv"
    P = T.write_preds(str(p), [1, 2], ["a", "b"], Z, ["a", "b"])
    r = list(csv.DictReader(open(p)))
    assert r[0]["z_a"] == "2.0" and r[1]["pred"] == "b" and abs(P.sum(1) - 1).max() < 1e-9


def test_calibration_fixes_overconfidence_and_is_fitted_on_val_only(tmp_path):
    rng = np.random.RandomState(0)

    def make(n):
        y = rng.randint(0, 3, n)
        Z = rng.randn(n, 3) * 3.0
        Z[np.arange(n), y] += np.where(rng.rand(n) < 0.55, 7.0, 0.0)           # ~55% informative but huge logits
        return Z, y

    def dump(path, Z, y):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "true", "pred", "z_a", "z_b", "z_c"])
            for i, (z, t) in enumerate(zip(Z, y)):
                w.writerow([i, "abc"[t], "abc"[int(z.argmax())], *z])
    (Zv, yv), (Zt, yt) = make(800), make(800)
    dump(tmp_path / "v.csv", Zv, yv)
    dump(tmp_path / "t.csv", Zt, yt)
    out = tmp_path / "c.json"
    assert calibrate.main(["--val", str(tmp_path / "v.csv"), "--test", str(tmp_path / "t.csv"), "--out", str(out)]) == 0
    d = json.load(open(out))
    assert d["temperature"] > 1.5 and d["test_after"]["ece"] < d["test_before"]["ece"]
    assert d["test_after"]["coverage"] <= 1.0


def _fusion_csv(path, n=500, seed=0):
    rng = np.random.RandomState(seed)
    labels = ["a", "b", "c"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true", "split"] + [f"{m}_present" for m in stack.MODS] + [f"{m}_p_{l}" for m in stack.MODS for l in labels])
        for i in range(n):
            t = rng.randint(3)
            row = [i, labels[t], "val" if i % 2 == 0 else "test"]
            pres, probs = [], []
            for noise in (1.4, 1.8, 1.1):                                     # three modalities of different quality
                present = rng.rand() > 0.25                                    # 25% of modalities missing per sample
                z = rng.randn(3) * noise
                z[t] += 1.2
                p = np.exp(z) / np.exp(z).sum()
                pres.append(int(present))
                probs += list(p if present else np.zeros(3))
            w.writerow(row + pres + [round(float(x), 5) for x in probs])


def test_fusion_stacking_handles_missing_modalities_and_reports_all_subsets(tmp_path):
    d = tmp_path / "f.csv"
    _fusion_csv(d)
    assert stack.main(["--data", str(d), "--out", str(tmp_path / "o")]) == 0
    r = json.load(open(tmp_path / "o" / "fusion_ablation.json"))
    assert len(r["ablation"]) == 7                                              # 3 singles + 3 pairs + all
    best = max(r["ablation"][m]["macro_f1"] for m in stack.MODS)
    assert r["ablation"]["text+vision+audio"]["macro_f1"] >= best - 0.03       # fusion should not be clearly worse
    assert "verdict" in r and len(r["fusion_minus_best_single_ci95"]) == 2


def test_audio_training_helpers():
    rng = np.random.RandomState(0)
    w = rng.randn(16000 * 2).astype(np.float32) * 0.1
    assert len(U.crop_or_pad(w, 64000, True, rng)) == 64000 and len(U.crop_or_pad(w, 16000, False, rng)) == 16000
    z = U.normalize(w)
    assert abs(z.mean()) < 1e-3 and abs(z.std() - 1) < 1e-2
    for s in range(20):
        a = U.augment(w, np.random.RandomState(s))
        assert np.isfinite(a).all() and np.abs(a).max() <= 1.0 and len(a) > 20000
    assert U.LABELS == ["angry", "happy", "neutral", "sad"]


def test_text_normalisation_unifies_urdu_variants_and_strips_noise():
    assert X.normalize_text("میں ٹھیك ہوں https://x.co @user") == "میں ٹھیک ہوں"      # Arabic kaf -> Urdu kaf; url/mention removed
    assert X.normalize_text("نہيں") == X.normalize_text("نہیں")                         # Arabic yeh == Urdu yeh
    assert X.LABELS == ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
