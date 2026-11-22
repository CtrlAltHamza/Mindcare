"""
ml/audio/train_urdu_ser.py — AU3: fine-tune XLS-R (wav2vec 2.0) for 4-class Urdu speech emotion (angry/happy/neutral/sad).

RUN ON A GPU (Kaggle/Colab T4).  Manifest: id,input,label,group,split  from eval/make_splits.py with a SPEAKER group.
  python -m ml.audio.train_urdu_ser --manifest eval/datasets/manifests/audio_v1.csv --out models/audio/urdu_ser          # full
  python -m ml.audio.train_urdu_ser --manifest ... --out /tmp/smoke --smoke                                               # 2-minute sanity check

WHY these choices (be ready to explain each):
 * Pretrained XLS-R already learned speech structure from 128 languages; we only teach it emotion -> works with ~hundreds of clips.
 * CNN feature encoder FROZEN (it is the part that learns raw-waveform filters; fine-tuning it on a tiny set overfits).
 * Waveform is zero-mean/unit-variance normalised exactly like the Wav2Vec2FeatureExtractor does at inference (backend model.py).
 * Class-weighted loss + label smoothing: small, imbalanced data and noisy emotion labels.
 * Augmentation (gain, noise, speed, shift) so the model does not memorise one microphone/room.
 * The saved config.json contains id2label = {0:'angry',1:'happy',...} so backend/modules/audio_emotion/model.py can never mis-order labels.
Outputs: HF checkpoint + feature extractor in --out, label_order.json, train_log.csv, val_preds.csv / test_preds.csv (logits for calibration).
"""
import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

from ml.common.trainutils import EarlyStopper, class_weights, lr_multiplier, macro_f1_names, read_manifest, set_seed, write_preds

LABELS = ["angry", "happy", "neutral", "sad"]
SR = 16000


# ── torch-free helpers (unit-tested) ─────────────────────────────────────────────
def crop_or_pad(wave: np.ndarray, n: int, train: bool, rng: np.random.RandomState) -> np.ndarray:
    if len(wave) >= n:
        s = rng.randint(0, len(wave) - n + 1) if train else (len(wave) - n) // 2     # random crop (train) / centre crop (eval)
        return wave[s:s + n]
    return np.pad(wave, (0, n - len(wave)))


def normalize(wave: np.ndarray) -> np.ndarray:
    return ((wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)).astype(np.float32)


def augment(wave: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    y = wave * rng.uniform(0.5, 1.5)                                              # gain
    if rng.rand() < 0.7:                                                          # additive noise, SNR 8-30 dB
        snr = rng.uniform(8, 30)
        p = float(np.mean(y ** 2)) + 1e-12
        y = y + rng.randn(len(y)).astype(np.float32) * np.sqrt(p / (10 ** (snr / 10)))
    if rng.rand() < 0.5 and len(y) > 1000:                                        # speed 0.9-1.1 (pitch moves with it)
        f = rng.uniform(0.9, 1.1)
        y = np.interp(np.arange(0, len(y) - 1, f), np.arange(len(y)), y)
    if rng.rand() < 0.3:                                                          # small time shift
        y = np.roll(y, rng.randint(-int(0.1 * SR), int(0.1 * SR) + 1))
    return np.clip(np.nan_to_num(y), -1.0, 1.0).astype(np.float32)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="facebook/wav2vec2-xls-r-300m", help="use facebook/wav2vec2-base on CPU/small GPU")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the pipeline")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    import librosa
    import torch
    import torch.nn.functional as F
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
    set_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    rows = [r for r in read_manifest(a.manifest) if r["label"] in LABELS]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    if a.smoke:
        tr, va, te, a.epochs = tr[:16], va[:8], te[:8], 1
    if not tr or not va:
        print("need non-empty train and val splits (speaker-independent: make_splits --group-regex)")
        return 2
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  | labels {LABELS}")
    n = int(a.seconds * SR)
    cache: Dict[str, np.ndarray] = {}

    def load(path: str) -> np.ndarray:
        if path not in cache:
            cache[path] = librosa.load(path, sr=SR, mono=True)[0].astype(np.float32)
        return cache[path]

    def batch_of(items, train):
        X = np.stack([normalize(crop_or_pad(augment(load(r["input"]), rng) if train else load(r["input"]), n, train, rng)) for r in items])
        y = np.array([LABELS.index(r["label"]) for r in items])
        return torch.from_numpy(X), torch.from_numpy(y)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        a.base, num_labels=len(LABELS), id2label={i: l for i, l in enumerate(LABELS)}, label2id={l: i for i, l in enumerate(LABELS)},
        mask_time_prob=0.05, layerdrop=0.05, final_dropout=0.1).to(dev)
    (model.freeze_feature_encoder if hasattr(model, "freeze_feature_encoder") else model.freeze_feature_extractor)()
    head = [p for nme, p in model.named_parameters() if nme.startswith(("classifier", "projector")) and p.requires_grad]
    body = [p for nme, p in model.named_parameters() if not nme.startswith(("classifier", "projector")) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.head_lr}], weight_decay=0.01)
    steps_per_epoch = max(1, int(np.ceil(len(tr) / (a.batch * a.accum))))
    total = steps_per_epoch * a.epochs
    base_lrs = [g["lr"] for g in opt.param_groups]
    cw = torch.tensor(class_weights([LABELS.index(r["label"]) for r in tr], len(LABELS)), dtype=torch.float32, device=dev)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    stop, best_state, step, log = EarlyStopper(a.patience), None, 0, []

    def evaluate(items):
        model.eval()
        Z = []
        with torch.no_grad():
            for i in range(0, len(items), a.batch):
                x, _ = batch_of(items[i:i + a.batch], False)
                Z.append(model(input_values=x.to(dev)).logits.float().cpu().numpy())
        return np.concatenate(Z) if Z else np.zeros((0, len(LABELS)))

    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(tr))
        t0, tot_loss, nb = time.time(), 0.0, 0
        for bi, s in enumerate(range(0, len(order), a.batch)):
            x, y = batch_of([tr[i] for i in order[s:s + a.batch]], True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                logits = model(input_values=x.to(dev)).logits
            loss = F.cross_entropy(logits.float(), y.to(dev), weight=cw, label_smoothing=0.1) / a.accum
            scaler.scale(loss).backward()
            tot_loss += float(loss) * a.accum
            nb += 1
            if (bi + 1) % a.accum == 0 or s + a.batch >= len(order):
                m = lr_multiplier(step, total)
                for g, b0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = b0 * m
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
        Zv = evaluate(va)
        f1 = macro_f1_names([r["label"] for r in va], [LABELS[i] for i in Zv.argmax(1)], LABELS)
        improved = stop.step(f1)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"epoch": ep, "train_loss": round(tot_loss / max(nb, 1), 4), "val_macro_f1": round(f1, 4), "best": stop.best})
        print(f"epoch {ep:02d} | loss {log[-1]['train_loss']} | val macro-F1 {f1:.3f} | best {stop.best:.3f} | {time.time() - t0:.0f}s")
        if stop.should_stop:
            print("early stop")
            break

    model.load_state_dict(best_state)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0, do_normalize=True, return_attention_mask=False).save_pretrained(a.out)
    json.dump({"labels": LABELS, "base": a.base, "seconds": a.seconds, "seed": a.seed, "best_val_macro_f1": stop.best}, open(os.path.join(a.out, "label_order.json"), "w"), indent=2)
    with open(os.path.join(a.out, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    write_preds(os.path.join(a.out, "val_preds.csv"), [r.get("id", i) for i, r in enumerate(va)], [r["label"] for r in va], evaluate(va), LABELS)
    if te:
        write_preds(os.path.join(a.out, "test_preds.csv"), [r.get("id", i) for i, r in enumerate(te)], [r["label"] for r in te], evaluate(te), LABELS)
        from eval import harness
        harness.main(["score", "--preds", os.path.join(a.out, "test_preds.csv"), "--module", "audio", "--name", "xlsr_urdu_ser", "--level", "L1", "--labels", ",".join(LABELS)])
    print(f"saved model to {a.out}. Next: python -m ml.common.calibrate --val {a.out}/val_preds.csv --test {a.out}/test_preds.csv --out {a.out}/calibration.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
