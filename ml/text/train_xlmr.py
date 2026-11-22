"""
ml/text/train_xlmr.py — T2: fine-tune xlm-roberta-base for 6-class emotion (normal/happy/sad/angry/frustrated/anxious) in Urdu + English.

RUN ON A GPU.  Manifest: id,input,label,group,split (author-independent split).
  python -m ml.text.train_xlmr --manifest eval/datasets/manifests/text_v1.csv --out models/text/xlmr --seeds 1,2,3
  python -m ml.text.train_xlmr --manifest ... --out /tmp/smoke --smoke

Always run >=3 seeds and report mean +- std (a single lucky seed proves nothing). The best-validation seed is saved to <out>/best.
Compare against ml/text/baseline_tfidf.py on the SAME manifest; if XLM-R does not beat it, say so in the model card.
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata

import numpy as np

from ml.common.trainutils import EarlyStopper, class_weights, lr_multiplier, macro_f1_names, read_manifest, set_seed, write_preds

LABELS = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
_MAP = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ"}


def normalize_text(t: str) -> str:
    """Same Urdu canonicalisation as the backend (spelling variants of one letter must not become different tokens)."""
    t = unicodedata.normalize("NFKC", str(t))
    t = "".join(_MAP.get(c, c) for c in t)
    t = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f]", "", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="xlm-roberta-base")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rows = [r for r in read_manifest(a.manifest) if r["label"] in LABELS]
    tr, va, te = ([r for r in rows if r["split"] == s] for s in ("train", "val", "test"))
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:
        tr, va, te, a.epochs, seeds = tr[:32], va[:16], te[:16], 1, seeds[:1]
    if not tr or not va:
        print("need non-empty train and val splits")
        return 2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.base)

    def enc(items):
        return tok([normalize_text(r["input"]) for r in items], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")

    def predict(model, items):
        model.eval()
        Z = []
        with torch.no_grad():
            for i in range(0, len(items), 64):
                b = {k: v.to(dev) for k, v in enc(items[i:i + 64]).items()}
                Z.append(model(**b).logits.float().cpu().numpy())
        return np.concatenate(Z) if Z else np.zeros((0, len(LABELS)))

    summary, best_overall = [], (-1.0, None)
    cw = torch.tensor(class_weights([LABELS.index(r["label"]) for r in tr], len(LABELS)), dtype=torch.float32, device=dev)
    for seed in seeds:
        set_seed(seed)
        rng = np.random.RandomState(seed)
        model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                                                                    label2id={l: i for i, l in enumerate(LABELS)}).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        total = int(np.ceil(len(tr) / a.batch)) * a.epochs
        stop, best_state, step = EarlyStopper(a.patience), None, 0
        for ep in range(1, a.epochs + 1):
            model.train()
            order = rng.permutation(len(tr))
            for s in range(0, len(order), a.batch):
                items = [tr[i] for i in order[s:s + a.batch]]
                b = {k: v.to(dev) for k, v in enc(items).items()}
                y = torch.tensor([LABELS.index(r["label"]) for r in items], device=dev)
                loss = F.cross_entropy(model(**b).logits, y, weight=cw, label_smoothing=0.1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for g in opt.param_groups:
                    g["lr"] = a.lr * lr_multiplier(step, total)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            Zv = predict(model, va)
            f1 = macro_f1_names([r["label"] for r in va], [LABELS[i] for i in Zv.argmax(1)], LABELS)
            if stop.step(f1):
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"seed {seed} epoch {ep} | val macro-F1 {f1:.3f} | best {stop.best:.3f}")
            if stop.should_stop:
                break
        model.load_state_dict(best_state)
        run = os.path.join(a.out, f"seed{seed}")
        os.makedirs(run, exist_ok=True)
        write_preds(os.path.join(run, "val_preds.csv"), [r.get("id", i) for i, r in enumerate(va)], [r["label"] for r in va], predict(model, va), LABELS)
        tf1 = None
        if te:
            Zt = predict(model, te)
            write_preds(os.path.join(run, "test_preds.csv"), [r.get("id", i) for i, r in enumerate(te)], [r["label"] for r in te], Zt, LABELS)
            tf1 = macro_f1_names([r["label"] for r in te], [LABELS[i] for i in Zt.argmax(1)], LABELS)
        summary.append({"seed": seed, "val_macro_f1": stop.best, "test_macro_f1": tf1})
        if stop.best > best_overall[0]:
            best_overall = (stop.best, seed)
            best_dir = os.path.join(a.out, "best")
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            json.dump({"labels": LABELS, "seed": seed, "base": a.base}, open(os.path.join(best_dir, "label_order.json"), "w"), indent=2)
    t = [s["test_macro_f1"] for s in summary if s["test_macro_f1"] is not None]
    out = {"seeds": summary, "test_macro_f1_mean": round(float(np.mean(t)), 4) if t else None,
           "test_macro_f1_std": round(float(np.std(t)), 4) if t else None, "best_seed": best_overall[1]}
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
