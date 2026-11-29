import os, re, json, shutil, unicodedata
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset, Dataset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, classification_report
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM,
    TrainingArguments, Trainer, DataCollatorWithPadding
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = (DEVICE == "cuda")
print(f"Running on device={DEVICE}, fp16={USE_FP16}")

LABELS = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
MODEL_ID = "xlm-roberta-base"
OUT_DIR = os.path.abspath(r"models\text_xlmr")

def normalize_urdu(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    table = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ہ", "ة": "ہ", "أ": "ا", "إ": "ا"}
    text = "".join(table.get(c, c) for c in text)
    text = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()

_UR_CHAR_MAP = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ہ": "h", "ھ": "h", "ء": "", "ی": "i", "ے": "e", "۔": ".", "،": ",",
}
def urdu_to_roman(text: str) -> str:
    return " ".join(re.sub(r"([a-z])\1{2,}", r"\1\1", "".join(_UR_CHAR_MAP.get(ch, ch) for ch in w)) for w in text.split())

nllb_id = "facebook/nllb-200-distilled-600M"
nllb_tok = AutoTokenizer.from_pretrained(nllb_id, src_lang="eng_Latn", cache_dir="./hf_cache")
nllb_mod = AutoModelForSeq2SeqLM.from_pretrained(
    nllb_id, torch_dtype=(torch.float16 if USE_FP16 else torch.float32), cache_dir="./hf_cache"
).to(DEVICE).eval()
urd_id = nllb_tok.convert_tokens_to_ids("urd_Arab")

def translate_batch_ur(texts, batch_size=32):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = [t[:200] for t in texts[i:i+batch_size]]
            inp = nllb_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=96).to(DEVICE)
            gen = nllb_mod.generate(**inp, forced_bos_token_id=urd_id, max_new_tokens=96, num_beams=1)
            out.extend([normalize_urdu(s) for s in nllb_tok.batch_decode(gen, skip_special_tokens=True)])
    return out

rows = []
emo_ur = load_dataset("sepidmnorozy/Urdu_sentiment", split="train", cache_dir="./hf_cache")
for lbl_id, target in [(0, "sad"), (1, "happy")]:
    subset = [normalize_urdu(x["text"]) for x in emo_ur if int(x["label"]) == lbl_id and 8 <= len(x["text"]) <= 200][:450]
    for t in subset:
        rows.append({"text": t, "label": LABEL2ID[target]})
    for t in subset[:150]:
        rows.append({"text": urdu_to_roman(t), "label": LABEL2ID[target]})

multi = load_dataset("umar178/UrduMultiDomainClassification", split="train", cache_dir="./hf_cache")
norm_ur = [normalize_urdu(x.get("text") or x.get("headline") or "")[:180] for x in multi.select(range(1000))]
norm_ur = [t for t in norm_ur if len(t) >= 15]
for t in norm_ur[:700]:
    rows.append({"text": t, "label": LABEL2ID["normal"]})
for t in norm_ur[:200]:
    rows.append({"text": urdu_to_roman(t), "label": LABEL2ID["normal"]})

en_ds = load_dataset("dair-ai/emotion", split="train", cache_dir="./hf_cache")
names = en_ds.features["label"].names
for en_lbl, mc_lbl in [("joy", "happy"), ("sadness", "sad"), ("anger", "angry"), ("fear", "anxious")]:
    en_texts = [x["text"].strip() for x in en_ds if names[x["label"]] == en_lbl][:700]
    ur_texts = [u for u in translate_batch_ur(en_texts) if len(u) >= 5]
    for u in ur_texts:
        rows.append({"text": u, "label": LABEL2ID[mc_lbl]})
    for u in ur_texts[:220]:
        rows.append({"text": urdu_to_roman(u), "label": LABEL2ID[mc_lbl]})
    for e in en_texts[:180]:
        rows.append({"text": e, "label": LABEL2ID[mc_lbl]})

go_ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train", cache_dir="./hf_cache")
go_names = go_ds.features["labels"].feature.names
annoy_id = go_names.index("annoyance")
exclude_ids = {go_names.index(k) for k in ("anger", "sadness", "fear", "grief", "nervousness", "disappointment") if k in go_names}
frust_en = [x["text"].strip() for x in go_ds if annoy_id in x["labels"] and not any(l in exclude_ids for l in x["labels"])][:450]
frust_ur = [u for u in translate_batch_ur(frust_en) if len(u) >= 5]
for u in frust_ur:
    rows.append({"text": u, "label": LABEL2ID["frustrated"]})
for u in frust_ur[:150]:
    rows.append({"text": urdu_to_roman(u), "label": LABEL2ID["frustrated"]})
for e in frust_en[:120]:
    rows.append({"text": e, "label": LABEL2ID["frustrated"]})

del nllb_mod, nllb_tok
if USE_FP16:
    torch.cuda.empty_cache()

df = pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
caps = {"normal": 900, "happy": 1050, "sad": 1050, "angry": 1050, "anxious": 1050, "frustrated": 650}
df = pd.concat([g.sample(min(len(g), caps[ID2LABEL[lbl]]), random_state=42) for lbl, g in df.groupby("label")]).reset_index(drop=True)
print("Clean Non-Overlapping 6-Class Counts:\n", df["label"].map(ID2LABEL).value_counts())

splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_idx, val_idx = next(splitter.split(df, df["label"]))
train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir="./hf_cache")
train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(lambda b: tokenizer(b["text"], truncation=True, max_length=160), batched=True)
val_ds = Dataset.from_pandas(val_df[["text", "label"]]).map(lambda b: tokenizer(b["text"], truncation=True, max_length=160), batched=True)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID, cache_dir="./hf_cache")
for param in model.roberta.embeddings.parameters():
    param.requires_grad = False
for layer in model.roberta.encoder.layer[:4]:
    for param in layer.parameters():
        param.requires_grad = False

optimizer = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if "classifier" not in n and p.requires_grad], "lr": 2.5e-5, "weight_decay": 0.01},
    {"params": [p for n, p in model.named_parameters() if "classifier" in n], "lr": 1e-4, "weight_decay": 0.01},
])

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./xlmr_v3_out",
        eval_strategy="epoch",
        save_strategy="no",
        num_train_epochs=5,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=32,
        warmup_steps=40,
        lr_scheduler_type="cosine",
        label_smoothing_factor=0.05,
        fp16=USE_FP16,
        logging_steps=50,
        report_to="none",
    ),
    optimizers=(optimizer, None),
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids, np.argmax(p.predictions, axis=-1), average="macro")},
)
trainer.train()

val_preds = trainer.predict(val_ds)
print("\nValidation Classification Report:\n", classification_report(val_preds.label_ids, np.argmax(val_preds.predictions, axis=-1), target_names=LABELS))

logits_t = torch.tensor(val_preds.predictions, dtype=torch.float32)
labels_t = torch.tensor(val_preds.label_ids, dtype=torch.long)
best_T, best_nll = 1.0, float("inf")
for T in np.linspace(0.5, 3.0, 51):
    nll = torch.nn.functional.cross_entropy(logits_t / T, labels_t).item()
    if nll < best_nll:
        best_nll, best_T = nll, float(T)

if os.path.isdir(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(os.path.join(OUT_DIR, "calibration.json"), "w") as f:
    json.dump({"temperature": round(best_T, 4), "labels": LABELS}, f, indent=2)
shutil.rmtree("./xlmr_v3_out", ignore_errors=True)
print(f"\nDONE! Saved calibrated V3 checkpoint directly to {OUT_DIR} (T={best_T:.2f})")
