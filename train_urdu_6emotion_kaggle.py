import os
import json
import random
import re
import shutil
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    Adafactor,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "xlm-roberta-base"
OUT_DIR = "./urdu_6emotion_verified"
LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
DISTRESS_SET = set(LABELS[:4])
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}

PER_SCRIPT_CAP = 1200
MAX_LEN = 160
BATCH_SIZE = 16
MICRO_BATCH_SIZE = 2
ACCUMULATION_STEPS = BATCH_SIZE // MICRO_BATCH_SIZE
EPOCHS = 4
LR = 2.5e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda"
if USE_FP16:
    gpu_memory_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, (4 * 1024**3) / gpu_memory_bytes), device=0
    )


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = (
        text.replace("ي", "ی")
        .replace("ى", "ی")
        .replace("ك", "ک")
        .replace("ه", "ہ")
        .replace("ۀ", "ہ")
        .replace("ة", "ہ")
    )
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


_URDU_ROMAN_CHARS = {
    "ا": "a", "آ": "aa", "ع": "a", "ء": "", "ئ": "i", "ؤ": "o",
    "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s", "ج": "j",
    "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh",
    "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "غ": "gh", "ف": "f",
    "ق": "q", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n",
    "ں": "n", "و": "o", "ہ": "h", "ھ": "h", "ۃ": "h", "ی": "i",
    "ے": "e", "َ": "a", "ِ": "i", "ُ": "u", "ٰ": "a", "ّ": "",
    "ً": "an", "ٍ": "in", "ٌ": "un",
}


def urdu_to_roman(text: str) -> str:
    """Transliterate normalized Urdu script into a readable Roman-Urdu approximation."""
    normalized = norm_text(text)
    roman = []
    for character in normalized:
        mapped = _URDU_ROMAN_CHARS.get(character)
        if mapped is not None:
            roman.append(mapped)
        elif character.isspace() or unicodedata.category(character).startswith("P"):
            roman.append(character)
        elif character.isascii() or not ("\u0600" <= character <= "\u06ff"):
            roman.append(character)
    result = "".join(roman)
    result = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", result, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", result).strip()


def is_urdu_script(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text))


PATTERNS = {
    "anxious": re.compile(r"(pareshan|ghabra|khauf|dar\b|darr|tension|bechain|fikar|پریشان|گھبرا|خوف|ڈر|بے\s*چین|فکر)", re.I),
    "frustrated": re.compile(r"(tang\b|bezaar|aajiz|mayoos|thak\s*gaya|dimagh\s*kharab|تنگ|بیزار|عاجز|مایوس)", re.I),
    "angry": re.compile(r"(ghussa|gussa|naraz|nafrat|bakwas|ghatiya|غصہ|ناراض|نفرت|برہم|بدتمیز)", re.I),
    "sad": re.compile(r"(udas|udaas|dukh|gham|rona|afsos|tanha|dil\s*toot|اداس|دکھ|غم|رونا|افسوس|تنہا)", re.I),
    "happy": re.compile(r"(khush|maza|behtareen|shukar|zabardast|خوش|بہترین|شکر|زبردست|مسرت)", re.I),
}
_NEGATION_RE = re.compile(
    r"\b(?:not|no|nothing|never|without|nahi|nahin|nhi|ni|na)\b|نہیں|نہ|مت",
    re.I,
)


def detect_emotion(text: str):
    normalized = norm_text(text)
    for emotion in ("anxious", "frustrated", "angry", "sad", "happy"):
        for match in PATTERNS[emotion].finditer(normalized):
            preceding = normalized[max(0, match.start() - 32):match.start()].rsplit(",", 1)[-1]
            following = normalized[match.end():match.end() + 24].split(",", 1)[0]
            previous_words = re.findall(r"[\w\u0600-\u06FF]+", preceding)[-3:]
            next_words = re.findall(r"[\w\u0600-\u06FF]+", following)[:3]
            if _NEGATION_RE.search(" ".join(previous_words + next_words)):
                continue
            return emotion
    return None


pools = {label: {"urdu": [], "roman": []} for label in LABELS}


def add_sample(label: str, text: str):
    if label not in pools:
        raise ValueError(f"Unknown emotion label: {label!r}")
    script = "urdu" if is_urdu_script(text) else "roman"
    pools[label][script].append(text)


def _column_name(dataset, candidates):
    return next((name for name in candidates if name in dataset.column_names), None)


def _emotion_name(dataset, column, value):
    feature = dataset.features.get(column)
    names = getattr(feature, "names", None)
    if names is None:
        names = getattr(getattr(feature, "feature", None), "names", None)
    if isinstance(value, (int, np.integer)) and names and 0 <= int(value) < len(names):
        return str(names[int(value)]).strip().lower()
    return str(value).strip().lower()


def collect_dataset():
    global pools
    pools = {label: {"urdu": [], "roman": []} for label in LABELS}
    ds1 = load_dataset("umar178/UrduMultiDomainClassification", split="train")
    ds1_text_column = _column_name(ds1, ("text", "sentence", "review"))
    ds1_label_column = _column_name(ds1, ("sentiment", "label"))
    if not ds1_text_column or not ds1_label_column:
        raise ValueError(
            "UrduMultiDomainClassification must include a text and sentiment/label column."
        )
    for text, label in zip(ds1[ds1_text_column], ds1[ds1_label_column]):
        clean = norm_text(text)
        if len(clean) < 6:
            continue
        sentiment = _emotion_name(ds1, ds1_label_column, label)
        if sentiment in ("positive", "pos", "1", "happy"):
            add_sample("happy", clean)
        elif sentiment in ("neutral", "neu", "0", "normal"):
            add_sample("normal", clean)
            if is_urdu_script(clean):
                roman = urdu_to_roman(clean)
                if roman:
                    add_sample("normal", roman)
        elif sentiment in ("negative", "neg", "-1"):
            emotion = detect_emotion(clean)
            if emotion == "happy":
                emotion = None
            if emotion is None and _NEGATION_RE.search(clean):
                emotion = "sad"
            if emotion:
                add_sample(emotion, clean)

    native_urdu = load_dataset("sepidmnorozy/Urdu_sentiment", split="train")
    native_text_column = _column_name(
        native_urdu, ("text", "sentence", "review", "content")
    )
    native_label_column = _column_name(native_urdu, ("label", "sentiment"))
    if not native_text_column or not native_label_column:
        raise ValueError("Urdu_sentiment must include text and label/sentiment columns.")
    native_counts = {"sad": 0, "happy": 0}
    native_roman_counts = {"sad": 0, "happy": 0}
    for row in native_urdu.shuffle(seed=SEED):
        try:
            class_id = int(row[native_label_column])
        except (TypeError, ValueError):
            continue
        label = {0: "sad", 1: "happy"}.get(class_id)
        if label is None or native_counts[label] >= 450:
            continue
        clean = norm_text(row[native_text_column])
        if len(clean) < 3 or not is_urdu_script(clean):
            continue
        add_sample(label, clean)
        native_counts[label] += 1
        if native_roman_counts[label] < 150:
            roman = urdu_to_roman(clean)
            if roman:
                add_sample(label, roman)
                native_roman_counts[label] += 1

    ds2 = load_dataset("Mavkif/Roman-Urdu-Parl-split", split="train")
    if "Urdu text" in ds2.column_names and "Roman-Urdu text" in ds2.column_names:
        for urdu_text, roman_text in zip(ds2["Urdu text"], ds2["Roman-Urdu text"]):
            urdu_text, roman_text = norm_text(urdu_text), norm_text(roman_text)
            if len(urdu_text) < 8 or len(roman_text) < 8:
                continue
            emotion = detect_emotion(f"{urdu_text} {roman_text}")
            if emotion:
                add_sample(emotion, urdu_text)
                add_sample(emotion, roman_text)

    translated_rows = []
    gold_datasets = [
        (
            load_dataset("dair-ai/emotion", split="train"),
            ("text", "sentence"),
            "label",
            {
                "joy": "happy",
                "sadness": "sad",
                "anger": "angry",
                "fear": "anxious",
            },
            650,
            "dair-ai/emotion",
        ),
        (
            load_dataset(
                "google-research-datasets/go_emotions",
                "simplified",
                split="train",
            ),
            ("text",),
            "labels",
            {"annoyance": "frustrated"},
            450,
            "google-research-datasets/go_emotions",
        ),
    ]
    excluded_go_emotions = {
        "anger", "sadness", "fear", "grief", "nervousness", "disappointment",
    }
    for dataset, text_candidates, label_column, mapping, limit, dataset_name in gold_datasets:
        text_column = _column_name(dataset, text_candidates)
        if not text_column or label_column not in dataset.column_names:
            raise ValueError(f"{dataset_name} is missing the expected text or label column.")
        counts = {label: 0 for label in set(mapping.values())}
        for row in dataset.shuffle(seed=SEED):
            raw_labels = row[label_column]
            row_labels = raw_labels if isinstance(raw_labels, (list, tuple, np.ndarray)) else [raw_labels]
            emotion_names = {
                _emotion_name(dataset, label_column, value)
                for value in row_labels
            }
            if dataset_name.endswith("go_emotions"):
                if "annoyance" not in emotion_names or emotion_names & excluded_go_emotions:
                    continue
                label = "frustrated"
            else:
                label = next(
                    (mapped for source, mapped in mapping.items() if source in emotion_names),
                    None,
                )
                if label is None:
                    continue
            if counts[label] >= limit:
                continue
            english = norm_text(row[text_column])
            if len(english) < 3:
                continue
            translated_rows.append((label, english))
            if counts[label] < 120:
                add_sample(label, english)
            counts[label] += 1
            if all(count >= limit for count in counts.values()):
                break

    required_gold_labels = {"sad", "anxious", "angry", "happy", "frustrated"}
    missing_gold_labels = required_gold_labels - {
        label for label, _ in translated_rows
    }
    if missing_gold_labels:
        raise RuntimeError(
            f"Gold emotion datasets supplied no rows for labels: {sorted(missing_gold_labels)}"
        )

    nllb_tok = None
    nllb_mod = None
    translated_counts = {label: 0 for label in LABELS}
    try:
        from transformers import AutoModelForSeq2SeqLM

        nllb_tok = AutoTokenizer.from_pretrained(
            "facebook/nllb-200-distilled-600M"
        )
        nllb_tok.src_lang = "eng_Latn"
        nllb_dtype = torch.float16 if USE_FP16 else torch.float32
        nllb_mod = AutoModelForSeq2SeqLM.from_pretrained(
            "facebook/nllb-200-distilled-600M",
            torch_dtype=nllb_dtype,
        ).to(DEVICE).eval()
        urd_id = nllb_tok.convert_tokens_to_ids("urd_Arab")
        if urd_id is None or urd_id == nllb_tok.unk_token_id:
            raise ValueError("NLLB tokenizer does not expose the urd_Arab language token.")
        transliterated_counts = {label: 0 for label in LABELS}
        for start in range(0, len(translated_rows), 4):
            batch = translated_rows[start:start + 4]
            encoded = nllb_tok(
                [text for _, text in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(DEVICE)
            with torch.inference_mode():
                generated = nllb_mod.generate(
                    **encoded,
                    forced_bos_token_id=urd_id,
                    max_new_tokens=160,
                    num_beams=1,
                )
            urdu_texts = nllb_tok.batch_decode(
                generated, skip_special_tokens=True
            )
            for (label, _), translated in zip(batch, urdu_texts):
                urdu = norm_text(translated)
                if len(urdu) < 3 or not is_urdu_script(urdu):
                    continue
                add_sample(label, urdu)
                translated_counts[label] += 1
                if transliterated_counts[label] < 250:
                    roman = urdu_to_roman(urdu)
                    if roman:
                        add_sample(label, roman)
                        transliterated_counts[label] += 1
            del generated, encoded
    finally:
        del nllb_mod, nllb_tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    missing_translations = required_gold_labels - {
        label for label, count in translated_counts.items() if count
    }
    if missing_translations:
        raise RuntimeError(
            f"NLLB returned no Urdu-script translations for labels: {sorted(missing_translations)}"
        )
    print(
        "Gold dataset additions: native Urdu "
        f"{native_counts}, native Roman transliterations {native_roman_counts}; "
        f"NLLB translations={translated_counts}."
    )
    return pools


pools = collect_dataset()

base_rows = []
for label in LABELS:
    urdu_unique = list(dict.fromkeys(pools[label]["urdu"]))
    roman_unique = list(dict.fromkeys(pools[label]["roman"]))
    random.shuffle(urdu_unique)
    random.shuffle(roman_unique)
    urdu_take = urdu_unique[:PER_SCRIPT_CAP]
    roman_take = roman_unique[:PER_SCRIPT_CAP]
    print(
        f"{label:11s}: urdu={len(urdu_take):4d}/{len(urdu_unique):5d} "
        f"| roman={len(roman_take):4d}/{len(roman_unique):5d}"
    )
    for text in urdu_take + roman_take:
        base_rows.append({
            "text": text,
            "y": LABEL2ID[label],
            "target": [float(index == LABEL2ID[label]) for index in range(len(LABELS))],
        })

base_df = pd.DataFrame(base_rows)
if base_df.empty:
    raise RuntimeError("No training rows were collected.")

train_df, val_df = train_test_split(
    base_df,
    test_size=0.1,
    random_state=SEED,
    stratify=base_df["y"] if base_df["y"].nunique() > 1 else None,
)

SEED_EXAMPLES = [
    ("angry", "mujhe bohat gussa aa raha hai yeh kya bakwas hai"),
    ("angry", "dimagh kharab mat karo mera bohat ghussa aa raha hai"),
    ("angry", "مجھے اس کی بات پر شدید غصہ آ رہا ہے"),
    ("angry", "yeh bilkul ghalat baat hai mujhe sakht nafrat hai is se"),
    ("frustrated", "kuch bhi theek nahi chal raha bohat thak gaya hoon life se"),
    ("frustrated", "deadline kal hai aur kuch samajh nahi aa raha"),
    ("frustrated", "میری طبیعت ٹھیک نہیں ہے اور میں بہت تنگ آ گیا ہوں"),
    ("frustrated", "دل بہت بوجھل ہے اور کچھ سمجھ نہیں آ رہا"),
    ("sad", "میرا حال کافی خراب ہے"),
    ("sad", "میری طبیعت ٹھیک نہیں ہے"),
    ("sad", "دل بہت بوجھل ہے"),
    ("sad", "kuch karney ko nahi hai aur dil udaas hai"),
    ("sad", "sab kuch khatam hujayga aur mujhe umeed nahi"),
    ("sad", "sab kuch khaali hai aur kuch samajh nahi aa raha"),
    ("anxious", "مجھے مستقبل کے بارے میں بہت فکر اور گھبراہٹ ہو رہی ہے"),
    ("anxious", "مجھے بہت ڈر لگ رہا ہے کہ کل کیا ہوگا"),
    ("anxious", "mujhe kal ke bare mein bohat fikar ho rahi hai"),
    ("anxious", "دل گھبرا رہا ہے اور مجھے کچھ ہونے کا ڈر ہے"),
    ("happy", "آج میں بہت خوش ہوں اور دل مطمئن ہے"),
    ("happy", "aaj ka din bohat acha aur khushgawar hai"),
    ("normal", "آج موسم ابر آلود ہے اور کل بارش کا امکان ہے"),
    ("normal", "میں کل لاہور جا رہا ہوں اور شام کو واپس آؤں گا"),
    ("normal", "کھانا تیار ہے آ کر کھا لیں"),
    ("normal", "آج دفتر میں معمول کے مطابق کام ہو رہا ہے"),
    ("normal", "کل صبح دس بجے میٹنگ شروع ہوگی"),
    ("normal", "میں ابھی بازار سے سبزی لے کر آ رہا ہوں"),
    ("normal", "میں آج بس سے دفتر جا رہا ہوں"),
    ("normal", "aaj mausam theek hai aur mein bazaar ja raha hoon"),
    ("normal", "kal subah meeting das baje shuru hogi"),
    ("normal", "mein bilkul bhi udas nahi hoon balkay mutmain hoon"),
    ("normal", "mujhe bilkul bhi gussa nahi hai sab theek hai"),
    ("normal", "ab mujhe koi dar ya fikar nahi hai"),
    ("sad", "aaj kuch bhi khushi ki baat nahi hui dil udas hai"),
    ("normal", "مجھے اب کوئی پریشانی یا گھبراہٹ نہیں ہے"),
    ("sad", "Merey pas karney ko kuch ni hai, mujhe lagta hai sab kuch khatam hujayga"),
    ("sad", "sab kuch khaali hai aur kuch samajh nahi aa raha"),
]

seed_rows = [
    {
        "text": norm_text(text),
        "y": LABEL2ID[label],
        "target": [float(index == LABEL2ID[label]) for index in range(len(LABELS))],
    }
    for label, text in SEED_EXAMPLES * 6
]
train_df = pd.concat([train_df, pd.DataFrame(seed_rows)], ignore_index=True)
MIXED_EXAMPLES = [
    ("Mujhe bohat udaasi hai.", "Kal ke bare mein fikar bhi ho rahi hai.", ("sad", "anxious")),
    ("Yeh kaam baar baar ruk raha hai.", "Mujhe is baat par bohat gussa aa raha hai.", ("frustrated", "angry")),
    ("Aaj main ghar ja raha hoon.", "Lekin andar se dil udaas hai.", ("normal", "sad")),
]
mixed_rows = []
for first_sentence, second_sentence, labels in MIXED_EXAMPLES:
    target_ids = {LABEL2ID[label] for label in labels}
    for _ in range(6):
        mixed_rows.append({
            "text": norm_text(f"{first_sentence} {second_sentence}"),
            "y": min(target_ids),
            "target": [float(index in target_ids) for index in range(len(LABELS))],
        })
train_df = pd.concat([train_df, pd.DataFrame(mixed_rows)], ignore_index=True)
train_df = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID,
).to(DEVICE)
model.config.problem_type = "multi_label_classification"
model.config.mindcare_max_length = MAX_LEN
model.config.use_cache = False
model.gradient_checkpointing_enable()


def build_loader(dataframe, shuffle):
    encoded = tokenizer(
        dataframe["text"].tolist(),
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    dataset = torch.utils.data.TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor(dataframe["target"].tolist(), dtype=torch.float32),
        torch.tensor(
            [
                1.0
                + min(
                    0.6,
                    max(0.0, 8.0 - len(text.split())) / 8.0 * 0.45
                    + (0.25 if _NEGATION_RE.search(text) else 0.0),
                )
                for text in dataframe["text"].tolist()
            ],
            dtype=torch.float32,
        ),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
    )


train_loader = build_loader(train_df, True)
val_loader = build_loader(val_df, False)
optimizer = Adafactor(
    model.parameters(),
    lr=LR,
    scale_parameter=False,
    relative_step=False,
    warmup_init=False,
    weight_decay=0.01,
)
steps = ((len(train_loader) + ACCUMULATION_STEPS - 1) // ACCUMULATION_STEPS) * EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer, int(0.1 * steps), steps
)
positive_counts = torch.tensor(
    np.asarray(train_df["target"].tolist(), dtype=np.float32).sum(axis=0),
    dtype=torch.float32,
)
negative_counts = len(train_df) - positive_counts
class_weights = torch.sqrt(
    negative_counts.clamp_min(1) / positive_counts.clamp_min(1)
)
class_weights = class_weights / class_weights.mean()
criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)

history = {
    "train_loss": [],
    "val_loss": [],
    "val_macro_f1": [],
    "val_macro_precision": [],
    "val_macro_recall": [],
    "val_acc": [],
}
best_macro_f1 = -1.0
best_epoch = 0
best_state = None


def evaluate(split_loader):
    model.eval()
    all_targets = []
    all_predictions = []
    total_loss = 0.0
    with torch.no_grad():
        for input_ids, attention_mask, targets, sample_weights in split_loader:
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            targets = targets.to(DEVICE)
            sample_weights = sample_weights.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=USE_FP16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits
                elementwise_loss = criterion(logits, targets)
                loss = (
                    elementwise_loss
                    * class_weights.to(DEVICE)
                    * sample_weights.unsqueeze(1)
                ).mean()
            total_loss += loss.item() * targets.size(0)
            target_values = targets.detach().cpu().numpy() >= 0.5
            predicted_values = torch.sigmoid(logits).detach().cpu().numpy() >= 0.5
            all_targets.extend(target_values.tolist())
            all_predictions.extend(predicted_values.tolist())

    target_array = np.asarray(all_targets, dtype=bool)
    prediction_array = np.asarray(all_predictions, dtype=bool)
    macro_f1 = f1_score(target_array, prediction_array, average="macro", zero_division=0)
    macro_precision = precision_score(target_array, prediction_array, average="macro", zero_division=0)
    macro_recall = recall_score(target_array, prediction_array, average="macro", zero_division=0)
    val_acc = float(np.mean(np.all(target_array == prediction_array, axis=1)))
    per_class = f1_score(
        target_array, prediction_array, average=None, zero_division=0
    )
    report = classification_report(
        target_array,
        prediction_array,
        target_names=LABELS,
        zero_division=0,
        output_dict=True,
    )
    cm = np.asarray([
        confusion_matrix(
            target_array[:, index],
            prediction_array[:, index],
            labels=[False, True],
        )
        for index in range(len(LABELS))
    ])
    return {
        "loss": total_loss / max(len(split_loader.dataset), 1),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "val_acc": float(val_acc),
        "per_class_f1": {label: float(score) for label, score in zip(LABELS, per_class)},
        "classification_report": report,
        "confusion_matrix": cm,
    }


for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_batches = 0
    optimizer.zero_grad(set_to_none=True)
    for batch_index, (input_ids, attention_mask, targets, sample_weights) in enumerate(train_loader):
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        targets = targets.to(DEVICE)
        sample_weights = sample_weights.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=USE_FP16):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits
            smoothed_targets = targets * 0.95 + 0.025
            elementwise_loss = criterion(logits, smoothed_targets)
            loss = (
                elementwise_loss
                * class_weights.to(DEVICE)
                * sample_weights.unsqueeze(1)
            ).mean()
        group_start = (batch_index // ACCUMULATION_STEPS) * ACCUMULATION_STEPS
        group_size = min(ACCUMULATION_STEPS, len(train_loader) - group_start)
        scaler.scale(loss / group_size).backward()
        should_step = (
            (batch_index + 1) % ACCUMULATION_STEPS == 0
            or batch_index + 1 == len(train_loader)
        )
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        train_loss += loss.item()
        train_batches += 1

    metrics = evaluate(val_loader)
    history["train_loss"].append(train_loss / max(train_batches, 1))
    history["val_loss"].append(metrics["loss"])
    history["val_macro_f1"].append(metrics["macro_f1"])
    history["val_macro_precision"].append(metrics["macro_precision"])
    history["val_macro_recall"].append(metrics["macro_recall"])
    history["val_acc"].append(metrics["val_acc"])
    print(
        f"Epoch {epoch}/{EPOCHS} | loss={history['train_loss'][-1]:.4f} "
        f"| val_loss={metrics['loss']:.4f} | val_acc={metrics['val_acc']:.4f} "
        f"| macro_f1={metrics['macro_f1']:.4f} "
        f"| macro_precision={metrics['macro_precision']:.4f} "
        f"| macro_recall={metrics['macro_recall']:.4f}"
    )
    if metrics["macro_f1"] > best_macro_f1:
        best_macro_f1 = metrics["macro_f1"]
        best_epoch = epoch
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        best_metrics = metrics

model.load_state_dict(best_state)
model.to(DEVICE)
model.eval()


def predict_probs(text):
    encoded = tokenizer(
        norm_text(text),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
    )
    encoded = {key: value.to(DEVICE) for key, value in encoded.items()}
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=USE_FP16):
        logits = model(**encoded).logits
    return torch.sigmoid(logits)[0].detach().cpu().float().numpy()


probes = {
    "roman_pos": {"text": "aaj mein bohat khush hoon aur sab kuch acha chal raha hai", "expected": {"happy"}},
    "roman_distress": {"text": "mein bohat pareshan aur udas hoon kuch acha nahi lag raha", "expected": DISTRESS_SET},
    "roman_angry": {"text": "mujhe bohat gussa aa raha hai yeh kya bakwas hai", "expected": {"angry", "frustrated"}},
    "urdu_sad": {"text": "میں بہت اداس ہوں اور میرا دل ٹوٹ گیا ہے", "expected": DISTRESS_SET},
    "urdu_anxious": {"text": "مجھے مستقبل کے بارے میں بہت فکر اور گھبراہٹ ہو رہی ہے", "expected": {"anxious"}},
    "urdu_normal": {"text": "آج موسم ابر آلود ہے اور کل بارش کا امکان ہے", "expected": {"normal"}},
    "short_urdu_distress": {
        "text": "میرا حال کافی خراب ہے",
        "expected": DISTRESS_SET,
        "min_distress": 0.45,
        "max_normal": 0.35,
    },
    "compositional_empty_roman": {
        "text": "Merey pas karney ko kuch ni hai , mujhe lagta hai sab kuch khatam hujayga",
        "expected": DISTRESS_SET,
        "min_distress": 0.45,
        "max_normal": 0.35,
    },
    "compositional_empty_mixed": {
        "text": "sab kuch khaali hai aur kuch samajh nahi aa raha",
        "expected": DISTRESS_SET,
        "min_distress": 0.45,
        "max_normal": 0.35,
    },
    "negated_anxiety": {
        "text": "ab mujhe koi dar ya fikar nahi hai",
        "expected": {"normal"},
        "min_normal": 0.50,
        "max_distress": 0.30,
    },
}
probe_results = {}
for name, probe in probes.items():
    text = probe["text"]
    expected_set = probe["expected"]
    probabilities = predict_probs(text)
    top = ID2LABEL[int(probabilities.argmax())]
    normal_probability = float(probabilities[LABEL2ID["normal"]])
    distress_probability = float(max(probabilities[:len(DISTRESS_SET)]))
    passed = (
        top in expected_set
        and distress_probability >= probe.get("min_distress", 0.0)
        and normal_probability < probe.get("max_normal", 1.01)
        and normal_probability >= probe.get("min_normal", 0.0)
        and distress_probability < probe.get("max_distress", 1.01)
    )
    probe_results[name] = {
        "text": text,
        "top": top,
        "probabilities": {
            label: float(probability)
            for label, probability in zip(LABELS, probabilities)
        },
        "normal_probability": normal_probability,
        "distress_probability": distress_probability,
        "requirements": {
            "min_distress": probe.get("min_distress"),
            "max_normal": probe.get("max_normal"),
            "min_normal": probe.get("min_normal"),
            "max_distress": probe.get("max_distress"),
        },
        "passed": passed,
    }
    print(
        f"{name:15s} -> {top:10s} | "
        f"{dict(zip(LABELS, np.round(probabilities, 3).tolist()))}"
    )
    if not passed:
        raise RuntimeError(
            f"Probe {name} failed: expected {sorted(expected_set)}, got {top} "
            f"(P(normal)={normal_probability:.4f}, max distress={distress_probability:.4f})"
        )

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
plots_dir = Path(OUT_DIR) / "plots"
plots_dir.mkdir(parents=True)

epochs = np.arange(1, EPOCHS + 1)
plt.figure(figsize=(9, 5))
plt.plot(epochs, history["train_loss"], marker="o", label="Train loss")
plt.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
plt.plot(epochs, history["val_macro_f1"], marker="o", label="Validation macro-F1")
plt.xlabel("Epoch")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(plots_dir / "training_curves.png", dpi=160)
plt.close()

cm = best_metrics["confusion_matrix"]
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for index, (axis, matrix, label) in enumerate(zip(axes.flat, cm, LABELS)):
    normalized = matrix.astype(np.float64) / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks((0, 1), ("off", "on"))
    axis.set_yticks((0, 1), ("off", "on"))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"{label} (count / normalized)")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]}\n{normalized[row, column]:.2f}",
                ha="center",
                va="center",
                color="white" if normalized[row, column] > 0.55 else "black",
            )
fig.tight_layout()
fig.savefig(plots_dir / "confusion_matrix.png", dpi=160)
plt.close(fig)

per_class_f1 = best_metrics["per_class_f1"]
fig, axis = plt.subplots(figsize=(8, 5))
axis.barh(LABELS, [per_class_f1[label] for label in LABELS], color="#4C78A8")
axis.axvline(best_macro_f1, color="#E45756", linestyle="--", label=f"Macro-F1 {best_macro_f1:.4f}")
axis.set_xlim(0, 1)
axis.set_xlabel("F1 score")
axis.set_title("Per-class F1")
axis.legend()
axis.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(plots_dir / "per_class_f1.png", dpi=160)
plt.close(fig)

model.save_pretrained(OUT_DIR, safe_serialization=True)
tokenizer.save_pretrained(OUT_DIR)
with open(Path(OUT_DIR) / "label_mapping.json", "w", encoding="utf-8") as handle:
    json.dump(
        {"labels": LABELS, "id2label": ID2LABEL, "label2id": LABEL2ID},
        handle,
        indent=2,
    )

onnx_summary = {}
onnx_path = Path(OUT_DIR) / "model.onnx"
sample = tokenizer(
    "mera haal kaafi kharab hai",
    return_tensors="pt",
    truncation=True,
    max_length=MAX_LEN,
)
dummy_input_ids = sample["input_ids"].to("cpu")
dummy_attention_mask = sample["attention_mask"].to("cpu")
export_model = model.cpu().eval()
torch.onnx.export(
    export_model,
    (dummy_input_ids, dummy_attention_mask),
    str(onnx_path),
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    },
    opset_version=17,
    do_constant_folding=True,
)
import onnxruntime as ort

session = ort.InferenceSession(
    str(onnx_path),
    providers=["CPUExecutionProvider"],
)
with torch.inference_mode():
    torch_logits = model(
        input_ids=dummy_input_ids,
        attention_mask=dummy_attention_mask,
    ).logits.detach().cpu().float().numpy()[0]
start = pd.Timestamp.now().timestamp()
ort_logits = session.run(
    ["logits"],
    {
        "input_ids": dummy_input_ids.numpy(),
        "attention_mask": dummy_attention_mask.numpy(),
    },
)[0][0]
elapsed_ms = (pd.Timestamp.now().timestamp() - start) * 1000.0
onnx_summary = {
    "max_diff": float(np.max(np.abs(torch_logits - ort_logits))),
    "latency_ms": float(elapsed_ms),
    "onnxruntime_available": True,
}
if onnx_summary["max_diff"] >= 1e-3:
    raise RuntimeError(
        f"PyTorch/ONNX numerical mismatch: max_diff={onnx_summary['max_diff']}"
    )

metrics_summary = {
    "base_model": BASE_MODEL,
    "labels": LABELS,
    "label2id": LABEL2ID,
    "id2label": ID2LABEL,
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_macro_f1,
    "macro_f1": best_macro_f1,
    "macro_precision": best_metrics["macro_precision"],
    "macro_recall": best_metrics["macro_recall"],
    "val_acc": best_metrics["val_acc"],
    "per_class_f1": best_metrics["per_class_f1"],
    "classification_report": best_metrics["classification_report"],
    "probe_gate": probe_results,
    "onnx": onnx_summary,
    "training": {
        "seed": SEED,
        "epochs": EPOCHS,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "per_script_cap": PER_SCRIPT_CAP,
        "fp16": USE_FP16,
        "multi_label": True,
        "loss": "BCEWithLogitsLoss",
        "label_smoothing": 0.05,
        "history": history,
    },
}
with open(Path(OUT_DIR) / "metrics_summary.json", "w", encoding="utf-8") as handle:
    json.dump(metrics_summary, handle, indent=2, ensure_ascii=False)

from export_onnx_and_xai import (
    ModelRunner,
    explain_text,
    save_explainability_artifacts,
)

xai_runner = ModelRunner(Path(OUT_DIR), backend="pytorch", device="cpu")
explanation_samples = [
    "mujhe bohat udas aur akela mehsoos ho raha hai",
    "ab mujhe koi dar ya fikar nahi hai",
    "میں بہت اداس ہوں اور میرا دل ٹوٹ گیا ہے",
]
explanation_results = [explain_text(xai_runner, text) for text in explanation_samples]
save_explainability_artifacts(Path(OUT_DIR), explanation_results, onnx_summary)

shutil.make_archive("urdu_6emotion_verified", "zip", OUT_DIR)

try:
    from google.colab import files

    files.download("urdu_6emotion_verified.zip")
except ImportError:
    print("Package:", Path("urdu_6emotion_verified.zip").resolve())
