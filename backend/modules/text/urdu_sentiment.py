"""
modules/text/urdu_sentiment.py — Comprehensive Urdu Text Sentiment & Mental Health Analysis Engine.

Handles:
  1. Language identification (Urdu script, Roman Urdu, Mixed).
  2. Text canonicalization & normalization for Urdu script variants.
  3. Valence & Sentiment scoring (Positive, Neutral, Negative).
  4. Mental-health emotion classification (Happy, Sad, Angry, Anxious, Frustrated, Normal).
  5. Urdu negation handling (e.g. "خوش نہیں" -> sad, "سکون نہیں" -> anxious/sad).
  6. Crisis & self-harm detection with regional emergency hotlines.
  7. Clinical disorder correlation (Depression, Anxiety, Bipolar, PTSD).
  8. Culturally supportive therapeutic guidance & recommendations.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from ..fusion.calibration import bounded_temperature
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

logger = logging.getLogger("mindcare.text.urdu_sentiment")

_XLMR_URDU_LOCK = threading.Lock()
_XLMR_URDU_LOADED = False
_XLMR_URDU: Optional[Dict[str, Any]] = None
_XLMR_URDU_LABELS = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
_XAI_STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "and", "or", "to", "of",
    "in", "on", "at", "for", "with", "i", "me", "my", "you", "we", "they", "hai",
    "hain", "ho", "hoon", "hun", "tha", "thi", "the", "mein", "main", "ka", "ki", "ke", "ko",
    "se", "par", "اور", "میں", "ہے", "ہیں", "کا", "کی", "کے", "کو", "سے", "پر",
}
_XAI_WORD_RE = re.compile(r"[A-Za-z0-9']+|[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+")
_CONTRASTIVE_MARKERS = {"but", "however", "although", "yet", "مگر", "لیکن", "magar", "lekin"}


def _get_xlmr_urdu() -> Optional[Dict[str, Any]]:
    """Load the local Urdu XLM-R model once, without network access."""
    global _XLMR_URDU_LOADED, _XLMR_URDU
    if _XLMR_URDU_LOADED:
        return _XLMR_URDU

    with _XLMR_URDU_LOCK:
        if _XLMR_URDU_LOADED:
            return _XLMR_URDU

        candidates = [
            os.environ.get("MINDCARE_URDU_XLMR_DIR"),
            os.fspath(ModelPaths().text_xlmr_dir),
        ]
        if not os.environ.get("MINDCARE_MODEL_ROOT"):
            candidates.append(os.fspath(ModelPaths().legacy_models / "text_xlmr"))
        model_dir = next(
            (os.path.abspath(path) for path in candidates
             if path and is_nonempty_file(os.path.join(path, "config.json"))
             and (
                 is_nonempty_file(os.path.join(path, "model.safetensors"))
                 or is_nonempty_file(os.path.join(path, "pytorch_model.bin"))
             )),
            None,
        )
        if model_dir:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_dir, local_files_only=True
                ).to("cpu").eval()

                temperature = 1.0
                calibration_path = os.path.join(model_dir, "calibration.json")
                if os.path.isfile(calibration_path):
                    try:
                        with open(calibration_path, "r", encoding="utf-8") as calibration_file:
                            temperature = bounded_temperature(
                                json.load(calibration_file).get("temperature", 1.0)
                            )
                    except (OSError, ValueError, TypeError, json.JSONDecodeError):
                        temperature = 1.0

                id2label = model.config.id2label
                labels = [
                    str(id2label.get(index, id2label.get(str(index), ""))).lower()
                    for index in range(len(id2label))
                ]
                if len(labels) != len(_XLMR_URDU_LABELS) or set(labels) != set(_XLMR_URDU_LABELS):
                    labels = _XLMR_URDU_LABELS
                _XLMR_URDU = {
                    "tokenizer": tokenizer,
                    "model": model,
                    "temperature": temperature,
                    "labels": labels,
                    "torch": torch,
                }
            except Exception:
                _XLMR_URDU = None

        _XLMR_URDU_LOADED = True
        return _XLMR_URDU


def _compute_word_attributions(
    text: str, base_probs: Dict[str, float], target_emotion: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Estimate token impacts with one batched model pass and Urdu/Roman-Urdu cues."""
    matches = list(_XAI_WORD_RE.finditer(text))
    words = [match.group(0) for match in matches]
    if not words:
        return {"attended_words": [], "discarded_words": []}

    lowered = [word.lower() for word in words]
    contrast_at = next(
        (index for index, word in enumerate(lowered) if word in _CONTRASTIVE_MARKERS),
        None,
    )
    lexical_scores = [0.0] * len(words)
    negated_cues = set()
    is_script = bool(_URDU_SCRIPT_RE.search(text))
    lexicon_key = "urdu" if is_script else "roman"

    for emotion, lexicon in URDU_LEXICON.items():
        for cue in lexicon[lexicon_key]:
            sequence = (
                cue.split()
                if is_script
                else re.findall(r"[a-zA-Z']+", cue.lower())
            )
            sequence = [part.lower() for part in sequence]
            if not sequence:
                continue
            for start in range(len(words) - len(sequence) + 1):
                if lowered[start:start + len(sequence)] != sequence:
                    continue
                context_start = max(0, start - 3)
                context_end = min(len(words), start + len(sequence) + 3)
                negated = any(
                    lowered[index] in URDU_NEGATORS
                    for index in range(context_start, context_end)
                    if not start <= index < start + len(sequence)
                )
                if negated and emotion == "happy":
                    negated_cues.update(range(start, start + len(sequence)))
                if negated and emotion in ("sad", "angry", "anxious"):
                    cue_target = "normal"
                elif negated and emotion == "happy":
                    cue_target = "sad"
                else:
                    cue_target = emotion
                cue_weight = 2.5 if len(sequence) > 1 else 1.0
                signed_weight = cue_weight if cue_target == target_emotion else -cue_weight * 0.5
                for index in range(start, start + len(sequence)):
                    lexical_scores[index] += signed_weight / len(sequence)

    model_deltas = [None] * len(words)
    xlmr = _XLMR_URDU if _XLMR_URDU_LOADED else None
    if xlmr is not None:
        eligible = [
            index for index, word in enumerate(lowered)
            if word not in _XAI_STOPWORDS and word not in _CONTRASTIVE_MARKERS
        ]
        eligible = sorted(
            eligible, key=lambda index: abs(lexical_scores[index]), reverse=True
        )[:1]
        if eligible:
            mask_token = xlmr["tokenizer"].mask_token or " "
            variants = [
                text[:matches[index].start()] + mask_token + text[matches[index].end():]
                for index in eligible
            ]
            try:
                encoded = xlmr["tokenizer"](
                    variants, return_tensors="pt", padding=True, truncation=True, max_length=512
                )
                with xlmr["torch"].inference_mode():
                    logits = xlmr["model"](**encoded).logits
                    probabilities = xlmr["torch"].softmax(
                        logits / xlmr["temperature"], dim=-1
                    ).detach().cpu().tolist()
                baseline = float(base_probs.get(target_emotion, 0.0))
                target_index = xlmr["labels"].index(target_emotion)
                for index, row in zip(eligible, probabilities):
                    model_deltas[index] = baseline - float(row[target_index])
            except Exception as exc:
                logger.warning("Batched Urdu word attribution failed; using lexicon cues: %s", exc)

    aggregated = {}
    discarded = []
    seen_discarded = set()
    for index, word in enumerate(words):
        lexical_delta = float(np.tanh(lexical_scores[index] / 2.0) * 0.08)
        model_delta = model_deltas[index]
        delta = lexical_delta if model_delta is None else 0.75 * model_delta + lexical_delta
        if contrast_at is not None and index < contrast_at:
            delta *= 0.5
            reason = "pre_contrastive_mask"
            key = (word, reason)
            if key not in seen_discarded:
                discarded.append({"word": word, "reason": reason})
                seen_discarded.add(key)
        if index in negated_cues:
            key = (word, "negation_flipped")
            if key not in seen_discarded:
                discarded.append({"word": word, "reason": "negation_flipped"})
                seen_discarded.add(key)
        if word.lower() in _XAI_STOPWORDS and abs(delta) < 0.01:
            key = (word, "stopword_neutral")
            if key not in seen_discarded:
                discarded.append({"word": word, "reason": "stopword_neutral"})
                seen_discarded.add(key)
        aggregated[word] = aggregated.get(word, 0.0) + delta

    attended = [
        {
            "word": word,
            "weight": round(weight, 4),
            "role": "amplifies" if weight > 0 else "opposes",
        }
        for word, weight in sorted(aggregated.items(), key=lambda item: abs(item[1]), reverse=True)
        if abs(weight) >= 0.0001
    ][:6]
    return {"attended_words": attended, "discarded_words": discarded}


# ── Character & Script Patterns ──────────────────────────────────────────────
_URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")

_ROMAN_URDU_MARKERS = {
    "mein", "main", "mujhe", "mera", "meri", "mere", "hum", "humein", "hamara",
    "hai", "hain", "tha", "thi", "the", "nahi", "nahin", "nhi", "bohat", "boht",
    "bht", "bohot", "zyada", "zada", "kam", "kuch", "koi", "dil", "dimagh",
    "udaas", "toota hua", "udasi", "khush", "khushi", "pareshan", "pareshani", "gussa",
    "darr", "khauf", "dard", "takleef", "rona", "roti", "aansu", "sukoon",
    "khatam", "zindagi", "marna", "jeena", "theek", "acha", "bura", "yar",
    "ma", "hu", "chahta", "chahti", "chalaang", "ghar", "kya", "karunga",
    "gayi", "gaya", "neend",
}

_URDU_VARIANTS = {
    "ي": "ی", "ى": "ی",
    "ك": "ک",
    "ه": "ہ", "ۀ": "ہ", "ة": "ہ",
    "أ": "ا", "إ": "ا", "آ": "آ",
    "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
    "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
}

_STRIP_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]")

# ── Crisis / Emergency Phrases ───────────────────────────────────────────────
_URDU_CRISIS_RE = re.compile(
    r"(خود\s*کشی"
    r"|اپنی\s+جان\s+(?:لے|دے|دینا|لوں|دوں)"
    r"|مرنا\s+چاہت[ای]\s+ہوں"
    r"|مر\s*جانا\s+چاہت[ای]"
    r"|جینا\s+نہیں\s+چاہت[ای]"
    r"|زندہ\s+نہیں\s+رہنا\s+چاہت[ای]"
    r"|زندگی\s+ختم\s+کر"
    r"|اپنے\s+آپ\s+کو\s+(?:ختم|نقصان|زخمی)"
    r"|خود\s+کو\s+(?:ختم|نقصان|مار))"
)

_ROMAN_URDU_CRISIS_RE = re.compile(
    r"\b("
    r"khud[\s-]?kushi|khudkushi"
    r"|marna\s+chaht[ai]\s+ho?n?"
    r"|mar\s+jana\s+chaht[ai]"
    r"|jeena\s+nahi\s+chaht[ai]"
    r"|zinda\s+nahi\s+rehna\s+chaht[ai]"
    r"|jaan\s+de\s+d(?:e|u)n?"
    r"|apni\s+jaan\s+(?:le|de)\s*(?:l[ou]n|d[ou]n)?"
    r"|zindagi\s+khatam\s+kar"
    r"|apne\s+aap\s+ko\s+(?:khatam|nuqsan|zakhm[iy])"
    r"|khud\s+ko\s+(?:khatam|nuqsan)"
    r")\b",
    re.IGNORECASE,
)

URDU_SAFETY_NOTICE = (
    "اگر آپ خود کو نقصان پہنچانے یا زندگی ختم کرنے کے بارے میں سوچ رہے ہیں، "
    "تو براہ کرم فوری طور پر مدد حاصل کریں: پاکستان میں مفت ہیلپ لائن Umang پر رابطہ کریں "
    "(0317-4288665 / 0311-7786264) یا findahelpline.com پر رجوع کریں۔ آپ اکیلے نہیں ہیں، "
    "اور کسی بااعتماد انسان سے بات کرنا آپ کی مدد کر سکتا ہے۔"
)

# ── Emotion Lexicons for Urdu & Roman Urdu ────────────────────────────────────
URDU_LEXICON = {
    "happy": {
        "urdu": {
            "خوش", "خوشی", "خوشگوار", "مسکرا", "مسکراہٹ", "شکر", "الحمدللہ", "بہترین",
            "اچھا", "عمدہ", "شاندار", "سکون", "راحت", "امید", "محبت", "پیار", "کامیاب",
            "کامیابی", "اطمینان", "مبارک", "دلکش", "پرسکون", "خوشحال", "زندہ دل", "فخر",
            "لطف", "خوبصورت", "شادمانی", "تسلی", "جشن", "حوصلہ", "روشنی",
            "سکون ملا", "مزہ آیا", "بہت مزہ"
        },
        "roman": {
            "khush", "khushi", "sukoon", "behtareen", "acha", "achha", "shukar",
            "alhamdulillah", "umeed", "pyar", "kamiyab", "rahat", "mutmain", "enjoy",
            "hansi", "muskurahat", "proud", "shandar", "pyara", "khoobsurat",
            "approve", "achha aaya", "maza aaya", "sukoon mila"
        }
    },
    "sad": {
        "urdu": {
            "اداس", "اداسی", "غم", "غمگین", "رونا", "روتی", "روتا", "آنسو", "تنہا", "تنہائی",
            "اکیلا", "اکیلی", "مایوس", "مایوسی", "تکلیف", "درد", "مردہ", "بےکار", "بوجھ",
            "خالی", "دل ٹوٹ", "افسردہ", "مصیبت", "صدمہ", "حوصلہ ہار", "تباہ", "تاریکی",
            "اندھیرا", "محرومی", "برباد", "رنج", "پژمردہ", "بے بسی", "بیزاری", "موت",
            "اکتاہٹ", "نقصان", "حسرت", "بے رونق", "ارمان", "بچھڑے", "رنجش", "ظلمت",
            "سوکھے ہوئے پھول", "دل دکھانے", "چھوڑ کے جانے"
        },
        "roman": {
            "udaas", "udasi", "gham", "ghamgeen", "rona", "roti", "rota", "aansu",
            "tanha", "tanhai", "akela", "akeli", "mayoos", "mayoosi", "takleef", "dard",
            "bekaar", "bojh", "khali", "afsurda", "barbaad", "toot", "sad", "depression",
            "depressed", "bebasi", "mehroom", "bechain", "toota", "toota hua"
        }
    },
    "angry": {
        "urdu": {
            "غصہ", "غصے", "نفرت", "برا", "بدمزاج", "چیخ", "جھگڑا", "لڑائی", "مارنا",
            "بیزار", "پاگل", "خباثت", "سخت", "برہم", "اشتعال", "دشمنی", "ناراض", "ناراضگی",
            "بدلہ", "دھمکی", "ناراضگی", "حسد", "جلن", "کینہ", "بغض",
            "ناانصافی", "ظلم", "بدتمیزی", "شدید غصہ", "غصہ آ"
        },
        "roman": {
            "gussa", "gusse", "nafrat", "bura", "larai", "bizaar", "pagal",
            "naraaz", "narazgi", "cheekh", "dushmani", "badla", "irritate", "hate",
            "ghussa", "na-insafi", "zulm", "badtameezi"
        }
    },
    "anxious": {
        "urdu": {
            "پریشان", "پریشانی", "خوف", "ڈر", "ڈرنا", "گھبراہٹ", "بے چینی", "بےچین",
            "دھڑکن", "فکر", "فکرمند", "سانس پھول", "پینک", "وسوسہ", "خطرہ", "سہم",
            "سہمنا", "دباؤ", "سٹریس", "ٹینشن", "ڈراونا", "ہراس", "اضطراب", "بے آرامی"
        },
        "roman": {
            "pareshan", "pareshani", "khauf", "darr", "ghabrahat", "bechaini", "fakar",
            "tension", "soch", "overthinking", "stress", "panic", "dar", "khof", "dhadkan",
            "pressure"
        }
    },
    "frustrated": {
        "urdu": {
            "الجھن", "رکاوٹیں", "سمجھ نہیں آتا", "سمجھ نہیں آ رہا", "تھک گیا", "تھک گئی", "اکتاہٹ", "بےبس", "عاجز", "بیوس", "پھنس گیا",
            "بیزار", "بے بس", "ناکام", "رکاوٹ", "مسئلہ", "تنگ", "تنگ آ", "نہیں چل رہا",
            "مجبور"
        },
        "roman": {
            "uljhan", "thak gaya", "thak gayi", "bebas", "aajiz", "frustrate", "fas gaya",
            "tang agaya", "tang a gayi", "thak", "atak", "dimagh kharab", "tang aa",
            "tang", "koi faida nahi"
        }
    },
    "normal": {
        "urdu": {
            "ٹھیک", "عام", "روزمرہ", "معمول", "صحیح", "کام", "آج", "بات", "خبر",
            "کتاب", "کتابیں", "لائبریری", "یونیورسٹی", "کلاس", "لیکچر", "گھر", "دفتر",
            "پڑھائی", "دوست", "طبیعت", "حالات"
        },
        "roman": {
            "theek", "aam", "normal", "kam", "baat", "routine", "rozmarrah", "sahi", "chal",
            "university", "lecture", "lab", "library", "market", "sabzi", "doodh"
        }
    }
}

URDU_NEGATORS = {
    "نہیں", "نہ", "مت", "کبھی نہیں", "کوئی نہیں", "بغیر", "بنا", "نقصان نہیں",
    "nahi", "nahin", "nhi", "mat", "kabhi nahi", "bina", "baghair", "no", "not"
}

URDU_INTENSIFIERS = {
    "بہت", "بے حد", "انتہائی", "شدید", "سخت", "زیادہ", "حد سے زیادہ", "مکمل",
    "bohat", "boht", "bht", "bohot", "zyada", "intehai", "shadeed", "sakht", "puree"
}

_MASKED_URDU_RE = re.compile(
    r"(?:مگر|لیکن).{0,60}(?:اندر\s+سے|خالی|اداس|غم|تنہا|رونے|درد|ٹوٹ)"
    r"|اندر\s+سے.{0,40}(?:خالی|اداس|غم|تنہا|درد|ٹوٹ)"
)
_MASKED_ROMAN_URDU_RE = re.compile(
    r"(?:andar\s+se).{0,60}(?:khali|udaas|gham|tanha|toot\w*|dard)"
    r".{0,60}(?:normal|act|smil\w*|hans\w*)"
    r"|(?:bas|magar|lekin|but).{0,60}(?:khali|udaas|gham|tanha|toot\w*|dard)",
    re.IGNORECASE,
)


def is_urdu_or_roman_urdu(text: str) -> bool:
    """True if text contains Urdu Arabic-script characters or distinct Roman Urdu words."""
    if not text or not isinstance(text, str):
        return False
    if _URDU_SCRIPT_RE.search(text):
        return True
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return False
    urdu_word_count = sum(1 for w in words if w in _ROMAN_URDU_MARKERS)
    return urdu_word_count >= 2 or (len(words) <= 3 and urdu_word_count >= 1)


def is_urdu_text(text: str) -> bool:
    """Backward-compatible language-detection entry point."""
    return is_urdu_or_roman_urdu(text)


def normalize_urdu_script(text: str) -> str:
    """Canonicalize Urdu script variants for robust lexical matching."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(_URDU_VARIANTS.get(c, c) for c in text)
    text = _STRIP_DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def check_urdu_safety(text: str) -> Tuple[bool, Optional[str]]:
    """Checks for self-harm or emergency crisis phrases in Urdu and Roman Urdu."""
    if not text:
        return False, None
    s = str(text)
    norm = normalize_urdu_script(s)
    if _URDU_CRISIS_RE.search(norm) or _ROMAN_URDU_CRISIS_RE.search(s):
        return True, URDU_SAFETY_NOTICE
    return False, None


def analyze_urdu_sentiment(text: str) -> Dict[str, Any]:
    """
    Performs sentiment analysis and mental-health emotion categorization
    on Urdu (Arabic script or Roman transliteration).

    Returns the contract matching format_result() in app.py:
      {
        "input_text": text,
        "clean_text": normalized_text,
        "selected_emotion": "sad",
        "emotion": "sad",
        "emotion_confidence": 0.88,
        "confidence": 0.88,
        "sentiment": "negative",
        "sentiment_score": -0.75,
        "emotion_probabilities": {...},
        "disorder_probabilities": {...},
        "top_disorder": {...},
        "urgent": bool,
        "safety_notice": Optional[str],
        "language": "ur" | "ur-Latn",
        "recommendations": {...}
      }
    """
    raw = str(text).strip()
    is_script = bool(_URDU_SCRIPT_RE.search(raw))
    language_code = "ur" if is_script else "ur-Latn"
    normalized = normalize_urdu_script(raw) if is_script else raw.lower()

    # Safety check
    is_urgent, safety_notice = check_urdu_safety(raw)

    # Tokenize
    if is_script:
        tokens = [t.strip("،۔؟!؛:") for t in normalized.split() if t.strip("،۔؟!؛:")]
    else:
        tokens = re.findall(r"\b[a-zA-Z']+\b", normalized.lower())

    # Score emotions with negation & intensifier context
    scores: Counter = Counter()
    negation_flipped = False
    masked_sentiment = bool(
        _MASKED_URDU_RE.search(normalized)
        if is_script else _MASKED_ROMAN_URDU_RE.search(normalized)
    )
    for emo in URDU_LEXICON:
        scores[emo] = 0.1  # baseline smoothing

    cue_sequences = {
        emotion: [
            (
                cue,
                tuple(cue.split()) if is_script else tuple(re.findall(r"\b[a-zA-Z']+\b", cue.lower())),
            )
            for cue in lex_dict["urdu" if is_script else "roman"]
        ]
        for emotion, lex_dict in URDU_LEXICON.items()
    }
    poetic_sadness_cues = {
        "دل ٹوٹ", "تاریکی", "اندھیرا", "خالی", "بے رونق"
    } if is_script else {"toot", "khali", "andhera"}
    poetic_sadness = False

    total_tokens = max(1, len(tokens))
    for i, tok in enumerate(tokens):
        # Look around for negators and intensifiers
        lookback = set(tokens[max(0, i - 3):i])
        lookahead = set(tokens[i + 1:min(len(tokens), i + 3)])
        has_negator = bool(URDU_NEGATORS & (lookback | lookahead))
        has_intensifier = bool(URDU_INTENSIFIERS & lookback)
        weight = 2.0 if has_intensifier else 1.2

        for emo, lex_dict in URDU_LEXICON.items():
            cue_matches = [
                cue for cue, sequence in cue_sequences[emo]
                if sequence and tuple(tokens[i:i + len(sequence)]) == sequence
            ]
            if cue_matches:
                cue_weight = weight * (
                    2.5 if any(
                        len(sequence) > 1 and cue in cue_matches
                        for cue, sequence in cue_sequences[emo]
                    ) else 1.0
                )
                if emo == "sad" and poetic_sadness_cues.intersection(cue_matches):
                    poetic_sadness = True
                negated_frustration_phrase = emo == "frustrated" and any(
                    set(cue.split()) & URDU_NEGATORS for cue in cue_matches
                )
                if has_negator and not negated_frustration_phrase:
                    if emo == "happy":
                        negation_flipped = True
                        scores["sad"] += cue_weight * 1.5
                        scores["anxious"] += cue_weight * 0.8
                    elif emo in ("sad", "angry", "anxious"):
                        scores["normal"] += cue_weight * 1.2
                        scores[emo] = max(0.0, scores[emo] - 0.5)
                else:
                    scores[emo] += cue_weight

    # If safety triggered, heavily elevate sad/depression
    if is_urgent:
        scores["sad"] += 5.0
        scores["anxious"] += 3.0

    # Probability normalization
    all_emotions = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
    raw_vals = np.array([scores[e] for e in all_emotions], dtype=np.float64)
    exp_vals = np.exp(raw_vals - np.max(raw_vals))
    probs = exp_vals / np.sum(exp_vals)
    rule_probs = {e: float(p) for e, p in zip(all_emotions, probs)}
    prob_dict = {e: round(p, 4) for e, p in rule_probs.items()}
    rule_top = max(rule_probs, key=rule_probs.get)
    has_rule_cue = max(
        rule_probs[emotion]
        for emotion in ("happy", "sad", "angry", "frustrated", "anxious")
    ) > rule_probs["normal"] + 0.08

    selected_emotion = max(prob_dict, key=prob_dict.get)
    confidence = prob_dict[selected_emotion]
    urdu_model_used = "urdu-lexicon-rules"
    model_probs = None
    temperature = 1.0
    fusion_branch = "lexicon_rules"
    if is_urgent:
        fusion_branch = "urgent_safety_rules"

    if not is_urgent:
        xlmr = _get_xlmr_urdu()
        if xlmr is not None:
            try:
                temperature = float(xlmr["temperature"])
                inputs = xlmr["tokenizer"](
                    raw, return_tensors="pt", truncation=True, max_length=512
                )
                with xlmr["torch"].inference_mode():
                    logits = xlmr["model"](**inputs).logits
                    xlmr_probs = xlmr["torch"].softmax(
                        logits / temperature, dim=-1
                    ).squeeze(0).detach().cpu().tolist()

                model_probs = {
                    emotion: float(xlmr_probs[xlmr["labels"].index(emotion)])
                    for emotion in all_emotions
                }
                raw_xlmr_probs = dict(model_probs)
                poetic_sadness = poetic_sadness and (
                    rule_top == "sad" or model_probs["sad"] >= 0.90
                )

                if negation_flipped or poetic_sadness or masked_sentiment:
                    fusion_branch = "negation_or_poetic_fusion"
                    blended = {
                        emotion: 0.55 * rule_probs[emotion] + 0.45 * model_probs[emotion]
                        for emotion in all_emotions
                    }
                    blended["sad"] = max(
                        blended["sad"],
                        max(blended[emotion] for emotion in all_emotions if emotion != "sad")
                        + 0.01,
                    )
                elif not has_rule_cue:
                    has_explicit_normal_cue = scores["normal"] > 0.1
                    confident_non_sad = max(
                        model_probs[emotion]
                        for emotion in all_emotions if emotion != "sad"
                    ) >= 0.85
                    if rule_top == "normal" and has_explicit_normal_cue:
                        rule_weight = 0.85
                        fusion_branch = "rule_dominant_neutral_cues"
                    else:
                        rule_weight = 0.20 if confident_non_sad else 0.80
                        fusion_branch = (
                            "model_dominant_without_rule_cue"
                            if confident_non_sad else "rule_dominant_without_rule_cue"
                        )
                    blended = {
                        emotion: rule_weight * rule_probs[emotion]
                        + (1.0 - rule_weight) * model_probs[emotion]
                        for emotion in all_emotions
                    }
                    if not confident_non_sad and rule_top == "normal":
                        blended["normal"] = max(
                            blended["normal"],
                            max(blended[emotion] for emotion in all_emotions if emotion != "normal")
                            + 1e-6,
                        )
                elif rule_top in ("angry", "frustrated", "anxious"):
                    model_top = max(model_probs, key=model_probs.get)
                    conflicting_negative_cue = (
                        model_top in ("angry", "frustrated", "anxious", "sad")
                        and model_top != rule_top
                    )
                    rule_weight = 0.80 if conflicting_negative_cue else 0.55
                    fusion_branch = (
                        "rule_dominant_conflicting_negative_class"
                        if conflicting_negative_cue else "negative_class_rebalanced"
                    )
                    negative_classes = ("sad", "angry", "frustrated", "anxious")
                    negative_total = sum(rule_probs[emotion] for emotion in negative_classes)
                    adjusted_model_probs = dict(model_probs)
                    sad_mass = adjusted_model_probs["sad"]
                    for emotion in negative_classes:
                        adjusted_model_probs[emotion] = (
                            adjusted_model_probs[emotion]
                            - (sad_mass if emotion == "sad" else 0.0)
                            + sad_mass * rule_probs[emotion] / negative_total
                        )
                    blended = {
                        emotion: (1.0 - rule_weight) * adjusted_model_probs[emotion]
                        + rule_weight * rule_probs[emotion]
                        for emotion in all_emotions
                    }
                elif rule_top == "happy" and not negation_flipped:
                    fusion_branch = "happy_rule_fusion"
                    blended = {
                        emotion: 0.60 * rule_probs[emotion] + 0.40 * model_probs[emotion]
                        for emotion in all_emotions
                    }
                else:
                    fusion_branch = "balanced_rule_model_fusion"
                    blended = {
                        emotion: 0.55 * rule_probs[emotion] + 0.45 * model_probs[emotion]
                        for emotion in all_emotions
                    }
                total = sum(blended.values())
                prob_dict = {
                    emotion: round(probability / total, 4)
                    for emotion, probability in blended.items()
                }
                selected_emotion = max(prob_dict, key=prob_dict.get)
                confidence = prob_dict[selected_emotion]
                urdu_model_used = "xlm-roberta-urdu+rules"
            except Exception as exc:
                model_probs = None
                temperature = 1.0
                raw_xlmr_probs = None
                fusion_branch = "lexicon_rules_after_model_error"
                logger.warning("Urdu XLM-R inference failed; using lexicon rules: %s", exc)
        else:
            raw_xlmr_probs = None
    else:
        raw_xlmr_probs = None

    attribution_base = model_probs if model_probs is not None else prob_dict
    word_attributions = _compute_word_attributions(
        raw, attribution_base, selected_emotion
    )
    explainability = {
        **word_attributions,
        "confidence_trace": {
            "raw_xlmr_probs": (
                {emotion: round(value, 4) for emotion, value in raw_xlmr_probs.items()}
                if raw_xlmr_probs is not None else None
            ),
            "temperature": temperature,
            "rule_probs": {emotion: round(value, 4) for emotion, value in rule_probs.items()},
            "fusion_branch": fusion_branch,
            "final_probs": dict(prob_dict),
            "final_confidence": confidence,
        },
    }

    # Map sentiment polarity
    pos_score = prob_dict["happy"]
    neg_score = prob_dict["sad"] + prob_dict["angry"] + prob_dict["anxious"] + prob_dict["frustrated"]
    if selected_emotion == "normal" and not is_urgent and neg_score < 0.6:
        sentiment = "neutral"
        sentiment_score = 0.0
    elif pos_score > neg_score + 0.10:
        sentiment = "positive"
        sentiment_score = round(pos_score - neg_score, 3)
    elif neg_score > pos_score + 0.10:
        sentiment = "negative"
        sentiment_score = round(pos_score - neg_score, 3)
    else:
        sentiment = "neutral"
        sentiment_score = 0.0

    # Map clinical mental health disorder correlations
    # Trained disorders: adhd, aspergers, depression, ocd, ptsd
    # Untrained disorders: anxiety_disorder, bipolar, bpd, schizophrenia
    dep_score = min(0.98, prob_dict["sad"] * 1.3 + (0.3 if is_urgent else 0.0))
    anx_score = min(0.95, prob_dict["anxious"] * 1.2 + prob_dict["frustrated"] * 0.3)
    ptsd_score = min(0.92, (prob_dict["anxious"] + prob_dict["sad"]) * 0.55 + (0.4 if is_urgent else 0.0))
    bipolar_score = min(0.85, (prob_dict["happy"] * prob_dict["angry"]) * 2.0 + prob_dict["frustrated"] * 0.4)

    disorder_probabilities = {
        "adhd": round(min(0.85, prob_dict["frustrated"] * 0.6 + 0.05), 3),
        "anxiety_disorder": round(anx_score, 3),
        "aspergers": 0.04,
        "bipolar": round(bipolar_score, 3),
        "bpd": round(min(0.90, (prob_dict["sad"] + prob_dict["angry"]) * 0.45), 3),
        "depression": round(dep_score, 3),
        "ocd": round(min(0.80, prob_dict["anxious"] * 0.5 + 0.05), 3),
        "ptsd": round(ptsd_score, 3),
        "schizophrenia": round(min(0.70, (prob_dict["anxious"] + (0.3 if is_urgent else 0.0)) * 0.4), 3),
    }

    top_name = max(disorder_probabilities, key=disorder_probabilities.get)
    top_prob = disorder_probabilities[top_name]
    top_disorder = (
        {"name": top_name, "probability": top_prob}
        if top_prob >= 0.50
        else None
    )

    # Urdu-friendly empathetic recommendations
    if is_urgent:
        recs = {
            "title": "فوری مدد اور معاونت (Urgent Support)",
            "urgent": True,
            "consolation": "آپ کا تحفظ اور زندگی بے حد قیمتی ہے۔ اس مشکل گھڑی میں اکیلے نہ رہیں، ہمدرد افراد اور ماہرین آپ کی مدد کے لیے موجود ہیں۔",
            "steps": [
                "پاکستان میں مفت مینٹل ہیلتھ ہیلپ لائن Umang پر کال کریں: 0317-4288665",
                "اپنے کسی بااعتماد دوست، بہن بھائی یا والدین سے فوری بات کریں۔",
                "قریبی ہسپتال یا کلینک کے شعبہ ایمرجنسی سے رابطہ کریں۔",
                "اگر آپ بیرون ملک ہیں تو findahelpline.com پر اپنے ملک کی فری کرائسز سروس منتخب کریں۔"
            ]
        }
    elif selected_emotion in ("sad", "anxious", "frustrated"):
        recs = {
            "title": "ذہنی سکون اور بحالی کے اقدامات (Self-Care & Calm)",
            "urgent": False,
            "consolation": "ذہنی تناؤ یا اداسی کا احساس وقتی ہو سکتا ہے۔ اپنے آپ پر سختی نہ کریں اور آرام کو ترجیح دیں۔",
            "steps": [
                "گہری سانس لینے کی مشق (Deep Breathing): 4 سیکنڈ اندر، 4 سیکنڈ روکیں، اور 4 سیکنڈ باہر نکالیں۔",
                "کسی اچھے دوست یا قریبی ساتھی سے دل کی بات شیئر کریں۔",
                "روزانہ 20 منٹ کھلی ہوا میں چہل قدمی کریں اور نیند کا خیال رکھیں۔",
                "اگر اداسی طویل عرصے سے برقرار ہے تو مستند کونسلر یا سائیکالوجسٹ سے مشورہ لیں۔"
            ]
        }
    elif selected_emotion == "angry":
        recs = {
            "title": "غصے پر قابو اور جذباتی توازن (Emotional Regulation)",
            "urgent": False,
            "consolation": "غصہ ایک فطری جذبہ ہے، مگر اس کا مثبت طریقے سے اظہار آپ کی ذہنی صحت کو بہتر بناتا ہے۔",
            "steps": [
                "فوری ردعمل دینے سے گریز کریں اور 10 تک گنتی گن کر گہرا سانس لیں۔",
                "ٹھنڈا پانی پیئیں اور تھوڑی دیر کے لیے ماحول کو تبدیل کریں۔",
                "اپنے جذبات کو ڈائری میں لکھ کر باہر نکالیں۔"
            ]
        }
    else:
        recs = {
            "title": "مثبت توانائی اور توازن (Healthy Mindset)",
            "urgent": False,
            "consolation": "ماشاءاللہ آپ کا ذہنی مزاج مثبت اور متوازن نظر آ رہا ہے۔ اس کیفیت کو برقرار رکھیں۔",
            "steps": [
                "اپنی صحت بخش عادات، شکر گزاری اور معمولات کو جاری رکھیں۔",
                "دوسروں کے ساتھ خوشیاں بانٹیں اور ان کی ہمت بندھائیں۔"
            ]
        }

    # Style mapping
    emotion_styles = {
        "happy": {"icon": "😊", "color": "#22C55E"},
        "sad": {"icon": "😢", "color": "#3B82F6"},
        "angry": {"icon": "😠", "color": "#EF4444"},
        "anxious": {"icon": "😰", "color": "#A78BFA"},
        "frustrated": {"icon": "😤", "color": "#F97316"},
        "normal": {"icon": "😐", "color": "#64748B"},
    }
    style = emotion_styles.get(selected_emotion, {"icon": "🙂", "color": "#94A3B8"})

    return {
        "input_text": raw,
        "clean_text": normalized,
        "clean_tokens": tokens,
        "token_ids": [1] * min(len(tokens), 50),
        "padded_length": 50,
        "truncated": False,
        "language": language_code,
        "language_name": "Urdu" if is_script else "Roman Urdu",
        "selected_emotion": selected_emotion,
        "emotion": selected_emotion,
        "emotion_confidence": confidence,
        "confidence": confidence,
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "icon": style["icon"],
        "color": style["color"],
        "emotion_probabilities": prob_dict,
        "disorder_probabilities": disorder_probabilities,
        "trained_disorders": ["adhd", "aspergers", "depression", "ocd", "ptsd"],
        "untrained_disorders": ["anxiety_disorder", "bipolar", "bpd", "schizophrenia"],
        "top_disorder": top_disorder,
        "urgent": is_urgent,
        "safety_notice": safety_notice,
        "recommendations": recs,
        "model_used": "Urdu NLP Multilingual Emotion Engine",
        "urdu_model_used": urdu_model_used,
        "explainability": explainability,
        "is_urdu": True,
    }
