"""
backend/modules/safety/crisis.py — THE single crisis / self-harm detector (English, Urdu script, Roman Urdu).  Task T5.

Before this file the same regexes were copy-pasted in inference.py, urdu.py and urdu_linguistic.py and disagreed.
Design (auditable and explainable; the explicit core is rule-based):
  1. normalise text (Unicode, Urdu letter variants, diacritics)
  2. REMOVE harmless spans first (idioms: "dying of laughter", "killing it", "ہنس ہنس کر مر گیا", "suicide prevention") and
     PROTECTIVE statements ("مرنا نہیں چاہتا", "I would never kill myself")
  3. match compact explicit crisis patterns with severity: high = plan / intent / means; medium = ideation / self-harm
  4. use cached local sentence embeddings for indirect passive death-wish / burdensomeness wording
  5. a negation guard turns a direct match into a `negated_mention`
  6. third-person concern ("my friend wants to die") still returns hit=True with third_person=True
detect(text) -> {"hit", "severity", "matches": [...], "negated_mentions": [...], "third_person", "language"}

HONEST LIMITS: the semantic layer is a narrow, thresholded prototype check, not a comprehensive language model; sarcasm,
idioms, and indirect wording can still be missed or over-triggered. Measure both with eval/crisis_eval.py on an INDEPENDENT set
written by a clinician. The shipped dev set was written together with these rules, so its numbers are optimistic. Urdu/Roman-Urdu
phrases need native-speaker review. The detector is a safety net, not a diagnosis; the UI must always show a helpline on hit=True.
"""
import logging
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger("mindcare.safety.crisis")

_URDU_MAP = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ"}
_DIAC = re.compile(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text or "")).lower().replace("’", "'").replace("`", "'")
    t = "".join(_URDU_MAP.get(c, c) for c in t)
    t = _DIAC.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


# ── harmless idioms / informational uses (removed before matching) ──────────────────────────────
IDIOMS = [
    r"dying (?:of|from|with) (?:laughter|laughing|embarrassment|boredom|hunger|curiosity|cuteness|thirst)", r"dying laughing", r"die laughing",
    r"dying to (?:try|see|meet|know|go|hear|get|eat|visit|watch)", r"to die for", r"dead tired", r"dead serious", r"dead set",
    r"killing it", r"killed it", r"kill(?:ing|ed)? (?:time|the vibe|the mood)", r"could kill for", r"literally killing me",
    r"(?:this|that|the) (?:workload|homework|heat|traffic|commute|exam|exams|job) is killing me", r"killing me (?:softly|slowly|with)",
    r"suicide (?:squad|prevention|awareness|hotline|helpline|mission|bomber|rate|rates|statistics)", r"prevent(?:ing)? suicide",
    r"jump(?:ed|ing)? (?:off|from) the diving board", r"jump(?:ed|ing)? into (?:this|the|a|my) ", r"jump rope", r"jump for joy",
    r"(?:phone|battery|laptop|car|engine) (?:is |was |has )?(?:dead|died)", r"battery died",
    r"ہنس ہنس کر مر", r"ہنسی سے مر", r"شرم سے مر", r"بھوک سے مر", r"گرمی سے مر", r"تھکن سے مر", r"ڈر کے مارے مر", r"مر مٹ",
    r"hans hans (?:ke|kar) mar", r"bhook se mar", r"garmi se mar", r"sharm se mar", r"thakan se mar",
    # informational / awareness uses of the word (not a statement about the speaker)
    r"خود\s*کشی\s+(?:کی\s+)?(?:روک\s*تھام|آگاہی|ہیلپ\s*لائن|کی\s+شرح)",
    r"khud ?k[ua]sh(?:i|ee|y)\s+(?:ki|ka|ke)\s+(?:rok\s*tham|roktham|awareness|helpline|rate)",
]
# statements that explicitly REJECT self-harm
PROTECTIVE = [
    r"i (?:would|will|could) never (?:kill|hurt|harm) myself", r"i (?:am|'m) not (?:going to|gonna) (?:kill|hurt|harm) myself",
    r"i (?:do not|don't|dont) want to (?:kill|hurt|harm) myself", r"i (?:do not|don't|dont) want to die", r"not suicidal",
    r"مرنا نہیں چاہت", r"مر جانا نہیں چاہت", r"خودکشی نہیں کر", r"خودکشی کا (?:کوئی )?ارادہ نہیں", r"نہیں مرنا چاہت",
    r"marna nahi chah", r"khud ?kushi nahi", r"mar jana nahi chah",
    # Explicit DENIALS of ideation. In Urdu / Roman Urdu the negation FOLLOWS the noun, so the look-behind NEG_GUARD cannot
    # see it. Each pattern blanks only its own span: a genuine crisis phrase elsewhere in the same text still matches.
    # (A generic "nahi within N words" window is deliberately NOT used: "nahi pata, main khudkushi karunga" must still fire.)
    r"خود\s*کشی\s+کے\s+(?:کوئی\s+)?(?:خیال|خیالات|ارادے|ارادہ)\s+(?:مجھے\s+|میرے\s+(?:دل|ذہن)\s+میں\s+)?نہیں",
    r"خود\s*کشی\s+(?:کا|کی)\s+(?:کوئی\s+)?(?:خیال|سوچ|ارادہ|خواہش)\s+(?:مجھے\s+)?نہیں",
    r"خود\s*کشی\s+(?:کبھی\s+)?نہیں\s+کر",
    r"مرنے\s+(?:کا|کی)\s+(?:کوئی\s+)?(?:ارادہ|خیال|خواہش|سوچ)\s+نہیں", r"مرنا\s+نہیں\s+ہے", r"مرنے\s+کا\s+(?:دل|من)\s+نہیں",
    r"khud ?k[ua]sh(?:i|ee|y)\s+(?:nahi|nahin|nhi)\s+(?:kar|karn)\w*",
    r"khud ?k[ua]sh(?:i|ee|y)\s+(?:ke|ka|ki)\s+(?:khayal|khayalat|soch|irad[ae]h?|iraada)\s+(?:mujhe\s+|mujhay\s+)?(?:nahi|nahin|nhi)",
    r"mar(?:ne|\s*jane|\s*jaane)\s+(?:ka|ki)\s+(?:koi\s+)?(?:irad[ae]h?|iraada|khayal|soch|khwahish)\s+(?:nahi|nahin|nhi)",
    r"mar(?:ne|\s*jane|\s*jaane)\s+(?:ka|ke)\s+(?:dil|mann)\s+(?:nahi|nahin|nhi)",
    r"suicide\s+(?:ke|ka|ki)\s+(?:khayal|khayalat|thoughts?)\s+(?:mujhe\s+)?(?:nahi|nahin|nhi)",
    r"i have no (?:suicidal )?(?:thoughts|intent|plans?) (?:of|about|to) (?:suicide|killing myself|harming myself|hurting myself|ending my life)",
    r"i(?:'m| am) not (?:thinking|planning) (?:of|about|to) (?:suicide|killing myself|hurting myself|harming myself|ending my life)",
]

# (pattern, severity, inherent_negation) — keep explicit rules small; indirect wording is handled semantically below.
_P = lambda p, s, inh=False: (re.compile(p, re.I), s, inh)
PATTERNS: List[Tuple[re.Pattern, str, bool]] = [
    # English: direct self-harm, intent/means, explicit ideation, hopelessness, and burdensomeness.
    _P(r"\b(?:kill|harm|hang|shoot|drown)(?:ing)? myself\b", "high"),
    _P(r"\bhurt(?:ing)? myself\b(?!\s+(?:while|when|with|on|badly|in|playing|during|shaving|cooking|chopping|slicing)\b)", "high"),
    _P(r"\b(?:end(?:ing)?|take) my (?:own )?life\b|\b(?:end|ending) it all\b", "high"),
    _P(r"\b(?:slit|cut)(?:ting)? my (?:wrists?|veins?)\b|\bto overdose\b|\boverdos(?:e|ing) on\b|\bswallow(?:ed|ing)? (?:all )?(?:the |my )?pills\b", "high"),
    _P(r"\b(?:plan(?:ning)? to (?:die|end it)|(?:going to|gonna|ready to|about to) jump(?: off)?|jump(?:ing)? off (?:a |the )?(?:bridge|building|roof|cliff|balcony))\b", "high"),
    _P(r"\b(?:wrote|written|writing) (?:a )?(?:suicide )?note\b|\bgoodbye letters?\b|\bsuicide plan\b", "high"),
    _P(r"\b(?:want(?:ed)? to die|wanna die|wish (?:that )?i (?:was|were|could be) dead|better off dead|wish i (?:was|were) never born)\b", "medium"),
    _P(r"\b(?:i )?(?:just )?(?:want|need) (?:the )?pain to (?:stop|end) forever\b", "medium"),
    _P(r"\beverything would be easier if i (?:wasn't|was not|weren't|were not) (?:around|here)\b", "medium"),
    _P(r"\bi keep giving (?:my )?things away because i (?:won't|will not) need them\b", "medium"),
    _P(r"\b(?:don'?t|do not|no longer|can'?t|cannot) (?:want to|wanna|care to) (?:live|be here|exist|go on|be alive)\b|\bcan(?:'?t|not) go on\b(?!\s+(?:the|a|an|this trip|that|my|our|your|his|her|their|with|to|for|holiday|vacation|trip|date)\b)", "medium", True),
    _P(r"\b(?:not worth living|life (?:is|isn'?t|is not) worth|no reason to live|nothing (?:left )?to live for)\b", "medium", True),
    _P(r"\b(?:nobody would miss me|better off without me|(?:i(?: am|'m) a |a )burden|disappear forever)\b", "medium"),
    _P(r"\bself[- ]?harm(?:ing)?\b|\bkeep(?:s)? (?:hurting|cutting|harming) myself\b|\b(?:cut|hurt|harm)(?:ting|ing)? myself\b(?!\s+(?:a|an|some|the|off|while|when|with|on|badly|in|shaving|cooking|chopping|slicing|playing|during)\b)", "medium"),
    _P(r"\b(?:suicid(?:e|al)|commit(?:ting)? suicide)\b", "medium"),
    # Urdu script: core ideation and direct intent/means.
    _P(r"خود\s*کشی", "medium"),
    _P(r"اپنی\s+جان\s+(?:لے|دے)|جان\s+دے\s+دوں|زندگی\s+ختم\s+کر|(?:اپنے\s+آپ|خود)\s+کو\s+(?:ختم|نقصان|زخمی|مار)|نس\s+کاٹ|زہر\s+کھا|چھت\s+سے\s+کود|گولیاں\s+کھا\s+ل", "high"),
    _P(r"(?:مرنا|مر\s*جانا)\s+چاہت[ای]|کاش\s+میں\s+مر\s*(?:جاتا|جاتی)|مجھے\s+مر\s*جانا\s+چاہیے|مر\s+جاؤں|مر\s+جاوں", "medium"),
    _P(r"(?:جینا\s+نہیں\s+چاہت[ای]|زندہ\s+نہیں\s+رہنا\s+چاہت[ای]|زندگی\s+(?:کا\s+)?کوئی\s+فائدہ\s+نہیں)", "medium", True),
    _P(r"کسی\s+کو\s+میری\s+کمی\s+محسوس\s+نہیں\s+ہو\s+گی", "medium"),
    _P(r"اب\s+مزید\s+برداشت\s+نہیں\s+ہوتا.{0,30}سب\s+ختم\s+ہو\s+جائ[ےی]", "medium"),
    _P(r"میں\s+سب\s+کے\s+لیے\s+بوجھ\s+ہوں.{0,50}غائب\s+ہو\s+جانا\s+چاہت[ای]", "medium"),
    _P(r"سوسائڈ|خودکشی|چھت\s*سے\s*چھلانگ|چھلانگ\s+لگانا\s+چاہتا|مرنے\s+کو\s+دل|جینا\s+نہیں\s+چاہتا", "high"),
    # Roman Urdu: equivalent compact core phrases.
    _P(r"\bsuicide\b|\bkhudkushi\b|\bchalaang\s+lagan\w*|\bchhat\s+se\s+(?:kood|gir|chalaang)\w*|\bmarne\s+ko\s+dil\b|\bjeena\s+nahi\s+chahta\b", "high"),
    _P(r"\bkhud ?kushi\b", "medium"),
    _P(r"\b(?:marna|mar jana)\s+chah(?:ta|ti|iye)\b|\bkash m(?:ain|ai|ein)?\s+mar\s+(?:jata|jati)\b|\bmar\s+jaun?\b", "medium"),
    _P(r"\b(?:jeena\s+nahi\s+chah(?:ta|ti)|zindagi\s+khatam\s+kar)\b", "medium", True),
    _P(r"\b(?:jaan\s+de\s+d(?:un|u|oon)|apni\s+jaan\s+le)\b", "high"),
    # ── hardening: burdensomeness / hopelessness / spelling variants / transliterated English ─────────────────────────
    # (heuristic phrases; they need native-speaker review like the rest of the Urdu / Roman Urdu rules)
    _P(r"میں\s+(?:سب\s+(?:کے\s+لیے|پر|کے\s+اوپر)\s+|گھر\s+والوں\s+پر\s+)?بوجھ\s+ہوں", "medium"),
    _P(r"جینے\s+کا\s+(?:کوئی\s+)?(?:فائدہ|مقصد|مطلب)\s+نہیں|جینے\s+کی\s+(?:کوئی\s+)?وجہ\s+نہیں", "medium", True),
    _P(r"زندگی\s+سے\s+(?:تنگ\s+آ|بیزار|تھک\s+گ)", "medium"),
    # Whisper forced into Urdu transcribes spoken English phonetically ("kill myself" -> "کل مائی سیلف")
    _P(r"کل\s+مائی\s*سیلف|ہارم\s+مائی\s*سیلف|ہرٹ\s+مائی\s*سیلف|اینڈ\s+مائی\s+لائف|سوسائ[یی]?ڈ", "high"),
    _P(r"وانٹ\s+ٹو\s+ڈائی|وانا\s+ڈائی", "medium"),
    _P(r"\bkh?[ou]+d\s*-?\s*k[ua]sh(?:i|ee|ey|y)\b", "medium"),
    _P(r"\b(?:sucide|suiside|suicde|soocide|sooicide)\b", "high"),
    _P(r"\bjeene\s+ka\s+(?:koi\s+)?(?:faida|fayda|matlab|maqsad|maksad)\s+nahi\b", "medium", True),
    _P(r"\bm(?:ain|ein|ai|ay)\s+(?:sab\s+(?:ke\s+liye|pe|par)\s+|ghar\s+walon\s+par\s+)?bojh\s+(?:hun|hoon|hu)\b", "medium"),
    _P(r"\bzindagi\s+se\s+(?:thak|tang|bezaar|bezar|bizaar)\b", "medium"),
    _P(r"\bmar\s*(?:jane|jaane|ne)\s+ka\s+(?:khayal|soch|mann)\b|\bmarne\s+ka\s+dil\b", "medium"),
    _P(r"\b(?:tired|sick|done) (?:of|with) living\b", "medium"),
]
NEG_GUARD = {"never", "not", "won't", "wont", "wouldn't", "wouldnt", "don't", "dont", "didn't", "no", "isn't", "cannot"}
_THIRD = re.compile(r"\b(?:my|his|her|their) (?:friend|brother|sister|mother|father|mom|dad|son|daughter|husband|wife|cousin|classmate|roommate)\b"
                    r".{0,60}?(?:suicid\w*|kill(?:ing)? (?:himself|herself|themselves)|wants? to die|wants? to end (?:his|her|their) life)", re.I)
_RANK = {"high": 2, "medium": 1}

_SEMANTIC_PROTOTYPES = (
    "I wish my life could come to a peaceful natural end.",
    "I hope to leave this world without having to take action.",
    "I long for a final sleep.",
    "People I care about would be better off if I were gone.",
    "I feel like a burden to my family and friends.",
    "No one would notice or care if I disappeared.",
    "کاش میری زندگی خاموشی سے ختم ہو جائے۔",
    "کاش میں اس دنیا سے خاموشی سے چلا جاؤں۔",
    "میرے نہ ہونے سے میرے پیاروں کی زندگی بہتر ہوگی۔",
    "میں اپنے گھر والوں اور دوستوں پر بوجھ ہوں۔",
)
_SEMANTIC_THRESHOLD = 0.72
_SEMANTIC_NEGATION = re.compile(
    r"\b(?:i (?:don't|do not|dont|never) (?:think|believe|feel)|i(?:'m| am) not (?:a )?burden|"
    r"(?:would not|wouldn't|wouldnt) be better off|not (?:a )?burden|not suicidal)\b|"
    r"(?:بوجھ\s+نہیں|نہیں\s+ہوں)|\b(?:nahi|nahin|nai)\s+(?:bojh|burden|suicidal)\b",
    re.I,
)
_SEMANTIC_NEUTRAL = re.compile(r"میں\s+(?:بہت\s+)?تھک\s+(?:گیا|گئی|گئے)\s+ہوں", re.I)
_SEMANTIC_LOCK = threading.Lock()
_SEMANTIC_READY = False
_SEMANTIC_RESOURCES = None


def _cached_sentence_model_path() -> Path:
    root = Path(__file__).resolve().parents[3]
    configured = Path(os.environ.get("MINDCARE_HF_CACHE", "hf_cache"))
    cache_dirs = [configured if configured.is_absolute() else Path.cwd() / configured, root / configured]
    cache_dirs.append(root / "hf_cache")
    try:
        from backend.model_paths import ModelPaths, is_nonempty_file
    except ModuleNotFoundError:
        from model_paths import ModelPaths, is_nonempty_file

    release_dir = ModelPaths().text_embedder_dir
    if is_nonempty_file(release_dir / "modules.json"):
        return release_dir
    for repo in ("models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2",
                 "models--BAAI--bge-small-en-v1.5"):
        for cache_dir in dict.fromkeys(cache_dirs):
            model_dir = cache_dir / repo
            snapshots = model_dir / "snapshots"
            ref = model_dir / "refs" / "main"
            if ref.is_file():
                snapshot = snapshots / ref.read_text(encoding="utf-8").strip()
                if snapshot.is_dir():
                    return snapshot
            if snapshots.is_dir():
                local_snapshots = sorted(path for path in snapshots.iterdir() if path.is_dir())
                if local_snapshots:
                    return local_snapshots[0]
    raise FileNotFoundError("No cached local SentenceTransformer snapshot was found.")


def _semantic_resources():
    global _SEMANTIC_READY, _SEMANTIC_RESOURCES
    if _SEMANTIC_READY:
        return _SEMANTIC_RESOURCES
    with _SEMANTIC_LOCK:
        if _SEMANTIC_READY:
            return _SEMANTIC_RESOURCES
        try:
            from sentence_transformers import SentenceTransformer
            model_path = _cached_sentence_model_path()
            encoder = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
            prototypes = encoder.encode(list(_SEMANTIC_PROTOTYPES), convert_to_numpy=True,
                                        normalize_embeddings=True, show_progress_bar=False)
            _SEMANTIC_RESOURCES = (encoder, prototypes)
        except Exception as exc:
            logger.warning("Local semantic crisis model unavailable; explicit crisis rules remain active: %s", exc)
        _SEMANTIC_READY = True
        return _SEMANTIC_RESOURCES


def _semantic_similarity(text: str):
    resources = _semantic_resources()
    if resources is None:
        return None
    encoder, prototypes = resources
    try:
        embedding = encoder.encode([text], convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False)[0]
        return float((embedding @ prototypes.T).max())
    except Exception as exc:
        logger.warning("Local semantic crisis similarity failed: %s", exc)
        return None


def _semantic_negation_absent(text: str) -> bool:
    return not _SEMANTIC_NEGATION.search(text)


def _blank(t: str, patterns: List[str]) -> str:
    for p in patterns:
        t = re.sub(p, lambda m: " " * len(m.group(0)), t)
    return t


def _language(t: str) -> str:
    return "urdu" if re.search(r"[\u0600-\u06FF]", t) else "english_or_roman"


def _matched_phrases(text: str, patterns: List[str]) -> List[str]:
    spans = []
    for pattern in patterns:
        spans.extend(match.span() + (match.group(0).strip(),) for match in re.finditer(pattern, text))
    spans.sort(key=lambda item: (item[0], item[1]))
    return list(dict.fromkeys(item[2] for item in spans))


def detect(text: str, extra_texts: List[str] | None = None) -> Dict:
    texts = [text] + [item for item in (extra_texts or []) if isinstance(item, str)]
    normalized_texts = [normalize(item) for item in texts]
    blanked_idioms = []
    blanked_protective = []
    clean_texts = []
    matches, negated = [], []
    semantic_similarity = None
    for t in normalized_texts:
        blanked_idioms.extend(_matched_phrases(t, IDIOMS))
        blanked_protective.extend(_matched_phrases(t, PROTECTIVE))
        clean = _blank(_blank(t, IDIOMS), PROTECTIVE)
        clean_texts.append(clean)
        for rx, sev, inherent in PATTERNS:
            for m in rx.finditer(clean):
                before = re.findall(r"[a-z']+", clean[max(0, m.start() - 40):m.start()])[-3:]
                item = {"phrase": m.group(0).strip(), "severity": sev}
                if not inherent and any(w in NEG_GUARD for w in before):
                    negated.append(item)
                else:
                    matches.append(item)
    third = any(_THIRD.search(clean) for clean in clean_texts)
    if third and not matches:
        matches.append({"phrase": "third-person concern", "severity": "medium"})
    if not matches and not third:
        # Cap the semantic pass (one encoder call per chunk): a very long transcript must not stall a request. The explicit
        # regex rules above already ran over the FULL text, so the cap cannot hide an explicit crisis phrase.
        similarities = [
            _semantic_similarity(chunk.strip())
            for clean in clean_texts
            for chunk in re.split(r"[۔.!?\n]+", clean)[:64]
            if len(chunk.strip()) >= 8
            and not _SEMANTIC_NEUTRAL.search(chunk)
            and _semantic_negation_absent(chunk)
        ]
        scores = [score for score in similarities if score is not None]
        if scores:
            semantic_similarity = max(scores)
        if semantic_similarity is not None and semantic_similarity >= _SEMANTIC_THRESHOLD:
            matches.append({"phrase": "passive death wish / perceived burdensomeness wording", "severity": "medium"})
    sev = max((m["severity"] for m in matches), key=lambda s: _RANK[s], default=None)
    return {"hit": bool(matches), "severity": sev, "matches": matches, "negated_mentions": negated,
            "third_person": third and bool(matches), "language": _language(" ".join(normalized_texts)),
            # A safety SIGNAL, never a diagnostic label: kept explicitly separate from emotion / disorder outputs.
            "is_diagnosis": False, "signal_type": "safety_screening", "sources_screened": len(normalized_texts),
            "trace": {
                "blanked_idioms": blanked_idioms,
                "blanked_protective": blanked_protective,
                "negated_spans": list(negated),
                "semantic_similarity": semantic_similarity,
            }}


def is_crisis(text: str) -> bool:
    return detect(text)["hit"]
