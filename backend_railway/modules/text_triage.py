"""Rule-based behavioral indicators and optional short-timeout chat completion."""

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

import requests

from backend_railway.config import settings


MAX_TEXT_LENGTH = 8000
MAX_CHAT_LENGTH = 4000

EMOTION_TERMS = {
    "sad": {
        "sad", "down", "low", "hopeless", "empty", "cry", "crying", "lonely",
        "worthless", "udaas", "udas", "ghamgeen", "dil udaas", "dil nahi lagta",
        "rona", "ro raha", "ro rahi", "tanha", "akela", "akeli",
    },
    "anxious": {
        "anxious", "anxiety", "worry", "worried", "nervous", "panic", "tense",
        "restless", "ghabrahat", "pareshan", "fikar", "bechain", "dar lag",
        "darr", "tension", "ghabra raha", "ghabra rahi",
    },
    "angry": {
        "angry", "anger", "irritated", "frustrated", "furious", "gussa",
        "chirchira", "chirchiri", "tang aa",
    },
    "happy": {
        "happy", "good", "calm", "hopeful", "relieved", "grateful", "khush",
        "behtar", "pur sukoon", "sukoon", "shukar",
    },
    "fear": {
        "afraid", "scared", "fear", "terrified", "unsafe", "dara", "khauf",
        "mehfooz nahi",
    },
}

DEPRESSION_TERMS = {
    "sad", "down", "hopeless", "empty", "worthless", "udaas", "udas",
    "dil nahi lagta", "interest nahi", "kuch acha nahi lagta",
}
ANXIETY_TERMS = {
    "anxious", "anxiety", "worry", "worried", "nervous", "panic", "tense",
    "restless", "ghabrahat", "pareshan", "fikar", "bechain", "tension",
}

SELF_HARM_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bkill myself\b",
        r"\bend my life\b",
        r"\btake my own life\b",
        r"\bsuicid(?:e|al)\b",
        r"\bhurt myself\b",
        r"\bself[- ]?harm\b",
        r"\bwant to die\b",
        r"\b(?:want|wish) to (?:end it all|not be alive)\b",
        r"\b(?:want|wish) to be dead\b",
        r"\bbetter off dead\b",
        r"\bkhudkushi\b",
        r"\bkhud ko (?:nuqsan|nuksan|maar)\b",
        r"\bzindagi khatam\b",
        r"\bmar jana chahta\b",
        r"\bmar jana chahti\b",
        r"\bmar jaun\b",
        r"\bjaan dena\b",
    )
]
IMMEDIATE_RISK_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:plan|planning|going|about) to (?:kill|hurt) myself\b",
        r"\b(?:have|got) (?:a )?(?:plan|method) to die\b",
        r"\btonight\b.{0,60}\b(?:kill myself|end my life|suicide)\b",
        r"\b(?:kill myself|end my life|suicide)\b.{0,60}\b(?:tonight|today|now)\b",
        r"\b(?:abhi|aaj raat)\b.{0,50}\b(?:khudkushi|jaan dena|mar jana)\b",
    )
]
NEGATION_WORDS = {
    "not", "never", "no", "dont", "don't", "didnt", "didn't", "cannot",
    "can't", "cant", "won't", "wont", "without", "nahi", "nahin", "nhi",
    "mat", "bilkulnahi",
}
NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|don't|dont|didn't|didnt|can't|cant|cannot|won't|wont|"
    r"without|nahi|nahin|nhi|mat)\b",
    re.IGNORECASE,
)

DISTORTION_PATTERNS = {
    "all_or_nothing_thinking": re.compile(
        r"\b(?:always|never|everyone|no one|nothing|everything)\b|"
        r"\b(?:hamesha|kabhi nahi|sab log|koi nahi)\b",
        re.IGNORECASE,
    ),
    "catastrophizing": re.compile(
        r"\b(?:worst case|disaster|ruined|everything will go wrong|can't cope)\b|"
        r"\b(?:sab khatam|barbaad|kuch theek nahi hoga)\b",
        re.IGNORECASE,
    ),
    "self_blame": re.compile(
        r"\b(?:it's all my fault|everything is my fault|i am to blame|"
        r"i am useless|i am a failure)\b|"
        r"\b(?:meri hi ghalti|meri wajah se|main nakaam)\b",
        re.IGNORECASE,
    ),
    "mind_reading": re.compile(
        r"\b(?:they all hate me|everyone thinks|they think i am)\b|"
        r"\b(?:sab mujh se nafrat|log mere bare mein)\b",
        re.IGNORECASE,
    ),
    "overgeneralization": re.compile(
        r"\b(?:this always happens|nothing ever works|i always fail)\b|"
        r"\b(?:mere sath hamesha|har dafa nakaam)\b",
        re.IGNORECASE,
    ),
}

PHQ9_BANDS = ((4, "minimal"), (9, "mild"), (14, "moderate"), (19, "moderately_severe"), (27, "severe"))
GAD7_BANDS = ((4, "minimal"), (9, "mild"), (14, "moderate"), (21, "severe"))


def _contains_term(text: str, term: str) -> bool:
    if " " in term:
        return term in text
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) is not None


def _count_terms(text: str, terms: Iterable[str]) -> int:
    return sum(1 for term in terms if _contains_term(text, term))


def _score_band(total: int, bands: Sequence[tuple]) -> str:
    for maximum, label in bands:
        if total <= maximum:
            return label
    return bands[-1][1]


def _score_responses(
    payload: Dict[str, Any],
    key: str,
    instrument: str,
    count: int,
    maximum: int,
    bands: Sequence[tuple],
) -> Optional[Dict[str, Any]]:
    if key not in payload or payload[key] is None:
        return None
    responses = payload[key]
    if not isinstance(responses, list) or len(responses) != count:
        raise ValueError(f"{key} must be a list of {count} integer responses.")
    normalized: List[int] = []
    for response in responses:
        if isinstance(response, bool) or not isinstance(response, int) or not 0 <= response <= 3:
            raise ValueError(f"Each {key} response must be an integer from 0 to 3.")
        normalized.append(response)
    total = sum(normalized)
    review_flag = "item_9_positive" if instrument == "PHQ-9" and normalized[8] > 0 else None
    return {
        "instrument": instrument,
        "total": total,
        "maximum": maximum,
        "band": _score_band(total, bands),
        "responses": normalized,
        "review_flag": review_flag,
        "interpretation": "screening indicator only; not a diagnosis",
    }


def _match_risk(text: str) -> Dict[str, Any]:
    clauses = re.split(r"[\n.!?;]+|but|however", text, flags=re.IGNORECASE)
    matched = False
    active_clauses: List[str] = []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        terms = [pattern.search(clause) for pattern in SELF_HARM_PATTERNS]
        hits = [match for match in terms if match is not None]
        if not hits:
            continue
        for hit in hits:
            prefix = clause[max(0, hit.start() - 70):hit.start()]
            suffix = clause[hit.end():hit.end() + 40]
            words = re.findall(r"[\w']+", prefix.lower())[-6:]
            normalized = {word.replace("'", "") for word in words}
            has_negation = bool(normalized.intersection(NEGATION_WORDS)) or bool(
                NEGATION_PATTERN.search(suffix)
            )
            if has_negation and not re.search(r"\bno\s+longer\b", prefix, re.IGNORECASE):
                continue
            matched = True
            active_clauses.append(clause)
            break
    if not matched:
        return {
            "level": "none",
            "score": 0.0,
            "flagged": False,
            "immediate_concern": False,
            "indicator": "No direct self-harm language detected by the lite text rules.",
        }
    immediate = any(pattern.search(clause) for clause in active_clauses for pattern in IMMEDIATE_RISK_PATTERNS)
    return {
        "level": "urgent" if immediate else "elevated",
        "score": 1.0 if immediate else 0.65,
        "flagged": True,
        "immediate_concern": immediate,
        "indicator": (
            "Direct self-harm language with possible immediate intent or timing was detected."
            if immediate
            else "Direct self-harm or suicide-related language was detected."
        ),
    }


def _provider_completion(text: str) -> Optional[str]:
    if not text:
        return None
    provider = None
    if settings.mistral_api_key:
        provider = (
            "https://api.mistral.ai/v1/chat/completions",
            settings.mistral_api_key,
            "mistral-small-latest",
        )
    elif settings.groq_api_key:
        provider = (
            "https://api.groq.com/openai/v1/chat/completions",
            settings.groq_api_key,
            "llama-3.1-8b-instant",
        )
    if provider is None:
        return None
    url, api_key, model = provider
    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 90,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Offer one brief, warm, non-diagnostic reflection and a small "
                            "supportive next step. Do not label or diagnose the person."
                        ),
                    },
                    {"role": "user", "content": text[:MAX_CHAT_LENGTH]},
                ],
            },
            timeout=min(10.0, settings.inference_timeout_sec),
        )
        if response.status_code == 429:
            return None
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, str) and content.strip():
            return content.strip()[:1200]
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        return None
    return None


def supportive_reflection(text: str, allow_external: bool = True) -> str:
    if _match_risk(text)["flagged"]:
        return (
            "I’m sorry this feels so difficult. Please connect with someone you trust or a "
            "local crisis support service now; if you may act on these thoughts, contact "
            "local emergency services or go to a nearby emergency department."
        )
    lowered = text.lower()
    if allow_external:
        completion = _provider_completion(text)
        if completion:
            return completion
    if any(_contains_term(lowered, term) for term in ANXIETY_TERMS):
        return (
            "It sounds like worry or tension may be weighing on you. Consider pausing for a "
            "slow breath and sharing what feels most pressing with someone you trust."
        )
    if any(_contains_term(lowered, term) for term in DEPRESSION_TERMS):
        return (
            "It sounds like things may feel heavy right now. A small next step could be "
            "reaching out to someone supportive and naming what has been hardest today."
        )
    return (
        "Thank you for sharing. I can help you reflect on what is happening and identify "
        "a manageable next step; this tool provides behavioral indicators, not a diagnosis."
    )


def analyze_text(
    text: str,
    assessments: Optional[Dict[str, Any]] = None,
    allow_external: bool = True,
) -> Dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("text must be a string.")
    cleaned = text.strip()
    if len(cleaned) > MAX_TEXT_LENGTH:
        raise ValueError(f"text must be no more than {MAX_TEXT_LENGTH} characters.")
    assessment_input = assessments if isinstance(assessments, dict) else {}
    normalized = cleaned.lower()
    term_counts = {
        emotion: _count_terms(normalized, terms)
        for emotion, terms in EMOTION_TERMS.items()
    }
    sad_count = term_counts["sad"]
    anxious_count = term_counts["anxious"]
    anger_count = term_counts["angry"]
    happy_count = term_counts["happy"]
    fear_count = term_counts["fear"]
    total_count = sum(term_counts.values())
    if total_count == 0:
        probabilities = {
            "normal": 0.75,
            "sad": 0.05,
            "anxious": 0.05,
            "angry": 0.05,
            "happy": 0.05,
            "fear": 0.05,
        }
    else:
        category_counts = {
            "normal": 1,
            "sad": sad_count,
            "anxious": anxious_count,
            "angry": anger_count,
            "happy": happy_count,
            "fear": fear_count,
        }
        total = sum(category_counts.values())
        probabilities = {
            emotion: round(count / total, 4)
            for emotion, count in category_counts.items()
        }
    emotion = max(
        ("sad", "anxious", "angry", "happy", "fear"),
        key=lambda name: probabilities[name],
    )
    if probabilities[emotion] <= probabilities["normal"]:
        emotion = "normal"
    distortion_hits = [
        name for name, pattern in DISTORTION_PATTERNS.items() if pattern.search(cleaned)
    ]
    risk = _match_risk(cleaned)
    phq9 = _score_responses(
        assessment_input, "phq9_responses", "PHQ-9", 9, 27, PHQ9_BANDS
    )
    gad7 = _score_responses(
        assessment_input, "gad7_responses", "GAD-7", 7, 21, GAD7_BANDS
    )
    if phq9 and phq9["review_flag"] and not risk["flagged"]:
        risk = {
            "level": "elevated",
            "score": 0.65,
            "flagged": True,
            "immediate_concern": False,
            "indicator": "A positive PHQ-9 item 9 response merits timely human follow-up.",
        }
    signal_strength = min(
        1.0,
        (sad_count + anxious_count + anger_count + fear_count + len(distortion_hits)) / 6.0,
    )
    if risk["level"] == "urgent":
        triage_level = "CRISIS_IMMEDIATE"
    elif risk["flagged"] or signal_strength >= 0.5:
        triage_level = "MODERATE_SUPPORT"
    else:
        triage_level = "LOW_ROUTINE"
    result: Dict[str, Any] = {
        "input_text": cleaned,
        "context_text": cleaned,
        "selected_emotion": emotion,
        "emotion_confidence": round(max(probabilities.values()), 4),
        "emotion_probabilities": probabilities,
        "probabilities": probabilities,
        "detected_emotions": [
            label for label, count in term_counts.items() if count > 0
        ],
        "multi_label": sum(count > 0 for count in term_counts.values()) > 1,
        "language": "roman_ur"
        if re.search(r"\b(?:nahi|nahin|nhi|hai|hoon|mera|meri|mujhe|pareshan)\b", normalized)
        else "en",
        "language_name": "Roman Urdu"
        if re.search(r"\b(?:nahi|nahin|nhi|hai|hoon|mera|meri|mujhe|pareshan)\b", normalized)
        else "English",
        "model_used": "deterministic_lite_rules",
        "lite_mode": settings.lite_mode,
        "clinical_indicators": {
            "distress_signal_strength": round(signal_strength, 3),
            "sadness_language_count": sad_count,
            "worry_language_count": anxious_count,
            "cognitive_distortion_rate": round(
                len(distortion_hits) / max(1, len(cleaned.split())), 4
            ),
            "cognitive_distortions": distortion_hits,
            "self_harm_risk": risk,
        },
        "risk": risk,
        "screening_scores": {
            "PHQ-9": phq9,
            "GAD-7": gad7,
        },
        "triage_level": triage_level,
        "supportive_reflection": supportive_reflection(cleaned, allow_external)
        if cleaned
        else "Share a short check-in if you would like a descriptive behavioral indicator.",
        "interpretation": (
            "Descriptive behavioral indicators only; screening scores and text rules are "
            "not a medical diagnosis."
        ),
    }
    return result

