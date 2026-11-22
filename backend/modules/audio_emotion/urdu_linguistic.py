"""
modules/audio_emotion/urdu_linguistic.py — Mental-state indicators from URDU GRAMMAR and wording.

WHAT THIS DOES
--------------
Reads the (normalised) Urdu transcript and measures well-studied linguistic markers of emotional state:
  GRAMMAR : first-person-singular focus (میں/مجھے/میرا...), negation density (نہیں/نہ/مت), absolutist wording
            (ہمیشہ/کبھی نہیں/سب کچھ), tense balance (past تھا/گیا = rumination, future گا/گی/گے + negation = hopelessness
            about the future), progressive aspect (رہا/رہی), sentence length / fragmentation, "why" questions (کیوں).
  LEXICON : negative affect, hopelessness, self-blame/worthlessness, social withdrawal, anxiety, stress/overload,
            anger, frustration, somatic/sleep complaints, positive affect (with negation handling:
            "خوش نہیں ہوں" counts as negative, not positive).
Output: indicator scores 0-1, a 6-state label aligned with the text model (normal/happy/sad/angry/frustrated/anxious)
plus 'crisis', matched evidence, and a reliability grade.

HONEST LIMITS (read before trusting a number)
---------------------------------------------
* Rule/lexicon based and UNCALIBRATED: scores are relative evidence strengths, not probabilities of a disorder.
* "میں" means both "I" and "in"; it is counted as first-person only in clause-initial / pronoun-like contexts.
* Whisper errors, dialect and code-switching lower accuracy. Under ~12 words the result is flagged low reliability.
* Screening support only — NOT a diagnosis. A clinician must interpret it.
"""
import math
import re
from typing import Dict, List, Tuple

from .urdu_asr import normalize_urdu

DISCLAIMER = ("Language-pattern indicators for screening support only; not a diagnosis. Scores are uncalibrated "
              "evidence strengths from a rule-based Urdu lexicon and grammar analysis.")

# ── crisis phrases (self-harm / suicide), Urdu script + Roman Urdu ─────────────────────────────────
_CRISIS_RE = re.compile(
    r"(خود\s*کشی|اپنی\s+جان\s+(?:لے|دے)|مرنا\s+چاہت[ای]\s+ہوں|مر\s*جانا\s+چاہت[ای]|جینا\s+نہیں\s+چاہت[ای]|"
    r"زندہ\s+نہیں\s+رہنا\s+چاہت[ای]|زندگی\s+ختم\s+کر|اپنے\s+آپ\s+کو\s+(?:ختم|نقصان|زخمی)|خود\s+کو\s+(?:ختم|نقصان)|"
    r"مر\s+جاؤں|مر\s+جاوں|جان\s+دے\s+دوں)"
    r"|\b(khud[\s-]*kushi|marna\s+chah(?:ta|ti)\s+ho+n?|jeena\s+nahi\s+chah(?:ta|ti)|jaan\s+de\s+d(?:e|u)n?)\b",
    re.IGNORECASE)


def crisis_hit(text: str) -> bool:
    try:                                                  # T5: shared, idiom/negation-aware detector
        from modules.safety.crisis import detect
        return bool(detect(text or "")["hit"])
    except Exception:
        return bool(_CRISIS_RE.search(normalize_urdu(text or "")))


# ── lexicon ───────────────────────────────────────────────────────────────────────────────────────
def _stems(*s): return tuple(s)

NEG_AFFECT_STEMS = _stems("اداس", "دکھ", "غم", "رنج", "تنہا", "مایوس", "ناامید", "بیکار", "ناکام", "آنسو", "ڈپریشن",
                          "بیزار", "شرمند", "بےبس", "بےقدر", "بےمعنی", "بےحس", "خالی", "کمزور", "ٹوٹ", "افسردہ", "افسردگی")
NEG_AFFECT_EXACT = {"بوجھ", "رو", "روتا", "روتی", "رونا", "روتے", "اکیلا", "اکیلی", "تھکا", "تھکی", "تھک"}
HOPELESS_STEMS = _stems("مایوس", "ناامید", "بےبس")
HOPELESS_PHRASES = [r"کوئی\s+امید\s+نہیں", r"امید\s+نہیں", r"کوئی\s+راستہ\s+نہیں", r"کوئی\s+فائدہ\s+نہیں",
                    r"کچھ\s+نہیں\s+(?:بدلے\s+گا|ہو\s+سکتا|ہوگا)", r"کوئی\s+مقصد\s+نہیں", r"ہار\s+مان", r"سب\s+ختم",
                    r"زندگی\s+بےمعنی", r"کچھ\s+بھی\s+ٹھیک\s+نہیں", r"کبھی\s+ٹھیک\s+نہیں"]
SELF_BLAME_PHRASES = [r"میری\s+(?:ہی\s+)?غلطی", r"میرا\s+(?:ہی\s+)?قصور", r"میں\s+(?:بالکل\s+)?(?:بیکار|ناکام|نکما|نکمی)",
                      r"کسی\s+کام\s+کا\s+نہیں", r"میں\s+(?:ایک\s+)?بوجھ", r"مجھ\s+سے\s+کچھ\s+نہیں\s+ہوتا",
                      r"مجھ\s+سے\s+نفرت", r"میں\s+اچھ[ای]\s+نہیں", r"میں\s+کسی\s+قابل\s+نہیں"]
WITHDRAWAL_PHRASES = [r"کوئی\s+نہیں\s+سمجھتا", r"کسی\s+کو\s+(?:میری\s+)?پرواہ?\s+نہیں", r"الگ\s+تھلگ",
                      r"کسی\s+سے\s+(?:بات|ملنے)\s+(?:کرنے\s+)?(?:کا\s+)?(?:دل\s+)?نہیں", r"اکیلا\s+رہ", r"اکیلی\s+رہ"]
WITHDRAWAL_EXACT = {"تنہا", "تنہائی", "اکیلا", "اکیلی"}
ANXIETY_STEMS = _stems("پریشان", "گھبرا", "خوف", "بےچین", "ٹینشن", "فکر", "اندیشہ", "وسوسہ", "خدشہ", "دھڑکن", "اضطراب", "پینک")
ANXIETY_EXACT = {"ڈر", "ڈرتا", "ڈرتی", "ڈرتے", "ڈرا", "ڈری", "ڈرنے", "ڈرلگتا"}
STRESS_EXACT = {"دباؤ", "دباو", "ٹینشن", "بوجھ", "امتحان", "ڈیڈلائن"}
STRESS_PHRASES = [r"ذمہ\s*داری", r"وقت\s+نہیں", r"کام\s+بہت", r"تھک\s+گ[یئے]"]
ANGER_EXACT = {"غصہ", "غصے", "غصّہ", "چڑچڑا", "چڑچڑی", "نفرت", "بدتمیز"}
FRUSTRATION_EXACT = {"تنگ", "بیزار", "بیزاری", "چڑ", "ناانصافی", "زیادتی", "ظلم"}
FRUSTRATION_PHRASES = [r"برداشت\s+نہیں", r"تنگ\s+آ"]
POSITIVE_STEMS = _stems("خوش", "بہتر", "سکون", "شکر", "مطمئن", "شاندار", "بہترین", "مزہ", "محبت", "ہنس", "پرسکون")
POSITIVE_EXACT = {"اچھا", "اچھی", "اچھے", "امید", "الحمدللہ", "شکریہ"}
SOMATIC_PHRASES = [r"نیند\s+نہیں", r"بےخوابی", r"سردرد|سر\s+درد", r"بھوک\s+نہیں", r"تھکاوٹ", r"کمزوری",
                   r"دل\s+بھاری", r"سانس\s+(?:نہیں|رک|پھول)"]
RUMINATION_PHRASES = [r"بار\s+بار", r"ہر\s+وقت\s+(?:یہی\s+)?سوچ", r"سوچتا\s+رہتا", r"سوچتی\s+رہتی", r"ذہن\s+میں", r"دماغ\s+میں"]
ABSOLUTIST_EXACT = {"ہمیشہ", "بالکل", "قطعی", "ہرگز", "مکمل", "ساری", "سارا"}
ABSOLUTIST_PHRASES = [r"کبھی\s+نہیں", r"کبھی\s+بھی", r"سب\s+کچھ", r"کچھ\s+نہیں", r"کوئی\s+نہیں", r"ہر\s+(?:وقت|بار|چیز|کوئی)"]

FIRST_SG = {"مجھے", "مجھ", "میرا", "میری", "میرے"}
FIRST_PL = {"ہم", "ہمیں", "ہمارا", "ہماری", "ہمارے"}
NEGATIONS = {"نہیں", "نہ", "مت", "نہی"}
PAST = {"تھا", "تھی", "تھے", "تھیں", "گیا", "گئی", "گئے", "گئیں", "چکا", "چکی", "چکے", "چکیں"}
FUTURE = {"گا", "گی", "گے", "ہوگا", "ہوگی", "ہوگے"}
PROGRESSIVE = {"رہا", "رہی", "رہے", "رہیں"}
# 'میں' = "I" only in these contexts (otherwise it is the postposition "in")
MAIN_PREV = {"اور", "کہ", "تو", "جب", "لیکن", "مگر", "پھر", "کیونکہ", "اگر", "شاید", "اب", "آج", "بس", "جیسے", "کیوں"}
MAIN_NEXT = {"نے", "بہت", "بھی", "ہی", "نہیں", "کچھ", "کبھی", "ہمیشہ", "اب", "سے", "تو", "ہوں", "اتنا", "اتنی", "کسی",
             "ایک", "خود", "بالکل", "ابھی", "آج", "کل"}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[\u0600-\u06FF]+", text)


def _sentences(text: str) -> List[str]:
    return [s for s in re.split(r"[۔؟!?.\n]+", text) if s.strip()]


def _phrase_hits(text: str, patterns: List[str]) -> List[str]:
    """All phrase matches, longest first, with overlapping/contained matches dropped (so 'کوئی امید نہیں' and 'امید نہیں'
    count ONCE, not twice)."""
    found = [(m.start(), m.end(), m.group(0)) for p in patterns for m in re.finditer(p, text)]
    found.sort(key=lambda t: -(t[1] - t[0]))
    kept: List[Tuple[int, int, str]] = []
    for s, e, g in found:
        if all(e <= ks or s >= ke for ks, ke, _ in kept):
            kept.append((s, e, g))
    return [g for _, _, g in sorted(kept)]


def _tok_hits(tokens: List[str], exact=(), stems=()) -> List[str]:
    return [t for t in tokens if t in exact or any(t.startswith(s) for s in stems)]


def _score(weighted_hits: float, n_tokens: int) -> float:
    """Saturating evidence strength: 2 weighted hits in a 10-word utterance ~0.63; in 40 words ~0.46."""
    return float(1.0 - math.exp(-weighted_hits / max(2.0, 0.08 * n_tokens)))


def analyze_urdu_linguistic_state(text: str) -> Dict:
    norm = normalize_urdu(text or "")
    lex = re.sub(r"\bبے\s+", "بے", norm)                  # 'بے بس' -> 'بےبس' so stems match
    lex = re.sub(r"\bنا\s+(?=امید|کام|خوش)", "نا", lex)
    toks = _tokens(lex)
    n = len(toks)
    sents = _sentences(lex)
    out: Dict = {"language": "urdu", "token_count": n, "sentence_count": len(sents), "disclaimer": DISCLAIMER}
    if n == 0:
        out.update({"mental_state": {"label": "unknown", "confidence": 0.0, "scores": {}},
                    "reliability": "none", "crisis": False, "indicators": {}, "grammar_features": {},
                    "lexicon_hits": {}, "explanation": ["No Urdu words were recognised."]})
        return out

    # first person ('میں' disambiguation)
    main_i = 0
    for i, t in enumerate(toks):
        if t == "میں":
            prev_t = toks[i - 1] if i > 0 else None
            nxt = toks[i + 1] if i + 1 < n else None
            if prev_t is None or prev_t in MAIN_PREV or nxt in MAIN_NEXT:
                main_i += 1
    fp_sg = main_i + sum(1 for t in toks if t in FIRST_SG)
    fp_pl = sum(1 for t in toks if t in FIRST_PL)
    neg_cnt = sum(1 for t in toks if t in NEGATIONS)
    past = sum(1 for t in toks if t in PAST)
    fut = sum(1 for t in toks if t in FUTURE)
    prog = sum(1 for t in toks if t in PROGRESSIVE)
    why = sum(1 for t in toks if t == "کیوں")
    q_marks = norm.count("؟") + norm.count("?")

    hopeless = _tok_hits(toks, stems=HOPELESS_STEMS) + _phrase_hits(lex, HOPELESS_PHRASES)
    selfblame = _phrase_hits(lex, SELF_BLAME_PHRASES)
    withdrawal = _tok_hits(toks, exact=WITHDRAWAL_EXACT) + _phrase_hits(lex, WITHDRAWAL_PHRASES)
    anxiety = _tok_hits(toks, ANXIETY_EXACT, ANXIETY_STEMS)
    stress = _tok_hits(toks, STRESS_EXACT) + _phrase_hits(lex, STRESS_PHRASES)
    anger = _tok_hits(toks, ANGER_EXACT)
    frustr = _tok_hits(toks, FRUSTRATION_EXACT) + _phrase_hits(lex, FRUSTRATION_PHRASES)
    somatic = _phrase_hits(lex, SOMATIC_PHRASES)
    rumin = _phrase_hits(lex, RUMINATION_PHRASES) + ["کیوں"] * why
    absol = _tok_hits(toks, exact=ABSOLUTIST_EXACT) + _phrase_hits(lex, ABSOLUTIST_PHRASES)
    neg_aff = _tok_hits(toks, NEG_AFFECT_EXACT, NEG_AFFECT_STEMS)

    # positive words, with negation handling ("خوش نہیں ہوں" -> negative)
    pos, pos_negated = [], []
    for i, t in enumerate(toks):
        if t in POSITIVE_EXACT or any(t.startswith(s) for s in POSITIVE_STEMS):
            if t == "امید" and re.search(r"امید\s+نہیں", lex):
                continue                                         # already counted as hopelessness
            (pos_negated if any(x in NEGATIONS for x in toks[i + 1:i + 4]) else pos).append(t)

    neg_total = len(neg_aff) + len(pos_negated) + len(hopeless)
    i_ratio = fp_sg / n
    w_dep = (len(neg_aff) + 0.5 * len(pos_negated) + 2.0 * len(hopeless) + 1.5 * len(selfblame) + len(withdrawal)
             + 0.5 * len(somatic) + 0.5 * len(rumin))
    if i_ratio > 0.12 and neg_total > 0:
        w_dep += 1.0                                             # self-focused attention alongside negative affect
    if neg_total > 0:
        w_dep += 0.5 * min(len(absol), 3)                        # absolutist thinking with negative content
        if past + fut > 0 and past / max(past + fut, 1) > 0.6:
            w_dep += 0.5                                         # past-dominated narrative = rumination
        if fut > 0 and neg_cnt > 0:
            w_dep += 0.5                                         # negated future ("کچھ نہیں ہوگا")
    positive = _score(len(pos), n)
    ind = {
        "depressive_language": round(_score(w_dep, n) * (1.0 - 0.6 * positive), 3),
        "hopelessness": round(_score(2.0 * len(hopeless), n), 3),
        "self_blame_worthlessness": round(_score(1.5 * len(selfblame), n), 3),
        "social_withdrawal": round(_score(1.5 * len(withdrawal), n), 3),
        "anxious_language": round(_score(1.5 * len(anxiety) + 0.5 * len(rumin) + 0.5 * len(somatic)
                                         + (0.5 if fut and why else 0), n), 3),
        "stress_overload": round(_score(len(stress) + 0.5 * len(anxiety), n), 3),
        "anger": round(_score(1.5 * len(anger), n), 3),
        "frustration": round(_score(len(frustr) + 0.5 * len(stress), n), 3),
        "positive_affect": round(positive, 3),
    }
    scores = {"sad": ind["depressive_language"], "anxious": max(ind["anxious_language"], 0.8 * ind["stress_overload"]),
              "angry": ind["anger"], "frustrated": ind["frustration"], "happy": ind["positive_affect"]}
    label, top = max(scores.items(), key=lambda kv: kv[1])
    if top < 0.30:
        label = "normal"
    reliability = "none" if n < 3 else "very_low" if n < 6 else "low" if n < 12 else "moderate"
    conf = round(min(1.0, top) * min(1.0, n / 10.0), 3) if label != "normal" else round(0.5 * min(1.0, n / 10.0), 3)
    crisis = crisis_hit(norm)
    if crisis:
        label, conf = "crisis", 0.96

    expl: List[str] = []
    if i_ratio > 0.12:
        expl.append(f"High first-person-singular focus ({i_ratio:.0%} of words).")
    if neg_aff or pos_negated:
        expl.append(f"Negative-affect wording: {', '.join((neg_aff + pos_negated)[:6])}.")
    if hopeless:
        expl.append(f"Hopelessness phrasing: {', '.join(hopeless[:4])}.")
    if selfblame:
        expl.append(f"Self-blame / worthlessness phrasing: {', '.join(selfblame[:3])}.")
    if withdrawal:
        expl.append(f"Loneliness / withdrawal: {', '.join(withdrawal[:3])}.")
    if anxiety:
        expl.append(f"Anxiety wording: {', '.join(anxiety[:5])}.")
    if absol and neg_total:
        expl.append(f"Absolutist wording with negative content: {', '.join(absol[:4])}.")
    if past and past / max(past + fut, 1) > 0.6 and neg_total:
        expl.append("Past-tense dominated, negative narrative (possible rumination).")
    if crisis:
        expl.append("Self-harm / suicide phrase detected — treat as urgent.")
    if reliability in ("none", "very_low", "low"):
        expl.append(f"Only {n} words: reliability is {reliability}.")

    out.update({
        "grammar_features": {
            "first_person_singular_ratio": round(i_ratio, 3), "first_person_plural_ratio": round(fp_pl / n, 3),
            "negation_density": round(neg_cnt / n, 3), "absolutist_density": round(len(absol) / n, 3),
            "past_tense_ratio": round(past / n, 3), "future_tense_ratio": round(fut / n, 3),
            "progressive_aspect_ratio": round(prog / n, 3),
            "avg_sentence_length_words": round(n / max(len(sents), 1), 2),
            "why_questions": why, "question_marks": q_marks,
            "lexical_diversity": round(len(set(toks)) / n, 3)},
        "lexicon_hits": {k: v[:8] for k, v in {
            "negative_affect": neg_aff + pos_negated, "hopelessness": hopeless, "self_blame": selfblame,
            "withdrawal": withdrawal, "anxiety": anxiety, "stress": stress, "anger": anger, "frustration": frustr,
            "somatic_sleep": somatic, "rumination": rumin, "absolutist": absol, "positive": pos}.items() if v},
        "indicators": ind,
        "mental_state": {"label": label, "confidence": conf, "scores": {k: round(v, 3) for k, v in scores.items()}},
        "reliability": reliability, "crisis": crisis, "explanation": expl,
    })
    return out
