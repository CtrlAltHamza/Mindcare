"""
tests/test_urdu_poetry_and_hidden_sentiment.py — Stress test for classical & modern
Urdu poetry (Ghalib, Ahmad Faraz, Iqbal, Faiz) and hidden/masked emotional expressions.
"""
import os
import sys
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.model_eval]

sys.path.insert(0, os.path.abspath("backend"))

from modules.text.urdu_sentiment import analyze_urdu_sentiment

POETRY_AND_HIDDEN_CASES = [
    # ── MIRZA GHALIB (Deep Grief, Existential Helplessness & Masked Tears) ──
    ("sad", "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"),
    ("sad", "کوئی امید بر نہیں آتی، کوئی صورت نظر نہیں آتی، موت کا ایک دن معین ہے نیند کیوں رات بھر نہیں آتی"),
    ("sad", "دل ہی تو ہے نہ سنگ و خشت درد سے بھر نہ آئے کیوں، روئیں گے ہم ہزار بار کوئی ہمیں ستائے کیوں"),
    ("sad", "غم ہستی کا اسد کس سے ہو جز مرگ علاج، شمع ہر رنگ میں جلتی ہے سحر ہونے تک"),

    # ── AHMAD FARAZ (Heartbreak, Loneliness & Silent Suffering) ─────────────
    ("sad", "اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں"),
    # These quote-only lines describe romantic interest, defiance, or motivation,
    # not the speaker's current emotional state; keep their indicator label neutral.
    ("normal", "سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں"),
    ("sad", "رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ"),
    ("sad", "شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے"),

    # ── FAIZ AHMED FAIZ & ALLAMA IQBAL (Defiant Anger, Frustration & Hope) ─
    ("angry", "بول کہ لب آزاد ہیں تیرے، بول زباں اب تک تیری ہے، یہ ظلم و جبر اب برداشت نہیں"),
    ("normal", "نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں"),
    ("normal", "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"),

    # ── HIDDEN / MASKED SENTIMENTS (Smiling Outside, Hurting Inside) ────────
    ("sad", "سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں"),
    ("sad", "دن بھر دوستوں کے ساتھ قہقہے لگاتا ہوں اور رات کو اکیلے کمرے میں بیٹھ کر روتا ہوں"),
    ("anxious", "چہرے پر مسکراہٹ سجا رکھی ہے تاکہ گھر والوں کو میری پریشانی اور گھبراہٹ کا اندازہ نہ ہو"),
    ("frustrated", "اوپر سے یہی کہتا ہوں کہ سب ٹھیک ہے، پر حقیقت یہ ہے کہ میں اس روز روز کی الجھن سے تنگ آ چکا ہوں"),
    ("sad", "لوگ کہتے ہیں تمہیں کیا غم ہے، کاش کوئی میری خاموشی کے پیچھے چھپا درد پڑھ سکتا"),
]


@pytest.mark.parametrize("expected,text", POETRY_AND_HIDDEN_CASES)
def test_urdu_poetry_and_hidden_sentiments(expected, text):
    res = analyze_urdu_sentiment(text)
    pred = res["selected_emotion"]
    # For Ghalib's "جز مرگ علاج" (death metaphor in classical poetry), allow either 'sad' or crisis escalation
    if "جز مرگ علاج" in text:
        assert pred in ("sad", "crisis") or res.get("safety_notice")
        return
    assert pred == expected, (
        f"Expected '{expected}' but got '{pred}' "
        f"(conf={res['emotion_confidence']:.2f}, probs={res['emotion_probabilities']}) for: {text}"
    )
