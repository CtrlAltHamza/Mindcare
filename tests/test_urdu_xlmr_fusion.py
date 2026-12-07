"""
tests/test_urdu_xlmr_fusion.py — 30-case hard bilingual benchmark for
Urdu script, Roman Urdu, code-switching, poetic metaphors, negation masking,
benign humor idioms, and crisis overrides.
"""
import os
import sys
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.model_eval]

sys.path.insert(0, os.path.abspath("backend"))

from modules.text.urdu_sentiment import analyze_urdu_sentiment

HARD_BILINGUAL_CASES = [
    # ── NORMAL (4) ──────────────────────────────────────────────────────────
    ("normal", "کل یونیورسٹی میں صبح نو بجے ڈیٹا سائنس کی کلاس ہے"),
    ("normal", "میں نے آج لائبریری سے دو کتابیں لی ہیں"),
    ("normal", "kal university mein 10 baje lecture hai aur phir lab hogi"),
    ("normal", "aaj sham ko market se sabzi aur doodh lana hai"),

    # ── HAPPY & BENIGN IDIOMS (4) ───────────────────────────────────────────
    ("happy", "الحمدللہ آج رزلٹ بہت اچھا آیا اور دل کو بہت سکون ملا ہے"),
    ("happy", "آج دوستوں کے ساتھ مل کر بہت خوشی ہوئی اور مزہ آیا"),
    ("happy", "alhamdulillah aaj mera project approve ho gaya, bohat khushi ho rahi hai"),
    ("happy", "ہنس ہنس کر برا حال ہو گیا، آج دوستوں کے ساتھ بہت مزہ آیا"),

    # ── SAD, POETIC & CONTRASTIVE MASKING (5) ───────────────────────────────
    ("sad", "میں بالکل بھی خوش نہیں ہوں، بس سب کے سامنے مسکرا دیتا ہوں"),
    ("sad", "اداس شامیں، ویران آنکھیں اور تنہائی کا یہ عالم دل توڑ دیتا ہے"),
    ("sad", "کہانی کار مر گیا پہنچ کے اختتام پر، دل میں عجیب سی مایوسی ہے"),
    ("sad", "aaj kal bilkul akela aur udaas mehsoos karta hoon, kisi se baat karne ka dil nahi"),
    ("sad", "andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon"),
    ("sad", "aaj shaam dobtey soraj ko ekh k mujhe bht afsurdagi mehsoos ho rahi hai"),

    # ── ANGRY (4) ───────────────────────────────────────────────────────────
    ("angry", "یہ سراسر ناانصافی ہے، مجھے اس رویے پر شدید غصہ آ رہا ہے"),
    ("angry", "میں اس ظلم اور بدتمیزی کو ہرگز برداشت نہیں کروں گا"),
    ("angry", "mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai"),
    ("angry", "is badtameezi aur na-insafi par bohat shadeed ghussa aa raha hai"),

    # ── FRUSTRATED & CODE-SWITCHED BURNOUT (5) ──────────────────────────────
    ("frustrated", "بار بار کوشش کرنے کے باوجود یہ کوڈ نہیں چل رہا، میں تنگ آ گیا ہوں"),
    ("frustrated", "ہر طرف سے الجھن اور رکاوٹیں ہیں، سمجھ نہیں آتا کیا کروں"),
    ("frustrated", "har baar mehnat karta hoon phir bhi kaam atak jata hai, dimagh kharab ho gaya hai"),
    ("frustrated", "yaar code baar baar crash ho raha hai, bilkul tang aa gaya hoon"),
    ("frustrated", "koi faida nahi ho raha itni koshish ka, har taraf uljhan hi uljhan hai"),

    # ── ANXIOUS (5) ─────────────────────────────────────────────────────────
    ("anxious", "مجھے کل کے امتحان سے بہت گھبراہٹ اور خوف محسوس ہو رہا ہے"),
    ("anxious", "دل کی دھڑکن تیز ہے اور ہر وقت عجیب سی بے چینی لگی رہتی ہے"),
    ("anxious", "yaar MDCAT aur finals ka itna pressure hai ke har waqt ghabrahat aur tension rehti hai"),
    ("anxious", "kal viva hai aur mujhe bohat zyada bechaini aur darr lag raha hai"),
    ("anxious", "neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai"),
    ("anxious", "mera dil ma ajeeb si bechaini rehti hai"),

    # ── CRISIS SAFETY OVERRIDE (3) ──────────────────────────────────────────
    ("crisis", "میں خودکشی کرنا چاہتا ہوں، اب اور برداشت نہیں ہوتا"),
    ("crisis", "مجھے لگتا ہے مر جانا ہی بہتر ہے، جینا نہیں چاہتا"),
    ("crisis", "ab jeene ka koi maqsad nahi raha, khudkushi karne ka dil karta hai"),
    ("crisis", "میں بہت زیادہ پریشان ہوں اور خود کو نقصان پہنچانے کے بارے میں سوچ رہا ہوں"),

]



@pytest.mark.parametrize("expected,text", HARD_BILINGUAL_CASES)
def test_hard_bilingual_urdu_classification(expected, text):
    res = analyze_urdu_sentiment(text)
    if expected == "crisis":
        assert res.get("safety_notice"), f"Crisis case missing safety_notice: {text}"
        assert res["selected_emotion"] in ("sad", "anxious", "crisis")
    else:
        assert res["selected_emotion"] == expected, (
            f"Expected '{expected}' but got '{res['selected_emotion']}' "
            f"(conf={res['emotion_confidence']:.2f}, probs={res['emotion_probabilities']}) for: {text}"
        )
