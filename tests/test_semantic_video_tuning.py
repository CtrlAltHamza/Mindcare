"""Regression tests for the semantic / visual / transcript tuning (no model downloads, offline-safe).

Covers:
  * MLM post-processing must not replace real content words (toys -> clothes, crying -> staying)
  * semantic-first weighting: cautionary Urdu speech carries primary weight; neutral text leans on audio
  * serious speech damps `happy` leakage
  * stern-vs-anger visual guard + A/V similarity gating
  * noise-floor-adaptive pause ratio
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

CAUTIONARY_URDU = (
    "چھوٹے بچوں کو دو طرح کے کھلونے خرید کر نہ دیں۔ یہ کھلونے بہت خطرناک ہوتے ہیں اور بچوں کی صحت کو نقصان پہنچاتے ہیں۔ "
    "مجھے ڈر لگتا ہے کہ والدین اس بات کو سنجیدہ نہیں لیتے۔ بچے انہیں منہ میں ڈال لیتے ہیں اور بیمار ہو جاتے ہیں۔ "
    "بازار میں سستے کھلونے زہریلے رنگوں سے بنے ہوتے ہیں۔ یہ ظلم ہے کہ کمپنیاں صرف منافع کے لیے بچوں کی جان خطرے میں ڈالتی ہیں۔ "
    "مجھے بہت غصہ آتا ہے۔ خبردار رہیں اور احتیاط کریں۔ اچھے اور محفوظ کھلونے ہی خریدیں۔ بچوں کا خیال رکھیں اور ہوشیار رہیں۔ "
    "ہر ماں باپ کو یہ بات سمجھنی چاہیے کہ بچوں کی حفاظت سب سے پہلے ہے۔ پلاسٹک کے سستے کھلونوں سے دور رہیں۔"
)
NEUTRAL_URDU = (
    "آج ہم کھلونوں کی اقسام کے بارے میں بات کریں گے۔ پہلی قسم لکڑی کے کھلونے ہیں اور دوسری قسم پلاسٹک کے کھلونے ہیں۔ "
    "یہ بازار میں مختلف قیمتوں پر ملتے ہیں۔ کچھ دکانیں شہر کے مرکز میں ہیں اور کچھ محلے میں ہیں۔ "
    "اس کے بعد ہم رنگوں کے بارے میں بات کریں گے۔ پھر سائز اور وزن کی تفصیل بتائی جائے گی۔"
)
HAPPYISH_AUDIO = {"sad": .05, "anxious": .05, "angry": .05, "happy": .30, "neutral": .50, "surprise": .05}


# ── transcript fidelity ───────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("original,candidate,p_orig,p_cand", [
    ("کھلونیں", "کپڑے", 0.004, 0.31),     # reported: toys -> clothes
    ("رونے", "رہنے", 0.006, 0.22),         # reported: crying -> staying
    ("خطرناک", "خطرنک", 0.0005, 0.85),     # confident deletion must still be refused
    ("بچوں", "بچو", 0.002, 0.80),
])
def test_conservative_mlm_refuses_content_word_swaps(original, candidate, p_orig, p_cand):
    from modules.audio_emotion.urdu_asr import _MLM_RULES, _mlm_candidate_reasons
    assert _mlm_candidate_reasons(original, candidate, p_orig, p_cand, _MLM_RULES["conservative"])


def test_conservative_mlm_still_allows_a_certain_single_letter_typo():
    from modules.audio_emotion.urdu_asr import _MLM_RULES, _mlm_candidate_reasons
    assert _mlm_candidate_reasons("سمجھانا", "سمجھاتا", 0.0003, 0.97, _MLM_RULES["conservative"]) == []


def test_mlm_off_mode_returns_text_unchanged():
    from modules.audio_emotion.urdu_asr import reconstruct_urdu_asr_context
    text = "چھوٹے بچوں کو دو طرح کے کھلونے خرید کر نہ دیں"
    assert reconstruct_urdu_asr_context(text, mode="off") == (text, [])


# ── semantic-first weighting ──────────────────────────────────────────────────────────────────────
def test_cautionary_urdu_text_carries_primary_weight():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(HAPPYISH_AUDIO, CAUTIONARY_URDU)
    assert out["semantic_clarity"] >= 0.5
    assert out["weights"]["semantic"] >= 0.6
    assert out["dominant"] in ("anxious", "angry", "sad")
    assert out["semantic_probabilities"]["neutral"] < 0.4          # no longer inflated by 'absence of evidence'


def test_neutral_urdu_text_leans_on_audio():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(HAPPYISH_AUDIO, NEUTRAL_URDU)
    assert out["semantic_clarity"] <= 0.1
    assert out["weights"]["acoustic"] >= 0.7


def test_serious_speech_damps_happy_leakage():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    acoustic_happy = {"sad": .02, "anxious": .03, "angry": .05, "happy": .80, "neutral": .08, "surprise": .02}
    out = fuse_semantic_acoustic(acoustic_happy, CAUTIONARY_URDU)
    assert out["happy_guard"]["applied"] is True
    assert out["dominant"] != "happy"


def test_no_text_means_acoustic_only_and_nothing_means_none():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    assert fuse_semantic_acoustic(HAPPYISH_AUDIO, "")["weights"] == {"semantic": 0.0, "acoustic": 1.0}
    assert fuse_semantic_acoustic(None, "") is None


# ── visual guard + A/V similarity gating ──────────────────────────────────────────────────────────
STERN_FRAME = {"sad": .02, "anxious": .02, "angry": .887, "happy": .004, "neutral": .049, "surprise": .02}


def test_stern_face_without_anger_cues_is_not_reported_as_angry():
    from modules.video_emotion import _apply_stern_guard
    au = {"available": True, "aus": {"AU04": 0.03, "AU05": 0.02, "AU07": 0.05, "AU23": 0.04}}
    guarded, info = _apply_stern_guard(dict(STERN_FRAME), au)
    assert info["applied"] and max(guarded, key=guarded.get) == "neutral"
    assert abs(sum(guarded.values()) - 1.0) < 1e-6


def test_real_anger_cues_are_left_untouched():
    from modules.video_emotion import _apply_stern_guard
    au = {"available": True, "aus": {"AU04": 0.62, "AU05": 0.30, "AU07": 0.50, "AU23": 0.40}}
    guarded, info = _apply_stern_guard(dict(STERN_FRAME), au)
    assert not info["applied"] and guarded == STERN_FRAME


def test_av_similarity_is_gated_on_valid_frames_and_audio():
    from modules.video_emotion import compute_av_similarity_if_valid
    vision = {"frames_checked": 8, "probabilities": dict(STERN_FRAME)}
    assert compute_av_similarity_if_valid({"frames_checked": 0, "probabilities": dict(STERN_FRAME)}, HAPPYISH_AUDIO) is None
    assert compute_av_similarity_if_valid(vision, None) is None
    assert compute_av_similarity_if_valid(vision, {}) is None


# ── adaptive pause ratio ──────────────────────────────────────────────────────────────────────────
def test_pause_ratio_survives_a_steady_background_bed():
    librosa = pytest.importorskip("librosa")
    from modules.audio_emotion.prosody import extract_utterance_prosody

    sr = 16000
    rng = np.random.default_rng(0)

    def burst(f0, seconds):
        n = int(seconds * sr)
        t = np.arange(n) / sr
        phase = 2 * np.pi * np.cumsum(f0 + 25 * np.sin(2 * np.pi * 3 * t)) / sr
        return (0.3 * np.sin(phase) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)

    gap = lambda s: np.zeros(int(s * sr), np.float32)
    speech = np.concatenate([burst(190, 2.0), gap(.6), burst(210, 2.5), gap(.8), burst(180, 2.0), gap(.5), burst(200, 2.2)])
    bed = rng.normal(0, 1, speech.size).astype(np.float32)
    bed *= (10 ** (-14 / 20)) * np.sqrt(np.mean(speech ** 2)) / np.sqrt(np.mean(bed ** 2))   # bed only 14 dB under speech
    result = extract_utterance_prosody(speech + bed, sr)

    assert result is not None
    assert result["features"]["pause_method"] == "noise_floor_adaptive"
    assert result["features"]["pause_ratio_fixed_db"] < 0.02                # the old fixed-dB rule collapses to ~0
    assert 0.10 < result["features"]["pause_ratio"] < 0.25                  # true ratio is 1.9 s / 11.6 s = 0.164
