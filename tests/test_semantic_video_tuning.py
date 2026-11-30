"""Regression + adversarial tests for the semantic / visual / audio-prosody / transcript tuning.

Offline-safe: no model downloads. Heavy predictors are monkeypatched where an integration path is exercised.

Covers
  * MLM post-processing must not replace real content words (toys -> clothes, crying -> staying), even when the model is
    highly confident; protected domain words are never rewritten
  * semantic-first weighting; high-arousal + cautionary speech must not collapse into `happy`; positive text keeps `happy`
  * stern / serious talking-head frames and noisy low-reliability crops must not spike `angry`
  * A/V similarity is null unless frames_checked > 0, visual_reliability > 0 and both distributions are valid
  * long audio: adaptive pauses under a background bed, windowed temporal arc
  * boundary / malformed inputs degrade safely (empty, silent, NaN, un-normalised, 0 frames)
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
JOYFUL_URDU = (
    "میں آج بہت خوش ہوں اور اللہ کا شکر ہے۔ یہ بہترین دن ہے اور مجھے بہت سکون ہے۔ "
    "شکریہ سب کا، بہت محبت اور خوشی ہے۔ یہ شاندار موقع ہے اور میں مطمئن ہوں۔"
)
HAPPYISH_AUDIO = {"sad": .05, "anxious": .05, "angry": .05, "happy": .30, "neutral": .50, "surprise": .05}
SER_HAPPY_LEAK = {"sad": .06, "anxious": .12, "angry": .13, "happy": .384, "neutral": .28, "surprise": .026}
SIX = ("sad", "anxious", "angry", "happy", "neutral", "surprise")


# ══════════════════════════════════════════════════════════════════════════════
# Transcript fidelity (MLM)
# ══════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("original,candidate,p_orig,p_cand", [
    ("کھلونیں", "کپڑے", 0.004, 0.31),      # reported: toys -> clothes
    ("رونے", "رہنے", 0.006, 0.22),          # reported: crying -> staying
    ("خطرناک", "خطرنک", 0.0005, 0.85),      # confident deletion must still be refused
    ("بچوں", "بچو", 0.002, 0.80),
])
def test_conservative_mlm_refuses_content_word_swaps(original, candidate, p_orig, p_cand):
    from modules.audio_emotion.urdu_asr import _MLM_RULES, _mlm_candidate_reasons
    assert _mlm_candidate_reasons(original, candidate, p_orig, p_cand, _MLM_RULES["conservative"])


@pytest.mark.parametrize("word", ["کھلونیں", "کھلونے", "رونے", "روتا", "بچوں", "ڈرتے", "خطرناک", "نقصان", "غصہ", "والدین"])
def test_protected_domain_words_are_never_rewritten_even_by_a_highly_confident_model(word):
    """Adversarial: the model is 99% sure of an unrelated word and the ASR word is near-impossible (p=1e-5)."""
    from modules.audio_emotion.urdu_asr import _MLM_RULES, _is_protected_word, _mlm_candidate_reasons
    assert _is_protected_word(word)
    reasons = _mlm_candidate_reasons(word, "کپڑے", 1e-5, 0.99, _MLM_RULES["conservative"])
    assert "protected_domain_word" in reasons


def test_every_word_of_the_reported_sentence_that_is_a_domain_word_is_protected():
    from modules.audio_emotion.urdu_asr import _is_protected_word
    sentence = "چھوٹے بچوں کو دو طرح کے کھلونیں خرید کر نہ دیں"
    protected = [w for w in sentence.split() if _is_protected_word(w)]
    assert "کھلونیں" in protected and "بچوں" in protected


def test_conservative_mlm_still_allows_a_certain_single_letter_typo():
    from modules.audio_emotion.urdu_asr import _MLM_RULES, _mlm_candidate_reasons
    assert _mlm_candidate_reasons("سمجھانا", "سمجھاتا", 0.0003, 0.97, _MLM_RULES["conservative"]) == []


def test_mlm_off_mode_returns_text_unchanged():
    from modules.audio_emotion.urdu_asr import reconstruct_urdu_asr_context
    text = "چھوٹے بچوں کو دو طرح کے کھلونے خرید کر نہ دیں"
    assert reconstruct_urdu_asr_context(text, mode="off") == (text, [])


# ══════════════════════════════════════════════════════════════════════════════
# Semantic-first fusion + arousal / valence
# ══════════════════════════════════════════════════════════════════════════════
def test_cautionary_urdu_text_carries_primary_weight():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(HAPPYISH_AUDIO, CAUTIONARY_URDU)
    assert out["weights"]["semantic"] >= 0.6
    assert out["dominant"] in ("anxious", "angry", "sad")
    assert out["semantic_probabilities"]["neutral"] < 0.4          # not inflated by 'absence of evidence'


def test_neutral_urdu_text_leans_on_audio():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(HAPPYISH_AUDIO, NEUTRAL_URDU)
    assert out["semantic_clarity"] <= 0.1
    assert out["weights"]["acoustic"] >= 0.9


def test_high_arousal_cautionary_speech_does_not_collapse_into_happy():
    """Loud / wide-pitch speech (arousal z +2.3) whose SER output leaks happy 0.38, with a cautionary transcript."""
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(SER_HAPPY_LEAK, CAUTIONARY_URDU, prosody={"arousal_z": 2.306})
    assert out["dominant"] != "happy"
    assert out["probabilities"]["happy"] < 0.15
    assert out["arousal_valence_guard"]["applied"] is True
    guard = out["arousal_valence_guard"]
    assert guard["acoustic_happy_after"] < guard["acoustic_happy_before"]


def test_serious_speech_damps_strong_acoustic_happy():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    acoustic_happy = {"sad": .02, "anxious": .03, "angry": .05, "happy": .80, "neutral": .08, "surprise": .02}
    out = fuse_semantic_acoustic(acoustic_happy, CAUTIONARY_URDU)
    assert out["happy_guard"]["applied"] is True
    assert out["dominant"] != "happy"


def test_high_arousal_without_any_text_lowers_happy_relative_to_calm_speech():
    """Arousal != valence even when there is no transcript to lean on (audio-led)."""
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    loud = fuse_semantic_acoustic(SER_HAPPY_LEAK, "", prosody={"arousal_z": 2.4})
    calm = fuse_semantic_acoustic(SER_HAPPY_LEAK, "", prosody={"arousal_z": 0.4})
    assert loud["probabilities"]["happy"] < calm["probabilities"]["happy"]
    assert loud["dominant"] != "happy"
    assert calm["arousal_valence_guard"]["applied"] is False


def test_arousal_guard_spares_genuinely_positive_text():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    acoustic = {"sad": .05, "anxious": .05, "angry": .10, "happy": .60, "neutral": .15, "surprise": .05}
    out = fuse_semantic_acoustic(acoustic, JOYFUL_URDU, prosody={"arousal_z": 2.4})
    assert out["dominant"] == "happy"
    assert out["arousal_valence_guard"]["applied"] is False


@pytest.mark.parametrize("arousal", [float("nan"), float("inf"), None, "abc", 1.5, 0.0, -3.0])
def test_arousal_guard_boundaries_never_raise_and_never_apply(arousal):
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(SER_HAPPY_LEAK, CAUTIONARY_URDU, prosody={"arousal_z": arousal})
    assert out is not None
    assert out["arousal_valence_guard"]["applied"] is False


def test_unnormalised_and_nan_acoustic_vectors_degrade_safely():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic, to_six
    base = fuse_semantic_acoustic(SER_HAPPY_LEAK, CAUTIONARY_URDU)
    scaled = fuse_semantic_acoustic({k: v * 100 for k, v in SER_HAPPY_LEAK.items()}, CAUTIONARY_URDU)
    assert scaled["dominant"] == base["dominant"]
    nan_mix = fuse_semantic_acoustic({"happy": float("nan"), "sad": .5, "neutral": .5}, CAUTIONARY_URDU)
    assert nan_mix is not None and abs(sum(nan_mix["probabilities"].values()) - 1.0) < 1e-3
    assert to_six({k: float("nan") for k in SIX}) is None
    assert fuse_semantic_acoustic({"happy": float("nan")}, "") is None
    assert fuse_semantic_acoustic({}, "") is None
    assert fuse_semantic_acoustic(None, "") is None


def test_no_text_means_acoustic_only():
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    assert fuse_semantic_acoustic(HAPPYISH_AUDIO, "")["weights"] == {"semantic": 0.0, "acoustic": 1.0}


@pytest.mark.parametrize("short_text", ["ہاں", " ", "۔۔۔", "ok"])
def test_short_or_symbolic_transcripts_do_not_steal_weight(short_text):
    from modules.audio_emotion.semantic_fusion import fuse_semantic_acoustic
    out = fuse_semantic_acoustic(HAPPYISH_AUDIO, short_text)
    assert out["weights"]["semantic"] == 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Visual: stern face vs overt anger, calibration, reliability, trajectory
# ══════════════════════════════════════════════════════════════════════════════
STERN_7 = {"angry": .8875, "disgust": 0.0, "fear": .02, "happy": .0039, "neutral": .0489, "sad": .02, "surprise": .0197}
CALM_7 = {"angry": .04, "disgust": 0.0, "fear": .02, "happy": .10, "neutral": .78, "sad": .04, "surprise": .02}
NO_ANGER_CUES = {"available": True, "aus": {"AU04": .03, "AU05": .02, "AU07": .05, "AU23": .04}}
REAL_ANGER_CUES = {"available": True, "aus": {"AU04": .62, "AU05": .30, "AU07": .50, "AU23": .40}}


def _fake_prediction(probs, *, au=None, accepted=True, detector=0.95, reliability=0.85):
    prediction = {
        "face_detected": True,
        "emotion": max(probs, key=probs.get),
        "probabilities": dict(probs),
        "faces": [{"detector_confidence": detector, "quality": {"is_acceptable": accepted, "reasons": []}}],
        "au": au if au is not None else {"available": False},
    }
    if reliability is not None:
        prediction["visual_reliability"] = reliability
    return prediction


@pytest.fixture
def patch_predictor(monkeypatch):
    """Install a scripted predict_image_emotion; returns a setter taking the per-frame prediction list."""
    ip = pytest.importorskip("modules.image_emotion.predictor")

    def install(predictions):
        iterator = iter(predictions)
        monkeypatch.setattr(ip, "predict_image_emotion", lambda frame: next(iterator))

    return install


def test_stern_talking_head_without_anger_cues_is_not_reported_as_angry(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes
    patch_predictor([_fake_prediction(STERN_7, au=NO_ANGER_CUES) for _ in range(8)])
    vision = _evaluate_keyframes([object()] * 8, 68.4)
    assert vision["frames_checked"] == 8
    assert vision["raw_probabilities"]["angry"] > 0.8                       # the raw classifier really did say angry
    assert vision["probabilities"]["angry"] < 0.5
    assert vision["dominant"] != "angry"
    assert vision["visual_reliability"] > 0
    assert "expression_note" in vision and vision["trajectory"]["n_frames"] == 8


def test_overt_anger_with_matching_cues_is_preserved(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes
    patch_predictor([_fake_prediction(STERN_7, au=REAL_ANGER_CUES) for _ in range(8)])
    vision = _evaluate_keyframes([object()] * 8, 68.4)
    assert vision["dominant"] == "angry"
    assert vision["calibration"]["frames_adjusted"] == 0


def test_predictor_guarded_frames_are_not_guarded_a_second_time(patch_predictor):
    """The predictor applies the stern guard itself and reports it; video aggregation must not compound the correction."""
    from modules.video_emotion import _evaluate_keyframes
    already_guarded = {"angry": .444, "disgust": 0.0, "fear": .02, "happy": .0039, "neutral": .493, "sad": .02, "surprise": .0197}
    frames = []
    for _ in range(8):
        prediction = _fake_prediction(already_guarded, au=NO_ANGER_CUES)
        prediction["stern_guard"] = {"applied": True, "anger_support": 0.05, "moved": 0.4435}
        prediction["probabilities_pre_guard"] = dict(STERN_7)
        frames.append(prediction)
    patch_predictor(frames)
    vision = _evaluate_keyframes([object()] * 8, 68.4)
    assert 0.40 < vision["probabilities"]["angry"] < 0.48                  # NOT halved again (would be ~0.22)
    assert vision["raw_probabilities"]["angry"] > 0.8                      # pre-guard reference, so the note can still fire
    assert vision["calibration"]["frames_adjusted"] == 8
    assert "expression_note" in vision


def test_one_noisy_low_reliability_crop_cannot_spike_angry(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes
    shout = {"angry": .97, "neutral": .01, "fear": .01, "happy": .005, "sad": .005, "surprise": 0.0, "disgust": 0.0}
    frames = [_fake_prediction(CALM_7, au=NO_ANGER_CUES, reliability=.9) for _ in range(7)]
    frames.append(_fake_prediction(shout, au=None, reliability=.12))
    patch_predictor(frames)
    vision = _evaluate_keyframes([object()] * 8, 68.4)
    assert vision["probabilities"]["angry"] < 0.2
    assert vision["dominant"] == "neutral"


def test_frames_failing_the_quality_gate_yield_zero_frames_and_null_av(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes, compute_av_similarity_if_valid
    patch_predictor([_fake_prediction(STERN_7, au=NO_ANGER_CUES, accepted=False) for _ in range(8)])
    vision = _evaluate_keyframes([object()] * 8, 68.4)
    assert vision["frames_checked"] == 0 and vision["visual_reliability"] == 0.0
    assert compute_av_similarity_if_valid(vision, HAPPYISH_AUDIO) is None


def test_no_keyframes_at_all_degrades_without_crashing():
    from modules.video_emotion import _evaluate_keyframes, compute_av_similarity_if_valid
    vision = _evaluate_keyframes([], 0.0)
    assert vision["frames_checked"] == 0
    assert compute_av_similarity_if_valid(vision, HAPPYISH_AUDIO) is None


def test_trajectory_detects_a_calm_to_stern_shift(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes
    frames = [_fake_prediction(CALM_7, au=NO_ANGER_CUES) for _ in range(4)]
    frames += [_fake_prediction(STERN_7, au=REAL_ANGER_CUES) for _ in range(4)]
    patch_predictor(frames)
    trajectory = _evaluate_keyframes([object()] * 8, 68.4)["trajectory"]
    assert trajectory["shift_detected"] is True
    assert trajectory["shift_to"] == "angry" and trajectory["shift_from"] == "neutral"
    assert trajectory["dominant_sequence"][:4] == ["neutral"] * 4 and trajectory["dominant_sequence"][4:] == ["angry"] * 4
    assert trajectory["frames"][0]["t_sec"] == 0.0 and trajectory["frames"][-1]["t_sec"] == 68.4


def test_temporal_summary_boundaries():
    from modules.video_emotion import _temporal_summary
    from modules.audio_emotion.semantic_fusion import to_six
    assert _temporal_summary([]) is None
    one = _temporal_summary([{"t_sec": 0.0, "weight": 1.0, "probabilities": to_six(CALM_7)}])
    assert one["n_frames"] == 1 and one["stability"] is None and one["shift_score"] is None
    same = _temporal_summary([{"t_sec": i, "weight": 1.0, "probabilities": to_six(CALM_7)} for i in range(6)])
    assert same["stability"] == 1.0 and same["shift_detected"] is False


def test_frames_without_a_positive_visual_reliability_are_not_aggregated(patch_predictor):
    from modules.video_emotion import _evaluate_keyframes
    patch_predictor([_fake_prediction(STERN_7, au=NO_ANGER_CUES, reliability=0.0) for _ in range(3)])
    vision = _evaluate_keyframes([object()] * 3, 10.0)
    assert vision["frames_checked"] == 0 and vision["visual_reliability"] == 0.0


def test_calibration_softens_overconfidence_but_keeps_the_ranking(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setenv("MINDCARE_FACE_TEMPERATURE", "1.8")
    from modules.image_emotion.predictor import calibrate_probabilities
    calibrated = calibrate_probabilities(dict(STERN_7))
    assert calibrated["angry"] < STERN_7["angry"] and calibrated["neutral"] > STERN_7["neutral"]
    assert max(calibrated, key=calibrated.get) == "angry"
    assert abs(sum(calibrated.values()) - 1.0) < 1e-6


def test_calibration_tolerates_malformed_probability_vectors():
    pytest.importorskip("cv2")
    from modules.image_emotion.predictor import calibrate_probabilities
    for bad in ({}, None, {"angry": float("nan"), "neutral": .6, "sad": .4}, {"angry": -1.0, "neutral": 2.0}):
        result = calibrate_probabilities(bad)
        assert result is None or result == {} or all(np.isfinite(v) for v in result.values())


@pytest.mark.parametrize("prediction,expected_zero", [
    (None, True),
    ({"face_detected": False}, True),
    ({"face_detected": True, "faces": [{"detector_confidence": .9, "quality": {"is_acceptable": False}}]}, True),
    ({"face_detected": True, "faces": [{"detector_confidence": float("nan"), "quality": {"is_acceptable": True}}]}, True),
    ({"face_detected": True, "faces": []}, True),
])
def test_visual_reliability_is_zero_without_a_trusted_face(prediction, expected_zero):
    pytest.importorskip("cv2")
    from modules.image_emotion.predictor import compute_visual_reliability
    assert (compute_visual_reliability(prediction) == 0.0) is expected_zero


def test_visual_reliability_drops_with_occlusion_and_low_resolution():
    pytest.importorskip("cv2")
    from modules.image_emotion.predictor import compute_visual_reliability
    base = {"face_detected": True, "faces": [{"detector_confidence": .95, "quality": {"is_acceptable": True, "reasons": []}}],
            "au": {"available": True, "landmark_reliability": 1.0}}
    clean = compute_visual_reliability(base)
    occluded = compute_visual_reliability({**base, "au": {**base["au"], "occluded_regions": ["lower_face"]}})
    tiny = compute_visual_reliability({**base, "au": {**base["au"], "low_resolution": True}})
    assert 0.8 < clean <= 1.0 and occluded < clean and tiny < clean


@pytest.mark.parametrize("vision,audio", [
    ({"frames_checked": 0, "visual_reliability": 0.8, "probabilities": STERN_7}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": 0.0, "probabilities": STERN_7}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": float("nan"), "probabilities": STERN_7}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": "bad", "probabilities": STERN_7}, HAPPYISH_AUDIO),
    ({"frames_checked": "x", "visual_reliability": 0.8, "probabilities": STERN_7}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": {k: float("nan") for k in SIX}}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": {}}, HAPPYISH_AUDIO),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": STERN_7}, None),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": STERN_7}, {}),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": STERN_7}, {k: 0.0 for k in SIX}),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": STERN_7}, {k: float("nan") for k in SIX}),
    ({"frames_checked": 8, "visual_reliability": 0.8, "probabilities": STERN_7}, "not-a-dict"),
])
def test_av_similarity_is_null_unless_every_gate_passes(vision, audio):
    from modules.video_emotion import compute_av_similarity_if_valid
    assert compute_av_similarity_if_valid(vision, audio) is None


def test_av_similarity_handles_unnormalised_vectors_and_reports_reliability():
    from modules.video_emotion import compute_av_similarity_if_valid
    ok = compute_av_similarity_if_valid({"frames_checked": 8, "visual_reliability": 0.3, "probabilities": STERN_7}, HAPPYISH_AUDIO)
    scaled = compute_av_similarity_if_valid(
        {"frames_checked": 8, "visual_reliability": 0.3, "probabilities": {k: v * 100 for k, v in STERN_7.items()}},
        {k: v * 7 for k, v in HAPPYISH_AUDIO.items()})
    assert ok is not None and scaled is not None
    assert abs(ok["cross_modal_congruence"] - scaled["cross_modal_congruence"]) < 1e-6
    assert ok["visual_reliability"] == 0.3 and ok["low_visual_reliability"] is True


def test_stern_guard_tolerates_malformed_distributions():
    """Probe: the guard (now implemented in image_emotion.predictor) must not raise or 'apply' on broken input."""
    pytest.importorskip("cv2")
    from modules.video_emotion import _apply_stern_guard
    for broken in ({"angry": float("nan"), "neutral": .5}, {}, {"angry": "x"}):
        guarded, info = _apply_stern_guard(broken, NO_ANGER_CUES)
        assert info["applied"] is False


# ══════════════════════════════════════════════════════════════════════════════
# Audio: long clips, adaptive pauses, temporal arc, boundaries
# ══════════════════════════════════════════════════════════════════════════════
SR = 16000


def _burst(f0, seconds, vibrato=25.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    phase = 2 * np.pi * np.cumsum(f0 + vibrato * np.sin(2 * np.pi * 3 * t)) / SR
    return (0.3 * np.sin(phase) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _gap(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def _with_bed(speech, bed_db, seed=0):
    bed = np.random.default_rng(seed).normal(0, 1, speech.size).astype(np.float32)
    bed *= (10 ** (bed_db / 20)) * np.sqrt(np.mean(speech ** 2)) / np.sqrt(np.mean(bed ** 2))
    return speech + bed


def test_pause_ratio_survives_a_steady_background_bed():
    pytest.importorskip("librosa")
    from modules.audio_emotion.prosody import extract_utterance_prosody
    speech = np.concatenate([_burst(190, 2.0), _gap(.6), _burst(210, 2.5), _gap(.8), _burst(180, 2.0), _gap(.5), _burst(200, 2.2)])
    result = extract_utterance_prosody(_with_bed(speech, -14), SR)
    assert result is not None
    assert result["features"]["pause_method"] == "noise_floor_adaptive"
    assert result["features"]["pause_ratio_fixed_db"] < 0.02                # the old fixed-dB rule collapses to ~0
    assert 0.10 < result["features"]["pause_ratio"] < 0.25                  # true ratio is 1.9 s / 11.6 s = 0.164


def test_waveform_tone_pause_and_voiced_ratio_are_not_artefacts_of_a_background_bed():
    pytest.importorskip("librosa")
    from modules.audio_emotion.waveform_tone import extract_waveform_tone_features
    speech = np.concatenate([_burst(190, 3), _gap(.7), _burst(210, 3.5), _gap(.9), _burst(180, 3), _gap(.6), _burst(200, 3)])
    features = extract_waveform_tone_features(_with_bed(speech, -14), SR)
    assert features["pause_ratio_fixed_db"] < 0.02 and 0.08 < features["pause_ratio"] < 0.25
    assert features["voiced_ratio"] < 0.9                                    # not the 0.97 'everything is voiced' artefact
    assert features["pause_method"] == "noise_floor_adaptive"


def test_long_audio_with_pauses_and_an_emotion_shift_produces_a_temporal_arc():
    pytest.importorskip("librosa")
    from modules.audio_emotion.prosody import extract_temporal_prosody
    calm = np.concatenate([_burst(160, 6, 3), _gap(.3), _burst(165, 6, 3), _gap(.3), _burst(160, 6, 3), _gap(.3)])
    forceful = np.concatenate([_burst(230, 3, 60), _gap(1.2), _burst(250, 3, 70), _gap(1.0), _burst(240, 3, 65), _gap(1.4),
                               _burst(260, 3, 70), _gap(1.1)])
    clip = _with_bed(np.concatenate([calm, forceful]), -16, seed=1)
    result = extract_temporal_prosody(clip, SR)
    assert result is not None and len(result["windows"]) >= 4
    summary = result["summary"]
    assert summary is not None and summary["n_usable"] >= 4
    assert summary["pause_ratio_max"] - summary["pause_ratio_min"] > 0.05   # non-trivial, varying pause metrics
    assert summary["arousal_shift"] > 0                                      # later windows are more aroused than earlier ones
    last, first = result["windows"][-1], result["windows"][0]
    assert last["pitch_std_semitones"] > first["pitch_std_semitones"]


def test_adaptive_pause_helper_boundaries():
    from modules.audio_emotion.prosody import adaptive_pause_from_rms
    assert adaptive_pause_from_rms([], 256, SR)["ratio"] == 0.0
    assert adaptive_pause_from_rms(None, 256, SR)["ratio"] == 0.0
    assert adaptive_pause_from_rms([.1, .1, .1], 256, SR)["ratio"] == 0.0
    assert adaptive_pause_from_rms(np.zeros(500), 256, SR)["ratio"] == 1.0   # silence is all pause
    assert adaptive_pause_from_rms(np.full(500, .1), 256, SR)["ratio"] == 0.0  # steady tone: no pause
    assert adaptive_pause_from_rms([np.nan, np.inf] + [.1] * 50, 256, SR)["ratio"] >= 0.0


def test_empty_silent_short_and_nan_audio_degrade_safely():
    pytest.importorskip("librosa")
    from modules.audio_emotion.prosody import extract_temporal_prosody, extract_utterance_prosody
    from modules.audio_emotion.waveform_tone import extract_waveform_tone_features
    assert extract_utterance_prosody(np.array([], np.float32), SR) is None
    assert extract_utterance_prosody(np.zeros(SR * 3, np.float32), SR) is None
    assert extract_utterance_prosody(np.full(SR * 3, np.nan, np.float32), SR) is None
    silent_clip = extract_temporal_prosody(np.zeros(SR * 40, np.float32), SR)
    assert silent_clip is None or silent_clip["summary"] is None
    short = _burst(190, 3.0)
    assert extract_temporal_prosody(short, SR) is None                       # < 12 s: no temporal windows
    assert extract_waveform_tone_features(np.array([], np.float32), SR)["pause_ratio"] == 1.0
    assert extract_waveform_tone_features(np.zeros(SR * 2, np.float32), SR)["pause_ratio"] == 1.0
