"""
modules/audio_emotion/config.py — Configuration for the Speech Emotion Recognition module (v4, Urdu-aware).

v4 CHANGES
----------
* Language routing prefers per-language SER checkpoints. When a non-English checkpoint is unavailable,
  the public predictor falls back to cached English SER plus acoustic prosody instead of failing.
* Browser microphone formats (webm/opus, m4a, aac, mp4) are accepted; decoding falls back to ffmpeg.
* Quality gates judge the RAW recording for voiced-speech duration, voice fraction and SNR; accepted quiet mics are
  rescued by loudness normalisation instead of being skipped.
"""
import os
from ..fusion.calibration import bounded_temperature

# ── Urdu SER ──────────────────────────────────────────────────────────────────
# UNVERIFIED hub id (kept from your config). Always check its id2label with model_status()/debug.
AUDIO_EMOTION_MODEL_ID = os.environ.get("MINDCARE_AUDIO_EMOTION_MODEL", "muhammadsuleman1533/urdu-ser-model-v3")
URDU_SER_LOCAL_DIR = os.environ.get("MINDCARE_URDU_SER_DIR", "./models/audio/urdu_ser")      # train_urdu_ser.py output
# Fine-tuned MindCare 6-class Urdu SER (sad, anxious, angry, happy, neutral, surprise). Checked FIRST when present;
# absent / unusable -> the loaders fall back to the existing checkpoints. Absolute path anchored to the repository root.
URDU_SER_MINDCARE_DIR = os.environ.get(
    "MINDCARE_URDU_SER_MINDCARE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "models",
        "urdu_ser_mindcare",
    ),
)
DISABLE_MINDCARE_SER = os.environ.get("MINDCARE_DISABLE_MINDCARE_SER", "0") == "1"
# ── English SER (used ONLY when the audio is detected as English) ─────────────
ENGLISH_SER_LOCAL_DIR = os.environ.get("MINDCARE_ENGLISH_SER_DIR", "./models/audio")
ENGLISH_SER_HUB_ID = os.environ.get("MINDCARE_ENGLISH_SER_MODEL",
                                    "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition")
# Escape hatch for checkpoints whose config only says LABEL_0..: comma list in TRAINING order.
AUDIO_LABEL_ORDER_OVERRIDE = os.environ.get("MINDCARE_AUDIO_LABEL_ORDER")
ALLOW_MODEL_DOWNLOAD = os.environ.get("MINDCARE_AUDIO_ALLOW_DOWNLOAD", "0") == "1"
NEURAL_CHUNK_SEC = float(os.environ.get("MINDCARE_AUDIO_NEURAL_CHUNK_SEC", "10.0"))

# ── Language routing ──────────────────────────────────────────────────────────
SUPPORTED_SER_LANGUAGES = ("urdu", "english")
DEFAULT_LANGUAGE = os.environ.get("MINDCARE_AUDIO_DEFAULT_LANG", "urdu")      # used only if detection is impossible
LANGUAGE_OVERRIDE = os.environ.get("MINDCARE_AUDIO_LANGUAGE", "auto")         # auto | urdu | english
LANGUAGE_MIN_CONFIDENCE = float(os.environ.get("MINDCARE_AUDIO_LANG_MIN_CONF", "0.40"))

# ── Format / sample-rate contract ─────────────────────────────────────────────
TARGET_SAMPLE_RATE = 16000        # wav2vec2 / XLS-R / Whisper all expect 16 kHz mono float32
SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm", ".weba", ".mp4"}
MAX_AUDIO_SIZE_BYTES = int(os.environ.get("MINDCARE_MAX_AUDIO_BYTES", str(25 * 1024 * 1024)))
MAX_AUDIO_DURATION_SEC = float(os.environ.get("MINDCARE_MAX_AUDIO_SEC", "600"))
MIN_AUDIO_DURATION_SEC = float(os.environ.get("MINDCARE_MIN_AUDIO_SEC", "0.5"))

# ── Pre-processing for noisy microphones ──────────────────────────────────────
BANDPASS_ENABLED = os.environ.get("MINDCARE_AUDIO_BANDPASS", "1") == "1"
BANDPASS_LOW_HZ = float(os.environ.get("MINDCARE_AUDIO_BP_LOW", "80"))        # removes rumble / mic handling noise
BANDPASS_HIGH_HZ = float(os.environ.get("MINDCARE_AUDIO_BP_HIGH", "7600"))    # just under Nyquist (8 kHz) of 16 kHz
DENOISE_ENABLED = os.environ.get("MINDCARE_AUDIO_DENOISE", "1") == "1"        # needs `pip install noisereduce`
NORMALIZE_ENABLED = os.environ.get("MINDCARE_AUDIO_NORMALIZE", "1") == "1"
TARGET_RMS_DBFS = float(os.environ.get("MINDCARE_AUDIO_TARGET_DBFS", "-20.0"))
MAX_NORMALIZE_GAIN_DB = 30.0

# ── MFCC contract (used for fixed-shape features / debug; wav2vec2 itself consumes the RAW waveform) ──
N_MFCC, N_FFT, HOP_LENGTH, WIN_LENGTH, FMIN, FMAX = 40, 2048, 512, 2048, 20, 8000
FIXED_FEATURE_SECONDS = float(os.environ.get("MINDCARE_AUDIO_FIXED_SEC", "3.0"))

# ── Quality gate (judged on the RAW clip; normalisation rescues quiet mics) ───
LOW_ENERGY_RMS_THRESHOLD = float(os.environ.get("MINDCARE_LOW_ENERGY_RMS", "0.002"))   # about -54 dBFS = near silence
MAX_CLIPPING_RATIO = float(os.environ.get("MINDCARE_MAX_CLIPPING_RATIO", "0.05"))
WARN_CLIPPING_RATIO = float(os.environ.get("MINDCARE_WARN_CLIPPING_RATIO", "0.005"))
MIN_VOICED_SPEECH_SEC = float(os.environ.get("MINDCARE_AUDIO_MIN_VOICED_SEC", "0.25"))
MIN_VOICED_SPEECH_RATIO = float(os.environ.get("MINDCARE_AUDIO_MIN_VOICED_RATIO", "0.05"))
MIN_AUDIO_SNR_DB = float(os.environ.get("MINDCARE_AUDIO_MIN_SNR_DB", "3.0"))
ASR_MIN_CONFIDENCE = float(os.environ.get("MINDCARE_AUDIO_ASR_MIN_CONFIDENCE", "0.45"))

# ── Windowed analysis ─────────────────────────────────────────────────────────
AUDIO_WINDOW_SEC = float(os.environ.get("MINDCARE_AUDIO_WINDOW_SEC", "3.0"))
AUDIO_WINDOW_STRIDE_SEC = float(os.environ.get("MINDCARE_AUDIO_WINDOW_STRIDE_SEC", "1.5"))
AUDIO_MIN_WINDOW_SEC = float(os.environ.get("MINDCARE_AUDIO_MIN_WINDOW_SEC", "0.75"))
EMOTION_TEMPERATURE = bounded_temperature(os.environ.get("MINDCARE_AUDIO_TEMP", "1.0"))

DIAGNOSTIC_DISCLAIMER = (
    "This is an AI-observed VOCAL EMOTION indicator based on acoustic patterns, not a mental-health diagnosis. "
    "Speech emotion recognition has known accuracy limits across accents, languages, and recording conditions, "
    "and lower accuracy still when falling back to the handcrafted-feature heuristic. Do not use this output alone."
)
HF_CACHE_DIR = os.environ.get("MINDCARE_HF_CACHE", "./hf_cache")
