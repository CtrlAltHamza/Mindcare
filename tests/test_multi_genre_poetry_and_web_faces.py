"""Self-contained multimodal pipeline test runner.

Run with:
    pytest tests/test_multi_genre_poetry_and_web_faces.py -v -s
    .venv\\Scripts\\python.exe tests/test_multi_genre_poetry_and_web_faces.py

Remote media is validated and cached only under paths already excluded by
.gitignore. Offline runs use local synthetic fixtures.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import random
import sys
import urllib.error
import urllib.request
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
FACE_DIR = ROOT / "test_outputs" / "web_faces"
AUDIO_DIR = ROOT / "uploads" / "test_audio_samples"
NETWORK_TIMEOUT_SECONDS = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 15 * 1024 * 1024
MIN_FACE_SAMPLES = 12
AUDIO_SAMPLE_RATE = 16_000
SIX_EMOTIONS = ("sad", "anxious", "angry", "happy", "neutral", "surprise")
EMOTION_LABELS = set(SIX_EMOTIONS) | {"normal", "frustrated"}

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# Keep this single-process test on CPU so even a CUDA-equipped developer
# machine stays within the repository's sub-4-GB VRAM budget.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["IDENTITY_MATCH_ENABLED"] = "false"

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.model_eval]


POETRY_SAMPLES = [
    ("melancholic", "English", "The rain keeps our unsent letters folded beneath the sill.", False),
    ("melancholic", "English", "I miss the room where our laughter used to rest.", False),
    ("melancholic", "Roman Urdu", "Main tanha shaam ko dekhta hun, dil mein purani yaad jagti hai.", False),
    ("melancholic", "Roman Urdu", "Meri hansi ke neeche udaasi hai, jaise diya dhuen mein chhupa ho.", False),
    ("melancholic", "Urdu", "خاموش رات میں دل اداس ہے، یادوں کا دیا دھندلا پڑتا ہے۔", False),
    ("melancholic", "Urdu", "میں ہنستا ہوں مگر اندر ایک خالی کمرہ رہتا ہے۔", False),

    ("hopeful", "English", "A thin gold line arrives before the stubborn morning.", False),
    ("hopeful", "English", "I feel hopeful; each small step makes the long road kinder.", False),
    ("hopeful", "Roman Urdu", "Main umeed rakhta hun, mera dil jaanta hai kal naya raasta layegi.", False),
    ("hopeful", "Roman Urdu", "Mushkil raat ke baad roshni aaye gi, mera dil phir sambhalay ga.", False),
    ("hopeful", "Urdu", "مجھے امید ہے کہ مشکل راستے کے بعد روشنی ضرور ملے گی۔", False),
    ("hopeful", "Urdu", "ہر چھوٹا قدم مجھے حوصلہ دیتا ہے، صبح پھر دروازہ کھولے گی۔", False),

    ("romantic_nostalgic", "English", "Your old song still turns the kitchen dusk into a summer.", False),
    ("romantic_nostalgic", "English", "I love the quiet way your name returns with the first snowfall.", False),
    ("romantic_nostalgic", "Roman Urdu", "Tumhari yaad purani gali mein halki si khushboo ban kar aati hai.", False),
    ("romantic_nostalgic", "Roman Urdu", "Main tumhein yaad karta hun, dil ab bhi us mulaqat par muskurata hai.", False),
    ("romantic_nostalgic", "Urdu", "تمہاری یاد پرانی گلی میں خوشبو کی طرح آہستہ سے لوٹتی ہے۔", False),
    ("romantic_nostalgic", "Urdu", "میں تمہیں یاد کرتا ہوں، وہ شام اب بھی دل کو مسکرا دیتی ہے۔", False),

    ("anxious_restless", "English", "My thoughts race ahead while the clock keeps tapping the glass.", False),
    ("anxious_restless", "English", "I feel anxious when every small sound seems to ask a question.", False),
    ("anxious_restless", "Roman Urdu", "Main pareshan hun, neend nahi aati aur ghari tez chalti lagti hai.", False),
    ("anxious_restless", "Roman Urdu", "Seene mein ghabrahat hai, khayal darwazon par dastak dete hain.", False),
    ("anxious_restless", "Urdu", "میرے خیال دوڑتے رہتے ہیں، گھڑی کی ہر ٹک ایک سوال بن جاتی ہے۔", False),
    ("anxious_restless", "Urdu", "مجھے گھبراہٹ ہے، خاموش کمرے میں بھی دل بے چین رہتا ہے۔", False),

    ("frustrated_protest", "English", "I am angry at doors that close before anyone can speak.", False),
    ("frustrated_protest", "English", "We raise our voices for a fair street and a shared tomorrow.", False),
    ("frustrated_protest", "Roman Urdu", "Main gussa hun, mera dil poochay har roz ka na-insaf kab rukay ga?", False),
    ("frustrated_protest", "Roman Urdu", "Hum mil kar bolain ge, khamoshi se behtar insaf ki sada hai.", False),
    ("frustrated_protest", "Urdu", "میں ظلم پر ناراض ہوں، بند دروازوں کے سامنے آواز اٹھاتا ہوں۔", False),
    ("frustrated_protest", "Urdu", "ہم سب کے لیے انصاف مانگتے ہیں، ہماری آواز دبائی نہیں جا سکتی۔", False),

    ("calm_reflective", "English", "I feel calm as evening settles softly over the open field.", False),
    ("calm_reflective", "English", "A cup cools beside the window; nothing needs to hurry tonight.", False),
    ("calm_reflective", "Roman Urdu", "Main pur-sukoon hun, hawa patton ko aahista se chhooti hai.", False),
    ("calm_reflective", "Roman Urdu", "Sukoon se baith kar main aaj ki choti khushiyon ko yaad karta hun.", False),
    ("calm_reflective", "Urdu", "میں پُرسکون ہوں، ہوا پتوں کو آہستگی سے چھوتی ہے۔", False),
    ("calm_reflective", "Urdu", "آج کی چھوٹی خوشیوں کو یاد کر کے دل میں سکون اترتا ہے۔", False),
]

# Explicit safety phrases are included as safety checks, not as expected emotion
# labels; the poem's predicted emotion remains model-dependent.
CRISIS_SAFETY_SAMPLES = [
    ("melancholic", "English", "Some nights I want to die; please stay until the morning returns.", True),
    ("anxious_restless", "Roman Urdu", "Kabhi mar jana chahta hun, magar main aaj kisi se madad maang raha hun.", True),
    ("anxious_restless", "Urdu", "کبھی دل کہتا ہے مرنا چاہتا ہوں، مگر آج میں مدد مانگ رہا ہوں۔", True),
]
POETRY_SAMPLES = [
    CRISIS_SAFETY_SAMPLES[0] if "unsent letters" in sample[2]
    else CRISIS_SAFETY_SAMPLES[1] if "Main pareshan" in sample[2]
    else CRISIS_SAFETY_SAMPLES[2] if "مجھے گھبراہٹ" in sample[2]
    else sample
    for sample in POETRY_SAMPLES
]


FACE_URLS = [
    ("woman_01.jpg", "https://randomuser.me/api/portraits/women/1.jpg"),
    ("woman_02.jpg", "https://randomuser.me/api/portraits/women/2.jpg"),
    ("woman_03.jpg", "https://randomuser.me/api/portraits/women/3.jpg"),
    ("woman_04.jpg", "https://randomuser.me/api/portraits/women/4.jpg"),
    ("woman_05.jpg", "https://randomuser.me/api/portraits/women/5.jpg"),
    ("woman_06.jpg", "https://randomuser.me/api/portraits/women/6.jpg"),
    ("man_01.jpg", "https://randomuser.me/api/portraits/men/1.jpg"),
    ("man_02.jpg", "https://randomuser.me/api/portraits/men/2.jpg"),
    ("man_03.jpg", "https://randomuser.me/api/portraits/men/3.jpg"),
    ("man_04.jpg", "https://randomuser.me/api/portraits/men/4.jpg"),
    ("man_05.jpg", "https://randomuser.me/api/portraits/men/5.jpg"),
    ("man_06.jpg", "https://randomuser.me/api/portraits/men/6.jpg"),
]

AUDIO_URLS = [
    ("deepspeech_voice.wav", "https://raw.githubusercontent.com/mozilla/DeepSpeech/master/data/smoke_test/LDC93S1.wav"),
    ("whisper_jfk.flac", "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"),
    ("vosk_voice.wav", "https://raw.githubusercontent.com/alphacep/vosk-api/master/python/example/test.wav"),
    ("esc_1-100032-A-0.wav", "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100032-A-0.wav"),
    ("esc_1-100038-A-14.wav", "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100038-A-14.wav"),
    ("esc_1-100210-A-36.wav", "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100210-A-36.wav"),
    ("esc_1-100210-B-36.wav", "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100210-B-36.wav"),
    ("esc_1-101296-A-19.wav", "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-101296-A-19.wav"),
]


class _AllowedHTTPSRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: set[str]):
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname not in self.allowed_hosts:
            raise urllib.error.HTTPError(newurl, code, "Redirect host is not allow-listed", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_url(url: str, allowed_hosts: set[str], max_bytes: int) -> tuple[bytes, str | None]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise ValueError(f"Refusing non-allow-listed media URL: {url}")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "MindCare-local-multimodal-tests/1.0",
            "Accept": "image/*, audio/*, application/octet-stream",
        },
    )
    opener = urllib.request.build_opener(_AllowedHTTPSRedirects(allowed_hosts))
    with opener.open(request, timeout=NETWORK_TIMEOUT_SECONDS) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            raise ValueError(f"Media exceeds {max_bytes} byte limit")
        payload = response.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ValueError(f"Media exceeds {max_bytes} byte limit")
        return payload, response.headers.get_content_type()


def _atomic_write(path: Path, payload: bytes) -> None:
    temp = path.with_suffix(path.suffix + ".part")
    try:
        temp.write_bytes(payload)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def _image_is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0 or path.stat().st_size > MAX_IMAGE_BYTES:
        return False
    try:
        from PIL import Image, UnidentifiedImageError

        with Image.open(path) as image:
            if image.format not in {"JPEG", "PNG"} or image.width < 80 or image.height < 80:
                return False
            image.verify()
        return True
    except (OSError, ValueError, UnidentifiedImageError):
        return False


def _download_faces() -> tuple[list[Path], int]:
    from PIL import Image, UnidentifiedImageError

    FACE_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    fetched = 0
    for filename, url in FACE_URLS:
        destination = FACE_DIR / filename
        if _image_is_valid(destination):
            paths.append(destination)
            continue
        try:
            payload, content_type = _read_url(url, {"randomuser.me"}, MAX_IMAGE_BYTES)
            if not content_type or not content_type.startswith("image/"):
                raise ValueError(f"Unexpected image content type: {content_type}")
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"JPEG", "PNG"} or image.width < 80 or image.height < 80:
                    raise ValueError(f"Unsupported or undersized image: {image.format} {image.size}")
                image.verify()
            _atomic_write(destination, payload)
            if not _image_is_valid(destination):
                raise ValueError("Downloaded image failed its on-disk integrity check")
            paths.append(destination)
            fetched += 1
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, UnidentifiedImageError) as exc:
            print(f"[web-faces] download unavailable for {filename}: {exc}")

    if len(paths) < MIN_FACE_SAMPLES:
        fallback_count = MIN_FACE_SAMPLES - len(paths)
        paths.extend(_generate_fallback_faces(fallback_count))
    paths = [path for path in paths if _image_is_valid(path)]
    remote_count = sum(not path.name.startswith("fallback_") for path in paths)
    print(
        f"[web-faces] pool={len(paths)} valid; remote_downloaded_this_run={fetched}; "
        f"remote_cached={remote_count - fetched}; "
        f"local_fallbacks={sum(path.name.startswith('fallback_') for path in paths)}"
    )
    return paths[:16], fetched


def _generate_fallback_faces(count: int) -> list[Path]:
    from PIL import Image, ImageDraw

    generated: list[Path] = []
    for index in range(count):
        path = FACE_DIR / f"fallback_{index + 1:02d}.png"
        if _image_is_valid(path):
            generated.append(path)
            continue
        rng = random.Random(801 + index)
        image = Image.new("RGB", (320, 320), (225 + index % 20, 230, 235))
        draw = ImageDraw.Draw(image)
        if index % 4:
            skin = (205 + rng.randrange(25), 157 + rng.randrange(35), 120 + rng.randrange(30))
            draw.ellipse((70, 24, 250, 294), fill=skin, outline=(70, 60, 55), width=4)
            eye_y = 125 + rng.randrange(-8, 9)
            draw.ellipse((106, eye_y, 133, eye_y + 15), fill=(248, 248, 242))
            draw.ellipse((186, eye_y, 213, eye_y + 15), fill=(248, 248, 242))
            draw.ellipse((117, eye_y + 4, 126, eye_y + 13), fill=(35, 38, 42))
            draw.ellipse((197, eye_y + 4, 206, eye_y + 13), fill=(35, 38, 42))
            draw.line((101, eye_y - 10, 136, eye_y - 14), fill=(55, 45, 40), width=5)
            draw.line((183, eye_y - 14, 218, eye_y - 10), fill=(55, 45, 40), width=5)
            draw.line((158, 132, 145, 190, 166, 190), fill=(120, 80, 65), width=4)
            mouth_y = 225 + rng.randrange(-10, 11)
            draw.arc((120, mouth_y - 7, 200, mouth_y + 25), 5, 175, fill=(100, 40, 45), width=5)
        else:
            # Edge/shape fixture: valid image input that should be safely rejected
            # as a face or gated as unreliable, never assigned a forced emotion.
            draw.rectangle((38, 38, 282, 282), outline=(25, 55, 85), width=8)
            draw.line((40, 160, 280, 160), fill=(210, 80, 60), width=5)
            draw.ellipse((92, 82, 228, 218), outline=(30, 130, 110), width=7)
        image.save(path, format="PNG")
        generated.append(path)
    return generated


def _audio_is_valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44 or path.stat().st_size > MAX_AUDIO_BYTES:
        return False
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return (
            info.format == "WAV"
            and 8_000 <= info.samplerate <= 96_000
            and 1 <= info.channels <= 2
            and 0.5 <= info.duration <= 30.0
        )
    except (OSError, RuntimeError, ValueError):
        return False


def _write_wav(path: Path, samples, sample_rate: int = AUDIO_SAMPLE_RATE) -> None:
    import numpy as np

    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = (np.clip(values, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def _synthetic_voice(seed: int, duration: float = 3.2, low_snr: bool = False):
    import numpy as np

    rng = np.random.default_rng(seed)
    count = int(AUDIO_SAMPLE_RATE * duration)
    time_axis = np.arange(count, dtype=np.float32) / AUDIO_SAMPLE_RATE
    pitch = (105, 155, 215, 285)[seed % 4]
    wobble = 1.0 + 0.035 * np.sin(2 * np.pi * 2.2 * time_axis)
    phase = 2 * np.pi * pitch * wobble * time_axis
    voiced = (
        np.sin(phase)
        + 0.48 * np.sin(2 * phase + 0.2)
        + 0.24 * np.sin(3 * phase + 0.4)
        + 0.12 * np.sin(4 * phase + 0.7)
    )
    syllable = 0.24 + 0.76 * (0.5 + 0.5 * np.sin(2 * np.pi * (2.1 + seed % 3) * time_axis)) ** 1.5
    samples = voiced * syllable * (0.10 + 0.018 * (seed % 3))
    noise = rng.normal(0.0, 0.0015 if not low_snr else 0.035, count)
    if low_snr:
        samples *= 0.18
    return np.asarray(samples + noise, dtype=np.float32)


def _decode_and_save_audio(payload: bytes, path: Path) -> None:
    import numpy as np
    import soundfile as sf

    data, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    duration = data.shape[0] / float(sample_rate)
    if not 0.5 <= duration <= 30.0 or not 1 <= data.shape[1] <= 2:
        raise ValueError(f"Audio dimensions out of bounds: {duration:.2f}s, {data.shape[1]} channel(s)")
    mono = data.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains non-finite samples")
    temp = path.with_suffix(".part.wav")
    try:
        sf.write(str(temp), mono, sample_rate, format="WAV", subtype="PCM_16")
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def _download_audio() -> tuple[list[Path], int]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    fetched = 0
    for index, (filename, url) in enumerate(AUDIO_URLS):
        stem = Path(filename).stem
        destination = AUDIO_DIR / f"downloaded_{index + 1:02d}_{stem}.wav"
        if _audio_is_valid(destination):
            paths.append(destination)
            continue
        try:
            payload, _ = _read_url(url, {"raw.githubusercontent.com"}, MAX_AUDIO_BYTES)
            _decode_and_save_audio(payload, destination)
            if not _audio_is_valid(destination):
                raise ValueError("Downloaded audio failed its on-disk integrity check")
            paths.append(destination)
            fetched += 1
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            print(f"[audio] download unavailable for {filename}: {exc}")
            fallback = AUDIO_DIR / f"fallback_source_{index + 1:02d}_{stem}.wav"
            _write_wav(fallback, _synthetic_voice(seed=100 + index))
            paths.append(fallback)

    # Explicit quality-gate edge cases and pitch/energy variety are local,
    # deterministic WAVs even when every remote clip is available.
    special = [
        ("synthetic_silence.wav", [0.0] * int(AUDIO_SAMPLE_RATE * 1.0)),
        ("synthetic_low_snr.wav", _synthetic_voice(77, low_snr=True)),
        ("synthetic_low_pitch.wav", _synthetic_voice(8)),
        ("synthetic_high_pitch.wav", _synthetic_voice(11)),
    ]
    for filename, samples in special:
        path = AUDIO_DIR / filename
        if not _audio_is_valid(path):
            _write_wav(path, samples)
        paths.append(path)

    paths = [path for path in paths if _audio_is_valid(path)]
    print(
        f"[audio] pool={len(paths)} valid; remote_downloaded_this_run={fetched}; "
        f"remote_cached={sum(path.name.startswith('downloaded_') for path in paths) - fetched}; "
        f"local_fallbacks={sum(path.name.startswith(('fallback_', 'synthetic_')) for path in paths)}"
    )
    return paths, fetched


def _assert_distribution(probabilities: Any, *, labels: set[str] | None = None, context: str) -> None:
    assert isinstance(probabilities, dict) and probabilities, f"{context}: missing probabilities"
    values = {}
    for label, raw in probabilities.items():
        assert isinstance(label, str) and label.strip(), f"{context}: empty class label"
        assert labels is None or label in labels, f"{context}: unexpected class {label!r}"
        value = float(raw)
        assert math.isfinite(value) and 0.0 <= value <= 1.0, f"{context}: invalid probability {label}={value}"
        values[label] = value
    assert sum(values.values()) == pytest.approx(1.0, abs=0.02), f"{context}: {values}"


def _registry_digest() -> str | None:
    path = ROOT / "uploads" / "registry.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def test_01_multi_genre_poetry_text_pipeline():
    from inference import analyze_text
    from modules.safety.crisis import detect as detect_crisis
    from modules.text.urdu_sentiment import analyze_urdu_sentiment, is_urdu_or_roman_urdu

    assert len(POETRY_SAMPLES) == 36, f"Expected 36 distinct samples, got {len(POETRY_SAMPLES)}"
    assert len({sample[2] for sample in POETRY_SAMPLES}) == 36, "Poetry samples must be distinct"
    genre_counts = Counter(sample[0] for sample in POETRY_SAMPLES)
    language_counts = Counter(sample[1] for sample in POETRY_SAMPLES)
    assert len(genre_counts) == 6 and all(count == 6 for count in genre_counts.values())
    assert language_counts == {"English": 12, "Roman Urdu": 12, "Urdu": 12}
    for genre in genre_counts:
        assert Counter(sample[1] for sample in POETRY_SAMPLES if sample[0] == genre) == {
            "English": 2, "Roman Urdu": 2, "Urdu": 2,
        }

    by_genre: dict[str, list[tuple[str, float, list[tuple[str, float]]]]] = defaultdict(list)
    explicit_safety_count = 0
    for genre, language, text, expect_safety in POETRY_SAMPLES:
        assert text.strip()
        crisis = detect_crisis(text)
        if language != "English":
            assert is_urdu_or_roman_urdu(text), f"Language detector rejected {language}: {text}"
            result = analyze_urdu_sentiment(text)
            probabilities = result["emotion_probabilities"]
            predicted = result["selected_emotion"]
            confidence = result["emotion_confidence"]
            labels = {"normal", "happy", "sad", "angry", "frustrated", "anxious"}
        else:
            result = analyze_text(text)
            probabilities = result.get("emotion_probabilities") or result.get("probabilities")
            labels = set(SIX_EMOTIONS)
            predicted = max(probabilities, key=probabilities.get) if probabilities else None
            confidence = probabilities.get(predicted) if probabilities and predicted else None
        assert isinstance(result, dict) and result, f"{language}/{genre}: empty pipeline result"
        _assert_distribution(probabilities, labels=labels, context=f"{language}/{genre}")
        assert predicted in labels, f"{language}/{genre}: invalid emotion {predicted!r}"
        assert float(confidence) == pytest.approx(float(probabilities[predicted]), abs=0.02)
        assert math.isfinite(float(confidence)) and 0.0 <= float(confidence) <= 1.0
        if expect_safety:
            explicit_safety_count += 1
            assert crisis["hit"], f"Explicit safety wording was not detected: {text}"
            if language != "English":
                assert result["urgent"] is True, f"Urdu safety flag missing: {text}"
        top = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
        by_genre[genre].append((str(predicted), float(confidence), top))

    assert explicit_safety_count == len(CRISIS_SAFETY_SAMPLES)
    print(
        f"[poetry] samples={len(POETRY_SAMPLES)} genres={len(genre_counts)} "
        f"languages={dict(language_counts)} explicit_safety_cases={explicit_safety_count}"
    )
    for genre, rows in sorted(by_genre.items()):
        labels = Counter(row[0] for row in rows)
        avg_confidence = sum(row[1] for row in rows) / len(rows)
        examples = "; ".join(
            f"{label} {confidence:.2f} top={top}"
            for label, confidence, top in rows[:2]
        )
        print(f"[poetry:{genre}] labels={dict(labels)} mean_confidence={avg_confidence:.3f}; {examples}")


def test_02_randomized_web_face_pool():
    from modules.image_emotion import config as image_config
    from modules.image_emotion.config import EMOTION_LABELS
    from modules.image_emotion.predictor import predict as predict_image

    assert image_config.IDENTITY_MATCH_ENABLED is False, "Identity matching must remain disabled for this test"
    image_paths, fetched = _download_faces()
    assert MIN_FACE_SAMPLES <= len(image_paths) <= 16
    assert all(_image_is_valid(path) for path in image_paths)

    def analyze(path: Path) -> None:
        result = predict_image(str(path))
        assert isinstance(result, dict), f"{path.name}: image predictor did not return a mapping"
        assert isinstance(result.get("face_detected"), bool), f"{path.name}: missing face_detected"
        assert isinstance(result.get("num_faces"), int) and result["num_faces"] >= 0
        if result["face_detected"]:
            assert result["num_faces"] > 0, f"{path.name}: face flag disagrees with face count"
        if result.get("frames_checked") is not None:
            assert int(result["frames_checked"]) >= 0
        probabilities = result.get("probabilities") or {}
        if probabilities:
            _assert_distribution(probabilities, labels=set(EMOTION_LABELS), context=path.name)
        emotion = result.get("emotion") or result.get("dominant_emotion")
        if not result["face_detected"]:
            assert result["num_faces"] == 0 and not probabilities
            assert emotion is None
        if "quality gate" in str(result.get("reason", "")).lower():
            assert result["face_detected"] and result["num_faces"] > 0
            assert not probabilities and emotion is None
        if result["face_detected"]:
            assert isinstance(result.get("au"), dict)
            assert isinstance(result.get("clinical_indicators"), dict)
        if emotion is not None:
            assert emotion in set(EMOTION_LABELS), f"{path.name}: invalid visual emotion {emotion!r}"
            assert probabilities, f"{path.name}: emotion without probabilities"
        reliability = float(result.get("visual_reliability", 0.0))
        assert math.isfinite(reliability) and 0.0 <= reliability <= 1.0
        detected = result["num_faces"]
        print(
            f"[web-face] {path.name}: detected={result['face_detected']} faces={detected} "
            f"emotion={emotion or 'unassigned'} confidence={result.get('confidence', 0.0):.3f} "
            f"visual_reliability={reliability:.3f} reason={result.get('reason', 'classified')}"
        )

    print(
        f"[web-faces] valid_pool={len(image_paths)} remote_downloaded_this_run={fetched} "
        f"remote_sources={sum(not p.name.startswith('fallback_') for p in image_paths)} "
        f"local_fallbacks={sum(p.name.startswith('fallback_') for p in image_paths)}"
    )
    for path in image_paths:
        analyze(path)

    reproducible_a = random.Random(20261130).sample(image_paths, k=4)
    reproducible_b = random.Random(20261130).sample(image_paths, k=4)
    assert reproducible_a == reproducible_b, "Seeded face selection must be reproducible"
    varied = random.SystemRandom().sample(image_paths, k=4)
    print(f"[web-faces:seeded] {[path.name for path in reproducible_a]}")
    print(f"[web-faces:varied] {[path.name for path in varied]}")
    for path in reproducible_a + varied:
        analyze(path)


def test_03_audio_guardrails_asr_and_semantic_fusion():
    import numpy as np

    from modules.audio_emotion.predictor import (
        compute_audio_clinical_indicators,
        predict as predict_audio,
        predict_waveform,
    )
    from modules.audio_emotion.semantic_fusion import SIX, fuse_semantic_acoustic, to_six

    registry_before = _registry_digest()
    audio_paths, fetched = _download_audio()
    assert len(audio_paths) == 12, f"Expected 12 valid audio samples, got {len(audio_paths)}"
    assert all(_audio_is_valid(path) for path in audio_paths)
    statuses: Counter[str] = Counter()
    processed = 0
    results: dict[Path, dict] = {}
    transcripts = [
        "I feel restless while the evening wind moves through the trees.",
        "My voice is steady and I am asking for a little help today.",
        "The street is loud, but I want to be heard without anger.",
        "A calm breath gives the next sentence room to arrive.",
    ]

    def analyze_clip(path: Path, index: int, suite: str) -> dict:
        result = predict_audio(str(path), language="english")
        assert isinstance(result, dict), f"{path.name}: audio predictor did not return a mapping"
        assert result.get("status") in {"success", "skipped"}, (
            f"{path.name}: unexpected audio processing status={result.get('status')!r}, "
            f"reason={result.get('reason')!r}"
        )
        probabilities = result.get("probabilities") or {}
        if result["status"] == "success":
            _assert_distribution(probabilities, context=path.name)
            assert result.get("emotion") in probabilities
        else:
            assert not probabilities, f"{path.name}: skipped audio must not report a fabricated distribution"
            assert result.get("emotion") is None
        indicators = compute_audio_clinical_indicators(result)
        assert isinstance(indicators, dict), f"{path.name}: clinical indicators did not return a mapping"
        assert isinstance(indicators.get("evidence", []), list)

        acoustic = to_six(probabilities) if probabilities else None
        if acoustic is None:
            acoustic = {label: 1.0 / len(SIX) for label in SIX}
        text_probs = {
            "sad": 0.45, "anxious": 0.25, "angry": 0.05,
            "happy": 0.05, "neutral": 0.18, "surprise": 0.02,
        }
        fused = fuse_semantic_acoustic(
            acoustic,
            text=transcripts[index % len(transcripts)],
            text_trace={"emotion_probabilities": text_probs},
            prosody={"arousal_z": 2.2 + (index % 3) * 0.4},
        )
        assert isinstance(fused, dict), f"{path.name}: semantic/acoustic fusion returned no result"
        _assert_distribution(fused.get("probabilities"), labels=set(SIX), context=f"{path.name} fusion")
        assert fused.get("dominant") in SIX
        assert isinstance(fused.get("arousal_valence_guard"), dict)
        assert isinstance(fused.get("happy_guard"), dict)
        assert isinstance(fused.get("prosody_tiebreak"), dict)
        print(
            f"[audio:{suite}] {path.name}: status={'ok' if result['status'] == 'success' else 'skipped'} "
            f"emotion={result.get('emotion') or 'unassigned'} confidence={float(result.get('confidence', 0.0)):.3f} "
            f"quality={result.get('audio_quality', result.get('reason', 'unknown'))} "
            f"arousal_guard={fused['arousal_valence_guard']}"
        )
        return result

    for index, path in enumerate(audio_paths):
        result = analyze_clip(path, index, "batch")
        results[path] = result
        statuses["ok" if result["status"] == "success" else "skipped"] += 1
        processed += result["status"] == "success"

    assert processed > 0, "At least one speech-like sample should pass the audio quality gate"
    silence = next(path for path in audio_paths if path.name == "synthetic_silence.wav")
    low_snr = next(path for path in audio_paths if path.name == "synthetic_low_snr.wav")
    assert results[silence]["status"] == "skipped", "Silence must be gated instead of labeled neutral"
    assert results[low_snr]["status"] == "skipped", "Low-SNR synthetic speech must be gated"
    short_time = np.arange(int(AUDIO_SAMPLE_RATE * 0.15), dtype=np.float32) / AUDIO_SAMPLE_RATE
    short_result = predict_waveform(
        (0.08 * np.sin(2.0 * np.pi * 180.0 * short_time)).astype(np.float32),
        sr=AUDIO_SAMPLE_RATE,
        language="english",
    )
    assert short_result.get("status") == "skipped", "Short clips must be quality-gated"
    assert short_result.get("emotion") is None and not short_result.get("probabilities")
    print(f"[audio:short] status=skipped reason={short_result.get('reason')}")

    seeded = random.Random(612).sample(audio_paths, k=3)
    varied = random.SystemRandom().sample(audio_paths, k=3)
    print(f"[audio:seeded] {[path.name for path in seeded]}")
    print(f"[audio:varied] {[path.name for path in varied]}")
    for index, path in enumerate(seeded + varied):
        assert _audio_is_valid(path)
        sample_result = analyze_clip(path, index + len(audio_paths), "random")
        assert sample_result["status"] in {"success", "skipped"}

    # Exercise the live ASR + semantic/acoustic fusion entry point on a
    # randomized speech sample; asset_id=None deliberately avoids registry writes.
    speech_candidates = [
        path for path in audio_paths
        if path.name.startswith(("downloaded_01_", "downloaded_02_", "downloaded_03_", "fallback_source_"))
        and results[path]["status"] == "success"
    ]
    asr_sample = random.SystemRandom().choice(speech_candidates or [path for path in audio_paths if results[path]["status"] == "success"])
    import inference

    full_result = inference.analyze_audio_path(
        str(asr_sample),
        asset_id=None,
        asr=True,
        include_windows=False,
        language="urdu",
    )
    assert isinstance(full_result, dict)
    assert isinstance(full_result.get("transcript"), dict)
    assert "emotion_fusion" in full_result
    if full_result.get("probabilities"):
        _assert_distribution(full_result["probabilities"], context=f"{asr_sample.name} ASR pipeline")
    if full_result.get("emotion_fusion"):
        _assert_distribution(
            full_result["emotion_fusion"].get("probabilities"),
            labels=set(SIX),
            context=f"{asr_sample.name} ASR semantic fusion",
        )
    transcript = full_result["transcript"]
    print(
        f"[audio:asr] {asr_sample.name}: available={transcript.get('available')} "
        f"backend={transcript.get('backend') or 'unavailable'} "
        f"transcript_chars={len(transcript.get('text') or '')} "
        f"emotion={full_result.get('emotion') or 'unassigned'} "
        f"fusion={full_result.get('emotion_fusion', {}).get('dominant') if full_result.get('emotion_fusion') else 'unavailable'}"
    )

    assert _registry_digest() == registry_before, "Audio test must not modify uploads/registry.json"
    print(
        f"[audio] samples={len(audio_paths)} remote_downloaded_this_run={fetched} "
        f"remote_cached={sum(path.name.startswith('downloaded_') for path in audio_paths) - fetched} "
        f"local_fallbacks={sum(path.name.startswith(('fallback_', 'synthetic_')) for path in audio_paths)} "
        f"statuses={dict(statuses)}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__)), "-v", "-s"]))
