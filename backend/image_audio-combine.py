import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from modules.audio_emotion.semantic_fusion import SIX, fuse_semantic_acoustic, to_six
from modules.video_emotion import compute_av_similarity_if_valid

# ---------------------------------------------------------------------------
# 1. Configuration (Matches MindCare 6-Class Clinical Space & RTX 3060)
# ---------------------------------------------------------------------------
CLASSES_6 = ["sad", "anxious", "angry", "happy", "neutral", "surprise"]
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

LOCAL_URDU_SER_DIR = os.environ.get(
    "MINDCARE_URDU_SER_MINDCARE_DIR",
    os.fspath(ModelPaths().audio_urdu_hf_dir),
)
FALLBACK_SER_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_SER_CACHE: Dict[Tuple[str, str], Tuple[object, object]] = {}
_SER_CACHE_LOCK = threading.Lock()


def _normalize_label(raw: str) -> str:
    s = (raw or "").strip().lower()
    mapping = {
        "sad": "sad",
        "sadness": "sad",
        "anxious": "anxious",
        "fear": "anxious",
        "fearful": "anxious",
        "angry": "angry",
        "anger": "angry",
        "disgust": "angry",
        "happy": "happy",
        "happiness": "happy",
        "joy": "happy",
        "neutral": "neutral",
        "calm": "neutral",
        "surprise": "surprise",
        "surprised": "surprise",
    }
    return mapping.get(s, "neutral")


# ---------------------------------------------------------------------------
# 2. Video Channel Separation (Demux 16kHz Audio + Evenly Spaced Keyframes)
# ---------------------------------------------------------------------------
def separate_video_channels(
    video_path: str,
    num_keyframes: int = 8,
    target_sr: int = 16000,
) -> Tuple[Optional[np.ndarray], List[np.ndarray], float]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    duration_sec = round(total_frames / max(fps, 1.0), 2)

    keyframes_rgb: List[np.ndarray] = []
    if total_frames > 0:
        indices = np.linspace(
            0, max(0, total_frames - 1), num=min(num_keyframes, total_frames), dtype=int
        )
        for idx in sorted(set(indices.tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                keyframes_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    wave: Optional[np.ndarray] = None
    tmp_wav = tempfile.mktemp(suffix=".wav")
    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    video_path,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    tmp_wav,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if os.path.exists(tmp_wav) and os.path.getsize(tmp_wav) > 1000:
            wave, _ = sf.read(tmp_wav, dtype="float32")
        else:
            wave, _ = librosa.load(video_path, sr=target_sr, mono=True)
    except Exception as e:
        print(f"[WARN] Audio demux issue: {e}")
        wave = None
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    return wave, keyframes_rgb, duration_sec


# ---------------------------------------------------------------------------
# 3. Audio Channel Inference (urdu_ser_mindcare + Z-Score Norm + Prosody)
# ---------------------------------------------------------------------------
class UrduAudioEmotionEngine:
    def __init__(self, model_dir: str = LOCAL_URDU_SER_DIR):
        def has_hf_weights(path: str) -> bool:
            return is_nonempty_file(os.path.join(path, "config.json")) and (
                is_nonempty_file(os.path.join(path, "model.safetensors"))
                or is_nonempty_file(os.path.join(path, "pytorch_model.bin"))
            )

        if (
            not os.environ.get("MINDCARE_MODEL_ROOT")
            and "MINDCARE_URDU_SER_MINDCARE_DIR" not in os.environ
            and not has_hf_weights(model_dir)
            and model_dir == LOCAL_URDU_SER_DIR
        ):
            legacy_dir = os.fspath(ModelPaths().legacy_models / "urdu_ser_mindcare")
            if has_hf_weights(legacy_dir):
                model_dir = legacy_dir
        local_only = has_hf_weights(model_dir)
        src = model_dir if local_only else FALLBACK_SER_ID
        key = (os.path.abspath(src) if local_only else src, DEVICE)
        with _SER_CACHE_LOCK:
            cached = _SER_CACHE.get(key)
            if cached is None:
                print(f"[INFO] Loading SER model from: {src} on {DEVICE} (local_only={local_only})")
                extractor = AutoFeatureExtractor.from_pretrained(src, local_files_only=local_only)
                model = AutoModelForAudioClassification.from_pretrained(
                    src, local_files_only=local_only
                ).to(DEVICE)
                model.eval()
                cached = (extractor, model)
                _SER_CACHE[key] = cached
        self.extractor, self.model = cached

    @staticmethod
    def zscore_normalize(wave: np.ndarray, sr: int = 16000) -> np.ndarray:
        w = np.asarray(wave, dtype=np.float32).flatten()
        std = float(np.std(w))
        if std > 1e-5:
            w = np.clip((w - float(np.mean(w))) / (std + 1e-6), -4.0, 4.0) / 4.0
        return w

    @staticmethod
    def extract_prosody(wave: np.ndarray, sr: int = 16000) -> Dict[str, float]:
        rms = float(np.sqrt(np.mean(wave ** 2))) if wave.size else 0.0
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(wave))) if wave.size else 0.0
        from modules.audio_emotion.prosody import extract_utterance_prosody

        measured = extract_utterance_prosody(wave, sr=sr, max_sec=600.0)
        if measured:
            pause_ratio = float(measured["features"]["pause_ratio"])
        else:
            intervals = librosa.effects.split(wave, top_db=28)
            voiced_sec = sum((end - start) / sr for start, end in intervals)
            total_sec = max(0.1, len(wave) / sr)
            pause_ratio = float(np.clip(1.0 - (voiced_sec / total_sec), 0.0, 1.0))

        f0, _, _ = librosa.pyin(wave, fmin=75, fmax=420, sr=sr)
        valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        f0_mean = float(np.mean(valid_f0)) if valid_f0.size > 0 else 0.0
        pitch_std_st = (
            float(
                np.std(
                    12.0
                    * np.log2(np.maximum(valid_f0, 1e-3) / max(f0_mean, 1e-3))
                )
            )
            if valid_f0.size > 2
            else 0.0
        )
        return {
            "f0_mean_hz": round(f0_mean, 2),
            "pitch_std_semitones": round(pitch_std_st, 2),
            "pause_ratio": round(pause_ratio, 3),
            "rms_energy": round(rms, 4),
            "zero_crossing_rate": round(zcr, 4),
        }

    @torch.inference_mode()
    def predict(self, wave: np.ndarray, sr: int = 16000) -> Dict[str, object]:
        norm_w = self.zscore_normalize(wave, sr=sr)
        chunk_size = sr * 6
        chunks = [norm_w[i : i + chunk_size] for i in range(0, len(norm_w), chunk_size)]
        if not chunks:
            chunks = [norm_w]
        weighted_probs = np.zeros(len(CLASSES_6), dtype=np.float64)
        total_samples = 0
        for chunk in chunks:
            inputs = self.extractor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            weighted_probs += probs * len(chunk)
            total_samples += len(chunk)
        probs_tensor = weighted_probs / max(total_samples, 1)

        dist = {c: 0.0 for c in CLASSES_6}
        id2label = self.model.config.id2label or {}
        for idx, p in enumerate(probs_tensor):
            lbl = _normalize_label(str(id2label.get(idx, id2label.get(str(idx), "neutral"))))
            dist[lbl] += float(p)

        total = sum(dist.values()) or 1.0
        dist = {k: round(v / total, 4) for k, v in dist.items()}
        dom_label, dom_conf = max(dist.items(), key=lambda item: item[1])
        prosody = self.extract_prosody(wave, sr=sr)
        return {
            "dominant": dom_label,
            "confidence": dom_conf,
            "probabilities": dist,
            "prosody": prosody,
        }


# ---------------------------------------------------------------------------
# 4. Semantic Transcript + Semantic-First / Acoustic-Tiebreaker Blending
# ---------------------------------------------------------------------------
def semantic_first_audio_blend(
    acoustic_probs: Dict[str, float],
    text_probs: Optional[Dict[str, float]],
    transcript: str,
) -> Tuple[Dict[str, float], float, float]:
    acoustic = to_six(acoustic_probs)
    text = to_six(text_probs) if len((transcript or "").split()) >= 3 else None
    if acoustic is None and text is None and not transcript:
        return {}, 0.0, 0.0
    fusion = fuse_semantic_acoustic(
        acoustic,
        text=transcript,
        text_trace={"emotion_probabilities": text} if text else None,
    )
    if fusion is None:
        return {}, 0.0, 0.0
    weights = fusion["weights"]
    return fusion["probabilities"], weights["semantic"], weights["acoustic"]


# ---------------------------------------------------------------------------
# 5. Visual Keyframe Emotion Extraction
# ---------------------------------------------------------------------------
def evaluate_visual_keyframes(keyframes_rgb: List[np.ndarray]) -> Dict[str, object]:
    if not keyframes_rgb:
        return {
            "dominant": None,
            "confidence": 0.0,
            "probabilities": {},
            "frames_checked": 0,
            "diagnostics": [],
        }

    backend_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isdir(backend_dir) and backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    agg = {c: 0.0 for c in CLASSES_6}
    valid_frames = 0
    diagnostics = []
    try:
        from modules.image_emotion.predictor import predict_image_emotion
    except (ImportError, OSError) as exc:
        return {
            "dominant": None,
            "confidence": 0.0,
            "probabilities": {},
            "frames_checked": 0,
            "diagnostics": [f"Visual predictor unavailable: {exc}"],
        }

    for rgb in keyframes_rgb:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        try:
            res = predict_image_emotion(bgr)
        except Exception as exc:
            diagnostics.append(f"Visual prediction failed: {exc}")
            continue
        probs = res.get("probabilities") or {}
        if res.get("face_detected") and res.get("emotion") and probs:
            six_probs = to_six(probs)
            if six_probs is None:
                continue
            for label, value in six_probs.items():
                agg[label] += value
            valid_frames += 1
        elif "unavailable" in str(res.get("reason", "")).lower():
            diagnostics.append(str(res["reason"]))

    if valid_frames == 0:
        return {
            "dominant": None,
            "confidence": 0.0,
            "probabilities": {},
            "frames_checked": 0,
            "diagnostics": diagnostics,
        }

    dist = {c: round(agg[c] / valid_frames, 4) for c in CLASSES_6}
    dom_label, dom_conf = max(dist.items(), key=lambda item: item[1])
    return {
        "dominant": dom_label,
        "confidence": dom_conf,
        "probabilities": dist,
        "frames_checked": valid_frames,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# 6. Cross-Modal Audio-Visual Similarity & Masked Affect Detection
# ---------------------------------------------------------------------------
def compute_av_similarity(
    vision_probs: Dict[str, float],
    audio_probs: Dict[str, float],
) -> Dict[str, object]:
    from modules.video_emotion import compute_av_similarity as _compute_av_similarity

    return _compute_av_similarity(vision_probs, audio_probs)


# ---------------------------------------------------------------------------
# 7. End-to-End Video Runner (CLI Test on RTX 3060)
# ---------------------------------------------------------------------------
def run_video_pipeline(video_path: str) -> Dict[str, object]:
    wave, keyframes, duration_sec = separate_video_channels(video_path, num_keyframes=8)
    print(
        f"[INFO] Separated video ({duration_sec}s): {len(keyframes)} keyframes, "
        f"audio_samples={0 if wave is None else len(wave)}"
    )

    diagnostics = []
    audio_out = {"status": "unavailable", "probabilities": {}, "prosody": {}}
    if wave is not None and len(wave) > 1600:
        try:
            audio_out = UrduAudioEmotionEngine().predict(wave)
            audio_out["status"] = "success"
        except Exception as exc:
            diagnostics.append(f"Audio SER unavailable: {exc}")

    vision_out = evaluate_visual_keyframes(keyframes)
    diagnostics.extend(vision_out.get("diagnostics") or [])

    transcript = ""
    transcript_en_translation = ""
    text_probs = None
    if wave is not None and len(wave) > 1600:
        try:
            from modules.audio_emotion.urdu_asr import get_urdu_asr
            from inference import analyze_text

            asr = get_urdu_asr()
            original = asr.transcribe(wave)
            transcript = str(original.get("text") or "")
            translated = asr.translate_to_english(wave)
            transcript_en_translation = str(translated.get("text") or "")
            if not transcript and original.get("error"):
                diagnostics.append(f"Urdu ASR unavailable: {original['error']}")
            if not transcript_en_translation and translated.get("error"):
                diagnostics.append(f"English translation unavailable: {translated['error']}")
            semantic_text = transcript_en_translation or transcript
            if semantic_text:
                text_result = analyze_text(semantic_text)
                text_probs = to_six(text_result.get("probabilities"))
        except Exception as exc:
            diagnostics.append(f"ASR/text analysis unavailable: {exc}")

    semantic_text = transcript or transcript_en_translation
    semantic_fusion = fuse_semantic_acoustic(
        audio_out.get("probabilities") or {},
        text=semantic_text,
        text_trace={"emotion_probabilities": text_probs} if text_probs else None,
        prosody=audio_out.get("prosody_normalized"),
    )
    blended_audio_probs = (
        semantic_fusion.get("probabilities") if semantic_fusion else {}
    )
    fusion_weights = (semantic_fusion or {}).get("weights") or {"semantic": 0.0, "acoustic": 0.0}
    w_text = fusion_weights["semantic"]
    w_audio = fusion_weights["acoustic"]
    similarity = (
        compute_av_similarity_if_valid(vision_out, blended_audio_probs)
        if audio_out.get("status") == "success"
        else None
    )

    return {
        "video_duration_sec": duration_sec,
        "transcript": transcript,
        "transcript_en_translation": transcript_en_translation,
        "weights_applied": {"w_text": w_text, "w_audio": w_audio},
        "vision": vision_out,
        "audio_raw": audio_out,
        "audio_semantic_fusion": semantic_fusion,
        "audio_semantic_blended": blended_audio_probs,
        "audio_visual_similarity": similarity,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(r"Usage: .venv\Scripts\python.exe image_audio-combine.py <path_to_video.mp4>")
        sys.exit(1)

    result = run_video_pipeline(sys.argv[1])
    print(json.dumps(result, indent=2))