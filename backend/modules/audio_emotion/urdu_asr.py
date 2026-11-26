"""
modules/audio_emotion/urdu_asr.py — Urdu speech recognition engine (replaces the "tiny" Whisper in urdu.py).

WHY URDU SPEECH WAS "NOT RECOGNISED"
------------------------------------
1. urdu.py created the engine with WhisperEngine(size="tiny"). Whisper-tiny/base are unusable for Urdu (very high word
   error rate, frequent hallucination). Default here is "medium" (use "large-v3" on a GPU).
2. Raw, un-normalised microphone audio (quiet, low-frequency rumble) went straight into the decoder.
   Here: 16 kHz mono -> band-pass 80-7600 Hz -> loudness normalise. Spectral-gating denoise is NOT applied by default,
   because it creates artefacts that hurt Whisper; it is used only as a retry when the first pass is poor.
3. VAD thresholds that drop soft speech, and no retry. Here: pass 1 (VAD on, sensitive threshold) -> pass 2 without
   VAD (if empty) -> pass 3 on denoised audio (if confidence is poor); the best-scoring pass wins.
4. Output was raw Whisper text. Here: Urdu orthography normalisation + punctuation repair + repetition-loop removal,
   and an OPTIONAL LLM grammar pass (off by default — see privacy note in postprocess_urdu_text).

Interface is compatible with urdu.WhisperEngine: available(), transcribe(waveform, sr) -> dict with the same keys,
so `urdu.enrich_audio_result()` keeps working unchanged once predictor.py installs this engine into urdu._asr.
"""
import logging
import os
import re
import threading
import unicodedata
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import HF_CACHE_DIR, TARGET_SAMPLE_RATE

logger = logging.getLogger("mindcare.audio_emotion.urdu_asr")

WHISPER_SIZE = os.environ.get("MINDCARE_WHISPER_SIZE", "medium")        # tiny/base/small/medium/large-v3
URDU_PROMPT = "یہ ایک اردو گفتگو ہے۔"                                      # short prompt: biases to Urdu script, low risk
LLM_GRAMMAR = os.environ.get("MINDCARE_URDU_GRAMMAR_LLM", "0") == "1"
LLM_MODEL = os.environ.get("MINDCARE_URDU_GRAMMAR_MODEL", "claude-sonnet-4-6")

# ══════════════════════════════════════════════════════════════════════════════
# Urdu text normalisation + grammar/orthography cleanup (rule based, deterministic)
# ══════════════════════════════════════════════════════════════════════════════
_CHAR_MAP = {"ي": "ی", "ى": "ی", "ې": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۀ": "ہ", "أ": "ا", "إ": "ا",
             "ؤ": "ؤ", "ڤ": "و"}
_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\u202a-\u202e\ufeff]")
# Frequent ASR / typing spelling variants -> standard Urdu orthography (token level, high-confidence only)
_SPELLING = {"نہی": "نہیں", "نھیں": "نہیں", "نہین": "نہیں", "مین": "میں", "ھوں": "ہوں", "ھے": "ہے", "ھیں": "ہیں",
             "کیلئے": "کے لیے", "کیلیے": "کے لیے", "لیے": "لیے", "اسلئے": "اس لیے", "اسلیے": "اس لیے",
             "کیونکے": "کیونکہ", "کیونکی": "کیونکہ", "بوہت": "بہت", "بہوت": "بہت", "تھک": "تھک"}
_AMBIGUOUS_NOT_FIXED = {"مین"}        # 'مین' is a real word (main) in English loans; only fixed when followed by a verb form
_VERB_AFTER_MAIN = {"ہوں", "نے", "بہت", "کچھ", "نہیں", "بھی", "ہی", "اب", "آج"}

_URDU_MLM_LOCK = threading.Lock()
_URDU_MLM_LOADED = False
_URDU_MLM: Optional[dict] = None


def normalize_urdu(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(_CHAR_MAP.get(c, c) for c in text)
    text = re.sub("ےہ", "ہے", text)
    text = _DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _fix_punctuation(text: str) -> str:
    text = text.replace("?", "؟").replace(",", "،").replace(";", "؛")
    text = re.sub(r"(?<=[\u0600-\u06FF])\s*\.(?=\s|$)", "۔", text)           # Urdu full stop after Urdu letters
    text = re.sub(r"\s+([۔؟،؛!])", r"\1", text)                               # no space BEFORE punctuation
    text = re.sub(r"([۔؟،؛!])(?=[^\s۔؟،؛!])", r"\1 ", text)                    # one space AFTER punctuation
    return re.sub(r"\s+", " ", text).strip()


def _collapse_repetition(text: str, max_repeat: int = 2) -> str:
    """Whisper hallucination loops ("نہیں نہیں نہیں نہیں ...", repeated phrases) -> at most `max_repeat` repeats."""
    toks = text.split()
    for n in (1, 2, 3, 4):
        out, i = [], 0
        while i < len(toks):
            gram = toks[i:i + n]
            reps = 1
            while toks[i + reps * n: i + (reps + 1) * n] == gram and len(gram) == n:
                reps += 1
            keep = min(reps, max_repeat) if reps > max_repeat else reps
            out.extend(gram * keep)
            i += reps * n if len(gram) == n else 1
        toks = out
    return " ".join(toks)


def _fix_spelling(text: str) -> str:
    toks = text.split(" ")
    for i, t in enumerate(toks):
        core = t.strip("۔؟،؛!")
        if core in _AMBIGUOUS_NOT_FIXED:
            nxt = toks[i + 1].strip("۔؟،؛!") if i + 1 < len(toks) else ""
            if nxt not in _VERB_AFTER_MAIN:
                continue
        if core in _SPELLING and _SPELLING[core] != core:
            toks[i] = t.replace(core, _SPELLING[core])
    return " ".join(toks)


def _get_urdu_mlm() -> Optional[dict]:
    """Load cached XLM-R MLM once, without attempting a network download."""
    global _URDU_MLM_LOADED, _URDU_MLM
    if _URDU_MLM_LOADED:
        return _URDU_MLM

    with _URDU_MLM_LOCK:
        if _URDU_MLM_LOADED:
            return _URDU_MLM
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            default_cache = os.path.join(
                os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                "hub",
            )
            if os.environ.get("HF_HUB_CACHE"):
                default_cache = os.environ["HF_HUB_CACHE"]
            cache_dirs = []
            for path in (
                os.path.join(os.getcwd(), "hf_cache"),
                HF_CACHE_DIR,
                default_cache,
            ):
                path = os.path.abspath(os.path.expanduser(path))
                if path not in cache_dirs:
                    cache_dirs.append(path)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            for cache_dir in cache_dirs:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        "xlm-roberta-base",
                        cache_dir=cache_dir,
                        local_files_only=True,
                    )
                    model = AutoModelForMaskedLM.from_pretrained(
                        "xlm-roberta-base",
                        cache_dir=cache_dir,
                        local_files_only=True,
                    ).to(device).eval()
                    _URDU_MLM = {
                        "tokenizer": tokenizer,
                        "model": model,
                        "torch": torch,
                        "device": device,
                    }
                    break
                except Exception:
                    continue
        except Exception:
            _URDU_MLM = None
        finally:
            _URDU_MLM_LOADED = True
    return _URDU_MLM


def reconstruct_urdu_asr_context(text: str) -> Tuple[str, List[dict]]:
    """Reconstruct low-probability Urdu words with bidirectional XLM-R context."""
    original_text = text
    normalized = normalize_urdu(text)
    mlm = _get_urdu_mlm()
    if mlm is None or not normalized:
        return original_text, []

    tokenizer = mlm["tokenizer"]
    mask_token = tokenizer.mask_token
    mask_token_id = tokenizer.mask_token_id
    if not mask_token or mask_token_id is None:
        return original_text, []

    word_pattern = re.compile(
        r"[\u0621-\u064a\u066e-\u06d3\u06d5-\u06d6\u06ee-\u06ef"
        r"\u06fa-\u06fc\u0750-\u077f\u08a0-\u08ff]+"
    )
    words = [
        match for match in word_pattern.finditer(normalized)
        if len(match.group(0)) >= 2
    ]
    if not words:
        return normalized, []

    try:
        original_encoding = tokenizer(
            normalized,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        )
        original_ids = original_encoding["input_ids"]
        original_attention = original_encoding["attention_mask"]
        model_rows = []
        attention_rows = []
        prediction_rows = []
        word_predictions = []

        for match in words:
            word_positions = [
                index
                for index, (start, end) in enumerate(
                    original_encoding["offset_mapping"]
                )
                if start < match.end() and end > match.start()
            ]
            if not word_positions:
                continue

            masked_text = (
                normalized[:match.start()]
                + mask_token
                + normalized[match.end():]
            )
            candidate_encoding = tokenizer(
                masked_text, truncation=True, max_length=512
            )
            candidate_positions = [
                index
                for index, token_id in enumerate(candidate_encoding["input_ids"])
                if token_id == mask_token_id
            ]
            if not candidate_positions:
                continue

            candidate_row = len(model_rows)
            model_rows.append(candidate_encoding["input_ids"])
            attention_rows.append(candidate_encoding["attention_mask"])
            prediction_rows.append(candidate_positions[0])

            original_score_rows = []
            original_word_ids = []
            for position in word_positions:
                masked_ids = list(original_ids)
                original_word_ids.append(masked_ids[position])
                masked_ids[position] = mask_token_id
                original_score_rows.append(len(model_rows))
                model_rows.append(masked_ids)
                attention_rows.append(list(original_attention))
                prediction_rows.append(position)
            word_predictions.append(
                (match, candidate_row, original_score_rows, original_word_ids)
            )

        if not word_predictions:
            return original_text, []

        encoded = tokenizer.pad(
            {"input_ids": model_rows, "attention_mask": attention_rows},
            padding=True,
            return_tensors="pt",
        )
        model_inputs = {
            key: value.to(mlm["device"])
            for key, value in encoded.items()
        }
        with mlm["torch"].inference_mode():
            hidden = mlm["model"].base_model(**model_inputs).last_hidden_state
            mask_hidden = hidden[
                mlm["torch"].arange(len(prediction_rows), device=hidden.device),
                mlm["torch"].tensor(prediction_rows, device=hidden.device),
            ]
            logits = mlm["model"].lm_head(mask_hidden)
            probabilities = mlm["torch"].softmax(logits.float(), dim=-1)
            top_probs, top_ids = mlm["torch"].topk(probabilities, k=8, dim=-1)

        replacements = []
        trace = []
        for match, candidate_row, original_score_rows, original_word_ids in word_predictions:
            original_word = match.group(0)
            original_token_probs = [
                probabilities[row_index, token_id]
                for row_index, token_id in zip(
                    original_score_rows, original_word_ids
                )
            ]
            p_orig = float(
                mlm["torch"].exp(
                    mlm["torch"].log(
                        mlm["torch"].stack(original_token_probs).clamp_min(1e-12)
                    ).sum()
                ).item()
            )
            if p_orig >= 0.03:
                continue

            best = None
            for candidate_probability, candidate_id in zip(
                top_probs[candidate_row].tolist(), top_ids[candidate_row].tolist()
            ):
                candidate = normalize_urdu(
                    tokenizer.decode([candidate_id], skip_special_tokens=True)
                ).strip()
                if not word_pattern.fullmatch(candidate):
                    continue
                similarity = SequenceMatcher(
                    None, original_word, candidate
                ).ratio()
                if (
                    candidate_probability >= 0.15
                    and (
                        similarity >= 0.55
                        or candidate[0] == original_word[0]
                    )
                    and (best is None or candidate_probability > best[1])
                ):
                    best = (candidate, float(candidate_probability))

            if best is not None:
                candidate, p_cand = best
                replacements.append((match.start(), match.end(), candidate))
                trace.append({
                    "original": original_word,
                    "reconstructed": candidate,
                    "p_orig": round(p_orig, 4),
                    "p_cand": round(p_cand, 4),
                })

        result = normalized
        for start, end, candidate in reversed(replacements):
            result = result[:start] + candidate + result[end:]
        return result, trace
    except Exception:
        return original_text, []


def postprocess_urdu_text(text: str, allow_llm: bool = True) -> Tuple[str, dict]:
    """Rule-based Urdu cleanup (always) + optional LLM grammar correction (opt-in, MINDCARE_URDU_GRAMMAR_LLM=1).

    PRIVACY: the LLM step sends the TRANSCRIPT of a (possibly sensitive, mental-health) recording to an external API.
    It is OFF by default, never runs on text that matches a self-harm phrase, and its output is rejected if it changes
    the length by >50% or introduces Latin text — in which case the rule-based text is kept."""
    info = {"rules_applied": ["normalize", "punctuation", "repetition", "spelling"], "llm_applied": False}
    t = normalize_urdu(text)
    t = _collapse_repetition(_fix_spelling(_fix_punctuation(t)))
    t, info["mlm_reconstructions"] = reconstruct_urdu_asr_context(t)
    if t and not re.search(r"[۔؟!]$", t):
        t += "۔"
    if allow_llm and LLM_GRAMMAR and t:
        try:
            from .urdu_linguistic import crisis_hit
            if not crisis_hit(t):
                import anthropic
                client = anthropic.Anthropic()
                msg = client.messages.create(
                    model=LLM_MODEL, max_tokens=1024,
                    messages=[{"role": "user", "content":
                               "You are an Urdu copy-editor. Correct the spelling, grammar, verb agreement and "
                               "punctuation of this speech transcript. Do NOT change the meaning, tense, person or "
                               "emotional content, do NOT translate, do NOT add or remove sentences. Return ONLY the "
                               "corrected Urdu text.\n\n" + t}])
                out = normalize_urdu("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
                if out and 0.5 <= len(out) / max(len(t), 1) <= 1.5 and not re.search(r"[A-Za-z]{3,}", out):
                    t, info["llm_applied"] = out, True
                else:
                    info["llm_rejected"] = "length/script guard"
        except Exception as exc:
            info["llm_error"] = str(exc)
    return t, info


# ══════════════════════════════════════════════════════════════════════════════
# Signal preparation for ASR
# ══════════════════════════════════════════════════════════════════════════════
def prepare_for_asr(wave: np.ndarray, denoise: bool = False) -> np.ndarray:
    from .preprocessing import _bandpass, _denoise, _normalize_loudness
    y = np.nan_to_num(np.asarray(wave, np.float32))
    y = y - float(np.mean(y))
    y = _bandpass(y, TARGET_SAMPLE_RATE)
    if denoise:
        d = _denoise(y, TARGET_SAMPLE_RATE)
        y = d if d is not None else y
    y, _ = _normalize_loudness(y)
    return y.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Engine
# ══════════════════════════════════════════════════════════════════════════════
class UrduASR:
    def __init__(self, size: str = WHISPER_SIZE):
        self.size = size
        self._lock = threading.Lock()
        self._tried = False
        self.backend: Optional[str] = None
        self.model = None
        self.error: Optional[str] = None
        self.device = "cpu"

    def _load(self):
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            errs = []
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
            try:
                from faster_whisper import WhisperModel
                local = os.path.abspath(os.path.join("local_models", f"faster-whisper-{self.size}"))
                use_local = os.path.isdir(local)
                self.model = WhisperModel(local if use_local else self.size, device=self.device,
                                          compute_type="int8_float16" if self.device == "cuda" else "int8",
                                          download_root=HF_CACHE_DIR, local_files_only=use_local,
                                          cpu_threads=max(1, (os.cpu_count() or 4) - 1))
                self.backend = "faster-whisper"
                logger.info("Urdu ASR ready: faster-whisper-%s on %s", self.size, self.device)
                return
            except ImportError:
                errs.append("faster-whisper not installed (pip install faster-whisper)")
            except Exception as exc:
                errs.append(f"faster-whisper: {exc}")
            try:
                import whisper
                self.model = whisper.load_model(self.size, device=self.device, download_root=HF_CACHE_DIR)
                self.backend = "openai-whisper"
                logger.info("Urdu ASR ready: openai-whisper-%s on %s", self.size, self.device)
                return
            except ImportError:
                errs.append("openai-whisper not installed")
            except Exception as exc:
                errs.append(f"openai-whisper: {exc}")
            self.error = " | ".join(errs)
            logger.warning("Urdu ASR unavailable: %s", self.error)

    def available(self) -> bool:
        self._load()
        return self.model is not None

    def status(self) -> dict:
        return {"loaded": self.model is not None, "backend": self.backend, "size": self.size, "device": self.device,
                "error": self.error, "llm_grammar": LLM_GRAMMAR}

    # ── language identification (used by language.py) ───────────────────────
    def detect_language(self, wave: np.ndarray) -> Optional[Dict[str, float]]:
        """-> {code: probability} from the first 30 s of the clip, or None if no ASR backend is available."""
        if not self.available():
            return None
        seg = wave[: 30 * TARGET_SAMPLE_RATE].astype(np.float32)
        try:
            with self._lock:
                if self.backend == "faster-whisper":
                    res = self.model.detect_language(seg)
                    probs = res[2] if isinstance(res, tuple) and len(res) >= 3 else {}
                    return {k: float(v) for k, v in (dict(probs) if probs else {res[0]: float(res[1])}).items()}
                import torch
                import whisper
                try:
                    with torch.no_grad():
                        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(seg)).to(self.model.device)
                        _, probs = self.model.detect_language(mel)
                        return {k: float(v) for k, v in probs.items()}
                finally:
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception as exc:
            logger.warning("Language detection failed: %s", exc)
            return None

    # ── decoding ────────────────────────────────────────────────────────────
    def _decode(self, audio: np.ndarray, vad: bool) -> dict:
        segs: List[dict] = []
        if self.backend == "faster-whisper":
            kw = dict(language="ur", task="transcribe", beam_size=5, best_of=5, patience=1.0,
                      temperature=[0.0, 0.2, 0.4, 0.6], condition_on_previous_text=False,
                      initial_prompt=URDU_PROMPT, no_speech_threshold=0.6, compression_ratio_threshold=2.4,
                      log_prob_threshold=-1.0, word_timestamps=True, suppress_blank=True,
                      repetition_penalty=1.05, no_repeat_ngram_size=4,
                      vad_filter=vad, vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 400,
                                                      "speech_pad_ms": 300})
            try:
                it, info = self.model.transcribe(audio, **kw)
            except TypeError:                                     # older faster-whisper: drop newer options
                for k in ("repetition_penalty", "no_repeat_ngram_size", "patience"):
                    kw.pop(k, None)
                it, info = self.model.transcribe(audio, **kw)
            for s in it:
                segs.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip(),
                             "avg_logprob": float(s.avg_logprob), "no_speech_prob": float(s.no_speech_prob)})
        else:
            import torch
            try:
                with torch.no_grad():
                    res = self.model.transcribe(audio, language="ur", task="transcribe", beam_size=5, best_of=5,
                                                temperature=(0.0, 0.2, 0.4, 0.6), condition_on_previous_text=False,
                                                initial_prompt=URDU_PROMPT, no_speech_threshold=0.6,
                                                compression_ratio_threshold=2.4, logprob_threshold=-1.0,
                                                word_timestamps=True, fp16=(self.device == "cuda"), verbose=None)
            finally:
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            for s in res.get("segments", []):
                segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(),
                             "avg_logprob": float(s.get("avg_logprob", 0.0)),
                             "no_speech_prob": float(s.get("no_speech_prob", 0.0))})
        good = [s for s in segs if s["text"] and not (s["no_speech_prob"] > 0.7 and s["avg_logprob"] < -1.0)]
        chars = sum(len(s["text"]) for s in good)
        dur = sum(max(s["end"] - s["start"], 1e-3) for s in good)
        lp = sum(s["avg_logprob"] * max(s["end"] - s["start"], 1e-3) for s in good) / dur if good else -9.0
        return {"segments": good, "avg_logprob": lp, "chars": chars}

    @staticmethod
    def _score(r: dict) -> float:
        return -9.0 if r["chars"] == 0 else r["avg_logprob"] + min(r["chars"], 400) / 4000.0

    def transcribe(self, waveform: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> dict:
        base = {"available": False, "text": "", "text_raw": "", "segments": [], "language": "ur", "backend": None,
                "error": None, "model": self.size}
        if not self.available():
            base["error"] = self.error
            return base
        wave = np.asarray(waveform, np.float32)
        if sr != TARGET_SAMPLE_RATE:
            import librosa
            wave = librosa.resample(wave, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
        try:
            clean = prepare_for_asr(wave, denoise=False)
            passes = {"pass1_vad": self._decode(clean, vad=True)}
            if passes["pass1_vad"]["chars"] == 0:                      # VAD may have removed soft speech
                passes["pass2_no_vad"] = self._decode(clean, vad=False)
            best_name = max(passes, key=lambda k: self._score(passes[k]))
            if passes[best_name]["chars"] == 0 or passes[best_name]["avg_logprob"] < -1.0:
                passes["pass3_denoised"] = self._decode(prepare_for_asr(wave, denoise=True), vad=True)
                best_name = max(passes, key=lambda k: self._score(passes[k]))
        except Exception as exc:
            logger.exception("Urdu transcription failed")
            base.update(error=f"transcription failed: {exc}", backend=self.backend)
            return base
        best = passes[best_name]
        raw_text = " ".join(s["text"] for s in best["segments"])
        text, pp = postprocess_urdu_text(raw_text)
        for s in best["segments"]:
            s["text"] = normalize_urdu(s["text"])
        conf = float(np.exp(best["avg_logprob"])) if best["chars"] else 0.0   # mean token probability proxy
        return {"available": True, "text": text if best["chars"] else "", "text_raw": raw_text,
                "segments": best["segments"], "language": "ur", "backend": self.backend, "model": self.size,
                "error": None if best["chars"] else "no speech recognised",
                "asr_confidence": round(conf, 3), "avg_logprob": round(best["avg_logprob"], 3),
                "winning_pass": best_name, "passes_tried": {k: v["chars"] for k, v in passes.items()},
                "postprocess": pp, "low_confidence": conf < 0.45}


_engine: Optional[UrduASR] = None
_engine_lock = threading.Lock()


def get_urdu_asr() -> UrduASR:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = UrduASR()
    return _engine
