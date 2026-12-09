#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_urdu_emotion_local.py — Urdu / Roman-Urdu 6-emotion classifier, built for a 6 GB local GPU.

Labels (same order as your Kaggle model): sad, anxious, frustrated, angry, happy, normal   (multi-label sigmoid)

WHAT'S NEW vs the Kaggle notebook
  * STREAMING data (HF `streaming=True`, bounded scans) -> nothing large is downloaded; the built corpus (a few MB)
    is cached to parquet, so re-runs skip data building. (Your 2nd cell had no training loop and re-ran the silent
    data build: Roman-Urdu-Parl scan + NLLB translation. That is why it looked "idle".)
  * Group-aware split (Urdu/Roman/English variants of one source stay together) -> no train/val leakage.
  * Negation: synthetic negation/contrast bank + negator-protected augmentation + negation sensitivity test.
  * Masked words: dynamic <mask> training augmentation + test-time MLM marginalisation (predict_masked).
  * Long paragraphs: paragraph synthesis (incl. "one emotional sentence among neutral ones"), sentence-level
    aggregation + sliding windows at inference (predict_long).
  * 6 GB tricks: frozen word-embedding matrix (192M of 278M params), fp16/bf16 autocast, grad checkpointing,
    length-bucketed micro-batches, gradient accumulation, auto micro-batch, OOM guard.
  * Accuracy tricks: layer-wise LR decay, EMA weights, label smoothing, sample weights (weak labels count less),
    per-class thresholds + temperature calibration fitted on validation.
  * Time estimators (ETA everywhere + --benchmark), atomic checkpoints (every N steps, Ctrl+C safe, exact
    mid-epoch resume), warm-start from your old checkpoint.
  * ONNX (fp32 + int8) with numeric verification, XAI (integrated gradients + occlusion + HTML), many plots.

INSTALL (once):
  pip install torch --index-url https://download.pytorch.org/whl/cu121        # pick your CUDA build
  pip install transformers datasets scikit-learn pandas pyarrow matplotlib tqdm sentencepiece onnx onnxruntime

RUN
  python train_urdu_emotion_local.py --stage data            # build + cache corpus (+ distribution plots)
  python train_urdu_emotion_local.py --benchmark             # 15 steps -> projected total time + peak VRAM
  python train_urdu_emotion_local.py                         # all stages (resumes automatically)
  python train_urdu_emotion_local.py --stage eval|export|xai # re-run one stage
  python train_urdu_emotion_local.py --stage predict --text "mujhe <mask> lag raha hai"
  Warm start from Kaggle model:  --init_from path/to/urdu_6emotion_verified
In Jupyter:  main(["--stage", "data"])

NOT YET RUN END-TO-END by the author of this file (no GPU/HF access where it was written): expect to fix a dataset
column name or two on first run; the data stage prints exactly what it found.
"""
from __future__ import annotations

import argparse
import hashlib
import html as _html
import json
import math
import os
import random
import re
import shutil
import sys
import time
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, fields, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# %% ============================ 0. CONFIG ====================================
LABELS = ["sad", "anxious", "frustrated", "angry", "happy", "normal"]
L2I = {l: i for i, l in enumerate(LABELS)}
YC = [f"y_{l}" for l in LABELS]          # target columns in the corpus parquet
NORMAL = L2I["normal"]


@dataclass
class Cfg:
    run_name: str = "urdu6_v2"
    out_root: str = "./runs"
    base_model: str = "xlm-roberta-base"
    init_from: str = ""                 # old HF dir (config.json inside) or best_model.pt
    seed: int = 42
    stage: str = "all"                  # data|train|eval|export|xai|predict|all
    text: str = ""                      # for --stage predict
    backend: str = "torch"              # predict backend: torch|onnx|onnx-int8
    # model / training
    max_len: int = 256
    micro_batch: int = 0                # 0 = auto from VRAM
    eff_batch: int = 32
    epochs: int = 6
    lr: float = 4e-5
    lr_head: float = 5e-4
    llrd: float = 0.9
    weight_decay: float = 0.01
    warmup_frac: float = 0.08
    ema_decay: float = 0.995
    label_smooth: float = 0.05
    freeze_word_emb: bool = True
    grad_ckpt: str = "auto"             # auto|on|off
    patience: int = 2
    save_every: int = 200               # optimizer steps
    resume: bool = True
    benchmark: bool = False
    benchmark_steps: int = 15
    # data
    rebuild_data: bool = False
    per_class_cap: int = 3500
    gold_per_class: int = 1200
    gold_en_keep: int = 300
    scan_native: int = 40000
    scan_parl: int = 120000
    parl_per_class: int = 500
    parl_normal: int = 600
    use_nllb: bool = True
    nllb_model: str = "facebook/nllb-200-distilled-600M"
    nllb_batch: int = 16
    paragraphs_frac: float = 0.25
    synth_repeat: int = 2
    # augmentation (train only, dynamic per epoch)
    p_kw_mask: float = 0.12
    p_rand_mask: float = 0.08
    p_word_drop: float = 0.08
    p_roman_var: float = 0.30
    mask_blend: float = 0.5             # predict_masked: weight of MLM-marginalised estimate


def parse_cfg(argv=None) -> Cfg:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Cfg()
    for f in fields(Cfg):
        v = getattr(d, f.name)
        if isinstance(v, bool):
            p.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=v)
        else:
            p.add_argument(f"--{f.name}", type=type(v), default=v)
    ns, _ = p.parse_known_args(argv if argv is not None else (sys.argv[1:] if "ipykernel" not in sys.modules else []))
    return Cfg(**vars(ns))


class Paths:
    def __init__(self, cfg: Cfg):
        self.root = Path(cfg.out_root) / cfg.run_name
        self.data, self.ckpt = self.root / "data", self.root / "ckpt"
        self.plots, self.export, self.xai = self.root / "plots", self.root / "export", self.root / "xai"
        for d in (self.data, self.ckpt, self.plots, self.export, self.xai):
            d.mkdir(parents=True, exist_ok=True)
        self.corpus = self.data / "corpus.parquet"
        self.nllb_cache = self.data / "nllb_cache.jsonl"
        self.last, self.best = self.ckpt / "last.pt", self.ckpt / "best.pt"


# %% ============================ 1. UTILITIES =================================
def fmt_t(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


class ETA:
    """Exponential-moving-average step timer -> remaining time."""
    def __init__(self, total: int, alpha: float = 0.05):
        self.total, self.done, self.alpha, self.avg = total, 0, alpha, None
        self.t = time.perf_counter()

    def reset_clock(self):
        self.t = time.perf_counter()

    def tick(self, n: int = 1):
        now = time.perf_counter()
        dt = (now - self.t) / n
        self.t, self.done = now, self.done + n
        self.avg = dt if self.avg is None else (1 - self.alpha) * self.avg + self.alpha * dt

    def remaining(self) -> float:
        return max(0, self.total - self.done) * (self.avg or 0.0)


class Timer:
    log: dict = {}
    def __init__(self, name): self.name = name
    def __enter__(self): self.t0 = time.perf_counter(); print(f"\n▶ {self.name} ..."); return self
    def __exit__(self, *a):
        Timer.log[self.name] = time.perf_counter() - self.t0
        print(f"✔ {self.name} done in {fmt_t(Timer.log[self.name])}")


def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def atomic_save(obj, path: Path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Dev:
    """Device / precision info (filled by setup_device)."""
    device = torch.device("cpu"); cuda = False; amp = False; dtype = torch.float32
    vram_gb = 0.0; bf16 = False


def setup_device():
    Dev.cuda = torch.cuda.is_available()
    Dev.device = torch.device("cuda" if Dev.cuda else "cpu")
    if Dev.cuda:
        prop = torch.cuda.get_device_properties(0)
        Dev.vram_gb = prop.total_memory / 1024 ** 3
        Dev.bf16 = prop.major >= 8
        Dev.amp, Dev.dtype = True, (torch.bfloat16 if Dev.bf16 else torch.float16)
        print(f"GPU: {prop.name} | {Dev.vram_gb:.1f} GB | autocast={'bf16' if Dev.bf16 else 'fp16'}")
    else:
        print("WARNING: CUDA not available — training on CPU will be very slow.")


def autocast():
    return torch.autocast(device_type="cuda", dtype=Dev.dtype, enabled=Dev.amp)


# %% ============================ 2. TEXT TOOLS ================================
def norm_text(text) -> str:
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = (t.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ه", "ہ")
          .replace("ۀ", "ہ").replace("ة", "ہ"))
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def is_urdu_script(t: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", t))


def script_of(t: str) -> str:
    return "urdu" if is_urdu_script(t) else "roman"


_CHAR = {"ا": "a", "آ": "aa", "ع": "a", "ء": "", "ئ": "i", "ؤ": "o", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t",
         "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r",
         "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "غ": "gh", "ف": "f",
         "ق": "q", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o", "ہ": "h", "ھ": "h",
         "ۃ": "h", "ی": "i", "ے": "e", "َ": "a", "ِ": "i", "ُ": "u", "ٰ": "a", "ّ": "", "ً": "an", "ٍ": "in", "ٌ": "un"}
# Word-level lexicon first (natural Roman-Urdu spellings), char map only as fallback.
_WORD = {"میں": "mein", "مجھے": "mujhe", "ہے": "hai", "ہوں": "hoon", "ہیں": "hain", "نہیں": "nahi", "بہت": "bohat",
         "اور": "aur", "کا": "ka", "کی": "ki", "کے": "ke", "کو": "ko", "سے": "se", "اب": "ab", "کل": "kal",
         "آج": "aaj", "کچھ": "kuch", "سب": "sab", "یہ": "yeh", "وہ": "woh", "تو": "to", "کیا": "kya",
         "لیکن": "lekin", "مگر": "magar", "بالکل": "bilkul", "دل": "dil", "اداس": "udas", "دکھ": "dukh", "غم": "gham",
         "غصہ": "gussa", "فکر": "fikar", "ڈر": "dar", "پریشان": "pareshan", "خوش": "khush", "تنگ": "tang",
         "بیزار": "bezaar", "ناراض": "naraz", "نفرت": "nafrat", "تھک": "thak", "رہا": "raha", "رہی": "rahi",
         "رہے": "rahe", "ہو": "ho", "تھا": "tha", "تھی": "thi", "گیا": "gaya", "گئی": "gayi", "لگ": "lag",
         "ٹھیک": "theek", "اچھا": "acha", "برا": "bura", "زندگی": "zindagi", "کوئی": "koi", "کبھی": "kabhi",
         "بھی": "bhi", "ہی": "hi", "پر": "par", "ہوا": "hua", "کر": "kar", "محسوس": "mehsoos", "تنہا": "tanha",
         "رونا": "rona", "گھبرا": "ghabra", "گھبراہٹ": "ghabrahat", "طبیعت": "tabiyat", "حال": "haal",
         "خراب": "kharab", "بوجھل": "bojhal", "امید": "umeed", "ختم": "khatam", "خالی": "khaali", "سمجھ": "samajh",
         "بس": "bas", "بلکہ": "balkay", "خوشی": "khushi", "آ": "aa", "آنا": "aana", "جا": "ja", "دن": "din"}
_PUNCT = str.maketrans({"۔": ".", "،": ",", "؟": "?", "؛": ";"})


def urdu_to_roman(text: str) -> str:
    t = norm_text(text).translate(_PUNCT)
    out = []
    for run in re.findall(r"[\u0600-\u06ff]+|[^\u0600-\u06ff]+", t):
        if is_urdu_script(run):
            out.append(_WORD.get(run) or "".join(_CHAR.get(c, "") for c in run))
        else:
            out.append(run)
    r = "".join(out)
    r = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", r)
    return re.sub(r"\s+", " ", r).strip()


# Emotion keyword lexicon: weak labelling + keyword-masking augmentation.
EMO_PAT = {
    "anxious": re.compile(r"\b(?:pareshan\w*|ghabra\w*|khauf|dar|darr|tension|bechain|fikar)\b|پریشان|گھبرا|خوف|ڈر|بے\s*چین|فکر", re.I),
    "frustrated": re.compile(r"\b(?:tang|bezaar|aajiz|mayoos\w*|thak\s*gaya|dimagh\s*kharab)\b|تنگ|بیزار|عاجز|مایوس", re.I),
    "angry": re.compile(r"\b(?:ghussa|gussa|naraz|nafrat|bakwas|ghatiya)\b|غصہ|ناراض|نفرت|برہم|بدتمیز", re.I),
    "sad": re.compile(r"\b(?:udas|udaas|dukh|gham|rona|afsos|tanha|dil\s*toot\w*)\b|اداس|دکھ|غم|رونا|افسوس|تنہا", re.I),
    "happy": re.compile(r"\b(?:khush\w*|maza|behtareen|shukar|zabardast)\b|خوش|بہترین|شکر|زبردست|مسرت", re.I),
}
ALL_KW = re.compile("|".join(p.pattern for p in EMO_PAT.values()), re.I)
NEG_RE = re.compile(r"\b(?:not|no|nothing|never|without|nahi|nahin|nhi|ni|nai|na|mat|bina|baghair)\b|نہیں|نہ|مت|بغیر", re.I)


def detect_emotion(text: str):
    """First non-negated keyword hit (negation window of 3 words each side, same idea as your notebook)."""
    t = norm_text(text)
    for emo in ("anxious", "frustrated", "angry", "sad", "happy"):
        for m in EMO_PAT[emo].finditer(t):
            before = re.findall(r"[\w\u0600-\u06FF]+", t[max(0, m.start() - 32):m.start()].rsplit(",", 1)[-1])[-3:]
            after = re.findall(r"[\w\u0600-\u06FF]+", t[m.end():m.end() + 24].split(",", 1)[0])[:3]
            if NEG_RE.search(" ".join(before + after)):
                continue
            return emo
    return None


# Roman-Urdu has no standard spelling -> train on the spelling zoo.
ROMAN_VAR = {
    "nahi": ["nahin", "nhi", "ni", "nai"], "bohat": ["bohot", "bahut", "boht"], "mein": ["main", "mn", "mai"],
    "hai": ["h", "he"], "hoon": ["hun", "hu"], "mujhe": ["mjhe", "mujhay"], "gussa": ["ghussa", "gusa"],
    "udas": ["udaas", "udass"], "acha": ["accha", "achha"], "kuch": ["kuchh", "kch"], "sab": ["sub"],
    "bilkul": ["bilqul", "bilkl"], "pareshan": ["pareshaan", "preshan"], "khush": ["khus"], "kya": ["kia"],
    "lekin": ["lakin", "magar"], "fikar": ["fikr"], "dil": ["dill"], "tang": ["tng"], "theek": ["thik", "thek"],
}
MASK_RE = re.compile(r"\[MASK\]|\[mask\]|<mask>|_{2,}|\*{3,}|\bX{3,}\b")


def normalize_masks(text: str, mask_tok="<mask>") -> str:
    return MASK_RE.sub(mask_tok, text)


def augment_text(text: str, script: str, rng: random.Random, cfg: Cfg, mask_tok: str = "<mask>") -> str:
    """Dynamic train-time augmentation. Negators are PROTECTED from masking/dropping (flipping them changes the label)."""
    words = text.split()
    if len(words) < 3:
        return text
    protected = {i for i, w in enumerate(words) if NEG_RE.search(w)}
    r = rng.random()
    if r < cfg.p_kw_mask:                                   # hide the emotion keyword -> must use context
        idx = [i for i, w in enumerate(words) if ALL_KW.search(w) and i not in protected]
        if idx:
            words[rng.choice(idx)] = mask_tok
    elif r < cfg.p_kw_mask + cfg.p_rand_mask:               # hide a random non-negator word
        idx = [i for i in range(len(words)) if i not in protected]
        if idx:
            words[rng.choice(idx)] = mask_tok
    elif r < cfg.p_kw_mask + cfg.p_rand_mask + cfg.p_word_drop:
        kept = [w for i, w in enumerate(words) if i in protected or rng.random() > 0.12]
        words = kept or words
    if script == "roman":
        for i, w in enumerate(words):
            m = re.match(r"^(\w+)(\W*)$", w)
            if m and m.group(1).lower() in ROMAN_VAR and rng.random() < cfg.p_roman_var:
                words[i] = rng.choice(ROMAN_VAR[m.group(1).lower()]) + m.group(2)
    return " ".join(words)


SENT_SPLIT = re.compile(r"(?<=[۔.!?؟])\s+|\n+")


def split_sentences(text: str):
    return [s.strip() for s in SENT_SPLIT.split(text) if s and len(s.strip()) > 1]


# %% ============================ 3. SYNTHETIC DATA ============================
# (script, positive phrase, negated phrase). Group = template id -> val/test contain UNSEEN templates.
NEG_BANK = {
    "sad": [("roman", "mein bohat udas hoon", "mein bilkul udas nahi hoon"),
            ("roman", "mujhe bohat dukh ho raha hai", "mujhe ab koi dukh nahi hai"),
            ("roman", "mujhe rona aa raha hai", "mujhe rona nahi aa raha"),
            ("roman", "mein bohat tanha mehsoos karta hoon", "mein ab tanha mehsoos nahi karta"),
            ("roman", "dil bohat udas hai", "dil bilkul udas nahi hai"),
            ("urdu", "میں بہت اداس ہوں", "میں بالکل اداس نہیں ہوں"),
            ("urdu", "مجھے بہت دکھ ہو رہا ہے", "مجھے اب کوئی دکھ نہیں ہے"),
            ("urdu", "مجھے رونا آ رہا ہے", "مجھے رونا نہیں آ رہا"),
            ("urdu", "میں بہت تنہا محسوس کرتا ہوں", "میں اب تنہا محسوس نہیں کرتا")],
    "anxious": [("roman", "mujhe bohat fikar ho rahi hai", "mujhe ab koi fikar nahi hai"),
                ("roman", "mujhe bohat dar lag raha hai", "mujhe bilkul dar nahi lag raha"),
                ("roman", "mein bohat pareshan hoon", "mein bilkul pareshan nahi hoon"),
                ("roman", "dil ghabra raha hai", "dil bilkul nahi ghabra raha"),
                ("urdu", "مجھے بہت فکر ہو رہی ہے", "مجھے اب کوئی فکر نہیں ہے"),
                ("urdu", "مجھے بہت ڈر لگ رہا ہے", "مجھے بالکل ڈر نہیں لگ رہا"),
                ("urdu", "میں بہت پریشان ہوں", "میں بالکل پریشان نہیں ہوں"),
                ("urdu", "دل گھبرا رہا ہے", "دل بالکل نہیں گھبرا رہا")],
    "angry": [("roman", "mujhe bohat gussa aa raha hai", "mujhe bilkul gussa nahi aa raha"),
              ("roman", "mein un se bohat naraz hoon", "mein un se naraz nahi hoon"),
              ("roman", "mujhe is se nafrat hai", "mujhe is se koi nafrat nahi hai"),
              ("urdu", "مجھے بہت غصہ آ رہا ہے", "مجھے بالکل غصہ نہیں آ رہا"),
              ("urdu", "میں ان سے بہت ناراض ہوں", "میں ان سے ناراض نہیں ہوں"),
              ("urdu", "مجھے اس سے نفرت ہے", "مجھے اس سے کوئی نفرت نہیں ہے")],
    "frustrated": [("roman", "mein is sab se tang aa gaya hoon", "mein is sab se tang nahi hoon"),
                   ("roman", "mein bohat bezaar hoon", "mein bilkul bezaar nahi hoon"),
                   ("urdu", "میں اس سب سے تنگ آ گیا ہوں", "میں اس سب سے تنگ نہیں ہوں"),
                   ("urdu", "میں بہت بیزار ہوں", "میں بالکل بیزار نہیں ہوں")],
    "happy": [("roman", "mein bohat khush hoon", "mein bilkul khush nahi hoon"),
              ("roman", "aaj ka din bohat acha hai", "aaj ka din acha nahi hai"),
              ("roman", "mujhe bohat khushi ho rahi hai", "mujhe koi khushi nahi ho rahi"),
              ("urdu", "میں بہت خوش ہوں", "میں بالکل خوش نہیں ہوں"),
              ("urdu", "آج کا دن بہت اچھا ہے", "آج کا دن اچھا نہیں ہے"),
              ("urdu", "مجھے بہت خوشی ہو رہی ہے", "مجھے کوئی خوشی نہیں ہو رہی")],
}
PREFIX = {"roman": ["", "yaar ", "sach kahun to ", "honestly "], "urdu": ["", "سچ کہوں تو ", "یار "]}
CONNECT = {"roman": [", lekin ", ", balkay ", ", magar "], "urdu": ["، لیکن ", "، بلکہ "]}
NEG_HAPPY_TARGET = {"sad": 0.7, "frustrated": 0.3}      # "I'm not happy" is mostly sad, sometimes frustrated

SEEDS = [  # your hand-written seeds (deduplicated) + a few everyday-normal lines
    ("angry", "mujhe bohat gussa aa raha hai yeh kya bakwas hai"), ("angry", "dimagh kharab mat karo mera bohat ghussa aa raha hai"),
    ("angry", "مجھے اس کی بات پر شدید غصہ آ رہا ہے"), ("angry", "yeh bilkul ghalat baat hai mujhe sakht nafrat hai is se"),
    ("frustrated", "kuch bhi theek nahi chal raha bohat thak gaya hoon life se"), ("frustrated", "deadline kal hai aur kuch samajh nahi aa raha"),
    ("frustrated", "میری طبیعت ٹھیک نہیں ہے اور میں بہت تنگ آ گیا ہوں"), ("frustrated", "دل بہت بوجھل ہے اور کچھ سمجھ نہیں آ رہا"),
    ("sad", "میرا حال کافی خراب ہے"), ("sad", "میری طبیعت ٹھیک نہیں ہے"), ("sad", "دل بہت بوجھل ہے"),
    ("sad", "kuch karney ko nahi hai aur dil udaas hai"), ("sad", "sab kuch khatam hujayga aur mujhe umeed nahi"),
    ("sad", "sab kuch khaali hai aur kuch samajh nahi aa raha"), ("sad", "aaj kuch bhi khushi ki baat nahi hui dil udas hai"),
    ("sad", "Merey pas karney ko kuch ni hai, mujhe lagta hai sab kuch khatam hujayga"),
    ("anxious", "مجھے مستقبل کے بارے میں بہت فکر اور گھبراہٹ ہو رہی ہے"), ("anxious", "مجھے بہت ڈر لگ رہا ہے کہ کل کیا ہوگا"),
    ("anxious", "mujhe kal ke bare mein bohat fikar ho rahi hai"), ("anxious", "دل گھبرا رہا ہے اور مجھے کچھ ہونے کا ڈر ہے"),
    ("happy", "آج میں بہت خوش ہوں اور دل مطمئن ہے"), ("happy", "aaj ka din bohat acha aur khushgawar hai"),
    ("normal", "آج موسم ابر آلود ہے اور کل بارش کا امکان ہے"), ("normal", "میں کل لاہور جا رہا ہوں اور شام کو واپس آؤں گا"),
    ("normal", "کھانا تیار ہے آ کر کھا لیں"), ("normal", "آج دفتر میں معمول کے مطابق کام ہو رہا ہے"),
    ("normal", "کل صبح دس بجے میٹنگ شروع ہوگی"), ("normal", "میں ابھی بازار سے سبزی لے کر آ رہا ہوں"),
    ("normal", "میں آج بس سے دفتر جا رہا ہوں"), ("normal", "aaj mausam theek hai aur mein bazaar ja raha hoon"),
    ("normal", "kal subah meeting das baje shuru hogi"), ("normal", "mein bilkul bhi udas nahi hoon balkay mutmain hoon"),
    ("normal", "mujhe bilkul bhi gussa nahi hai sab theek hai"), ("normal", "ab mujhe koi dar ya fikar nahi hai"),
    ("normal", "aaj class attend ki aur ghar aa gaya"), ("normal", "sab normal chal raha hai koi khaas baat nahi"),
    ("normal", "main ne aaj assignment submit kar diya hai"), ("normal", "مجھے اب کوئی پریشانی یا گھبراہٹ نہیں ہے"),
    ("normal", "mein bazaar se doodh lene ja raha hoon"), ("normal", "train sham chaar baje rawana hogi"),
    ("normal", "mujhe wifi ka password chahiye"), ("normal", "میں نے آج دوپہر کو بریانی کھائی"),
    ("normal", "ٹرین شام چار بجے روانہ ہوگی"), ("normal", "آج کلاس میں نیا باب شروع ہوا"),
]


def make_synthetic(seed: int = 42) -> list[dict]:
    """Returns rows: dict(text, label_vec(np.array), gid, script)."""
    rng = random.Random(seed)
    rows, flat = [], []                                   # flat: (tid, emo, script, pos, neg)
    for emo, items in NEG_BANK.items():
        for script, pos, neg in items:
            flat.append((len(flat), emo, script, pos, neg))

    def vec_pos(emo):
        v = np.zeros(6, np.float32); v[L2I[emo]] = 1; return v

    def vec_neg(emo):
        v = np.zeros(6, np.float32)
        if emo == "happy":
            for k, val in NEG_HAPPY_TARGET.items(): v[L2I[k]] = val
        else:
            v[NORMAL] = 1
        return v

    for tid, emo, script, pos, neg in flat:
        for pre in PREFIX[script]:
            rows.append(dict(text=norm_text(pre + pos), vec=vec_pos(emo), gid=f"neg:{tid}", script=script))
            rows.append(dict(text=norm_text(pre + neg), vec=vec_neg(emo), gid=f"neg:{tid}", script=script))
    for _ in range(450):                                  # contrast: "I'm NOT <A>, but <B>"  -> B
        script = rng.choice(["roman", "urdu"])
        pool = [f for f in flat if f[2] == script]
        a, b = rng.choice(pool), rng.choice(pool)
        if a[1] == b[1]:
            continue
        rows.append(dict(text=norm_text(a[4] + rng.choice(CONNECT[script]) + b[3]), vec=vec_pos(b[1]),
                         gid=f"neg:{a[0]}", script=script))
    for emo, text in SEEDS:
        rows.append(dict(text=norm_text(text), vec=vec_pos(emo), gid=f"seed:{hashlib.md5(text.encode()).hexdigest()[:8]}",
                         script=script_of(text)))
    return rows


# Held-out challenge set — NEVER trained on. Extend with native-speaker items!
CHALLENGE = [
    # negation
    dict(cat="negation", text="mein bilkul udas nahi hoon, bas thora thak gaya hoon", expect=["frustrated"]),
    dict(cat="negation", text="mujhe koi dar nahi hai, sab theek ho jayega", expect=["normal"]),
    dict(cat="negation", text="mein khush nahi hoon, dil bohat bojhal hai", expect=["sad"]),
    dict(cat="negation", text="mujhe is baat se koi pareshani nahi", expect=["normal"]),
    dict(cat="negation", text="yeh koi acha din nahi tha, sab kuch ulta hua", expect=["sad", "frustrated"]),
    dict(cat="negation", text="مجھے کوئی غم نہیں ہے، میں بالکل ٹھیک ہوں", expect=["normal"]),
    dict(cat="negation", text="میں خوش نہیں ہوں، دل بہت اداس ہے", expect=["sad"]),
    dict(cat="negation", text="مجھے ڈر نہیں لگ رہا بلکہ میں پرسکون ہوں", expect=["normal"]),
    dict(cat="negation", text="ایسا نہیں کہ مجھے فکر نہیں، مجھے بہت فکر ہے", expect=["anxious"]),
    dict(cat="negation", text="aisa nahi hai ke mujhe gussa nahi aata, lekin aaj mein pur sukoon hoon", expect=["normal"]),
    # masked word (context must decide)
    dict(cat="masked", text="mein aaj bohat <mask> hoon kyunke meri maa ka inteqal ho gaya hai", expect=["sad"]),
    dict(cat="masked", text="mujhe is par bohat <mask> aa raha hai, usne mera sab kuch tabah kar diya", expect=["angry", "frustrated"]),
    dict(cat="masked", text="kal imtihan hai aur mujhe bohat <mask> ho rahi hai, neend nahi aa rahi", expect=["anxious"]),
    dict(cat="masked", text="aaj meri nokri lag gayi, mein bohat [MASK] hoon", expect=["happy"]),
    dict(cat="masked", text="مجھے آج بہت <mask> محسوس ہو رہا ہے کیونکہ میرا بھائی مجھ سے ملنے آیا ہے", expect=["happy"]),
    dict(cat="masked", text="میں اس رویے سے بہت <mask> ہوں، بار بار ایک ہی بات سمجھانی پڑتی ہے", expect=["frustrated", "angry"]),
    dict(cat="masked", text="aaj ka din ___ tha, ghar gaya aur khana kha liya", expect=["normal"]),
    # long paragraphs
    dict(cat="long", expect=["normal"], text="Subah main jaldi utha aur nashta kiya. Phir main bus se university gaya. Wahan do lectures attend kiye aur dosto ke saath lunch kiya. Shaam ko ghar wapis aaya aur thori der tv dekha. Raat ko khana kha kar so gaya."),
    dict(cat="long", expect=["anxious"], text="Pichle kuch hafton se mujhe neend nahi aa rahi. Har waqt dil ghabrata rehta hai aur mujhe lagta hai ke kuch bura hone wala hai. Exams qareeb hain aur mujhe bohat fikar hai ke mein fail ho jaunga. Kisi se baat karne ka bhi dil nahi karta."),
    dict(cat="long", expect=["happy", "angry", "sad"], mode="all", text="Aaj ka din ajeeb tha. Subah mujhe bohat khushi hui jab meri scholarship ki khabar aayi. Lekin shaam ko mere dost ne meri bohat bezati ki aur mujhe bohat gussa aaya. Ab dil udas bhi hai aur sar dard bhi."),
    dict(cat="long", expect=["normal"], text="آج صبح میں جلدی اٹھا اور ناشتہ کیا۔ پھر میں دفتر گیا جہاں دن بھر میٹنگز ہوتی رہیں۔ شام کو واپس آ کر میں نے کھانا کھایا اور کچھ دیر ٹی وی دیکھا۔"),
    dict(cat="long", expect=["sad"], text="شروع میں سب کچھ ٹھیک لگ رہا تھا اور میں خوش تھا۔ لیکن پچھلے کچھ دنوں سے میں بہت تنہا محسوس کر رہا ہوں۔ کوئی میری بات نہیں سنتا۔ رات کو نیند نہیں آتی اور دل ہر وقت اداس رہتا ہے۔"),
    dict(cat="long", expect=["frustrated"], text="Mein pichle ek hafte se ek hi masla hal karne ki koshish kar raha hoon. Har dafa code chalta hai aur naya error aa jata hai. Professor se poocha to unhone bhi koi jawab nahi diya. Ab mein bohat tang aa gaya hoon aur kuch samajh nahi aa raha."),
    # code-switch / short
    dict(cat="mixed", text="yaar mein bohat stressed hoon about tomorrow's exam", expect=["anxious"]),
    dict(cat="mixed", text="I am not happy, mera dil bohat udas hai", expect=["sad"]),
    dict(cat="short", text="میرا حال کافی خراب ہے", expect=["sad", "frustrated"]),
    dict(cat="short", text="sab kuch khaali hai", expect=["sad"]),
]


# %% ============================ 4. DATA (STREAMING) ==========================
GO_NAMES = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
            "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
            "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
GO_MAP = {"joy": "happy", "amusement": "happy", "excitement": "happy", "gratitude": "happy", "love": "happy",
          "optimism": "happy", "pride": "happy", "relief": "happy", "admiration": "happy", "sadness": "sad", "grief": "sad",
          "disappointment": "sad", "remorse": "sad", "fear": "anxious", "nervousness": "anxious", "anger": "angry",
          "annoyance": "frustrated", "neutral": "normal"}
DAIR_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
DAIR_MAP = {"sadness": "sad", "joy": "happy", "anger": "angry", "fear": "anxious"}


def stream_rows(name, config=None, split="train", scan=50000, seed=42, buf=10000, desc=""):
    """Bounded streaming scan — never downloads the whole dataset."""
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split, streaming=True) if config else load_dataset(name, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buf)
    for i, row in enumerate(tqdm(ds, total=scan, desc=desc or name, unit="row")):
        if i >= scan:
            break
        yield i, row, ds


def label_names(ds, key, fallback):
    f = getattr(ds, "features", None)
    if f and key in f:
        feat = f[key]
        names = getattr(feat, "names", None) or getattr(getattr(feat, "feature", None), "names", None)
        if names:
            return list(names)
    return fallback


def pick(row, cands):
    return next((c for c in cands if c in row), None)


def nllb_translate(texts, cfg: Cfg, cache_path: Path):
    """English -> Urdu with a resumable jsonl cache + progress/ETA. Loads NLLB only if something is uncached."""
    key = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
    cache = {}
    if cache_path.exists():
        for line in cache_path.open(encoding="utf-8"):
            try:
                d = json.loads(line); cache[d["k"]] = d["u"]
            except Exception:
                pass
    todo = sorted({t for t in texts if key(t) not in cache}, key=len)
    if todo:
        print(f"NLLB: translating {len(todo)} uncached sentences (cache hits: {len(cache)})")
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.nllb_model, src_lang="eng_Latn")
        mod = AutoModelForSeq2SeqLM.from_pretrained(cfg.nllb_model, torch_dtype=torch.float16 if Dev.cuda else torch.float32)
        mod = mod.to(Dev.device).eval()
        urd = tok.convert_tokens_to_ids("urd_Arab")
        bs = cfg.nllb_batch
        with cache_path.open("a", encoding="utf-8") as fh, tqdm(total=len(todo), desc="NLLB en→ur", unit="sent") as bar:
            s = 0
            while s < len(todo):
                batch = todo[s:s + bs]
                try:
                    enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=96).to(Dev.device)
                    with torch.inference_mode():
                        gen = mod.generate(**enc, forced_bos_token_id=urd, max_new_tokens=110, num_beams=1)
                    outs = tok.batch_decode(gen, skip_special_tokens=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); bs = max(2, bs // 2); print(f"OOM -> NLLB batch {bs}"); continue
                for t, o in zip(batch, outs):
                    cache[key(t)] = o; fh.write(json.dumps({"k": key(t), "u": o}, ensure_ascii=False) + "\n")
                fh.flush(); s += len(batch); bar.update(len(batch))
        del mod
        if Dev.cuda:
            torch.cuda.empty_cache()
    return {t: cache.get(key(t)) for t in texts}


def build_corpus(cfg: Cfg, P: Paths) -> pd.DataFrame:
    rng = random.Random(cfg.seed)
    R: list[dict] = []

    def add(text, vec, source, gid, weight=1.0, script=None, kind="sentence"):
        text = norm_text(text)
        if len(text) < 3:
            return
        R.append(dict(text=text, gid=gid, source=source, script=script or script_of(text), kind=kind, weight=weight,
                      **{c: float(v) for c, v in zip(YC, vec)}))

    def oh(label):
        v = np.zeros(6, np.float32); v[L2I[label]] = 1; return v

    # --- A. synthetic (negation bank + seeds) --------------------------------
    for r in make_synthetic(cfg.seed):
        add(r["text"], r["vec"], "synthetic", r["gid"], 1.0, r["script"], "synthetic")

    # --- B. gold English emotion sets (streamed) -----------------------------
    gold_en, caps = [], {l: 0 for l in LABELS}
    for name, cfgname, text_keys, lab_key, fallback, mapper in [
        ("dair-ai/emotion", None, ("text",), "label", DAIR_NAMES,
         lambda ids, names: DAIR_MAP.get(names[ids[0]]) if len(ids) == 1 else None),
        ("google-research-datasets/go_emotions", "simplified", ("text",), "labels", GO_NAMES,
         lambda ids, names: GO_MAP.get(names[ids[0]]) if len(ids) == 1 else None),
    ]:
        got = {l: 0 for l in LABELS}
        for i, row, ds in stream_rows(name, cfgname, scan=60000, seed=cfg.seed, desc=name):
            names = label_names(ds, lab_key, fallback)
            raw = row[lab_key]
            ids = list(raw) if isinstance(raw, (list, tuple, np.ndarray)) else [raw]
            lab = mapper([int(x) for x in ids], names) if ids else None
            if lab is None or got[lab] >= cfg.gold_per_class:
                continue
            tk = pick(row, text_keys)
            gold_en.append((lab, norm_text(row[tk]), f"{name.split('/')[-1]}:{i}"))
            got[lab] += 1
            if all(v >= cfg.gold_per_class for v in got.values()):
                break
        print(f"  {name}: {got}")
    en_keep = Counter()
    for lab, t, gid in gold_en:                              # keep a few English rows (cross-lingual signal)
        if en_keep[lab] < cfg.gold_en_keep:
            add(t, oh(lab), "gold_en", gid, 0.6, "english"); en_keep[lab] += 1

    # --- C. NLLB translations of gold (cached) + Roman transliteration -------
    if cfg.use_nllb and gold_en:
        tr = nllb_translate([t for _, t, _ in gold_en], cfg, P.nllb_cache)
        for lab, t, gid in gold_en:
            u = tr.get(t)
            if u and is_urdu_script(norm_text(u)):
                add(u, oh(lab), "gold_nllb", gid, 0.85, "urdu")
                if rng.random() < 0.5:
                    add(urdu_to_roman(u), oh(lab), "gold_nllb", gid, 0.7, "roman")

    # --- D. native Urdu sentiment sets (weak) --------------------------------
    for name, kw in [("umar178/UrduMultiDomainClassification", dict()), ("sepidmnorozy/Urdu_sentiment", dict())]:
        seen_vals, used = Counter(), 0
        try:
            for i, row, ds in stream_rows(name, scan=cfg.scan_native, seed=cfg.seed, desc=name):
                tk, lk = pick(row, ("text", "sentence", "review", "content")), pick(row, ("sentiment", "label"))
                if not tk or not lk:
                    raise KeyError(f"columns not found in {list(row)}")
                names = label_names(ds, lk, None)
                v = row[lk]
                sv = (names[int(v)] if names and isinstance(v, (int, np.integer)) else str(v)).strip().lower()
                seen_vals[sv] += 1
                text, gid = norm_text(row[tk]), f"{name.split('/')[-1]}:{i}"
                if len(text) < 6:
                    continue
                if sv in ("positive", "pos", "happy"):
                    add(text, oh("happy"), name.split("/")[-1], gid, 0.7)
                elif sv in ("neutral", "neu", "normal"):
                    add(text, oh("normal"), name.split("/")[-1], gid, 0.6)
                elif sv in ("negative", "neg"):
                    emo = detect_emotion(text)
                    if emo and emo != "happy":
                        add(text, oh(emo), name.split("/")[-1], gid, 0.6)
                used += 1
            print(f"  {name}: label values seen = {dict(seen_vals)}")
            if not (set(seen_vals) & {"positive", "pos", "happy", "neutral", "neu", "normal", "negative", "neg"}):
                print(f"  ⚠ {name}: label values not recognised -> all rows skipped. Edit the mapping above.")
        except Exception as e:
            print(f"  ⚠ skipping {name}: {e}")

    # --- E. Roman-Urdu parliament parallel corpus (weak, bounded scan) -------
    per, normal_n = Counter(), 0
    try:
        for i, row, ds in stream_rows("Mavkif/Roman-Urdu-Parl-split", scan=cfg.scan_parl, seed=cfg.seed, desc="Roman-Urdu-Parl"):
            u, r = norm_text(row.get("Urdu text", "")), norm_text(row.get("Roman-Urdu text", ""))
            if len(u) < 8 or len(r) < 8:
                continue
            emo = detect_emotion(f"{u} {r}")
            gid = f"parl:{i}"
            if emo and per[emo] < cfg.parl_per_class:
                add(u, oh(emo), "parl", gid, 0.5, "urdu"); add(r, oh(emo), "parl", gid, 0.5, "roman"); per[emo] += 1
            elif not emo and not ALL_KW.search(u + " " + r) and 6 <= len(r.split()) <= 25 and normal_n < cfg.parl_normal:
                add(u, oh("normal"), "parl", gid, 0.4, "urdu"); add(r, oh("normal"), "parl", gid, 0.4, "roman"); normal_n += 1
            if all(per[l] >= cfg.parl_per_class for l in ("sad", "anxious", "frustrated", "angry")) and normal_n >= cfg.parl_normal:
                break
        print(f"  Parl weak labels: {dict(per)} normal={normal_n}")
    except Exception as e:
        print(f"  ⚠ skipping Roman-Urdu-Parl: {e}")

    df = pd.DataFrame(R).drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["primary"] = df[YC].values.argmax(1)
    # per-class cap: strong sources first, weak sources fill the remainder
    parts = []
    for lab, g in df.groupby("primary"):
        if len(g) > cfg.per_class_cap:
            strong, weak = g[g.weight >= 0.9], g[g.weight < 0.9]
            keep = strong.sample(min(len(strong), cfg.per_class_cap), random_state=cfg.seed)
            if len(keep) < cfg.per_class_cap:
                keep = pd.concat([keep, weak.sample(min(len(weak), cfg.per_class_cap - len(keep)), random_state=cfg.seed)])
            g = keep
        parts.append(g)
    return pd.concat(parts).reset_index(drop=True)


def make_paragraphs(df: pd.DataFrame, n: int, rng: random.Random, tag: str) -> pd.DataFrame:
    """Synthetic multi-sentence texts built ONLY from sentences of the same split (no leakage).
    40%: one emotional sentence hidden among neutral ones ("needle in a haystack")."""
    clean = df[(df.weight >= 0.7) & (df.kind != "paragraph") & (df.script.isin(["urdu", "roman"]))]
    out = []
    for _ in range(n):
        script = rng.choice(["urdu", "roman"])
        pool = clean[clean.script == script]
        if len(pool) < 20:
            continue
        k = rng.randint(3, 7)
        emo_pool, norm_pool = pool[pool.primary != NORMAL], pool[pool.primary == NORMAL]
        if rng.random() < 0.4 and len(emo_pool) and len(norm_pool) >= k:
            rows = [emo_pool.iloc[rng.randrange(len(emo_pool))]] + [norm_pool.iloc[rng.randrange(len(norm_pool))] for _ in range(k - 1)]
            rng.shuffle(rows)
        else:
            rows = [pool.iloc[rng.randrange(len(pool))] for _ in range(k)]
        Y = np.stack([r[YC].values.astype(np.float32) for r in rows])
        emo = Y[:, :NORMAL].max(0)
        tgt = np.concatenate([emo, [0.0 if emo.max() >= 0.5 else 1.0]]).astype(np.float32)
        end = "۔ " if script == "urdu" else ". "
        text = end.join(r.text.rstrip(".۔!?؟ ") for r in rows) + end.strip()
        out.append(dict(text=text, gid=f"para:{tag}:{len(out)}", source="paragraph", script=script, kind="paragraph",
                        weight=1.0, primary=int(tgt.argmax()), **{c: float(v) for c, v in zip(YC, tgt)}))
    return pd.DataFrame(out)


def assign_splits(df: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold
    folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=cfg.seed).split(df, df.primary, df.gid))
    df["split"] = "train"
    df.loc[df.index[folds[0][1]], "split"] = "test"
    df.loc[df.index[folds[1][1]], "split"] = "val"
    return df


def get_corpus(cfg: Cfg, P: Paths) -> pd.DataFrame:
    if P.corpus.exists() and not cfg.rebuild_data:
        df = pd.read_parquet(P.corpus)
        print(f"Loaded cached corpus: {len(df)} rows ({P.corpus})  [use --rebuild_data to rebuild]")
        return df
    with Timer("Build corpus (streaming)"):
        base = assign_splits(build_corpus(cfg, P), cfg)
        rng = random.Random(cfg.seed)
        parts = []
        for sp in ("train", "val", "test"):
            part = base[base.split == sp]
            frac = cfg.paragraphs_frac if sp == "train" else cfg.paragraphs_frac * 0.6
            paras = make_paragraphs(part, int(len(part) * frac), rng, sp)
            paras["split"] = sp
            syn = part[part.source == "synthetic"]
            rep = [syn] * (cfg.synth_repeat - 1) if sp == "train" else []
            parts += [part, paras] + rep
        df = pd.concat(parts).reset_index(drop=True)
        df.to_parquet(P.corpus)
    print(f"Corpus saved: {len(df)} rows -> {P.corpus}")
    return df


# %% ============================ 5. MODEL / TRAIN =============================
def load_tok_model(cfg: Cfg, P: Paths, trainable_state=None):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    src = cfg.init_from if cfg.init_from and Path(cfg.init_from).is_dir() else cfg.base_model
    tok = AutoTokenizer.from_pretrained(src if Path(src).is_dir() else cfg.base_model)
    conf = AutoConfig.from_pretrained(src, num_labels=6, id2label=dict(enumerate(LABELS)), label2id=L2I,
                                      problem_type="multi_label_classification", classifier_dropout=0.2)
    model = AutoModelForSequenceClassification.from_pretrained(src, config=conf, ignore_mismatched_sizes=True)
    if cfg.init_from and cfg.init_from.endswith(".pt") and Path(cfg.init_from).exists():
        obj = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        sd = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
        print("init_from .pt:", model.load_state_dict(sd, strict=False))
    if cfg.freeze_word_emb:
        model.roberta.embeddings.word_embeddings.weight.requires_grad_(False)
    if trainable_state:
        model.load_state_dict(trainable_state, strict=False)
    model.config.use_cache = False
    return tok, model


def enable_ckpt(model, cfg: Cfg):
    on = cfg.grad_ckpt == "on" or (cfg.grad_ckpt == "auto" and Dev.cuda and Dev.vram_gb <= 7.5)
    if on:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    print(f"gradient checkpointing: {'ON' if on else 'OFF'}")


def param_groups(model, cfg: Cfg):
    """Layer-wise LR decay: top layers learn fastest, embeddings slowest; head gets its own LR."""
    nl = model.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "classifier" in n:
            lr = cfg.lr_head
        elif "encoder.layer." in n:
            lr = cfg.lr * cfg.llrd ** (nl - 1 - int(n.split("encoder.layer.")[1].split(".")[0]))
        elif "embeddings" in n:
            lr = cfg.lr * cfg.llrd ** nl
        else:
            lr = cfg.lr
        wd = 0.0 if (n.endswith(".bias") or "LayerNorm" in n) else cfg.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return [dict(params=ps, lr=lr, weight_decay=wd) for (lr, wd), ps in groups.items()]


class EMA:
    def __init__(self, model, decay):
        self.decay, self.step = decay, 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    @torch.no_grad()
    def apply(self, model):
        self.backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.detach().clone(); p.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.copy_(self.backup[n])
        self.backup = {}


def bucket_batches(lengths, mbs: int, seed: int, epoch: int):
    """Deterministic (seed, epoch) length-bucketed micro-batches -> fast + exactly resumable."""
    rng = np.random.RandomState(seed * 1000 + epoch)
    idx = rng.permutation(len(lengths))
    mega = mbs * 50
    batches = []
    for s in range(0, len(idx), mega):
        chunk = sorted(idx[s:s + mega], key=lambda i: lengths[i])
        batches += [chunk[j:j + mbs] for j in range(0, len(chunk), mbs)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


@torch.no_grad()
def predict_logits(model, tok, texts, cfg: Cfg, bs: int = 32):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 6), np.float32)
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        enc = tok([texts[i] for i in ids], truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt").to(Dev.device)
        with autocast():
            out[ids] = model(**enc).logits.float().cpu().numpy()
    return out


def decide(P: np.ndarray, thr=0.5) -> np.ndarray:
    """Multi-label decision with 'normal' exclusive of emotions and at least one label."""
    pred = P >= thr
    pred[pred[:, :NORMAL].any(1), NORMAL] = False
    none = ~pred.any(1)
    if none.any():
        rows = np.where(none)[0]
        pred[rows, P[rows].argmax(1)] = True
    return pred


def compute_metrics(Y, P, thr=0.5):
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
    Yb, pred = Y >= 0.5, decide(P, thr)
    p, r, f, s = precision_recall_fscore_support(Yb, pred, zero_division=0)
    return dict(macro_f1=float(f1_score(Yb, pred, average="macro", zero_division=0)),
                micro_f1=float(f1_score(Yb, pred, average="micro", zero_division=0)),
                subset_acc=float((Yb == pred).all(1).mean()),
                mAP=float(np.mean([average_precision_score(Yb[:, c], P[:, c]) for c in range(6) if Yb[:, c].any()])),
                per_class={l: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i])) for i, l in enumerate(LABELS)})


def save_ckpt(path, model, ema, opt, sched, scaler, state):
    trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    atomic_save(dict(trainable=trainable, ema={k: v.cpu() for k, v in ema.shadow.items()}, ema_step=ema.step,
                     opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict() if scaler else None,
                     rng=torch.get_rng_state(), **state), path)


def train(cfg: Cfg, P: Paths, df: pd.DataFrame):
    from transformers import get_cosine_schedule_with_warmup
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    mbs = cfg.micro_batch or (8 if Dev.vram_gb <= 6.5 else 12 if Dev.vram_gb <= 9 else 16)
    accum = max(1, cfg.eff_batch // mbs)
    print(f"train={len(tr)} val={len(va)} | micro-batch {mbs} x accum {accum} = effective {mbs * accum}")

    tok, model = load_tok_model(cfg, P)
    model.to(Dev.device)
    enable_ckpt(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_tr / 1e6:.1f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    texts, scripts = tr.text.tolist(), tr.script.tolist()
    Y, W = tr[YC].values.astype(np.float32), tr.weight.values.astype(np.float32)
    lengths = [len(t) for t in texts]
    nb = len(bucket_batches(lengths, mbs, cfg.seed, 0))
    steps_per_epoch = math.ceil(nb / accum)
    total_steps = steps_per_epoch * cfg.epochs

    pos = Y.sum(0)
    pos_weight = torch.tensor(np.sqrt(np.clip((len(Y) - pos) / np.clip(pos, 1, None), 1, 20)), dtype=torch.float32, device=Dev.device)
    opt_kwargs = dict(betas=(0.9, 0.999), eps=1e-8)
    try:
        opt = torch.optim.AdamW(param_groups(model, cfg), fused=Dev.cuda, **opt_kwargs)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(param_groups(model, cfg), **opt_kwargs)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * total_steps), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=Dev.amp and not Dev.bf16) if Dev.cuda else None
    ema = EMA(model, cfg.ema_decay)
    hist = dict(step=[], loss=[], lr=[], epoch=[], val_macro_f1=[], val_mAP=[], val_loss=[])
    st = dict(epoch=0, batch=0, step=0, best=-1.0, bad=0, hist=hist, data_hash=hashlib.md5(pd.util.hash_pandas_object(tr[["text"]]).values.tobytes()).hexdigest())

    if cfg.resume and P.last.exists():
        ck = torch.load(P.last, map_location="cpu", weights_only=False)
        if ck["data_hash"] != st["data_hash"]:
            print("⚠ corpus changed since the checkpoint was written -> not resuming (use a new --run_name or delete ckpt/last.pt)")
        else:
            model.load_state_dict(ck["trainable"], strict=False)
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            ema.shadow = {k: v.to(Dev.device) for k, v in ck["ema"].items()}; ema.step = ck["ema_step"]
            if scaler and ck["scaler"]:
                scaler.load_state_dict(ck["scaler"])
            torch.set_rng_state(ck["rng"])
            st.update({k: ck[k] for k in ("epoch", "batch", "step", "best", "bad", "hist")}); hist = st["hist"]
            print(f"↻ resumed: epoch {st['epoch'] + 1}, micro-batch {st['batch']}, optimizer step {st['step']}/{total_steps}")

    eta = ETA(total_steps - st["step"])
    bench_t0, oom = time.perf_counter(), 0
    ts = lambda: dict(epoch=st["epoch"], batch=st["batch"], step=st["step"], best=st["best"], bad=st["bad"], hist=hist, data_hash=st["data_hash"])
    try:
        for epoch in range(st["epoch"], cfg.epochs):
            batches = bucket_batches(lengths, mbs, cfg.seed, epoch)
            start = st["batch"] if epoch == st["epoch"] else 0
            model.train(); opt.zero_grad(set_to_none=True)
            run_loss, n_loss = 0.0, 0
            bar = tqdm(range(start, len(batches)), initial=start, total=len(batches), desc=f"epoch {epoch + 1}/{cfg.epochs}", unit="mb")
            for bi in bar:
                idx = batches[bi]
                batch_texts = [ augment_text(texts[i],scripts[i],random.Random(int(cfg.seed * 1_000_003 + epoch * 10_007 + i)),cfg,tok.mask_token,)for i in idx]
                enc = tok(batch_texts, truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt").to(Dev.device)
                y = torch.tensor(Y[idx], device=Dev.device); w = torch.tensor(W[idx], device=Dev.device)
                try:
                    with autocast():
                        logits = model(**enc).logits
                    yt = y * (1 - cfg.label_smooth) + cfg.label_smooth / 2
                    loss = (F.binary_cross_entropy_with_logits(logits.float(), yt, pos_weight=pos_weight, reduction="none").mean(1) * w).mean()
                    if not torch.isfinite(loss):
                        print("non-finite loss, skipping batch"); opt.zero_grad(set_to_none=True); continue
                    (scaler.scale(loss / accum) if scaler else loss / accum).backward()
                except torch.cuda.OutOfMemoryError:
                    oom += 1; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    print(f"OOM #{oom} (batch {len(idx)}, longest {enc['input_ids'].shape[1]} tokens) — lower --micro_batch or --max_len")
                    if oom > 5:
                        raise
                    continue
                run_loss += float(loss); n_loss += 1
                st["batch"] = bi + 1
                if (bi + 1) % accum == 0 or bi + 1 == len(batches):
                    if scaler:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if scaler:
                        scaler.step(opt); scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True); sched.step(); ema.update(model)
                    st["step"] += 1; eta.tick()
                    hist["step"].append(st["step"]); hist["loss"].append(run_loss / max(n_loss, 1)); hist["epoch"].append(epoch + 1)
                    hist["lr"].append(sched.get_last_lr()[-1]); run_loss, n_loss = 0.0, 0
                    mem = torch.cuda.max_memory_allocated() / 1024 ** 3 if Dev.cuda else 0
                    bar.set_postfix(loss=f"{hist['loss'][-1]:.4f}", step=f"{st['step']}/{total_steps}", eta=fmt_t(eta.remaining()), vram=f"{mem:.1f}G")
                    if cfg.benchmark and st["step"] >= cfg.benchmark_steps:
                        per = (time.perf_counter() - bench_t0) / st["step"]
                        print(f"\n[benchmark] {per:.2f}s/step -> full run ≈ {fmt_t(per * total_steps)} for {cfg.epochs} epochs "
                              f"({steps_per_epoch} steps/epoch, ≈{fmt_t(per * steps_per_epoch)}/epoch) | peak VRAM {mem:.2f} GB")
                        return
                    if st["step"] % cfg.save_every == 0:
                        save_ckpt(P.last, model, ema, opt, sched, scaler, ts()); eta.reset_clock()
            # ---- end of epoch: evaluate with EMA weights ----
            ema.apply(model)
            lg = predict_logits(model, tok, va.text.tolist(), cfg)
            m = compute_metrics(va[YC].values, 1 / (1 + np.exp(-lg)))
            vloss = float(F.binary_cross_entropy_with_logits(torch.tensor(lg), torch.tensor(va[YC].values.astype(np.float32))))
            hist["val_macro_f1"].append(m["macro_f1"]); hist["val_mAP"].append(m["mAP"]); hist["val_loss"].append(vloss)
            print(f"\nEpoch {epoch + 1}: val macro-F1 {m['macro_f1']:.4f} | mAP {m['mAP']:.4f} | exact {m['subset_acc']:.4f} | loss {vloss:.4f}")
            per_class_str = ", ".join(f"{k}:{v['f1']:.2f}" for k, v in m["per_class"].items())
            msg = f"per-class F1 {{{per_class_str}}}"
            if m["macro_f1"] > st["best"]:
                st["best"], st["bad"] = m["macro_f1"], 0
                atomic_save(dict(trainable={k: v.cpu() for k, v in ema.shadow.items()}, epoch=epoch + 1, val=m), P.best)
                print(f"  ★ new best -> {P.best}")
            else:
                st["bad"] += 1
            ema.restore(model)
            st["epoch"], st["batch"] = epoch + 1, 0
            save_ckpt(P.last, model, ema, opt, sched, scaler, ts()); eta.reset_clock()
            print(f"  elapsed ETA for remaining epochs: {fmt_t(eta.remaining())}")
            if st["bad"] >= cfg.patience:
                print(f"early stop (no val improvement for {cfg.patience} epochs)"); break
    except KeyboardInterrupt:
        print("\nCtrl+C — saving checkpoint (resume later by re-running the same command)")
        save_ckpt(P.last, model, ema, opt, sched, scaler, ts())
        raise SystemExit(0)
    json.dump(hist, open(P.root / "history.json", "w"))


# %% ============================ 6. PREDICTOR (torch / onnx) ==================
class EmotionPredictor:
    """Single entry point for inference: predict(), predict_long() (paragraphs), predict_masked() (hidden word)."""
    def __init__(self, cfg: Cfg, calib: dict, model=None, tok=None, onnx_path: str | None = None, tokenizer_dir: str | None = None):
        self.cfg, self.T = cfg, float(calib.get("temperature", 1.0))
        self.thr = np.array(calib.get("thresholds", [0.5] * 6), np.float32)
        self.model, self.tok, self.sess, self._mlm = model, tok, None, None
        if onnx_path:
            import onnxruntime as ort
            from transformers import AutoTokenizer
            self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def logits(self, texts, bs=32):
        if self.sess is None:
            return predict_logits(self.model, self.tok, list(texts), self.cfg, bs)
        out = []
        for s in range(0, len(texts), bs):
            enc = self.tok(list(texts[s:s + bs]), truncation=True, max_length=self.cfg.max_len, padding=True, return_tensors="np")
            out.append(self.sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0])
        return np.concatenate(out)

    def probs(self, texts):
        return 1 / (1 + np.exp(-self.logits([norm_text(normalize_masks(t, self.tok.mask_token)) for t in texts]) / self.T))

    def labels(self, p):
        return [LABELS[i] for i in np.where(decide(p[None], self.thr)[0])[0]]

    def predict(self, text):
        p = self.probs([text])[0]
        return dict(probs={l: round(float(v), 4) for l, v in zip(LABELS, p)}, labels=self.labels(p))

    def predict_long(self, text):
        """Sentence-level scores + document aggregate (0.5*max + 0.5*mean for emotions) blended with a whole-text pass if it fits."""
        sents = split_sentences(text) or [text]
        ps = self.probs(sents)
        doc = 0.5 * ps.max(0) + 0.5 * ps.mean(0)
        if doc[:NORMAL].max() >= self.thr[:NORMAL].min():
            doc[NORMAL] = min(doc[NORMAL], 1 - doc[:NORMAL].max())
        n_tok = len(self.tok(text, add_special_tokens=True)["input_ids"])
        if len(sents) > 1 and n_tok <= self.cfg.max_len:
            doc = 0.5 * doc + 0.5 * self.probs([text])[0]
        return dict(probs={l: round(float(v), 4) for l, v in zip(LABELS, doc)}, labels=self.labels(doc), tokens=n_tok,
                    sentences=[dict(text=s, probs={l: round(float(v), 3) for l, v in zip(LABELS, p)}, labels=self.labels(p)) for s, p in zip(sents, ps)])

    def _mlm_model(self):
        if self._mlm is None:
            from transformers import AutoModelForMaskedLM
            self._mlm = AutoModelForMaskedLM.from_pretrained(self.cfg.base_model).eval()
        return self._mlm

    @torch.no_grad()
    def predict_masked(self, text, topk=8):
        """If the text has a hidden word: marginalise  p(label) = Σ_w p_MLM(w | context) · p(label | text with w)
        and blend with the direct '<mask>' prediction (the classifier was trained with <mask> inputs)."""
        text = normalize_masks(text, self.tok.mask_token)
        if self.tok.mask_token not in text:
            return self.predict_long(text)
        direct = self.probs([text])[0]
        mlm = self._mlm_model()
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.cfg.max_len)
        pos = (enc["input_ids"][0] == self.tok.mask_token_id).nonzero()[0, 0]
        pr = torch.softmax(mlm(**enc).logits[0, pos].float(), -1)
        vals, ids = pr.topk(topk * 4)
        cands, w = [], []
        for v, i in zip(vals.tolist(), ids.tolist()):
            word = self.tok.decode([i]).strip()
            if len(word) >= 2 and re.fullmatch(r"[\w\u0600-\u06ff]+", word) and word not in cands:
                cands.append(word); w.append(v)
            if len(cands) == topk:
                break
        w = np.array(w) / np.sum(w)
        pe = self.probs([text.replace(self.tok.mask_token, c, 1) for c in cands])
        marg = (w[:, None] * pe).sum(0)
        final = self.cfg.mask_blend * marg + (1 - self.cfg.mask_blend) * direct
        return dict(probs={l: round(float(v), 4) for l, v in zip(LABELS, final)}, labels=self.labels(final),
                    direct={l: round(float(v), 3) for l, v in zip(LABELS, direct)},
                    candidates=[dict(word=c, p_mlm=round(float(x), 3), top=LABELS[int(np.argmax(r))]) for c, x, r in zip(cands, w, pe)],
                    disagreement=round(float((w[:, None] * np.abs(pe - marg)).sum(0).mean()), 4))

    def run(self, item):
        t = item["text"]
        if "<mask>" in normalize_masks(t):
            return self.predict_masked(t)
        return self.predict_long(t) if item.get("cat") == "long" or len(t.split()) > 40 else self.predict(t)


def passed(item, res) -> bool:
    exp, got = set(item["expect"]), set(res["labels"])
    top = max(res["probs"], key=res["probs"].get)
    return exp <= got if item.get("mode") == "all" else (top in exp)


# %% ============================ 7. EVAL / CALIBRATION / PLOTS ================
def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=140); import matplotlib.pyplot as plt; plt.close(fig)


def fit_temperature(logits, Yb):
    z, y = torch.tensor(logits), torch.tensor(Yb, dtype=torch.float32)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(z / torch.exp(logT), y); l.backward(); return l
    opt.step(closure)
    return float(torch.exp(logT))


def tune_thresholds(P, Yb):
    from sklearn.metrics import f1_score
    grid = np.linspace(0.15, 0.85, 29)
    return [float(grid[int(np.argmax([f1_score(Yb[:, c], P[:, c] >= g, zero_division=0) for g in grid]))]) for c in range(6)]


def ece(p, y, bins=10):
    p, y, e = p.ravel(), y.ravel(), 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def load_best(cfg, P):
    ck = torch.load(P.best, map_location="cpu", weights_only=False)
    tok, model = load_tok_model(cfg, P, trainable_state=ck["trainable"])
    return tok, model.to(Dev.device).eval()


def evaluate(cfg: Cfg, P: Paths, df: pd.DataFrame):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    tok, model = load_best(cfg, P)
    va, te = df[df.split == "val"], df[df.split == "test"]
    with Timer("Calibration + thresholds (val)"):
        lv = predict_logits(model, tok, va.text.tolist(), cfg)
        Yv = va[YC].values >= 0.5
        T = fit_temperature(lv, Yv)
        thr = tune_thresholds(1 / (1 + np.exp(-lv / T)), Yv)
        calib = dict(temperature=T, thresholds=thr, labels=LABELS)
        json.dump(calib, open(P.root / "calibration.json", "w"), indent=2)
        print(f"temperature={T:.3f} thresholds={dict(zip(LABELS, np.round(thr, 2)))}")
    with Timer("Test evaluation"):
        lt = predict_logits(model, tok, te.text.tolist(), cfg)
        Yt, raw_p, cal_p = te[YC].values, 1 / (1 + np.exp(-lt)), 1 / (1 + np.exp(-lt / T))
        m_raw, m_cal = compute_metrics(Yt, raw_p, 0.5), compute_metrics(Yt, cal_p, np.array(thr))
        e_raw, e_cal = ece(raw_p, Yt >= 0.5), ece(cal_p, Yt >= 0.5)
        print(f"TEST macro-F1 raw@0.5 {m_raw['macro_f1']:.4f} -> calibrated+tuned {m_cal['macro_f1']:.4f} | ECE {e_raw:.3f} -> {e_cal:.3f}")
    pred = EmotionPredictor(cfg, calib, model=model, tok=tok)
    res = [(it, pred.run(it)) for it in CHALLENGE]
    cat = {}
    for it, r in res:
        cat.setdefault(it["cat"], []).append(passed(it, r))
    challenge = {c: float(np.mean(v)) for c, v in cat.items()}
    for it, r in res:
        print(f"  [{'PASS' if passed(it, r) else 'FAIL'}] {it['cat']:8s} exp={it['expect']} got={r['labels']}  | {it['text'][:60]}")
    print("challenge pass-rate:", {k: round(v, 2) for k, v in challenge.items()})
    words = te.text.str.split().str.len().values
    buckets = [("1-6", 1, 6), ("7-15", 7, 15), ("16-40", 16, 40), ("41+", 41, 10 ** 6)]
    by_len = {}
    for name, lo, hi in buckets:
        mk = (words >= lo) & (words <= hi)
        if mk.sum() > 20:
            by_len[name] = dict(n=int(mk.sum()), **{k: v for k, v in compute_metrics(Yt[mk], cal_p[mk], np.array(thr)).items() if k in ("macro_f1", "subset_acc")})
    json.dump(dict(raw=m_raw, calibrated=m_cal, ece_raw=e_raw, ece_cal=e_cal, challenge=challenge, by_length=by_len, timings=Timer.log),
              open(P.root / "metrics.json", "w"), indent=2, ensure_ascii=False)

    # ---------- plots ----------
    pc = m_cal["per_class"]
    fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(6)
    for k, (m, c) in enumerate([("precision", "#6366f1"), ("recall", "#10b981"), ("f1", "#f59e0b")]):
        ax.bar(x + (k - 1) * 0.27, [pc[l][m] for l in LABELS], 0.27, label=m, color=c)
    ax.set_xticks(x, LABELS); ax.set_ylim(0, 1); ax.legend(); ax.set_title("Per-class test metrics (calibrated thresholds)"); _save(fig, P.plots / "eval_per_class.png")

    sing = (Yt >= 0.5).sum(1) == 1
    cm = np.zeros((6, 6)); [cm.__setitem__((a, b), cm[a, b] + 1) for a, b in zip((Yt[sing]).argmax(1), cal_p[sing].argmax(1))]
    fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm / np.clip(cm.sum(1, keepdims=True), 1, None), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), LABELS, rotation=45); ax.set_yticks(range(6), LABELS); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    ax.set_title("Confusion (single-label test rows, row-normalised)"); fig.colorbar(im); _save(fig, P.plots / "eval_confusion.png")

    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for c, ax in enumerate(axs.ravel()):
        ax.hist(cal_p[Yt[:, c] < 0.5, c], bins=30, alpha=.6, label="negatives", color="#94a3b8")
        ax.hist(cal_p[Yt[:, c] >= 0.5, c], bins=30, alpha=.7, label="positives", color="#4f46e5")
        ax.axvline(thr[c], color="#d97706", ls="--"); ax.set_title(LABELS[c]); ax.set_yscale("log")
    axs[0, 0].legend(); fig.suptitle("Predicted-probability distributions (dashed = tuned threshold)"); _save(fig, P.plots / "eval_prob_distributions.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for c in range(6):
        pr, rc, _ = precision_recall_curve(Yt[:, c] >= 0.5, cal_p[:, c]); axs[0].plot(rc, pr, label=LABELS[c])
    axs[0].set_xlabel("recall"); axs[0].set_ylabel("precision"); axs[0].legend(); axs[0].set_title("PR curves")
    for pp, lab, col in [(raw_p, f"raw ECE {e_raw:.3f}", "#ef4444"), (cal_p, f"calibrated ECE {e_cal:.3f}", "#10b981")]:
        edges = np.linspace(0, 1, 11); mid, acc = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (pp.ravel() >= lo) & (pp.ravel() <= hi)
            if mk.sum() > 10:
                mid.append(pp.ravel()[mk].mean()); acc.append((Yt.ravel()[mk] >= 0.5).mean())
        axs[1].plot(mid, acc, marker="o", label=lab, color=col)
    axs[1].plot([0, 1], [0, 1], "k--"); axs[1].set_title("Reliability diagram"); axs[1].legend(); _save(fig, P.plots / "eval_calibration_pr.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].bar(list(challenge), list(challenge.values()), color="#4f46e5"); axs[0].set_ylim(0, 1); axs[0].set_title("Held-out challenge pass-rate")
    axs[1].bar(list(by_len), [v["macro_f1"] for v in by_len.values()], color="#10b981"); axs[1].set_ylim(0, 1)
    axs[1].set_title("Macro-F1 by text length (words)"); _save(fig, P.plots / "eval_challenge_and_length.png")


def plot_data(df: pd.DataFrame, tok, P: Paths):
    import matplotlib.pyplot as plt
    df = df.copy(); df["label"] = [LABELS[i] for i in df[YC].values.argmax(1)]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    ct = pd.crosstab(df.label, df.source).reindex(LABELS); ct.plot(kind="bar", stacked=True, ax=axs[0], width=.8); axs[0].set_title("Class × source"); axs[0].legend(fontsize=6)
    pd.crosstab(df.label, df.split).reindex(LABELS)[["train", "val", "test"]].plot(kind="bar", ax=axs[1]); axs[1].set_title("Class × split")
    sm = df.sample(min(4000, len(df)), random_state=0)
    lens = [len(x) for x in tok(sm.text.tolist(), add_special_tokens=True)["input_ids"]]
    sm = sm.assign(tokens=lens)
    for grp, g in sm.groupby(np.where(sm.kind == "paragraph", "paragraph", sm.script)):
        axs[2].hist(g.tokens.clip(upper=300), bins=40, alpha=.55, label=f"{grp} (median {int(g.tokens.median())})")
    axs[2].set_title("Token-length distribution"); axs[2].set_xlabel("tokens"); axs[2].legend(); axs[2].set_yscale("log")
    _save(fig, P.plots / "data_distributions.png")
    print(pd.crosstab(df.label, df.source).reindex(LABELS).to_string()); print(pd.crosstab(df.label, df.script).reindex(LABELS).to_string())


def plot_training(P: Paths):
    import matplotlib.pyplot as plt
    if not (P.root / "history.json").exists():
        return
    h = json.load(open(P.root / "history.json"))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(h["step"], h["loss"], lw=.7); axs[0].set_title("train loss / step")
    axs[1].plot(range(1, len(h["val_macro_f1"]) + 1), h["val_macro_f1"], "o-", label="macro-F1"); axs[1].plot(range(1, len(h["val_mAP"]) + 1), h["val_mAP"], "s-", label="mAP")
    axs[1].set_title("validation (EMA weights)"); axs[1].set_xlabel("epoch"); axs[1].legend()
    axs[2].plot(h["step"], h["lr"]); axs[2].set_title("LR (top layer)")
    _save(fig, P.plots / "training_curves.png")


# %% ============================ 8. ONNX EXPORT ===============================
def export_onnx(cfg: Cfg, P: Paths):
    calib = json.load(open(P.root / "calibration.json"))
    tok, model = load_best(cfg, P)
    model = model.cpu().float().eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    with Timer("Export HF + ONNX"):
        hf = P.export / "hf_model"
        model.save_pretrained(hf, safe_serialization=True); tok.save_pretrained(hf)
        json.dump(calib, open(P.export / "calibration.json", "w"), indent=2)
        json.dump(dict(labels=LABELS, id2label=dict(enumerate(LABELS)), max_len=cfg.max_len), open(P.export / "label_mapping.json", "w"))
        sample = tok(["mujhe bohat udas hai", "میں آج بہت خوش ہوں اور سب کچھ ٹھیک چل رہا ہے"], return_tensors="pt", padding=True)
        onnx_fp32 = P.export / "model.onnx"
        kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17, do_constant_folding=True,
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}})
        try:
            torch.onnx.export(model, (sample["input_ids"], sample["attention_mask"]), str(onnx_fp32), dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(model, (sample["input_ids"], sample["attention_mask"]), str(onnx_fp32), **kw)
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
        onnx_int8 = P.export / "model.int8.onnx"
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)

    df = pd.read_parquet(P.corpus); te = df[df.split == "test"].sample(min(300, (df.split == "test").sum()), random_state=0)
    texts, rep = te.text.tolist(), {}
    with torch.no_grad():
        ref = predict_logits_cpu(model, tok, texts, cfg)
    for name, path in [("onnx_fp32", onnx_fp32), ("onnx_int8", onnx_int8)]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        t0, out = time.perf_counter(), []
        for s in range(0, len(texts), 16):
            enc = tok(texts[s:s + 16], truncation=True, max_length=cfg.max_len, padding=True, return_tensors="np")
            out.append(sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0])
        lat = (time.perf_counter() - t0) / len(texts) * 1000
        o = np.concatenate(out)
        agree = float((decide(1 / (1 + np.exp(-o))) == decide(1 / (1 + np.exp(-ref)))).all(1).mean())
        rep[name] = dict(size_mb=round(path.stat().st_size / 1e6, 1), ms_per_text_cpu=round(lat, 2), max_abs_logit_diff=float(np.abs(o - ref).max()), decision_agreement=agree)
        print(f"{name}: {rep[name]}")
    json.dump(rep, open(P.export / "onnx_report.json", "w"), indent=2)
    (P.export / "README.txt").write_text(
        "Usage:\n python train_urdu_emotion_local.py --run_name %s --stage predict --backend onnx-int8 --text \"mujhe <mask> lag raha hai\"\n"
        "ONNX inputs: input_ids, attention_mask (int64) -> logits[6]. Probabilities = sigmoid(logits / temperature); thresholds in calibration.json.\n"
        "Decision rule: p>=threshold per class; 'normal' only if no emotion fires; at least one label (see decide()).\n" % cfg.run_name, encoding="utf-8")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5)); ax.bar(list(rep), [v["ms_per_text_cpu"] for v in rep.values()], color=["#6366f1", "#10b981"]); ax.set_ylabel("ms / text (CPU)")
    _save(fig, P.plots / "onnx_latency.png")


@torch.no_grad()
def predict_logits_cpu(model, tok, texts, cfg):
    out = []
    for s in range(0, len(texts), 16):
        enc = tok(texts[s:s + 16], truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt")
        out.append(model(**enc).logits.numpy())
    return np.concatenate(out)


# %% ============================ 9. XAI =======================================
def word_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def integrated_gradients(model, tok, text, cls, cfg, steps=24):
    """Token attributions for logit[cls] (baseline = pad embeddings, specials kept) -> aggregated per whitespace word."""
    enc = tok(text, return_tensors="pt", truncation=True, max_length=cfg.max_len, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    ids, am = enc["input_ids"].to(Dev.device), enc["attention_mask"].to(Dev.device)
    emb = model.roberta.embeddings.word_embeddings
    base_ids = torch.full_like(ids, tok.pad_token_id)
    special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id)
    base_ids[special] = ids[special]
    x, b = emb(ids).detach(), emb(base_ids).detach()
    grads = torch.zeros_like(x)
    model.eval()
    for a in torch.linspace(1 / steps, 1, steps):
        xi = (b + a * (x - b)).requires_grad_(True)
        out = model(inputs_embeds=xi, attention_mask=am).logits[0, cls]
        grads += torch.autograd.grad(out, xi)[0]
    attr = ((x - b) * grads / steps).sum(-1)[0].detach().cpu().numpy()
    spans, wattr = word_spans(text), np.zeros(len(word_spans(text)))
    for (s, e), a in zip(offs, attr):
        if e > s:
            for k, (ws, we) in enumerate(spans):
                if ws <= s < we:
                    wattr[k] += a; break
    return [text[s:e] for s, e in spans], wattr


def occlusion(pred: EmotionPredictor, text, cls):
    words = text.split()
    base = pred.probs([text])[0][cls]
    var = [" ".join(words[:i] + words[i + 1:]) or "." for i in range(len(words))]
    return words, base - pred.probs(var)[:, cls]


def html_tokens(words, attr):
    m = float(np.abs(attr).max()) or 1.0
    spans = []
    for w, a in zip(words, attr):
        c = f"rgba(220,38,38,{min(abs(a) / m, 1):.2f})" if a > 0 else f"rgba(37,99,235,{min(abs(a) / m, 1):.2f})"
        spans.append(f"<span style='background:{c};padding:2px 4px;border-radius:4px;margin:1px;display:inline-block'>{_html.escape(w)}</span>")
    return " ".join(spans)


def run_xai(cfg: Cfg, P: Paths, df: pd.DataFrame):
    import matplotlib.pyplot as plt
    calib = json.load(open(P.root / "calibration.json"))
    tok, model = load_best(cfg, P)
    pred = EmotionPredictor(cfg, calib, model=model, tok=tok)
    te = df[df.split == "test"]
    lt = predict_logits(model, tok, te.text.tolist(), cfg)
    wrong = te[(decide(1 / (1 + np.exp(-lt / pred.T)), pred.thr) != (te[YC].values >= 0.5)).any(1)].head(3).text.tolist()
    items = [it for it in CHALLENGE if it["cat"] in ("negation", "masked", "long", "mixed")][:14] + [dict(cat="error", text=t, expect=[]) for t in wrong]
    html = ["<meta charset='utf-8'><body style='font-family:system-ui;max-width:980px;margin:2rem auto;line-height:1.9'>",
            "<h1>XAI report</h1><p><span style='background:rgba(220,38,38,.5)'>red</span> pushes TOWARD the predicted label, "
            "<span style='background:rgba(37,99,235,.5)'>blue</span> pushes AWAY. Integrated gradients (top) vs word occlusion (bottom).</p>"]
    with Timer("XAI (integrated gradients + occlusion)"):
        for n, it in enumerate(tqdm(items, desc="explain")):
            text = normalize_masks(it["text"], tok.mask_token)
            res = pred.run(it)
            top = LABELS.index(max(res["probs"], key=res["probs"].get))
            w1, a1 = integrated_gradients(model, tok, text, top, cfg)
            w2, a2 = occlusion(pred, text, top)
            extra = ""
            if "candidates" in res:
                extra = "<p><b>Hidden-word candidates:</b> " + ", ".join(f"{c['word']} ({c['p_mlm']}→{c['top']})" for c in res["candidates"]) + f"<br>direct(&lt;mask&gt;)={res['direct']}</p>"
            html.append(f"<h3>[{it['cat']}] {_html.escape(it['text'][:90])}</h3><p>pred <b>{res['labels']}</b> (top: {LABELS[top]}) expected {it['expect']}</p>"
                        f"<div dir='auto'>{html_tokens(w1, a1)}</div><div dir='auto'>{html_tokens(w2, a2)}</div>{extra}")
            if n < 8:
                fig, ax = plt.subplots(figsize=(8, 2.4)); ax.bar(range(len(w1)), a1, color=["#dc2626" if v > 0 else "#2563eb" for v in a1])
                ax.set_xticks(range(len(w1)), w1, rotation=60, ha="right", fontsize=7); ax.set_title(f"IG → {LABELS[top]}"); _save(fig, P.xai / f"ig_{n:02d}.png")
        # negation sensitivity: remove the negator and see if the decision changes
        neg_items = [it for it in CHALLENGE if it["cat"] == "negation"]
        flips = deltas = 0
        for it in neg_items:
            t0, t1 = it["text"], norm_text(NEG_RE.sub(" ", it["text"]))
            p0, p1 = pred.probs([t0])[0], pred.probs([t1])[0]
            flips += int(pred.labels(p0) != pred.labels(p1)); deltas += float(np.abs(p0 - p1).max())
        rep = dict(negation_items=len(neg_items), decision_flip_rate_when_negator_removed=flips / len(neg_items), mean_max_prob_shift=deltas / len(neg_items))
        html.append(f"<h2>Negation sensitivity</h2><pre>{json.dumps(rep, indent=2)}</pre>")
        print("negation sensitivity:", rep)
    (P.xai / "xai_report.html").write_text("\n".join(html), encoding="utf-8")
    json.dump(rep, open(P.xai / "negation_sensitivity.json", "w"), indent=2)
    print(f"XAI report -> {P.xai / 'xai_report.html'}")


# %% ============================ 10. MAIN =====================================
def cmd_predict(cfg: Cfg, P: Paths):
    calib = json.load(open(P.export / "calibration.json"))
    if cfg.backend == "torch":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(P.export / "hf_model")
        model = AutoModelForSequenceClassification.from_pretrained(P.export / "hf_model").to(Dev.device).eval()
        pred = EmotionPredictor(cfg, calib, model=model, tok=tok)
    else:
        pred = EmotionPredictor(cfg, calib, onnx_path=str(P.export / ("model.onnx" if cfg.backend == "onnx" else "model.int8.onnx")),
                                tokenizer_dir=str(P.export / "hf_model"))
    print(json.dumps(pred.run(dict(text=cfg.text, cat="")), indent=2, ensure_ascii=False))


def main(argv=None):
    cfg = parse_cfg(argv)
    P = Paths(cfg)
    set_seed(cfg.seed)
    setup_device()
    json.dump(asdict(cfg), open(P.root / "config.json", "w"), indent=2)
    stages = ["data", "train", "eval", "export", "xai"] if cfg.stage == "all" else [cfg.stage]
    if cfg.benchmark:
        stages = ["data", "train"]
    t_all = time.perf_counter()
    if "predict" in stages:
        return cmd_predict(cfg, P)
    df = get_corpus(cfg, P)
    if "data" in stages:
        from transformers import AutoTokenizer
        plot_data(df, AutoTokenizer.from_pretrained(cfg.base_model), P)
    if "train" in stages:
        with Timer("Train"):
            train(cfg, P, df)
        plot_training(P)
    if cfg.benchmark:
        return
    if "eval" in stages:
        evaluate(cfg, P, df)
    if "export" in stages:
        export_onnx(cfg, P)
    if "xai" in stages:
        run_xai(cfg, P, df)
    print(f"\nAll requested stages finished in {fmt_t(time.perf_counter() - t_all)}. Outputs: {P.root}")


if __name__ == "__main__":
    main()