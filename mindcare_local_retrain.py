"""
MindCare local text-model retraining pipeline
Target: Python 3.12 + Windows/Linux + NVIDIA RTX 3060 6GB (or CPU fallback)

Models:
  1) BiLSTM + Attention
  2) SBERT + BiLSTM (gated fusion; matches the training notebook architecture)

Input CSV:
  - required columns: clean_text (preferred) or text
  - required label column: label

Run:
  python mindcare_local_retrain.py
Optional environment variables:
  MINDCARE_DATA_PATH, MINDCARE_SAMPLE_SIZE, MINDCARE_EPOCHS,
  MINDCARE_OUTPUT_DIR, MINDCARE_SBERT_BATCH, MINDCARE_TRAIN_BATCH
"""
from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import hashlib
import json
import random
import shutil
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
SEED = 42
DATA_PATH = os.getenv("MINDCARE_DATA_PATH", "").strip()
OUTPUT_DIR = Path(os.getenv("MINDCARE_OUTPUT_DIR", "mindcare_outputs"))
CACHE_DIR = OUTPUT_DIR / "cache"
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "visualizations"
REPORT_DIR = OUTPUT_DIR / "reports"

# Start with 50k on the RTX 3060. Set to "none" to use all available training rows.
SAMPLE_SIZE_ENV = os.getenv("MINDCARE_SAMPLE_SIZE", "200000").strip().lower()
SAMPLE_SIZE = None if SAMPLE_SIZE_ENV in {"none", "all", ""} else int(SAMPLE_SIZE_ENV)

SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_VOCAB = 20000
MAX_LEN = 128
MIN_FREQ = 2
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.35

SBERT_BATCH_SIZE = int(os.getenv("MINDCARE_SBERT_BATCH", "10"))  # conservative for 6GB VRAM
TRAIN_BATCH_SIZE = int(os.getenv("MINDCARE_TRAIN_BATCH", "32"))
EVAL_BATCH_SIZE = 64
EPOCHS = int(os.getenv("MINDCARE_EPOCHS", "10"))
NUM_WORKERS = 0  # reliable on Windows
USE_AMP = True

# Existing MindCare mapping retained from mindcare_train.ipynb.
MINDCARE_LEVEL_MAP = {
    "normal": 0, "wellness": 0, "fitness": 0, "meditation": 0, "jokes": 0,
    "stress": 1, "mild stress": 1, "relationships": 1, "life stress": 1,
    "adhd": 2, "autism": 2, "behavioral": 2,
    "anxiety": 3, "health anxiety": 3, "social anxiety": 3,
    "depression": 4, "depressed": 4, "bipolar": 4, "ptsd": 4,
    "bpd": 5, "lonely": 5, "personality disorder": 5,
    "schizophrenia": 6, "addiction": 6, "alcoholism": 6,
    "suicidal": 7, "suicide": 7, "suicidewatch": 7,
}
LABEL_FIX = {"depressed": "depression", "sad": "depression",
             "panic": "anxiety", "suicide": "suicidal"}
LEVEL_NAMES = {
    0: "Normal", 1: "Mild Stress", 2: "Moderate Behavioral",
    3: "Anxiety", 4: "Depression / Mood Disorder",
    5: "Personality / Social Distress", 6: "Severe Clinical",
    7: "Crisis / Suicidal Risk",
}

for folder in (OUTPUT_DIR, CACHE_DIR, MODEL_DIR, PLOT_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.90, 0)
    torch.backends.cuda.matmul.allow_tf32 = True

print("=" * 88)
print("MINDCARE LOCAL RETRAINING")
print(f"Python: {os.sys.version.split()[0]} | PyTorch: {torch.__version__}")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print(f"Sample size: {SAMPLE_SIZE if SAMPLE_SIZE is not None else 'ALL TRAINING ROWS'}")
print(f"Batch sizes: SBERT={SBERT_BATCH_SIZE}, neural={TRAIN_BATCH_SIZE}, eval={EVAL_BATCH_SIZE}")
print("=" * 88)


# =============================================================================
# 2. DATA DISCOVERY, CLEANING, CLASS STATISTICS
# =============================================================================
def discover_csv() -> Path:
    if DATA_PATH:
        p = Path(DATA_PATH).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"MINDCARE_DATA_PATH does not exist: {p}")
        return p
    candidates = [
        Path("full_processed.csv"), Path("processed_data.csv"), Path("train.csv"),
        Path("data/full_processed.csv"), Path("datasets/full_processed.csv"),
        Path("data/processed_data.csv"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    found = sorted(Path.cwd().glob("*.csv"))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(
        "Could not identify the dataset CSV. Set MINDCARE_DATA_PATH to its full path, "
        "for example: set MINDCARE_DATA_PATH=D:\\MindCare\\full_processed.csv"
    )


def clean_text(value) -> str:
    if not isinstance(value, str):
        return ""
    value = value.lower().strip()
    # Keep letters, digits, apostrophes and spaces; URLs/usernames removed.
    import re
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"@\w+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


csv_path = discover_csv()
print(f"\n[DATA] Reading: {csv_path.resolve()}")
df_raw = pd.read_csv(csv_path, low_memory=False)
print(f"[DATA] Original shape: {df_raw.shape}")
print(f"[DATA] Columns: {df_raw.columns.tolist()}")

text_col = "clean_text" if "clean_text" in df_raw.columns else ("text" if "text" in df_raw.columns else None)
if text_col is None:
    raise KeyError("CSV needs a 'clean_text' or 'text' column.")
if "label" not in df_raw.columns:
    raise KeyError("CSV needs a 'label' column.")

df = pd.DataFrame({
    "text": df_raw[text_col].map(clean_text),
    "label": df_raw["label"].fillna("").astype(str).str.lower().str.strip()
})
df["label"] = df["label"].replace(LABEL_FIX)
df = df[(df["text"].str.len() > 10) & (df["label"] != "")].copy()
df["target"] = df["label"].map(MINDCARE_LEVEL_MAP)
unknown = sorted(df.loc[df["target"].isna(), "label"].unique().tolist())
if unknown:
    print(f"[DATA] Unmapped labels removed ({len(unknown)} unique): {unknown[:40]}")
df = df.dropna(subset=["target"]).copy()
df["target"] = df["target"].astype("int64")
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

if df.empty:
    raise ValueError("No rows remain after cleaning and label mapping. Check your CSV labels.")
counts = df["target"].value_counts().sort_index()
# A stratified split requires at least two samples per class.
valid_classes = counts[counts >= 10].index
removed_classes = counts[counts < 3].to_dict()
if removed_classes:
    print(f"[DATA] Removing classes with fewer than 10 rows: {removed_classes}")
df = df[df["target"].isin(valid_classes)].reset_index(drop=True)

class_ids = sorted(df["target"].unique().tolist())
class_names = [LEVEL_NAMES.get(i, str(i)) for i in class_ids]
id_to_position = {class_id: pos for pos, class_id in enumerate(class_ids)}
# Keep target ids contiguous for CrossEntropyLoss; save original level IDs separately.
df["target_id"] = df["target"].map(id_to_position).astype("int64")
num_classes = len(class_ids)
if num_classes < 2:
    raise ValueError("At least two mapped classes are required for classification.")

print(f"\n[DATA] Cleaned dataset shape: {df.shape}")
print(f"[DATA] Number of classes: {num_classes}")
print("[DATA] Class statistics:")
class_stats = df.groupby(["target", "label"]).size().reset_index(name="samples")
class_stats.to_csv(REPORT_DIR / "class_statistics.csv", index=False)
print(class_stats.to_string(index=False))
plt.figure(figsize=(12, 6))
sns.barplot(data=class_stats, x="label", y="samples")
plt.xticks(rotation=40, ha="right")
plt.title("MindCare — Full Dataset Class Distribution")
plt.xlabel("Original dataset label")
plt.ylabel("Number of samples")
plt.tight_layout()
plt.savefig(PLOT_DIR / "class_distribution_full.png", dpi=160)
plt.close()


# =============================================================================
# 3. FIXED STRATIFIED SPLITS — SAMPLE TRAIN ONLY
# =============================================================================
all_idx = np.arange(len(df))
train_idx, temp_idx = train_test_split(
    all_idx, test_size=0.20, random_state=SEED, stratify=df["target_id"].to_numpy()
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, random_state=SEED,
    stratify=df["target_id"].to_numpy()[temp_idx]
)

train_frame = df.iloc[train_idx].reset_index(drop=True)
val_frame = df.iloc[val_idx].reset_index(drop=True)
test_frame = df.iloc[test_idx].reset_index(drop=True)

if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(train_frame):
    # Stratified sampling within training only; validation/test remain fixed.
    sample_n = max(SAMPLE_SIZE, num_classes)
    if sample_n >= len(train_frame):
        selected_train = train_frame
    else:
        selected_train, _ = train_test_split(
            train_frame, train_size=sample_n, random_state=SEED,
            stratify=train_frame["target_id"]
        )
        selected_train = selected_train.reset_index(drop=True)
else:
    selected_train = train_frame

X_train = selected_train["text"].tolist()
y_train = selected_train["target_id"].to_numpy(dtype=np.int64)
X_val = val_frame["text"].tolist()
y_val = val_frame["target_id"].to_numpy(dtype=np.int64)
X_test = test_frame["text"].tolist()
y_test = test_frame["target_id"].to_numpy(dtype=np.int64)

print("\n[SPLIT] Shapes:")
print(f"  X_train: {len(X_train):,} | y_train: {y_train.shape}")
print(f"  X_val:   {len(X_val):,} | y_val:   {y_val.shape}")
print(f"  X_test:  {len(X_test):,} | y_test:  {y_test.shape}")
for split_name, yy in (("Train", y_train), ("Validation", y_val), ("Test", y_test)):
    print(f"[SPLIT] {split_name} class counts: {np.bincount(yy, minlength=num_classes).tolist()}")


# =============================================================================
# 4. TRAIN-ONLY WORD VOCABULARY AND TOKEN IDS
# =============================================================================
print("\n[TOKENIZER] Building vocabulary from training data only...")
word_counts = Counter()
for text in X_train:
    tokens = text.split()
    word_counts.update(tokens)
    word_counts.update(f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1))

vocab_words = sorted(
    (word for word, count in word_counts.items() if count >= MIN_FREQ),
    key=lambda word: (-word_counts[word], word)
)[:MAX_VOCAB - 2]
vocab = ["<PAD>", "<OOV>"] + vocab_words
word2idx = {word: i for i, word in enumerate(vocab)}

def encode_texts(texts: list[str]) -> np.ndarray:
    encoded = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = text.split()
        features = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        ids = [word2idx.get(token, 1) for token in features[:MAX_LEN]]
        encoded[row, :len(ids)] = ids
    return encoded

X_train_ids = encode_texts(X_train)
X_val_ids = encode_texts(X_val)
X_test_ids = encode_texts(X_test)
print(f"[TOKENIZER] Vocabulary: {len(vocab):,}")
print(f"[SHAPE] X_train_ids={X_train_ids.shape}, X_val_ids={X_val_ids.shape}, X_test_ids={X_test_ids.shape}")
with open(MODEL_DIR / "vocab.json", "w", encoding="utf-8") as f:
    json.dump(word2idx, f, ensure_ascii=False)


# =============================================================================
# 5. SBERT EMBEDDING EXTRACTION WITH SAFE CACHE
# =============================================================================
try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError("Install sentence-transformers in your Python 3.12 environment: "
                      "pip install sentence-transformers") from exc

print(f"\n[SBERT] Loading {SBERT_MODEL_NAME} on {DEVICE}...")
sbert = SentenceTransformer(SBERT_MODEL_NAME, device=str(DEVICE))
sbert_dim = sbert.get_sentence_embedding_dimension()
print(f"[SBERT] Embedding dimension: {sbert_dim}")

def text_fingerprint(texts: list[str], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(str(len(texts)).encode("ascii"))
    # Hash all rows so cache cannot silently reuse a different split.
    for item in texts:
        h.update(item.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:20]

def encode_sbert(texts: list[str], split_name: str) -> np.ndarray:
    fingerprint = text_fingerprint(texts, SBERT_MODEL_NAME)
    cache_file = CACHE_DIR / f"{split_name}_{fingerprint}.npy"
    if cache_file.exists():
        arr = np.load(cache_file, mmap_mode="r")
        if arr.shape == (len(texts), sbert_dim):
            print(f"[SBERT] Loaded cache {cache_file.name}, shape={arr.shape}")
            return np.asarray(arr, dtype=np.float32)
        print("[SBERT] Cache shape mismatch; regenerating.")
    print(f"[SBERT] Encoding {len(texts):,} {split_name} samples...")
    started = time.perf_counter()
    arr = sbert.encode(
        texts, batch_size=SBERT_BATCH_SIZE, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)
    np.save(cache_file, arr)
    print(f"[SBERT] {split_name} embeddings: {arr.shape}, "
          f"{arr.nbytes / 1024**2:.1f} MB, {((time.perf_counter()-started)/60):.1f} min")
    return arr

train_emb = encode_sbert(X_train, "train")
val_emb = encode_sbert(X_val, "val")
test_emb = encode_sbert(X_test, "test")
print(f"[SHAPE] train_emb={train_emb.shape}, val_emb={val_emb.shape}, test_emb={test_emb.shape}")
# Release encoder memory before neural training; inference wrapper reloads it later.
del sbert
gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()


# =============================================================================
# 6. DATASETS / LOADERS
# =============================================================================
class MindCareDataset(Dataset):
    def __init__(self, ids, labels, embeddings=None):
        self.ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        self.embeddings = (torch.as_tensor(np.asarray(embeddings), dtype=torch.float32)
                           if embeddings is not None else None)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        if self.embeddings is None:
            return self.ids[idx], self.labels[idx]
        return self.ids[idx], self.embeddings[idx], self.labels[idx]

pin_memory = DEVICE.type == "cuda"
def make_loaders(use_sbert: bool):
    tr = MindCareDataset(X_train_ids, y_train, train_emb if use_sbert else None)
    va = MindCareDataset(X_val_ids, y_val, val_emb if use_sbert else None)
    te = MindCareDataset(X_test_ids, y_test, test_emb if use_sbert else None)
    return (
        DataLoader(tr, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                   pin_memory=pin_memory),
        DataLoader(va, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                   pin_memory=pin_memory),
        DataLoader(te, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                   pin_memory=pin_memory),
    )

train_dl, val_dl, test_dl = make_loaders(False)
ens_train_dl, ens_val_dl, ens_test_dl = make_loaders(True)
print(f"[LOADERS] Neural batch={TRAIN_BATCH_SIZE}, eval batch={EVAL_BATCH_SIZE}")


# =============================================================================
# 7. MODELS — MATCH THE PROJECT'S NOTEBOOK DESIGN
# =============================================================================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)
    def forward(self, sequence, mask):
        scores = self.attn(sequence).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return context, weights


class BiLSTMAttention(nn.Module):
    """Embedding -> BiLSTM -> masked attention -> MLP classifier."""
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes,
                 num_layers=2, dropout=0.35):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = AttentionLayer(hidden_dim * 2)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, n_classes)

    def forward(self, ids, return_attention=False):
        mask = ids.ne(0)
        x = self.embedding_dropout(self.embed(ids))
        sequence, _ = self.bilstm(x)
        context, attention = self.attention(sequence, mask)
        x = self.layer_norm(context)
        x = self.dropout(F.gelu(self.fc1(self.dropout(x))))
        x = self.dropout(F.gelu(self.fc2(x)))
        logits = self.fc3(x)
        return (logits, attention) if return_attention else logits


class SBERTBiLSTMEnsemble(nn.Module):
    """
    Two-branch gated fusion:
      token IDs -> Embedding -> BiLSTM -> Attention -> 512-d context
      SBERT 384-d vector -> projection -> 512-d semantic vector
      learned two-way gate -> weighted sum -> classifier
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, sbert_size, n_classes,
                 num_layers=2, dropout=0.35):
        super().__init__()
        text_dim = hidden_dim * 2
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = AttentionLayer(text_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.sbert_proj = nn.Sequential(
            nn.Linear(sbert_size, text_dim), nn.GELU(),
            nn.LayerNorm(text_dim), nn.Dropout(dropout)
        )
        self.gate = nn.Sequential(
            nn.Linear(text_dim * 2, 64), nn.ReLU(),
            nn.Linear(64, 2), nn.Softmax(dim=-1)
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(text_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, n_classes)

    def forward(self, ids, sbert_vectors, return_attention=False):
        mask = ids.ne(0)
        x = self.embedding_dropout(self.embed(ids))
        sequence, _ = self.bilstm(x)
        context, attention = self.attention(sequence, mask)
        context = self.text_norm(context)
        semantic = self.sbert_proj(sbert_vectors)
        gate = self.gate(torch.cat([context, semantic], dim=-1))
        fused = gate[:, 0:1] * context + gate[:, 1:2] * semantic
        x = self.dropout(F.gelu(self.fc1(self.dropout(fused))))
        x = self.dropout(F.gelu(self.fc2(x)))
        logits = self.fc3(x)
        return (logits, attention, gate) if return_attention else logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

bilstm_model = BiLSTMAttention(
    len(vocab), EMBED_DIM, HIDDEN_DIM, num_classes, NUM_LAYERS, DROPOUT
).to(DEVICE)
ensemble_model = SBERTBiLSTMEnsemble(
    len(vocab), EMBED_DIM, HIDDEN_DIM, sbert_dim, num_classes, NUM_LAYERS, DROPOUT
).to(DEVICE)

print("\n[ARCHITECTURE] BiLSTM + Attention")
print(bilstm_model)
print(f"[ARCHITECTURE] Trainable parameters: {count_parameters(bilstm_model):,}")
print("[ARCHITECTURE] SBERT + BiLSTM gated ensemble")
print(ensemble_model)
print(f"[ARCHITECTURE] Trainable parameters: {count_parameters(ensemble_model):,}")

# Print input/output shapes at each branch using a single safe dummy batch.
with torch.no_grad():
    dummy_ids = torch.zeros((2, MAX_LEN), dtype=torch.long, device=DEVICE)
    dummy_ids[:, :5] = torch.tensor([2, 3, 4, 5, 6], device=DEVICE)
    dummy_emb = torch.zeros((2, sbert_dim), dtype=torch.float32, device=DEVICE)
    a_logits, a_attn = bilstm_model(dummy_ids, return_attention=True)
    e_logits, e_attn, e_gate = ensemble_model(dummy_ids, dummy_emb, return_attention=True)
    print("\n[SHAPES] BiLSTM+Attention:")
    print(f"  token IDs: {tuple(dummy_ids.shape)} -> embedding: (2, {MAX_LEN}, {EMBED_DIM})")
    print(f"  BiLSTM sequence: (2, {MAX_LEN}, {HIDDEN_DIM*2})")
    print(f"  attention weights: {tuple(a_attn.shape)} | context: (2, {HIDDEN_DIM*2})")
    print(f"  logits: {tuple(a_logits.shape)}")
    print("[SHAPES] SBERT+BiLSTM:")
    print(f"  token IDs: {tuple(dummy_ids.shape)} | SBERT input: {tuple(dummy_emb.shape)}")
    print(f"  text context: (2, {HIDDEN_DIM*2}) | projected SBERT: (2, {HIDDEN_DIM*2})")
    print(f"  gate: {tuple(e_gate.shape)} | fused vector: (2, {HIDDEN_DIM*2})")
    print(f"  attention: {tuple(e_attn.shape)} | logits: {tuple(e_logits.shape)}")


# =============================================================================
# 8. TRAIN / VALIDATE / CHECKPOINT EACH EPOCH
# =============================================================================
class_weights_np = compute_class_weight(
    class_weight="balanced", classes=np.arange(num_classes), y=y_train
).astype(np.float32)
class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda" and USE_AMP))

def batch_to_device(batch, with_sbert):
    if with_sbert:
        ids, emb, labels = batch
        return (ids.to(DEVICE, non_blocking=True),
                emb.to(DEVICE, non_blocking=True),
                labels.to(DEVICE, non_blocking=True))
    ids, labels = batch
    return ids.to(DEVICE, non_blocking=True), None, labels.to(DEVICE, non_blocking=True)

def run_eval(model, loader, with_sbert=False, collect_attention=False):
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    preds, labels_all, probs_all = [], [], []
    attention_example = None
    with torch.inference_mode():
        for batch in loader:
            ids, emb, labels = batch_to_device(batch, with_sbert)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda" and USE_AMP)):
                if collect_attention and with_sbert:
                    logits, attention, _ = model(ids, emb, return_attention=True)
                    if attention_example is None:
                        attention_example = (ids[0].detach().cpu().numpy(),
                                             attention[0].detach().float().cpu().numpy())
                elif collect_attention:
                    logits, attention = model(ids, return_attention=True)
                    if attention_example is None:
                        attention_example = (ids[0].detach().cpu().numpy(),
                                             attention[0].detach().float().cpu().numpy())
                else:
                    logits = model(ids, emb) if with_sbert else model(ids)
                loss = criterion(logits, labels)
            prob = torch.softmax(logits.float(), dim=-1)
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_n += labels.size(0)
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
            labels_all.extend(labels.cpu().numpy().tolist())
            probs_all.extend(prob.cpu().numpy().tolist())
    return (total_loss / max(total_n, 1), total_correct / max(total_n, 1),
            np.asarray(preds), np.asarray(labels_all), np.asarray(probs_all), attention_example)

def train_one_model(model, train_loader, valid_loader, model_name, with_sbert, epochs, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_macro_f1": [], "epoch_seconds": []}
    best_f1 = -1.0
    best_path = MODEL_DIR / f"{model_name}_best.pt"
    last_path = MODEL_DIR / f"{model_name}_last.pt"

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for batch in train_loader:
            ids, emb, labels = batch_to_device(batch, with_sbert)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda" and USE_AMP)):
                logits = model(ids, emb) if with_sbert else model(ids)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = loss_sum / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc, val_pred, val_true, _, _ = run_eval(
            model, valid_loader, with_sbert=with_sbert
        )
        val_macro_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        epoch_seconds = time.perf_counter() - started
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)
        history["epoch_seconds"].append(epoch_seconds)

        # Save epoch checkpoint immediately; best chosen using validation macro-F1.
        checkpoint = {
            "epoch": epoch, "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history, "best_val_macro_f1": max(best_f1, val_macro_f1),
        }
        torch.save(checkpoint, last_path)
        torch.save(checkpoint, MODEL_DIR / f"{model_name}_epoch_{epoch:02d}.pt")
        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            torch.save(checkpoint, best_path)
            torch.save(model.state_dict(), MODEL_DIR / f"{model_name}_state_dict.pt")

        scheduler.step()
        avg_epoch = float(np.mean(history["epoch_seconds"]))
        eta_min = avg_epoch * (epochs - epoch) / 60
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
            f"loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_macroF1={val_macro_f1:.4f} | {epoch_seconds/60:.1f} min | "
            f"ETA {eta_min:.1f} min"
        )
        # A compact JSON history is durable even if a later model fails.
        (REPORT_DIR / f"{model_name}_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    best_checkpoint = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    return model, history, best_path


# =============================================================================
# 9. TRAIN MODEL 1 — BILSTM + ATTENTION
# =============================================================================
# print("\n" + "=" * 88)
# print("TRAINING MODEL 1: BiLSTM + Attention")
# print("=" * 88)
# bilstm_model, bilstm_history, bilstm_best_path = train_one_model(
#     bilstm_model, train_dl, val_dl, "bilstm_attention",
#     with_sbert=False, epochs=EPOCHS, lr=3e-4
# )
# b_loss, b_acc, b_pred, b_true, b_probs, b_attn_example = run_eval(
#     bilstm_model, test_dl, with_sbert=False, collect_attention=True
# )
# print(f"[TEST] BiLSTM+Attention accuracy={accuracy_score(b_true, b_pred):.4f} "
#       f"macroF1={f1_score(b_true, b_pred, average='macro', zero_division=0):.4f} "
#       f"weightedF1={f1_score(b_true, b_pred, average='weighted', zero_division=0):.4f}")
# # Durable model-only archive before starting the next model.
# shutil.make_archive(str(OUTPUT_DIR.parent / "MindCare_BiLSTM_Attention_Checkpoint"),
#                     "zip", root_dir=str(OUTPUT_DIR))


# # =============================================================================
# # 10. TRAIN MODEL 2 — SBERT + BILSTM GATED FUSION
# # =============================================================================
# print("\n" + "=" * 88)
# print("TRAINING MODEL 2: SBERT + BiLSTM gated fusion")
# print("=" * 88)
# ensemble_model, ensemble_history, ensemble_best_path = train_one_model(
#     ensemble_model, ens_train_dl, ens_val_dl, "sbert_bilstm_ensemble",
#     with_sbert=True, epochs=EPOCHS, lr=2e-4
# )
# e_loss, e_acc, e_pred, e_true, e_probs, e_attn_example = run_eval(
#     ensemble_model, ens_test_dl, with_sbert=True, collect_attention=True
# )
# print(f"[TEST] SBERT+BiLSTM accuracy={accuracy_score(e_true, e_pred):.4f} "
#       f"macroF1={f1_score(e_true, e_pred, average='macro', zero_division=0):.4f} "
#       f"weightedF1={f1_score(e_true, e_pred, average='weighted', zero_division=0):.4f}")
# shutil.make_archive(str(OUTPUT_DIR.parent / "MindCare_SBiLSTM_Checkpoint"),
#                     "zip", root_dir=str(OUTPUT_DIR))


# # =============================================================================
# # 11. METRICS, CLASS REPORTS, CONFUSION MATRICES, CURVES
# # =============================================================================
# def save_evaluation(name, y_true, y_pred, y_prob):
#     report = classification_report(
#         y_true, y_pred, labels=np.arange(num_classes), target_names=class_names,
#         output_dict=True, zero_division=0
#     )
#     pd.DataFrame(report).transpose().to_csv(REPORT_DIR / f"{name}_classification_report.csv")
#     (REPORT_DIR / f"{name}_classification_report.json").write_text(
#         json.dumps(report, indent=2), encoding="utf-8"
#     )
#     cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
#     plt.figure(figsize=(11, 9))
#     sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#                 xticklabels=class_names, yticklabels=class_names)
#     plt.title(f"MindCare — {name} Confusion Matrix")
#     plt.xlabel("Predicted"); plt.ylabel("Actual")
#     plt.xticks(rotation=40, ha="right")
#     plt.tight_layout()
#     plt.savefig(PLOT_DIR / f"{name}_confusion_matrix.png", dpi=170)
#     plt.close()
#     per_class = precision_recall_fscore_support(
#         y_true, y_pred, labels=np.arange(num_classes), zero_division=0
#     )
#     pd.DataFrame({
#         "class": class_names, "precision": per_class[0],
#         "recall": per_class[1], "f1": per_class[2], "support": per_class[3]
#     }).to_csv(REPORT_DIR / f"{name}_per_class_metrics.csv", index=False)
#     return {
#         "accuracy": float(accuracy_score(y_true, y_pred)),
#         "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
#         "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
#         "macro_precision": float(precision_recall_fscore_support(
#             y_true, y_pred, average="macro", zero_division=0)[0]),
#         "macro_recall": float(precision_recall_fscore_support(
#             y_true, y_pred, average="macro", zero_division=0)[1]),
#     }

# b_metrics = save_evaluation("bilstm_attention", b_true, b_pred, b_probs)
# e_metrics = save_evaluation("sbert_bilstm_ensemble", e_true, e_pred, e_probs)
# comparison = pd.DataFrame([
#     {"model": "BiLSTM + Attention", **b_metrics},
#     {"model": "SBERT + BiLSTM", **e_metrics},
# ])
# comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
# print("\n[COMPARISON]")
# print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# for name, hist, color in [
#     ("BiLSTM + Attention", bilstm_history, None),
#     ("SBERT + BiLSTM", ensemble_history, None),
# ]:
#     axes[0, 0].plot(hist["train_loss"], label=f"{name} train")
#     axes[0, 0].plot(hist["val_loss"], linestyle="--", label=f"{name} val")
#     axes[0, 1].plot(hist["train_acc"], label=f"{name} train")
#     axes[0, 1].plot(hist["val_acc"], linestyle="--", label=f"{name} val")
#     axes[1, 0].plot(hist["val_macro_f1"], label=name)
# axes[0, 0].set_title("Training / Validation Loss")
# axes[0, 1].set_title("Training / Validation Accuracy")
# axes[1, 0].set_title("Validation Macro-F1")
# axes[1, 1].bar(comparison["model"], comparison["macro_f1"])
# axes[1, 1].set_title("Test Macro-F1 Comparison")
# for ax in axes.flat:
#     ax.set_xlabel("Epoch / Model")
#     ax.legend(fontsize=8)
#     ax.grid(alpha=0.2)
# plt.tight_layout()
# plt.savefig(PLOT_DIR / "training_and_comparison_curves.png", dpi=170)
# plt.close()

# # Per-class metric comparison plot.
# metric_long = comparison.melt(id_vars="model",
#     value_vars=["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"],
#     var_name="metric", value_name="score")
# plt.figure(figsize=(12, 6))
# sns.barplot(data=metric_long, x="metric", y="score", hue="model")
# plt.ylim(0, 1)
# plt.title("MindCare Model Evaluation Comparison")
# plt.tight_layout()
# plt.savefig(PLOT_DIR / "model_metrics_comparison.png", dpi=170)
# plt.close()

# =============================================================================
# 9 & 10. LOAD SAVED CHECKPOINTS (NO RETRAIN) OR TRAIN MODELS
# =============================================================================
SKIP_TRAIN = os.getenv("MINDCARE_SKIP_TRAIN", "1").strip().lower() in {"1", "true", "yes"}
# Optional override folder if your stored .pt files sit outside mindcare_outputs/models
EXTERNAL_CKPT_DIR = Path(os.getenv("MINDCARE_CKPT_DIR", "")).expanduser() if os.getenv("MINDCARE_CKPT_DIR") else None

def find_checkpoint(model_name: str) -> Optional[Path]:
    search_dirs = [d for d in (EXTERNAL_CKPT_DIR, MODEL_DIR, Path("models")) if d is not None and d.exists()]
    candidates = [
        f"{model_name}_best.pt",
        f"{model_name}_state_dict.pt",
        f"{model_name}_last.pt",
    ]
    for folder in search_dirs:
        for fname in candidates:
            p = folder / fname
            if p.is_file():
                return p
    return None

def load_model_and_history(model, model_name: str):
    ckpt_path = find_checkpoint(model_name)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    hist_path = REPORT_DIR / f"{model_name}_history.json"
    if hist_path.is_file():
        try:
            loaded_hist = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hist, dict):
                history = loaded_hist
        except Exception as exc:
            print(f"[LOAD] Warning: could not parse {hist_path}: {exc}")

    if ckpt_path is None:
        print(f"[LOAD] No saved checkpoint found for '{model_name}'.")
        return None, history, None

    raw = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        if isinstance(raw.get("history"), dict) and raw["history"].get("val_macro_f1"):
            history = raw["history"]
    elif isinstance(raw, dict):
        state_dict = raw
    else:
        raise ValueError(f"Unrecognized checkpoint format in {ckpt_path}: {type(raw)}")

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    print(f"[LOAD] Loaded '{model_name}' weights from: {ckpt_path.resolve()}")
    return model, history, ckpt_path


# --- Model 1: BiLSTM + Attention ---
b_loss = b_acc = None
b_pred = b_true = b_probs = b_attn_example = None
bilstm_best_path = None
bilstm_loaded = False

if SKIP_TRAIN:
    loaded_b, bilstm_history, bilstm_best_path = load_model_and_history(bilstm_model, "bilstm_attention")
    if loaded_b is not None:
        bilstm_model = loaded_b
        bilstm_loaded = True
else:
    print("\n" + "=" * 88)
    print("TRAINING MODEL 1: BiLSTM + Attention")
    print("=" * 88)
    bilstm_model, bilstm_history, bilstm_best_path = train_one_model(
        bilstm_model, train_dl, val_dl, "bilstm_attention",
        with_sbert=False, epochs=EPOCHS, lr=3e-4
    )
    bilstm_loaded = True
    shutil.make_archive(str(OUTPUT_DIR.parent / "MindCare_BiLSTM_Attention_Checkpoint"),
                        "zip", root_dir=str(OUTPUT_DIR))

if bilstm_loaded:
    b_loss, b_acc, b_pred, b_true, b_probs, b_attn_example = run_eval(
        bilstm_model, test_dl, with_sbert=False, collect_attention=True
    )
    print(f"[TEST] BiLSTM+Attention accuracy={accuracy_score(b_true, b_pred):.4f} "
          f"macroF1={f1_score(b_true, b_pred, average='macro', zero_division=0):.4f} "
          f"weightedF1={f1_score(b_true, b_pred, average='weighted', zero_division=0):.4f}")


# --- Model 2: SBERT + BiLSTM Gated Fusion ---
e_loss = e_acc = None
e_pred = e_true = e_probs = e_attn_example = None
ensemble_best_path = None
ensemble_loaded = False

if SKIP_TRAIN:
    loaded_e, ensemble_history, ensemble_best_path = load_model_and_history(
        ensemble_model, "sbert_bilstm_ensemble"
    )
    if loaded_e is not None:
        ensemble_model = loaded_e
        ensemble_loaded = True
else:
    print("\n" + "=" * 88)
    print("TRAINING MODEL 2: SBERT + BiLSTM gated fusion")
    print("=" * 88)
    ensemble_model, ensemble_history, ensemble_best_path = train_one_model(
        ensemble_model, ens_train_dl, ens_val_dl, "sbert_bilstm_ensemble",
        with_sbert=True, epochs=EPOCHS, lr=2e-4
    )
    ensemble_loaded = True
    shutil.make_archive(str(OUTPUT_DIR.parent / "MindCare_SBiLSTM_Checkpoint"),
                        "zip", root_dir=str(OUTPUT_DIR))

if ensemble_loaded:
    e_loss, e_acc, e_pred, e_true, e_probs, e_attn_example = run_eval(
        ensemble_model, ens_test_dl, with_sbert=True, collect_attention=True
    )
    print(f"[TEST] SBERT+BiLSTM accuracy={accuracy_score(e_true, e_pred):.4f} "
          f"macroF1={f1_score(e_true, e_pred, average='macro', zero_division=0):.4f} "
          f"weightedF1={f1_score(e_true, e_pred, average='weighted', zero_division=0):.4f}")

if not bilstm_loaded and not ensemble_loaded:
    raise RuntimeError(
        "No checkpoints were found for either model and MINDCARE_SKIP_TRAIN=1. "
        "Place .pt files in mindcare_outputs/models (or set MINDCARE_CKPT_DIR) or set MINDCARE_SKIP_TRAIN=0."
    )


# =============================================================================
# 11. METRICS, CLASS REPORTS, CONFUSION MATRICES, CURVES (SAFE FOR 1 OR 2 MODELS)
# =============================================================================
def save_evaluation(name, y_true, y_pred, y_prob):
    report = classification_report(
        y_true, y_pred, labels=np.arange(num_classes), target_names=class_names,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(REPORT_DIR / f"{name}_classification_report.csv")
    (REPORT_DIR / f"{name}_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"MindCare — {name} Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{name}_confusion_matrix.png", dpi=170)
    plt.close()
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), zero_division=0
    )
    pd.DataFrame({
        "class": class_names, "precision": per_class[0],
        "recall": per_class[1], "f1": per_class[2], "support": per_class[3]
    }).to_csv(REPORT_DIR / f"{name}_per_class_metrics.csv", index=False)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)[1]),
    }

b_metrics = save_evaluation("bilstm_attention", b_true, b_pred, b_probs) if bilstm_loaded else None
e_metrics = save_evaluation("sbert_bilstm_ensemble", e_true, e_pred, e_probs) if ensemble_loaded else None

comparison_rows = []
if b_metrics is not None:
    comparison_rows.append({"model": "BiLSTM + Attention", **b_metrics})
if e_metrics is not None:
    comparison_rows.append({"model": "SBERT + BiLSTM", **e_metrics})

comparison = pd.DataFrame(comparison_rows)
comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
print("\n[COMPARISON]")
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
plotted_history = False
history_items = []
if bilstm_loaded and bilstm_history.get("val_macro_f1"):
    history_items.append(("BiLSTM + Attention", bilstm_history))
if ensemble_loaded and ensemble_history.get("val_macro_f1"):
    history_items.append(("SBERT + BiLSTM", ensemble_history))

for name, hist in history_items:
    plotted_history = True
    axes[0, 0].plot(hist["train_loss"], label=f"{name} train")
    axes[0, 0].plot(hist["val_loss"], linestyle="--", label=f"{name} val")
    axes[0, 1].plot(hist["train_acc"], label=f"{name} train")
    axes[0, 1].plot(hist["val_acc"], linestyle="--", label=f"{name} val")
    axes[1, 0].plot(hist["val_macro_f1"], label=name)

axes[0, 0].set_title("Training / Validation Loss")
axes[0, 1].set_title("Training / Validation Accuracy")
axes[1, 0].set_title("Validation Macro-F1")
axes[1, 1].bar(comparison["model"], comparison["macro_f1"])
axes[1, 1].set_title("Test Macro-F1 Comparison")
for ax in axes.flat:
    ax.set_xlabel("Epoch / Model")
    if plotted_history or ax is axes[1, 1]:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(PLOT_DIR / "training_and_comparison_curves.png", dpi=170)
plt.close()

metric_long = comparison.melt(
    id_vars="model",
    value_vars=["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"],
    var_name="metric", value_name="score"
)
plt.figure(figsize=(12, 6))
sns.barplot(data=metric_long, x="metric", y="score", hue="model")
plt.ylim(0, 1)
plt.title("MindCare Model Evaluation Comparison")
plt.tight_layout()
plt.savefig(PLOT_DIR / "model_metrics_comparison.png", dpi=170)
plt.close()


# =============================================================================
# 12. ATTENTION VISUALIZATION FOR EXAMPLE TEST TEXT
# =============================================================================
def plot_attention(example, source_text, filename, title):
    if example is None:
        return
    ids, weights = example
    reverse_vocab = {v: k for k, v in word2idx.items()}
    token_pairs = [(reverse_vocab.get(int(i), "<OOV>"), float(w))
                   for i, w in zip(ids, weights) if int(i) != 0]
    if not token_pairs:
        print(f"[ATTENTION] No non-padding tokens for {title}")
        return
    tokens, vals = zip(*token_pairs)
    plt.figure(figsize=(max(10, len(tokens) * 0.42), 4.5))
    sns.heatmap(np.asarray(vals)[None, :], cmap="YlOrRd",
                xticklabels=tokens, yticklabels=["Attention"])
    plt.title(title)
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=180)
    plt.close()
    print(f"[ATTENTION] Saved {filename}")
    print(f"[ATTENTION] Source text: {source_text[:300]}")

plot_attention(b_attn_example, X_test[0], "bilstm_attention_heatmap.png",
               "BiLSTM + Attention — Example Token Weights")
plot_attention(e_attn_example, X_test[0], "sbert_bilstm_attention_heatmap.png",
               "SBERT + BiLSTM — Text-Branch Attention Weights")


# # =============================================================================
# # 13. LIME TEXT EXPLANATIONS (SMALL NUMBER OF EXAMPLES)
# # =============================================================================
# def run_lime_explanations():
#     try:
#         from lime.lime_text import LimeTextExplainer
#     except Exception as exc:
#         print(f"[LIME] Skipped; install lime: pip install lime. Reason: {exc}")
#         return
#     try:
#         from sentence_transformers import SentenceTransformer
#         encoder = SentenceTransformer(SBERT_MODEL_NAME, device=str(DEVICE))
#         explainer = LimeTextExplainer(class_names=class_names)

#         def predict_bilstm(texts):
#             ids = encode_texts([clean_text(x) for x in texts])
#             ds = MindCareDataset(ids, np.zeros(len(ids), dtype=np.int64))
#             dl = DataLoader(ds, batch_size=16, shuffle=False)
#             outputs = []
#             bilstm_model.eval()
#             with torch.inference_mode():
#                 for batch_ids, _ in dl:
#                     logits = bilstm_model(batch_ids.to(DEVICE))
#                     outputs.extend(torch.softmax(logits, dim=-1).cpu().numpy())
#             return np.asarray(outputs)

#         def predict_ensemble(texts):
#             clean = [clean_text(x) for x in texts]
#             ids = encode_texts(clean)
#             vectors = encoder.encode(clean, batch_size=SBERT_BATCH_SIZE,
#                 show_progress_bar=False, convert_to_numpy=True,
#                 normalize_embeddings=True).astype(np.float32)
#             ds = MindCareDataset(ids, np.zeros(len(ids), dtype=np.int64), vectors)
#             dl = DataLoader(ds, batch_size=16, shuffle=False)
#             outputs = []
#             ensemble_model.eval()
#             with torch.inference_mode():
#                 for batch_ids, batch_emb, _ in dl:
#                     logits = ensemble_model(batch_ids.to(DEVICE), batch_emb.to(DEVICE))
#                     outputs.extend(torch.softmax(logits, dim=-1).cpu().numpy())
#             return np.asarray(outputs)

#         sample = X_test[0]
#         for model_name, predict_fn in [
#             ("bilstm_attention", predict_bilstm),
#             ("sbert_bilstm_ensemble", predict_ensemble),
#         ]:
#             print(f"[LIME] Explaining one test sample for {model_name}...")
#             exp = explainer.explain_instance(
#                 sample, predict_fn, num_features=12, num_samples=150,
#                 labels=list(range(num_classes))
#             )
#             exp.save_to_file(str(REPORT_DIR / f"{model_name}_lime.html"))
#             fig = exp.as_pyplot_figure()
#             fig.tight_layout()
#             fig.savefig(PLOT_DIR / f"{model_name}_lime.png", dpi=160)
#             plt.close(fig)
#             print(f"[LIME] Saved HTML + PNG for {model_name}")
#         del encoder
#     except Exception as exc:
#         print(f"[LIME] Explanation skipped due to optional dependency/runtime issue: {exc}")


# run_lime_explanations()


# # =============================================================================
# # 14. SHAP — EXPLAIN SBERT FEATURE CONTRIBUTIONS ON A TINY SUBSET
# # =============================================================================
# def run_shap_explanation():
#     """
#     Kernel SHAP over the 384 SBERT embedding dimensions for one fixed example.
#     This explains semantic embedding dimensions, not individual original words.
#     LIME above provides word-level explanations.
#     """
#     try:
#         import shap
#         # Keep token branch fixed at one test sample; vary only its SBERT vector.
#         bg_count = min(8, len(train_emb))
#         background = np.asarray(train_emb[:bg_count], dtype=np.float32)
#         target_emb = np.asarray(test_emb[:1], dtype=np.float32)
#         fixed_ids = torch.as_tensor(X_test_ids[:1], dtype=torch.long, device=DEVICE)

#         def predict_from_sbert(vectors):
#             vectors = np.asarray(vectors, dtype=np.float32)
#             ids = fixed_ids.expand(vectors.shape[0], -1)
#             emb_tensor = torch.as_tensor(vectors, dtype=torch.float32, device=DEVICE)
#             ensemble_model.eval()
#             with torch.inference_mode():
#                 logits = ensemble_model(ids, emb_tensor)
#                 return torch.softmax(logits, dim=-1).cpu().numpy()

#         print("[SHAP] KernelExplainer on 384 SBERT dimensions; small sample only.")
#         explainer = shap.KernelExplainer(predict_from_sbert, background)
#         shap_values = explainer.shap_values(target_emb, nsamples=40)
#         # Save raw values for reproducibility; plot one class where supported.
#         np.savez_compressed(REPORT_DIR / "sbert_embedding_shap_values.npz",
#                             shap_values=np.asarray(shap_values, dtype=object))
#         try:
#             vals = shap_values[-1] if isinstance(shap_values, list) else shap_values
#             vals = np.asarray(vals)
#             if vals.ndim == 3:
#                 vals = vals[0, :, -1]
#             elif vals.ndim == 2:
#                 vals = vals[0]
#             else:
#                 vals = vals.reshape(-1)
#             plt.figure(figsize=(12, 4))
#             plt.bar(np.arange(min(30, len(vals))), vals[:30])
#             plt.title("SHAP — SBERT embedding dimensions (first 30)")
#             plt.xlabel("Embedding dimension")
#             plt.ylabel("SHAP value")
#             plt.tight_layout()
#             plt.savefig(PLOT_DIR / "shap_sbert_embedding_dimensions.png", dpi=170)
#             plt.close()
#         except Exception as plot_exc:
#             print(f"[SHAP] Values saved; plot format note: {plot_exc}")
#         print("[SHAP] Saved small-subset SHAP results.")
#     except Exception as exc:
#         print(f"[SHAP] Skipped due to optional dependency/runtime issue: {exc}")
#         print("[SHAP] Install/upgrade with: pip install shap")


# run_shap_explanation()


# # =============================================================================
# # 15. ONNX EXPORT FOR NETRON
# # =============================================================================
# def export_onnx():
#     try:
#         import onnx
#     except Exception as exc:
#         print(f"[ONNX] Skipped; install with: pip install onnx onnxscript. Reason: {exc}")
#         return
#     bilstm_model.eval()
#     ensemble_model.eval()
#     ids = torch.ones((1, MAX_LEN), dtype=torch.long, device=DEVICE)
#     emb = torch.zeros((1, sbert_dim), dtype=torch.float32, device=DEVICE)
#     exports = [
#         ("bilstm_attention.onnx", bilstm_model, (ids,), ("token_ids",), ("logits",)),
#         ("sbert_bilstm_ensemble.onnx", ensemble_model, (ids, emb),
#          ("token_ids", "sbert_embedding"), ("logits",)),
#     ]
#     for filename, model, args, input_names, output_names in exports:
#         path = MODEL_DIR / filename
#         try:
#             torch.onnx.export(
#                 model, args, str(path), export_params=True, opset_version=17,
#                 do_constant_folding=True, input_names=list(input_names),
#                 output_names=list(output_names),
#                 dynamic_axes={name: {0: "batch_size"} for name in (*input_names, *output_names)},
#                 dynamo=False
#             )
#             graph = onnx.load(str(path))
#             onnx.checker.check_model(graph)
#             print(f"[ONNX] Export + validation successful: {path} ({path.stat().st_size/1024:.1f} KB)")
#         except Exception as exc:
#             print(f"[ONNX] Export failed for {filename}: {type(exc).__name__}: {exc}")
#             print("[ONNX] PyTorch checkpoints are still saved; ONNX is an optional export.")
#             if path.exists():
#                 path.unlink()


# export_onnx()


# =============================================================================
# 13. LIME TEXT EXPLANATIONS (50k BILSTM + ENSEMBLE WHEN LOADED)
# =============================================================================
def run_lime_explanations():
    try:
        from lime.lime_text import LimeTextExplainer
    except Exception as exc:
        print(f"[LIME] Skipped; install lime: pip install lime. Reason: {exc}")
        return
    if len(X_test) == 0:
        return

    try:
        explainer = LimeTextExplainer(class_names=class_names)
        sample = X_test[0]
        targets = []

        if bilstm_loaded:
            bilstm_model.eval()
            def predict_bilstm(texts):
                ids = encode_texts([clean_text(x) for x in texts])
                ds = MindCareDataset(ids, np.zeros(len(ids), dtype=np.int64))
                dl = DataLoader(ds, batch_size=16, shuffle=False)
                outputs = []
                with torch.inference_mode():
                    for batch_ids, _ in dl:
                        logits = bilstm_model(batch_ids.to(DEVICE))
                        outputs.extend(torch.softmax(logits.float(), dim=-1).cpu().numpy())
                return np.asarray(outputs)
            targets.append(("bilstm_attention", predict_bilstm))

        encoder = None
        if ensemble_loaded:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(SBERT_MODEL_NAME, device=str(DEVICE))
            ensemble_model.eval()
            def predict_ensemble(texts):
                clean = [clean_text(x) for x in texts]
                ids = encode_texts(clean)
                vectors = encoder.encode(
                    clean, batch_size=SBERT_BATCH_SIZE,
                    show_progress_bar=False, convert_to_numpy=True,
                    normalize_embeddings=True
                ).astype(np.float32)
                ds = MindCareDataset(ids, np.zeros(len(ids), dtype=np.int64), vectors)
                dl = DataLoader(ds, batch_size=16, shuffle=False)
                outputs = []
                with torch.inference_mode():
                    for batch_ids, batch_emb, _ in dl:
                        logits = ensemble_model(batch_ids.to(DEVICE), batch_emb.to(DEVICE))
                        outputs.extend(torch.softmax(logits.float(), dim=-1).cpu().numpy())
                return np.asarray(outputs)
            targets.append(("sbert_bilstm_ensemble", predict_ensemble))

        for model_name, predict_fn in targets:
            print(f"[LIME] Explaining one test sample for {model_name}...")
            exp = explainer.explain_instance(
                sample, predict_fn, num_features=12, num_samples=150,
                labels=list(range(num_classes))
            )
            exp.save_to_file(str(REPORT_DIR / f"{model_name}_lime.html"))
            fig = exp.as_pyplot_figure()
            fig.tight_layout()
            fig.savefig(PLOT_DIR / f"{model_name}_lime.png", dpi=160)
            plt.close(fig)
            print(f"[LIME] Saved HTML + PNG for {model_name}")

        if encoder is not None:
            del encoder
    except Exception as exc:
        print(f"[LIME] Explanation skipped due to optional dependency/runtime issue: {exc}")


run_lime_explanations()


# =============================================================================
# 14. SHAP EXPLANATIONS (TOKEN-LEVEL FOR BILSTM + SBERT DIMS FOR ENSEMBLE)
# =============================================================================
def run_shap_explanation():
    try:
        import shap
    except Exception as exc:
        print(f"[SHAP] Skipped due to optional dependency/runtime issue: {exc}")
        print("[SHAP] Install/upgrade with: pip install shap")
        return

    # 14A. Token-ID KernelSHAP for BiLSTM + Attention (small background sample)
    if bilstm_loaded and len(X_test_ids) > 0:
        try:
            bilstm_model.eval()
            bg_ids = np.asarray(X_train_ids[:min(8, len(X_train_ids))], dtype=np.int64)
            target_ids = np.asarray(X_test_ids[:1], dtype=np.int64)

            def predict_bilstm_ids(ids_np):
                arr = np.clip(np.rint(np.asarray(ids_np)), 0, len(vocab) - 1).astype(np.int64)
                ds = MindCareDataset(arr, np.zeros(len(arr), dtype=np.int64))
                dl = DataLoader(ds, batch_size=32, shuffle=False)
                out = []
                with torch.inference_mode():
                    for b_ids, _ in dl:
                        logits = bilstm_model(b_ids.to(DEVICE))
                        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
                return np.vstack(out)

            b_explainer = shap.KernelExplainer(predict_bilstm_ids, bg_ids)
            b_shap = b_explainer.shap_values(target_ids, nsamples=40)
            np.savez_compressed(
                REPORT_DIR / "bilstm_token_shap_values.npz",
                shap_values=np.asarray(b_shap, dtype=object)
            )
            vals_b = np.asarray(b_shap[-1] if isinstance(b_shap, list) else b_shap)
            vals_b = vals_b[0, :, -1] if vals_b.ndim == 3 else (vals_b[0] if vals_b.ndim == 2 else vals_b.reshape(-1))
            plt.figure(figsize=(12, 4))
            plt.bar(np.arange(min(30, len(vals_b))), vals_b[:30])
            plt.title("SHAP — BiLSTM+Attention Token Positions (first 30)")
            plt.xlabel("Token position")
            plt.ylabel("SHAP value")
            plt.tight_layout()
            plt.savefig(PLOT_DIR / "shap_bilstm_token_positions.png", dpi=170)
            plt.close()
            print("[SHAP] Saved BiLSTM token SHAP results.")
        except Exception as exc:
            print(f"[SHAP] BiLSTM SHAP skipped: {exc}")

    # 14B. SBERT embedding dimension KernelSHAP for Ensemble (when loaded)
    if ensemble_loaded and len(X_test_ids) > 0:
        try:
            ensemble_model.eval()
            bg_count = min(8, len(train_emb))
            background = np.asarray(train_emb[:bg_count], dtype=np.float32)
            target_emb = np.asarray(test_emb[:1], dtype=np.float32)
            fixed_ids = torch.as_tensor(X_test_ids[:1], dtype=torch.long, device=DEVICE)

            def predict_from_sbert(vectors):
                vectors = np.asarray(vectors, dtype=np.float32)
                ids = fixed_ids.expand(vectors.shape[0], -1)
                emb_tensor = torch.as_tensor(vectors, dtype=torch.float32, device=DEVICE)
                with torch.inference_mode():
                    logits = ensemble_model(ids, emb_tensor)
                    return torch.softmax(logits.float(), dim=-1).cpu().numpy()

            explainer = shap.KernelExplainer(predict_from_sbert, background)
            shap_values = explainer.shap_values(target_emb, nsamples=40)
            np.savez_compressed(
                REPORT_DIR / "sbert_embedding_shap_values.npz",
                shap_values=np.asarray(shap_values, dtype=object)
            )
            vals = shap_values[-1] if isinstance(shap_values, list) else shap_values
            vals = np.asarray(vals)
            if vals.ndim == 3:
                vals = vals[0, :, -1]
            elif vals.ndim == 2:
                vals = vals[0]
            else:
                vals = vals.reshape(-1)
            plt.figure(figsize=(12, 4))
            plt.bar(np.arange(min(30, len(vals))), vals[:30])
            plt.title("SHAP — SBERT embedding dimensions (first 30)")
            plt.xlabel("Embedding dimension")
            plt.ylabel("SHAP value")
            plt.tight_layout()
            plt.savefig(PLOT_DIR / "shap_sbert_embedding_dimensions.png", dpi=170)
            plt.close()
            print("[SHAP] Saved SBERT embedding SHAP results.")
        except Exception as exc:
            print(f"[SHAP] Ensemble SHAP skipped: {exc}")


run_shap_explanation()


# =============================================================================
# 15. ONNX EXPORT FOR NETRON (ONLY FOR LOADED MODELS)
# =============================================================================
def export_onnx():
    try:
        import onnx
    except Exception as exc:
        print(f"[ONNX] Skipped; install with: pip install onnx onnxscript. Reason: {exc}")
        return
    ids = torch.ones((1, MAX_LEN), dtype=torch.long, device=DEVICE)
    emb = torch.zeros((1, sbert_dim), dtype=torch.float32, device=DEVICE)
    exports = []
    if bilstm_loaded:
        bilstm_model.eval()
        exports.append(("bilstm_attention.onnx", bilstm_model, (ids,), ("token_ids",), ("logits",)))
    if ensemble_loaded:
        ensemble_model.eval()
        exports.append((
            "sbert_bilstm_ensemble.onnx", ensemble_model, (ids, emb),
            ("token_ids", "sbert_embedding"), ("logits",)
        ))
    for filename, model, args, input_names, output_names in exports:
        path = MODEL_DIR / filename
        try:
            torch.onnx.export(
                model, args, str(path), export_params=True, opset_version=17,
                do_constant_folding=True, input_names=list(input_names),
                output_names=list(output_names),
                dynamic_axes={name: {0: "batch_size"} for name in (*input_names, *output_names)},
                dynamo=False
            )
            graph = onnx.load(str(path))
            onnx.checker.check_model(graph)
            print(f"[ONNX] Export + validation successful: {path} ({path.stat().st_size/1024:.1f} KB)")
        except Exception as exc:
            print(f"[ONNX] Export failed for {filename}: {type(exc).__name__}: {exc}")
            print("[ONNX] PyTorch checkpoints are still saved; ONNX is an optional export.")
            if path.exists():
                path.unlink()


export_onnx()

# =============================================================================
# 16. OPTIONAL PYTORCH GRAPH VISUALIZATION (TORCHVIZ) + MODEL SUMMARY
# =============================================================================
def export_torchviz():
    try:
        from torchviz import make_dot
        dummy_ids = torch.ones((1, MAX_LEN), dtype=torch.long, device=DEVICE)
        dummy_emb = torch.zeros((1, sbert_dim), dtype=torch.float32, device=DEVICE)
        out1 = bilstm_model(dummy_ids)
        dot1 = make_dot(out1, params=dict(bilstm_model.named_parameters()))
        dot1.format = "png"
        dot1.render(str(PLOT_DIR / "bilstm_attention_torchviz"), cleanup=True)
        out2 = ensemble_model(dummy_ids, dummy_emb)
        dot2 = make_dot(out2, params=dict(ensemble_model.named_parameters()))
        dot2.format = "png"
        dot2.render(str(PLOT_DIR / "sbert_bilstm_torchviz"), cleanup=True)
        print("[TORCHVIZ] Graph images exported.")
    except Exception as exc:
        print(f"[TORCHVIZ] Optional graph export skipped: {exc}")
        print("Install graphviz system application + pip install torchviz")


export_torchviz()


# =============================================================================
# 17. SAVE INFERENCE METADATA AND MODEL CONFIG
# =============================================================================
metadata = {
    "project": "MindCare",
    "task": "8-level text classification",
    "sbert_model_name": SBERT_MODEL_NAME,
    "sbert_dimension": int(sbert_dim),
    "max_length": MAX_LEN,
    "max_vocab": MAX_VOCAB,
    "vocab_size": len(vocab),
    "embed_dim": EMBED_DIM,
    "hidden_dim": HIDDEN_DIM,
    "num_layers": NUM_LAYERS,
    "dropout": DROPOUT,
    "num_classes": num_classes,
    "class_ids_original": class_ids,
    "class_names": class_names,
    "level_names": {str(k): v for k, v in LEVEL_NAMES.items()},
    "target_id_to_original_level": {str(i): int(class_ids[i]) for i in range(num_classes)},
    "sample_size_train": len(X_train),
    "full_clean_dataset_size": len(df),
    "train_size": len(X_train), "validation_size": len(X_val), "test_size": len(X_test),
    "seed": SEED,
    "architecture": {
        "bilstm_attention": "Embedding -> BiLSTM -> masked additive attention -> LayerNorm -> MLP",
        "sbert_bilstm_ensemble": "Embedding -> BiLSTM -> attention + SBERT 384->512 projection -> learned 2-way softmax gate -> MLP",
    },
    "test_metrics": {
        "bilstm_attention": b_metrics,
        "sbert_bilstm_ensemble": e_metrics,
    },
    "important_inference_note": (
        "The SBERT+BiLSTM checkpoint in this run uses the gated 512-d weighted-sum "
        "architecture defined in this training script. Inference code must use the "
        "same layer names/dimensions and forward signature."
    ),
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
(MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
(MODEL_DIR / "sbert_config.json").write_text(
    json.dumps({"model_name": SBERT_MODEL_NAME, "dimension": sbert_dim}, indent=2),
    encoding="utf-8"
)


# =============================================================================
# 18. FINAL BUNDLE — CREATED AFTER EACH MODEL TOO
# =============================================================================
def create_bundle():
    zip_base = OUTPUT_DIR.parent / "MindCare_Retraining_Artifacts"
    archive = shutil.make_archive(str(zip_base), "zip", root_dir=str(OUTPUT_DIR))
    print(f"\n[BUNDLE] Created: {archive}")
    print(f"[BUNDLE] Size: {Path(archive).stat().st_size / 1024**2:.2f} MB")
    return Path(archive)

# Save a final metrics summary.
summary = {
    "bilstm_attention": b_metrics,
    "sbert_bilstm_ensemble": e_metrics,
    "best_by_macro_f1": comparison.sort_values("macro_f1", ascending=False).iloc[0]["model"],
}
(REPORT_DIR / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
archive_path = create_bundle()

print("\n" + "=" * 88)
print("MINDCARE RETRAINING FINISHED")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
print(f"Artifact ZIP: {archive_path.resolve()}")
print("Open ONNX files with Netron: https://netron.app")
print("All model checkpoints, per-epoch checkpoints, reports and plots are saved.")
print("=" * 88)
