import io
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
from datasets import Audio, load_dataset
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

CANONICAL_LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LABEL2ID = {k: i for i, k in enumerate(CANONICAL_LABELS)}
ID2LABEL = {i: k for i, k in enumerate(CANONICAL_LABELS)}

DISCLAIMER = (
    "Non-diagnostic proxy indicator only: vocal, prosodic, and bilingual text signals "
    "support counsellor triage and do not constitute a clinical or psychiatric diagnosis."
)

# Weak-supervision Urdu/Roman-Urdu lexical anchors to filter & label unlabeled TTS rows
AFFECT_LEXICON = {
    "sad": ["افسردہ", "افسردگی", "اداس", "غم", "دکھ", "رونا", "مایوس", "تھکا", "afsurda", "udaas", "gham", "dukh", "mayoos"],
    "anger": ["غصہ", "ناراض", "نفرت", "چڑ", "بکواس", "ghussa", "naraz", "nafrat", "bakwas"],
    "fear": ["خوف", "ڈر", "پریشان", "گھبراہٹ", "فکر", "khauf", "dar", "pareshan", "ghabrahat", "fikar"],
    "happy": ["خوش", "خوشی", "مسکراہٹ", "بہترین", "شاندار", "مبارک", "khush", "khushi", "behtareen", "shandar"],
    "disgust": ["گھن", "کراہت", "گندا", "بدبو", "ghin", "ganda", "badbu"],
    "surprise": ["حیران", "حیرت", "اچانک", "واہ", "hairan", "hairat", "achanak"],
}


def fmt_sec(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(sec, 60.0)
    h, m = divmod(m, 60.0)
    if h >= 1:
        return f"{int(h)}h {int(m)}m {s:04.1f}s"
    if m >= 1:
        return f"{int(m)}m {s:04.1f}s"
    return f"{s:04.1f}s"


def normalize_urdu(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    repl = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ہ", "ة": "ہ", "أ": "ا", "إ": "ا"}
    text = "".join(repl.get(c, c) for c in text)
    text = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


_UR_CHAR_MAP = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ہ": "h", "ھ": "h", "ء": "", "ی": "i", "ے": "e",
}


def urdu_to_roman_fast(ur_text: str) -> str:
    words = []
    for w in ur_text.split():
        rom = "".join(_UR_CHAR_MAP.get(ch, ch) for ch in w)
        rom = re.sub(r"([a-z])\1{2,}", r"\1\1", rom)
        words.append(rom)
    return " ".join(words).strip()


def infer_proxy_label(ur_text: str, ro_text: str, neutral_keep_prob: float = 0.08, rng: np.random.Generator = None) -> int:
    """Assigns a weak affect proxy label when dataset has no emotion column."""
    combined = f"{ur_text} {ro_text}".lower()
    for lbl, kws in AFFECT_LEXICON.items():
        if any(kw in combined for kw in kws):
            return LABEL2ID[lbl]
    # Subsample unmarked neutral rows so neutral doesn't drown out emotional classes
    if rng is not None and rng.random() < neutral_keep_prob:
        return LABEL2ID["neutral"]
    return -1


def extract_acoustic_from_bytes_or_array(
    audio_obj: Dict[str, Any], target_sr: int = 16000, max_sec: float = 4.0
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Decodes streamed audio in RAM without writing WAVs to disk."""
    feat_dim = 92
    target_len = int(target_sr * max_sec)
    try:
        if "array" in audio_obj and audio_obj["array"] is not None:
            y = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", target_sr))
        elif "bytes" in audio_obj and audio_obj["bytes"] is not None:
            y, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
        elif "path" in audio_obj and audio_obj["path"] and os.path.exists(audio_obj["path"]):
            y, sr = sf.read(audio_obj["path"], dtype="float32")
        else:
            return np.zeros(feat_dim, dtype=np.float32), {"duration_sec": 0.0}

        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr and len(y) > 0:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    except Exception:
        return np.zeros(feat_dim, dtype=np.float32), {"duration_sec": 0.0}

    duration_sec = float(len(y) / target_sr) if len(y) > 0 else 0.0
    if len(y) == 0:
        return np.zeros(feat_dim, dtype=np.float32), {"duration_sec": 0.0}

    if len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start : start + target_len]
    else:
        y = np.pad(y, (0, target_len - len(y)))

    mfcc = librosa.feature.mfcc(y=y, sr=target_sr, n_mfcc=20, hop_length=512)
    delta = librosa.feature.delta(mfcc)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=target_sr, hop_length=512)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=1024, hop_length=512)[0]
    f0 = librosa.yin(y, fmin=65.0, fmax=500.0, sr=target_sr, frame_length=1024, hop_length=512)
    voiced = f0[(f0 > 70.0) & (f0 < 480.0)]

    vec = np.concatenate([
        np.mean(mfcc, axis=1).astype(np.float32),
        np.std(mfcc, axis=1).astype(np.float32),
        np.mean(delta, axis=1).astype(np.float32),
        np.std(delta, axis=1).astype(np.float32),
        np.array([
            float(np.mean(rms)), float(np.std(rms)), float(np.max(rms)),
            float(np.mean(voiced)) if len(voiced) else 0.0,
            float(np.std(voiced)) if len(voiced) else 0.0,
            float(len(voiced) / max(1, len(f0))),
            float(np.mean(centroid)), float(np.std(centroid)),
            float(np.mean(zcr)), float(np.std(zcr)),
            float(duration_sec), float(np.mean(np.abs(y))),
        ], dtype=np.float32),
    ], axis=0)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return vec, {"duration_sec": round(duration_sec, 3), "rms_mean": round(float(np.mean(rms)), 5)}


class MultimodalAudioTextHead(nn.Module):
    def __init__(self, acoustic_dim: int, text_dim: int, num_classes: int = 7):
        super().__init__()
        self.acoustic_proj = nn.Sequential(
            nn.Linear(acoustic_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, num_classes)
        )

    def forward(self, acoustic_feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([self.acoustic_proj(acoustic_feat), self.text_proj(text_emb)], dim=-1))


def stream_and_extract_features(
    dataset_id: str,
    out_dir: Path,
    text_encoder_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    max_kept_samples: int = 12000,
    max_stream_scan: int = 58000,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Streams the full HF dataset without downloading large archives, caching compact .npy vectors."""
    cache_ac = out_dir / "cached_X_ac.npy"
    cache_txt = out_dir / "cached_X_txt.npy"
    cache_y = out_dir / "cached_y.npy"
    cache_grp = out_dir / "cached_groups.npy"
    lex_path = out_dir / "tri_aligned_lexicon.json"

    if cache_ac.exists() and cache_txt.exists() and cache_y.exists() and cache_grp.exists():
        print("[CACHE HIT] Loading pre-extracted streaming features from disk...")
        return (
            np.load(cache_ac),
            np.load(cache_txt),
            np.load(cache_y),
            np.load(cache_grp, allow_pickle=True),
            json.loads(lex_path.read_text(encoding="utf-8")) if lex_path.exists() else {},
        )

    from sentence_transformers import SentenceTransformer
    txt_enc = SentenceTransformer(text_encoder_id, device=device)

    print(f"[STREAMING] Connecting to {dataset_id} (streaming=True, zero full-dataset disk download)...")
    ds = load_dataset(dataset_id, split="train", streaming=True)
    # Keep raw bytes so we decode cleanly with soundfile/librosa without HF torchcodec issues
    ds = ds.cast_column("audio", Audio(decode=False))

    rng = np.random.default_rng(42)
    ac_vecs, texts_batch, labels_list, groups_list = [], [], [], []
    txt_embs_chunks = []
    ur_to_ro: Dict[str, str] = {}

    t_start = time.perf_counter()
    scanned = 0
    kept = 0

    for item in ds:
        scanned += 1
        if scanned > max_stream_scan or kept >= max_kept_samples:
            break

        ur = normalize_urdu(item.get("text") or item.get("sentence") or item.get("transcription") or "")
        if len(ur) < 4:
            continue
        ro = urdu_to_roman_fast(ur)

        # Use dataset's own emotion column if present; otherwise infer weak proxy label
        raw_lbl = item.get("emotion") or item.get("label")
        if isinstance(raw_lbl, str) and raw_lbl.lower() in LABEL2ID:
            lbl_id = LABEL2ID[raw_lbl.lower()]
        elif isinstance(raw_lbl, int) and 0 <= raw_lbl < len(CANONICAL_LABELS):
            lbl_id = raw_lbl
        else:
            lbl_id = infer_proxy_label(ur, ro, neutral_keep_prob=0.06, rng=rng)
            if lbl_id == -1:
                continue

        ac_vec, _ = extract_acoustic_from_bytes_or_array(item.get("audio") or {})
        ac_vecs.append(ac_vec)
        texts_batch.append(f"{ur} | {ro}")
        labels_list.append(lbl_id)
        groups_list.append(str(item.get("speaker_id") or item.get("speaker") or f"spk_{kept % 40}"))
        if len(ur_to_ro) < 5000:
            ur_to_ro[ur] = ro
        kept += 1

        # Encode text in batches of 128 on RTX 3060 to keep RAM/VRAM flat
        if len(texts_batch) >= 128:
            emb = txt_enc.encode(texts_batch, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            txt_embs_chunks.append(emb.astype(np.float32))
            texts_batch.clear()

        if scanned % 2000 == 0:
            elapsed = time.perf_counter() - t_start
            est_total = (elapsed / scanned) * max_stream_scan
            print(
                f"  [STREAM] scanned={scanned}/{max_stream_scan} | kept={kept} | "
                f"elapsed={fmt_sec(elapsed)} | est_full_scan={fmt_sec(est_total)}"
            )

    if texts_batch:
        emb = txt_enc.encode(texts_batch, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        txt_embs_chunks.append(emb.astype(np.float32))

    del txt_enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    X_ac = np.stack(ac_vecs).astype(np.float32)
    X_txt = np.concatenate(txt_embs_chunks, axis=0).astype(np.float32)
    y = np.asarray(labels_list, dtype=np.int64)
    groups = np.asarray(groups_list, dtype=object)

    np.save(cache_ac, X_ac)
    np.save(cache_txt, X_txt)
    np.save(cache_y, y)
    np.save(cache_grp, groups)

    lex_summary = {
        "dataset_id": dataset_id,
        "scanned_rows": scanned,
        "kept_rows": kept,
        "urdu_to_roman_sample_count": len(ur_to_ro),
        "urdu_to_roman_preview": dict(list(ur_to_ro.items())[:200]),
    }
    lex_path.write_text(json.dumps(lex_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return X_ac, X_txt, y, groups, lex_summary


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("E:/mindcare/artifacts/audio_bilingual_hub")
    out_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = out_dir / "audio_multimodal_fusion_opset17.onnx"
    report_path = out_dir / "audio_multimodal_report.json"
    if onnx_path.exists() and report_path.exists():
        print(f"[SKIP] ONNX opset-17 and report already exist in {out_dir}. Delete them to retrain.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.cuda.set_per_process_memory_fraction(min(0.95, 3.7 / max(total_vram, 1.0)), 0)

    X_ac, X_txt, y, groups, lex_summary = stream_and_extract_features(
        dataset_id="kaab4321/UrduTTS",
        out_dir=out_dir,
        max_kept_samples=12000,   # Bounded high-signal subset streamed from full 57k hub dataset
        max_stream_scan=58000,    # Scans up to the full 57.1k dataset without downloading archive
        device=device,
    )

    class_dist = {lbl: int((y == idx).sum()) for idx, lbl in ID2LABEL.items()}
    print(f"[CLASS DISTRIBUTION] {class_dist}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(X_ac, y, groups=groups))

    mean_ac = X_ac[train_idx].mean(axis=0, keepdims=True)
    std_ac = np.where(X_ac[train_idx].std(axis=0, keepdims=True) < 1e-6, 1.0, X_ac[train_idx].std(axis=0, keepdims=True))
    X_ac_norm = ((X_ac - mean_ac) / std_ac).astype(np.float32)

    batch_size = 64
    epochs = 8
    shapes = {
        "acoustic_feat_shape": [batch_size, int(X_ac.shape[1])],
        "text_emb_shape": [batch_size, int(X_txt.shape[1])],
        "fused_hidden_shape": [batch_size, 256],
        "logits_shape": [batch_size, len(CANONICAL_LABELS)],
    }
    print(f"[SHAPES] {shapes}")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_ac_norm[train_idx]), torch.tensor(X_txt[train_idx]), torch.tensor(y[train_idx])),
        batch_size=batch_size,
        shuffle=True,
    )

    model = MultimodalAudioTextHead(X_ac.shape[1], X_txt.shape[1], len(CANONICAL_LABELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    val_ac_t = torch.tensor(X_ac_norm[val_idx], device=device)
    val_txt_t = torch.tensor(X_txt[val_idx], device=device)
    best_f1, best_state, best_logits = -1.0, None, None
    history = []

    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for b_ac, b_txt, b_y in train_loader:
            b_ac, b_txt, b_y = b_ac.to(device), b_txt.to(device), b_y.to(device)
            opt.zero_grad()
            loss = criterion(model(b_ac, b_txt), b_y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())

        model.eval()
        with torch.inference_mode():
            v_logits = model(val_ac_t, val_txt_t).cpu().numpy()
        macro_f1 = float(f1_score(y[val_idx], np.argmax(v_logits, axis=-1), average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(1, len(train_loader)), 4), "val_macro_f1": round(macro_f1, 4)})
        if macro_f1 >= best_f1:
            best_f1 = macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_logits = v_logits

        elapsed = time.perf_counter() - t_train
        rem = (elapsed / ep) * (epochs - ep)
        print(f"  [EPOCH {ep}/{epochs}] loss={history[-1]['train_loss']:.4f} | val_macro_f1={macro_f1:.4f} | est_rem={fmt_sec(rem)}")

    model.load_state_dict(best_state)
    model.eval().cpu()

    # Export & verify ONNX opset 17
    d_ac = torch.randn(2, X_ac.shape[1])
    d_txt = torch.randn(2, X_txt.shape[1])
    torch.onnx.export(
        model, (d_ac, d_txt), str(onnx_path),
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["acoustic_feat", "text_emb"], output_names=["logits"],
        dynamic_axes={"acoustic_feat": {0: "batch"}, "text_emb": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_b1 = sess.run(["logits"], {"acoustic_feat": d_ac[:1].numpy(), "text_emb": d_txt[:1].numpy()})[0]
    ort_b2 = sess.run(["logits"], {"acoustic_feat": d_ac[:2].numpy(), "text_emb": d_txt[:2].numpy()})[0]
    with torch.inference_mode():
        pt_b2 = model(d_ac[:2], d_txt[:2]).numpy()
    max_diff = float(np.max(np.abs(pt_b2 - ort_b2)))
    print(f"[ONNX VERIFIED] b1={list(ort_b1.shape)}, b2={list(ort_b2.shape)}, max_abs_diff={max_diff:.2e}")

    # Save class distribution & training curves graph
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(CANONICAL_LABELS, [class_dist[k] for k in CANONICAL_LABELS])
    ax1.set_title("Streamed Class Distribution")
    ax1.tick_params(axis="x", rotation=20)
    ax2.plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], marker="o", label="Val Macro-F1")
    ax2.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], marker="s", label="Train Loss")
    ax2.set_title("Training & Validation Metrics")
    ax2.legend()
    fig.tight_layout()
    graph_file = out_dir / "stream_training_and_distribution.png"
    fig.savefig(graph_file, dpi=150)
    plt.close(fig)

    report = {
        "dataset_id": "kaab4321/UrduTTS",
        "streaming_summary": lex_summary,
        "class_distribution": class_dist,
        "shapes": shapes,
        "onnx": {"path": str(onnx_path), "opset": 17, "b1_shape": list(ort_b1.shape), "b2_shape": list(ort_b2.shape), "max_abs_diff": max_diff},
        "best_val_macro_f1": round(best_f1, 4),
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "disclaimer": DISCLAIMER,
        "is_diagnosis": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Total elapsed={fmt_sec(time.perf_counter() - t0)} | Saved to {out_dir}")


if __name__ == "__main__":
    main()