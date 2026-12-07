# """
# MindCare Dual-Head (Emotion + Disorder) Self-Contained Training & Sweep Pipeline
# Loads public datasets directly:
#   - solomonk/reddit_mental_health_posts
#   - gxb912/large-twitter-tweets-sentiment
# Runs multi-epoch stability sweep (default: 8, 10, 12 epochs), saves dataset & split
# distributions, UMAP/t-SNE embedding scatter, top TF-IDF n-gram diverging bars,
# calibration/reliability diagrams, token attention heatmap, LIME, SHAP, Keras checkpoints,
# and ONNX export.
# """
# from __future__ import annotations

# import os
# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# import json
# import random
# import re
# import shutil
# import warnings
# from collections import Counter
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import joblib

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import seaborn as sns

# import tensorflow as tf
# import keras
# from keras import layers, Model
# from datasets import load_dataset

# from sklearn.model_selection import train_test_split
# from sklearn.utils.class_weight import compute_sample_weight
# from sklearn.metrics import (
#     confusion_matrix, classification_report, roc_auc_score,
#     accuracy_score, f1_score, brier_score_loss
# )
# from sklearn.calibration import calibration_curve
# from sklearn.manifold import TSNE
# from sklearn.feature_extraction.text import TfidfVectorizer

# warnings.filterwarnings("ignore")

# # =============================================================================
# # 1. CONFIGURATION
# # =============================================================================
# SEED = 42
# random.seed(SEED)
# np.random.seed(SEED)
# tf.random.set_seed(SEED)

# MAX_WORDS = 20000
# EMBED_DIM = 128
# KEY_DIM = 32
# MAX_LEN = 50
# SAMPLES_PER_CLASS = int(os.getenv("MINDCARE_SPC", "2500"))
# MIN_TRAIN_SAMPLES = 200
# BATCH_SIZE = int(os.getenv("MINDCARE_DUAL_BS", "64"))
# EPOCH_CANDIDATES = [
#     int(x.strip()) for x in os.getenv("MINDCARE_EPOCH_SWEEP", "8,10,12").split(",") if x.strip()
# ]

# EMOTIONS = ["normal", "happy", "sad", "angry", "frustrated", "anxious"]
# DISORDERS = [
#     "adhd", "anxiety_disorder", "aspergers", "bipolar", "bpd",
#     "depression", "ocd", "ptsd", "schizophrenia"
# ]

# REDDIT_DATASET = "solomonk/reddit_mental_health_posts"
# TWITTER_DATASET = "gxb912/large-twitter-tweets-sentiment"
# EXTRA_CLINICAL_PATH = os.getenv("MINDCARE_EXTRA_CLINICAL", "").strip()
# USE_NEGATIVE_TWEETS_FOR_EMOTION = True

# OUT_ROOT = Path(os.getenv("MINDCARE_DUAL_OUT", "mindcare_dual_sweep_outputs"))
# PLOTS_DIR = OUT_ROOT / "visualizations"
# REPORTS_DIR = OUT_ROOT / "reports"
# MODELS_OUT_DIR = OUT_ROOT / "models"

# for folder in (OUT_ROOT, PLOTS_DIR, REPORTS_DIR, MODELS_OUT_DIR):
#     folder.mkdir(parents=True, exist_ok=True)

# print("=" * 84)
# print("MINDCARE DUAL-HEAD SELF-CONTAINED SWEEP & XAI PIPELINE")
# print(f"Epochs sweep: {EPOCH_CANDIDATES} | Samples/stratum: {SAMPLES_PER_CLASS} | Batch: {BATCH_SIZE}")
# print(f"Output folder: {OUT_ROOT.resolve()}")
# print("=" * 84)


# # =============================================================================
# # 2. TEXT CLEANING, VOCABULARY & WEAK EMOTION LABELLER
# # =============================================================================
# _URL_RE = re.compile(r"https?://\S+|www\.\S+")
# _MENTION_RE = re.compile(r"@\w+")

# def clean_text(text) -> str:
#     text = str(text).lower().replace("\u2019", "'")
#     text = _URL_RE.sub(" ", text)
#     text = _MENTION_RE.sub(" ", text)
#     text = text.replace("'", "")
#     text = re.sub(r"[^a-z0-9\s!?]", " ", text)
#     text = re.sub(r"([!?])", r" \1 ", text)
#     return re.sub(r"\s+", " ", text).strip()

# def build_vocab(texts, max_words=MAX_WORDS):
#     counts = Counter(tok for t in texts for tok in t.split())
#     word_index = {"<UNK>": 1}
#     for i, (w, _) in enumerate(counts.most_common(max_words - 2), start=2):
#         word_index[w] = i
#     return word_index

# def encode_texts(texts, word_index, max_len=MAX_LEN):
#     seqs = [[word_index.get(tok, 1) for tok in t.split()] for t in texts]
#     return keras.utils.pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post", value=0)

# EMOTION_LEXICON = {
#     "sad": {
#         "sad", "cry", "crying", "cried", "tears", "hopeless", "empty", "lonely", "alone",
#         "depressed", "miserable", "grief", "heartbroken", "worthless", "numb", "hollow",
#         "unhappy", "hurts", "hurting", "gloomy", "sorrow"
#     },
#     "angry": {
#         "angry", "anger", "furious", "rage", "mad", "hate", "hated", "pissed", "livid",
#         "enraged", "hostile", "resent", "fuming", "irate", "outraged"
#     },
#     "frustrated": {
#         "frustrated", "frustrating", "frustration", "annoyed", "annoying", "irritated",
#         "irritating", "stuck", "ugh", "exhausted", "pointless", "useless", "struggling",
#         "struggle", "tired"
#     },
#     "anxious": {
#         "anxious", "anxiety", "worried", "worry", "panic", "nervous", "scared", "afraid",
#         "fear", "terrified", "dread", "paranoid", "overthinking", "uneasy", "stressed",
#         "stress", "overwhelmed", "racing"
#     },
#     "happy": {
#         "happy", "glad", "excited", "love", "loved", "great", "amazing", "awesome",
#         "wonderful", "joy", "grateful", "proud", "thrilled", "enjoy", "enjoyed", "fun",
#         "lol", "haha", "yay", "blessed"
#     },
# }
# EMOTION_PHRASES = {
#     "frustrated": ["fed up", "sick of", "tired of"],
#     "anxious": ["on edge", "what if"],
#     "sad": ["feel down", "give up"]
# }
# NEGATORS = {
#     "not", "no", "never", "dont", "cant", "isnt", "wasnt", "aint",
#     "without", "hardly", "barely", "wont", "didnt", "doesnt"
# }

# def emotion_hits(clean: str) -> Counter:
#     toks, hits = clean.split(), Counter()
#     for i, tok in enumerate(toks):
#         for emo, vocab in EMOTION_LEXICON.items():
#             if tok in vocab and not (NEGATORS & set(toks[max(0, i - 2):i])):
#                 hits[emo] += 1
#     for emo, phrases in EMOTION_PHRASES.items():
#         hits[emo] += sum(p in clean for p in phrases)
#     return hits

# def weak_emotion(clean: str, prior: str) -> str:
#     hits = emotion_hits(clean)
#     if not hits:
#         return prior
#     top = max(hits.values())
#     tied = [e for e in EMOTIONS if hits.get(e, 0) == top]
#     return prior if prior in tied else tied[0]


# # =============================================================================
# # 3. LOAD PUBLIC DATASETS (REDDIT CLINICAL + OPTIONAL EXTRA + TWITTER CONTROLS)
# # =============================================================================
# SUBREDDIT_TO_DISORDER = {
#     "adhd": "adhd", "anxiety": "anxiety_disorder", "anxious": "anxiety_disorder",
#     "aspergers": "aspergers", "autism": "aspergers", "bipolar": "bipolar",
#     "bpd": "bpd", "borderlinepersonalitydisorder": "bpd",
#     "depression": "depression", "ocd": "ocd", "ptsd": "ptsd", "schizophrenia": "schizophrenia",
# }
# DISORDER_EMOTION_PRIOR = {
#     "adhd": "frustrated", "anxiety_disorder": "anxious", "aspergers": "normal",
#     "bipolar": "frustrated", "bpd": "sad", "depression": "sad",
#     "ocd": "anxious", "ptsd": "anxious", "schizophrenia": "anxious",
# }
# OUT_COLS = ["text", "emotion", "disorder", "stratum", "source"]

# def prepare_clinical_frame(raw: pd.DataFrame, source: str, only_disorders=None) -> pd.DataFrame:
#     df = raw.copy()
#     sub_col = next((c for c in ("subreddit", "label", "category") if c in df.columns), None)
#     body_col = next((c for c in ("body", "selftext", "text", "post") if c in df.columns), None)
#     if sub_col is None or body_col is None:
#         raise ValueError(f"{source}: missing subreddit/body column. Found: {list(df.columns)}")

#     df["disorder"] = df[sub_col].astype(str).str.lower().str.strip().map(SUBREDDIT_TO_DISORDER)
#     df = df.dropna(subset=["disorder"])
#     if only_disorders is not None:
#         df = df[df["disorder"].isin(only_disorders)]
#     if df.empty:
#         return pd.DataFrame(columns=OUT_COLS)

#     df = pd.concat([
#         g.sample(n=min(len(g), SAMPLES_PER_CLASS * 3), random_state=SEED)
#         for _, g in df.groupby("disorder")
#     ])
#     body = df[body_col].fillna("").astype(str).replace({"[removed]": "", "[deleted]": ""})
#     title = df["title"].fillna("").astype(str) if "title" in df.columns else ""
#     df["text"] = (title + " " + body).apply(clean_text)
#     df = df[df["text"].str.split().str.len() >= 5].drop_duplicates("text")
#     df = pd.concat([
#         g.sample(n=min(len(g), SAMPLES_PER_CLASS), random_state=SEED)
#         for _, g in df.groupby("disorder")
#     ])
#     df["emotion"] = [weak_emotion(t, DISORDER_EMOTION_PRIOR[d]) for t, d in zip(df["text"], df["disorder"])]
#     df["stratum"] = df["disorder"]
#     df["source"] = source
#     return df[OUT_COLS].reset_index(drop=True)

# def load_reddit_clinical() -> pd.DataFrame:
#     print(f"\n[LOAD] Fetching Reddit dataset: {REDDIT_DATASET}")
#     ds = load_dataset(REDDIT_DATASET)
#     raw = ds["train"].to_pandas()
#     return prepare_clinical_frame(raw, "reddit:solomonk")

# def load_extra_clinical(path: str, missing: list[str]) -> pd.DataFrame:
#     if not path or not missing:
#         return pd.DataFrame(columns=OUT_COLS)
#     p = Path(path)
#     if not p.is_file():
#         print(f"[WARN] Extra clinical file not found: {p}")
#         return pd.DataFrame(columns=OUT_COLS)
#     ext = p.suffix.lower()
#     if ext == ".parquet":
#         raw = pd.read_parquet(p)
#     elif ext in {".json", ".jsonl"}:
#         raw = pd.read_json(p, lines=True)
#     else:
#         raw = pd.read_csv(p, low_memory=False)
#     return prepare_clinical_frame(raw, f"extra:{p.name}", only_disorders=missing)

# def load_twitter_controls(per_polarity=30000) -> pd.DataFrame:
#     print(f"[LOAD] Fetching Twitter dataset: {TWITTER_DATASET}")
#     ds = load_dataset(TWITTER_DATASET)
#     raw = ds["train"].to_pandas()
#     sent_col = "sentiment" if "sentiment" in raw.columns else "label"
#     text_col = next(c for c in raw.columns if c != sent_col and pd.api.types.is_string_dtype(raw[c]))
#     raw = raw[[text_col, sent_col]].rename(columns={text_col: "raw", sent_col: "sentiment"})
#     raw["sentiment"] = pd.to_numeric(raw["sentiment"], errors="coerce")
#     raw = raw.dropna()

#     rows = []
#     for polarity, grp in raw.groupby("sentiment"):
#         grp = grp.sample(n=min(len(grp), per_polarity), random_state=SEED)
#         for text in grp["raw"].apply(clean_text):
#             if len(text.split()) < 3:
#                 continue
#             hits = emotion_hits(text)
#             if polarity == 1:
#                 emo = "happy" if hits.get("happy", 0) > 0 else "normal"
#             elif USE_NEGATIVE_TWEETS_FOR_EMOTION:
#                 neg = {e: hits.get(e, 0) for e in ("sad", "angry", "frustrated", "anxious") if hits.get(e, 0) > 0}
#                 if not neg:
#                     continue
#                 emo = max(neg, key=neg.get)
#             else:
#                 continue
#             rows.append({
#                 "text": text, "emotion": emo, "disorder": None,
#                 "stratum": f"control_{emo}", "source": "twitter:gxb912"
#             })
#     return pd.DataFrame(rows, columns=OUT_COLS).drop_duplicates("text").reset_index(drop=True)

# reddit_df = load_reddit_clinical()
# missing_disorders = [d for d in DISORDERS if d not in set(reddit_df["disorder"])]
# extra_df = load_extra_clinical(EXTRA_CLINICAL_PATH, missing_disorders)
# twitter_df = load_twitter_controls()

# all_df = pd.concat([reddit_df, extra_df, twitter_df], ignore_index=True).drop_duplicates("text")
# counts = all_df["stratum"].value_counts()
# too_small = counts[counts < 30].index.tolist()
# if too_small:
#     all_df = all_df[~all_df["stratum"].isin(too_small)]

# master_df = pd.concat([
#     g.sample(n=min(len(g), SAMPLES_PER_CLASS), random_state=SEED)
#     for _, g in all_df.groupby("stratum")
# ]).reset_index(drop=True)

# master_df.assign(
#     word_count=master_df["text"].str.split().str.len(),
#     char_count=master_df["text"].str.len(),
#     has_disorder=master_df["disorder"].notna().astype(int),
# ).to_csv(REPORTS_DIR / "master_dataset.csv", index=False)

# dis2id = {d: i for i, d in enumerate(DISORDERS)}
# y_disorders_all = np.zeros((len(master_df), len(DISORDERS)), dtype="float32")
# for r, d in enumerate(master_df["disorder"]):
#     if pd.notna(d) and d in dis2id:
#         y_disorders_all[r, dis2id[d]] = 1.0

# emo2id = {e: i for i, e in enumerate(EMOTIONS)}
# y_emotion_all = master_df["emotion"].map(emo2id).to_numpy(dtype="int64")

# pos_counts = {d: int(y_disorders_all[:, i].sum()) for d, i in dis2id.items()}
# TRAINED_DISORDERS = [d for d in DISORDERS if pos_counts[d] >= MIN_TRAIN_SAMPLES]
# UNTRAINED_DISORDERS = [d for d in DISORDERS if pos_counts[d] < MIN_TRAIN_SAMPLES]

# print(f"\n[MASTER] {len(master_df):,} rows | Trained disorders: {TRAINED_DISORDERS}")
# print(f"[MASTER] Untrained disorders: {UNTRAINED_DISORDERS}")


# # =============================================================================
# # 4. DATASET & SPLIT DISTRIBUTIONS
# # =============================================================================
# dist_meta = master_df.assign(word_count=master_df["text"].str.split().str.len())
# fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# s_counts = master_df["stratum"].value_counts().sort_values()
# axes[0, 0].barh(s_counts.index, s_counts.values)
# axes[0, 0].set_title("Stratum Sample Counts")

# e_counts = master_df["emotion"].value_counts().reindex(EMOTIONS).fillna(0)
# axes[0, 1].bar(e_counts.index, e_counts.values)
# axes[0, 1].set_title("Emotion Distribution")
# axes[0, 1].tick_params(axis="x", rotation=25)

# d_counts = pd.Series(pos_counts).reindex(DISORDERS).fillna(0)
# colors_d = ["tab:blue" if d in TRAINED_DISORDERS else "tab:gray" for d in DISORDERS]
# axes[1, 0].bar(d_counts.index, d_counts.values, color=colors_d)
# axes[1, 0].set_title("Disorder Positives (Blue=Trained, Gray=Untrained)")
# axes[1, 0].tick_params(axis="x", rotation=30)

# axes[1, 1].hist(dist_meta["word_count"].clip(0, 100), bins=35)
# axes[1, 1].axvline(MAX_LEN, color="red", linestyle="--", label=f"MAX_LEN={MAX_LEN}")
# axes[1, 1].set_title("Word Count Distribution (Clipped at 100)")
# axes[1, 1].legend()

# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "dataset_distributions.png", dpi=170)
# plt.close(fig)


# # =============================================================================
# # 5. SPLITS, VOCABULARY & DUAL-HEAD ARCHITECTURE
# # =============================================================================
# row_ids = np.arange(len(master_df))
# train_ids, temp_ids = train_test_split(row_ids, test_size=0.20, random_state=SEED, stratify=master_df["stratum"])
# val_ids, test_ids = train_test_split(
#     temp_ids, test_size=0.50, random_state=SEED,
#     stratify=master_df["stratum"].iloc[temp_ids]
# )

# word_index = build_vocab(master_df["text"].iloc[train_ids])
# X_padded = encode_texts(master_df["text"], word_index)

# rng = np.random.default_rng(SEED)
# for arr_ids in (train_ids, val_ids, test_ids):
#     rng.shuffle(arr_ids)

# X_train, X_val, X_test = X_padded[train_ids], X_padded[val_ids], X_padded[test_ids]
# ye_train, ye_val, ye_test = y_emotion_all[train_ids], y_emotion_all[val_ids], y_emotion_all[test_ids]
# yd_train, yd_val, yd_test = y_disorders_all[train_ids], y_disorders_all[val_ids], y_disorders_all[test_ids]

# w_emotion = compute_sample_weight("balanced", ye_train).astype("float32")
# w_disorder = np.ones(len(X_train), dtype="float32")


# class TokenLevelAttention(layers.Layer):
#     def __init__(self, key_dim=32, **kwargs):
#         super().__init__(**kwargs)
#         self.key_dim = int(key_dim)

#     def build(self, input_shape):
#         d = int(input_shape[0][-1])
#         self.wq = self.add_weight(name="wq", shape=(d, self.key_dim), initializer="glorot_uniform")
#         self.wk = self.add_weight(name="wk", shape=(d, self.key_dim), initializer="glorot_uniform")
#         self.wv = self.add_weight(name="wv", shape=(d, d), initializer="glorot_uniform")
#         super().build(input_shape)

#     def call(self, inputs):
#         x, ids = inputs
#         valid = tf.not_equal(ids, 0)
#         valid = tf.logical_or(valid, tf.logical_not(tf.reduce_any(valid, axis=1, keepdims=True)))
#         q, k, v = tf.matmul(x, self.wq), tf.matmul(x, self.wk), tf.matmul(x, self.wv)
#         scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.key_dim, x.dtype))
#         scores = tf.where(valid[:, None, :], scores, tf.constant(-1e9, scores.dtype))
#         out = tf.matmul(tf.nn.softmax(scores, axis=-1), v)
#         return tf.where(valid[:, :, None], out, tf.constant(-1e9, out.dtype))

#     def compute_output_shape(self, input_shape):
#         return input_shape[0]

#     def get_config(self):
#         cfg = super().get_config()
#         cfg.update({"key_dim": self.key_dim})
#         return cfg


# def build_model():
#     inputs = layers.Input(shape=(MAX_LEN,), dtype="int32", name="text_input")
#     emb = layers.Embedding(MAX_WORDS, EMBED_DIM, name="token_embedding")(inputs)
#     attn = TokenLevelAttention(key_dim=KEY_DIM, name="token_attention")([emb, inputs])
#     pooled = layers.GlobalMaxPooling1D(name="token_max_pool")(attn)
#     shared = layers.Dropout(0.3, name="shared_dropout")(pooled)

#     emo = layers.Dense(64, activation="relu", name="emotion_dense")(shared)
#     emotion_out = layers.Dense(len(EMOTIONS), activation="softmax", name="emotion_head")(emo)

#     dis = layers.Dense(64, activation="relu", name="disorder_dense")(shared)
#     disorder_out = layers.Dense(len(DISORDERS), activation="sigmoid", name="disorder_head")(dis)

#     model = Model(inputs, {"emotion_head": emotion_out, "disorder_head": disorder_out}, name="mindcare_dual_head")
#     model.compile(
#         optimizer=keras.optimizers.Adam(1e-3),
#         loss={"emotion_head": "sparse_categorical_crossentropy", "disorder_head": "binary_crossentropy"},
#         metrics={"emotion_head": ["accuracy"], "disorder_head": ["binary_accuracy"]},
#     )
#     return model


# def unpack(pred):
#     return (pred["emotion_head"], pred["disorder_head"]) if isinstance(pred, dict) else (pred[0], pred[1])


# # =============================================================================
# # 6. EPOCH STABILITY SWEEP (e.g. 8, 10, 12 EPOCHS)
# # =============================================================================
# sweep_rows = []
# histories_by_ep = {}
# best_model = None
# best_score = -1.0
# best_ep = None

# for ep in EPOCH_CANDIDATES:
#     print(f"\n--- Training Dual-Head Model for {ep} Epochs ---")
#     m = build_model()
#     hist = m.fit(
#         X_train, {"emotion_head": ye_train, "disorder_head": yd_train},
#         sample_weight={"emotion_head": w_emotion, "disorder_head": w_disorder},
#         validation_data=(X_val, {"emotion_head": ye_val, "disorder_head": yd_val}),
#         epochs=ep, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
#         callbacks=[
#             keras.callbacks.ModelCheckpoint(
#                 filepath=str(MODELS_OUT_DIR / f"dual_head_ep{ep}_best.keras"),
#                 monitor="val_loss", save_best_only=True
#             )
#         ],
#     )
#     histories_by_ep[ep] = hist.history
#     pd.DataFrame(hist.history).to_csv(REPORTS_DIR / f"history_ep{ep}.csv", index=False)

#     ep_prob, dp_prob = unpack(m.predict(X_test, batch_size=256, verbose=0))
#     ep_pred = ep_prob.argmax(1)
#     emo_acc = float(accuracy_score(ye_test, ep_pred))
#     emo_mf1 = float(f1_score(ye_test, ep_pred, average="macro", zero_division=0))

#     aucs = [
#         roc_auc_score(yd_test[:, DISORDERS.index(d)], dp_prob[:, DISORDERS.index(d)])
#         for d in TRAINED_DISORDERS if yd_test[:, DISORDERS.index(d)].sum() > 0
#     ]
#     mean_auc = float(np.mean(aucs)) if aucs else np.nan
#     final_val_loss = float(hist.history["val_loss"][-1])

#     sweep_rows.append({
#         "epochs": ep,
#         "final_val_loss": final_val_loss,
#         "test_emotion_acc": emo_acc,
#         "test_emotion_macro_f1": emo_mf1,
#         "test_trained_disorder_mean_auc": mean_auc,
#     })

#     composite = emo_mf1 + (0.0 if np.isnan(mean_auc) else mean_auc)
#     if composite > best_score:
#         best_score = composite
#         best_model = m
#         best_ep = ep

# sweep_df = pd.DataFrame(sweep_rows)
# sweep_df.to_csv(REPORTS_DIR / "epoch_stability_sweep.csv", index=False)
# print("\n[SWEEP SUMMARY]")
# print(sweep_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# for ep, h in histories_by_ep.items():
#     axes[0].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", label=f"{ep} ep")
#     axes[1].plot(range(1, len(h["val_emotion_head_accuracy"]) + 1), h["val_emotion_head_accuracy"], marker="o", label=f"{ep} ep")
# axes[0].set_title("Validation Loss Across Epoch Budgets")
# axes[0].set_xlabel("Epoch")
# axes[0].legend()
# axes[1].set_title("Validation Emotion Accuracy Across Epoch Budgets")
# axes[1].set_xlabel("Epoch")
# axes[1].legend()
# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "epoch_stability_curves.png", dpi=170)
# plt.close(fig)

# model = best_model
# emo_prob, dis_prob = unpack(model.predict(X_test, batch_size=256, verbose=0))
# emo_pred = emo_prob.argmax(1)

# cm_emo = confusion_matrix(ye_test, emo_pred, labels=list(range(len(EMOTIONS))))
# plt.figure(figsize=(8, 6))
# sns.heatmap(cm_emo, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
# plt.title(f"Emotion Confusion Matrix (Best {best_ep}-Epoch Run)")
# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "emotion_confusion_matrix.png", dpi=170)
# plt.close()


# # =============================================================================
# # 7. UMAP & t-SNE EMBEDDING SCATTER
# # =============================================================================
# pool_model = keras.Model(inputs=model.input, outputs=model.get_layer("token_max_pool").output)
# n_vis = min(1500, len(X_test))
# vis_idx = np.random.default_rng(SEED).choice(len(X_test), size=n_vis, replace=False)
# emb_vis = pool_model.predict(X_test[vis_idx], batch_size=256, verbose=0)
# emo_vis_names = [EMOTIONS[i] for i in ye_test[vis_idx]]

# tsne_2d = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto").fit_transform(emb_vis)
# has_umap = False
# try:
#     import umap
#     umap_2d = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(emb_vis)
#     has_umap = True
# except Exception as exc:
#     print(f"[UMAP] Skipped ({exc})")

# fig, axes = plt.subplots(1, 2 if has_umap else 1, figsize=(15 if has_umap else 8, 6))
# ax_tsne = axes[0] if has_umap else axes
# for e_name in EMOTIONS:
#     mask = np.array([x == e_name for x in emo_vis_names])
#     if mask.any():
#         ax_tsne.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], s=10, alpha=0.65, label=e_name)
# ax_tsne.set_title("t-SNE of Pooled Representations")
# ax_tsne.legend(markerscale=2, fontsize=8)

# if has_umap:
#     for e_name in EMOTIONS:
#         mask = np.array([x == e_name for x in emo_vis_names])
#         if mask.any():
#             axes[1].scatter(umap_2d[mask, 0], umap_2d[mask, 1], s=10, alpha=0.65, label=e_name)
#     axes[1].set_title("UMAP of Pooled Representations")
#     axes[1].legend(markerscale=2, fontsize=8)

# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "embedding_scatter_umap_tsne.png", dpi=170)
# plt.close(fig)


# # =============================================================================
# # 8. TOP TF-IDF N-GRAM DIVERGING BAR CHARTS (+ OPTIONAL WORDCLOUDS)
# # =============================================================================
# tfidf_texts = master_df["text"].iloc[test_ids].tolist()
# tfidf_labels = [EMOTIONS[i] for i in ye_test]
# vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, stop_words="english")
# X_tfidf = vec.fit_transform(tfidf_texts).toarray()
# terms = np.array(vec.get_feature_names_out())

# fig, axes = plt.subplots(2, 3, figsize=(18, 10))
# for ax, e_name in zip(axes.flat, EMOTIONS):
#     pos_mask = np.array([lbl == e_name for lbl in tfidf_labels])
#     neg_mask = ~pos_mask
#     if pos_mask.sum() == 0 or neg_mask.sum() == 0:
#         continue
#     diff = X_tfidf[pos_mask].mean(axis=0) - X_tfidf[neg_mask].mean(axis=0)
#     sel = np.concatenate([np.argsort(diff)[:6], np.argsort(diff)[-6:]])
#     vals = diff[sel]
#     lbls = terms[sel]
#     colors = ["tomato" if v < 0 else "seagreen" for v in vals]
#     ax.barh(lbls, vals, color=colors)
#     ax.axvline(0, color="black", linewidth=0.8)
#     ax.set_title(f"Top TF-IDF N-Grams: {e_name} vs Rest")
#     ax.tick_params(axis="y", labelsize=8)

# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "tfidf_ngram_diverging_bars.png", dpi=170)
# plt.close(fig)

# try:
#     from wordcloud import WordCloud
#     wc_dir = PLOTS_DIR / "wordclouds"
#     wc_dir.mkdir(exist_ok=True)
#     for e_name in EMOTIONS:
#         corpus_e = " ".join(t for t, l in zip(tfidf_texts, tfidf_labels) if l == e_name)
#         if corpus_e.strip():
#             WordCloud(width=700, height=350, background_color="white", max_words=80).generate(corpus_e).to_file(
#                 str(wc_dir / f"wordcloud_{e_name}.png")
#             )
# except Exception as exc:
#     print(f"[WORDCLOUD] Skipped ({exc})")


# # =============================================================================
# # 9. CALIBRATION / RELIABILITY DIAGRAMS
# # =============================================================================
# fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# top1_conf = emo_prob.max(axis=1)
# top1_correct = (emo_pred == ye_test).astype(int)
# pt_emo, pp_emo = calibration_curve(top1_correct, top1_conf, n_bins=10, strategy="uniform")
# brier_emo = brier_score_loss(top1_correct, top1_conf)

# axes[0].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
# axes[0].plot(pp_emo, pt_emo, marker="o", label=f"Emotion Top-1 (Brier={brier_emo:.4f})")
# axes[0].set_title("Reliability Diagram — Softmax Emotion Head")
# axes[0].set_xlabel("Mean Predicted Confidence")
# axes[0].set_ylabel("Fraction Accurate")
# axes[0].legend()
# axes[0].grid(True, alpha=0.3)

# axes[1].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
# for d in TRAINED_DISORDERS:
#     idx = DISORDERS.index(d)
#     y_t = yd_test[:, idx]
#     y_p = dis_prob[:, idx]
#     if y_t.sum() >= 10:
#         pt, pp = calibration_curve(y_t, y_p, n_bins=8, strategy="quantile")
#         axes[1].plot(pp, pt, marker="s", markersize=4, label=d)
# axes[1].set_title("Reliability Diagram — Sigmoid Disorder Head")
# axes[1].set_xlabel("Mean Predicted Probability")
# axes[1].set_ylabel("Fraction of Positives")
# axes[1].legend(fontsize=8)
# axes[1].grid(True, alpha=0.3)

# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "calibration_reliability_diagrams.png", dpi=170)
# plt.close(fig)


# # =============================================================================
# # 10. TOKEN ATTENTION HEATMAP, LIME, SHAP & ONNX EXPORT
# # =============================================================================
# inv_vocab = {v: k for k, v in word_index.items()}
# attn_submodel = keras.Model(inputs=model.input, outputs=model.get_layer("token_attention").output)
# sample_ids = X_test[:1]
# attn_feat = attn_submodel.predict(sample_ids, verbose=0)[0]
# non_pad = max(1, min(int((sample_ids[0] != 0).sum()), 25))
# tok_labels = [inv_vocab.get(int(t), "<PAD>") for t in sample_ids[0][:non_pad]]

# plt.figure(figsize=(12, 3.2))
# sns.heatmap(attn_feat[:non_pad, :32].T, cmap="viridis", xticklabels=tok_labels, yticklabels=False)
# plt.xticks(rotation=35, ha="right")
# plt.title("TokenLevelAttention Output Features")
# plt.tight_layout()
# plt.savefig(PLOTS_DIR / "token_attention_heatmap.png", dpi=170)
# plt.close()

# try:
#     from lime.lime_text import LimeTextExplainer
#     sample_raw_text = master_df["text"].iloc[int(test_ids[0])]

#     def predict_emo_lime(texts):
#         ids = encode_texts([clean_text(t) for t in texts], word_index, MAX_LEN)
#         ep, _ = unpack(model.predict(ids, batch_size=64, verbose=0))
#         return ep

#     lime_emo = LimeTextExplainer(class_names=EMOTIONS)
#     exp_emo = lime_emo.explain_instance(sample_raw_text, predict_emo_lime, num_features=10, num_samples=200)
#     exp_emo.save_to_file(str(REPORTS_DIR / "lime_emotion_explanation.html"))
#     fig_le = exp_emo.as_pyplot_figure()
#     fig_le.tight_layout()
#     fig_le.savefig(PLOTS_DIR / "lime_emotion_explanation.png", dpi=160)
#     plt.close(fig_le)
# except Exception as exc:
#     print(f"[LIME] Skipped ({exc})")

# try:
#     import shap
#     bg = np.asarray(X_train[:12], dtype=np.int32)
#     tgt = np.asarray(X_test[:1], dtype=np.int32)

#     def predict_emo_shap(ids_2d):
#         arr = np.clip(np.rint(np.asarray(ids_2d)), 0, MAX_WORDS - 1).astype(np.int32)
#         ep, _ = unpack(model.predict(arr, batch_size=64, verbose=0))
#         return ep

#     explainer = shap.KernelExplainer(predict_emo_shap, bg)
#     shap_vals = explainer.shap_values(tgt, nsamples=50)
#     np.savez_compressed(REPORTS_DIR / "dual_head_shap.npz", shap_values=np.asarray(shap_vals, dtype=object))
#     arr_sv = np.asarray(shap_vals)
#     mean_abs_tok = np.mean(np.abs(arr_sv), axis=tuple(range(arr_sv.ndim - 1))) if arr_sv.ndim >= 2 else np.abs(arr_sv)
#     plt.figure(figsize=(11, 4))
#     plt.bar(np.arange(min(MAX_LEN, len(mean_abs_tok))), mean_abs_tok[:MAX_LEN])
#     plt.title("SHAP Mean |Value| Across Token Positions")
#     plt.xlabel("Token position")
#     plt.ylabel("Mean |SHAP|")
#     plt.tight_layout()
#     plt.savefig(PLOTS_DIR / "shap_token_positions.png", dpi=170)
#     plt.close()
# except Exception as exc:
#     print(f"[SHAP] Skipped ({exc})")

# model.save(str(MODELS_OUT_DIR / "expanded_9disorder_model.h5"), include_optimizer=False)
# joblib.dump(
#     {"word_index": word_index, "oov_token": "<UNK>", "num_words": MAX_WORDS, "max_len": MAX_LEN},
#     MODELS_OUT_DIR / "expanded_tokenizer.pkl"
# )
# joblib.dump(
#     {
#         "emotions": EMOTIONS, "disorders": DISORDERS,
#         "trained_disorders": TRAINED_DISORDERS, "untrained_disorders": UNTRAINED_DISORDERS,
#         "best_epochs": best_ep, "epoch_sweep_candidates": EPOCH_CANDIDATES,
#         "max_len": MAX_LEN, "max_words": MAX_WORDS,
#     },
#     MODELS_OUT_DIR / "expanded_labels.pkl"
# )

# try:
#     import tf2onnx, onnx
#     onnx_path = MODELS_OUT_DIR / "mindcare_dual_head.onnx"
#     spec = (tf.TensorSpec((None, MAX_LEN), tf.int32, name="text_input"),)

#     @tf.function(input_signature=spec)
#     def _serving_fn(x):
#         out = model(x, training=False)
#         return out["emotion_head"], out["disorder_head"]

#     tf2onnx.convert.from_function(_serving_fn, input_signature=spec, opset=15, output_path=str(onnx_path))
#     onnx.checker.check_model(onnx.load(str(onnx_path)))
#     print(f"[ONNX] Exported: {onnx_path}")
# except Exception as exc:
#     print(f"[ONNX] Skipped ({type(exc).__name__}: {exc})")

# shutil.make_archive(str(OUT_ROOT), "zip", root_dir=str(OUT_ROOT))
# print(f"\n[DONE] Saved everything to {OUT_ROOT.resolve()} and {OUT_ROOT}.zip")

import os
import re
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, f1_score, accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_VOCAB = 20000
MAX_LEN = 128
BATCH_SIZE = 64
EPOCHS = int(os.getenv("MINDCARE_EPOCHS", "20"))
EXTRA_DISORDER_FILE = os.getenv("MINDCARE_EXTRA_DISORDER_FILE", "").strip()  # e.g. Low et al. CSV/Parquet/JSONL
PT_SEARCH_DIRS = ["models", "mindcare_outputs/models", "mindcare_disorder_outputs/models", "."]
OUT_DIR = Path("mindcare_unmapped_pt_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text_raw(val) -> str:
    if not isinstance(val, str):
        return ""
    s = val.lower().strip()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"/?u/\w+|/?r/\w+|@\w+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_text_and_label(df: pd.DataFrame) -> pd.DataFrame:
    text_col = next((c for c in ("text", "selftext", "body", "post", "statement", "content") if c in df.columns), None)
    label_col = next((c for c in ("label", "disorder", "subreddit", "class", "category", "status") if c in df.columns), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Missing text/label columns. Available: {list(df.columns)}")

    title_series = df["title"].fillna("").astype(str) if "title" in df.columns else ""
    body_series = df[text_col].fillna("").astype(str)
    combined = (title_series + " " + body_series).map(clean_text_raw) if isinstance(title_series, pd.Series) else body_series.map(clean_text_raw)

    # Keep exact raw label strings without remapping
    raw_labels = df[label_col].dropna().astype(str).map(lambda x: x.strip())
    out = pd.DataFrame({"text": combined, "raw_label": df[label_col].astype(str).map(lambda x: x.strip())})
    out = out[(out["text"].str.len() >= 10) & (out["raw_label"] != "")].drop_duplicates("text").reset_index(drop=True)
    return out


# 1) Load mavinsao/reddit-mental-illness-82
ds_hf = load_dataset("mavinsao/reddit-mental-illness-82")
split_name = "train" if "train" in ds_hf else list(ds_hf.keys())[0]
frames = [extract_text_and_label(ds_hf[split_name].to_pandas())]

# 2) Optional Low et al. (or other local clinical file) loaded with unmapped labels
if EXTRA_DISORDER_FILE and Path(EXTRA_DISORDER_FILE).is_file():
    ext = Path(EXTRA_DISORDER_FILE).suffix.lower()
    if ext == ".parquet":
        extra_raw = pd.read_parquet(EXTRA_DISORDER_FILE)
    elif ext in {".json", ".jsonl"}:
        extra_raw = pd.read_json(EXTRA_DISORDER_FILE, lines=True)
    else:
        extra_raw = pd.read_csv(EXTRA_DISORDER_FILE, low_memory=False)
    frames.append(extract_text_and_label(extra_raw))

df = pd.concat(frames, ignore_index=True).drop_duplicates("text").reset_index(drop=True)
label_counts = df["raw_label"].value_counts()
valid_labels = label_counts[label_counts >= 20].index.tolist()
df = df[df["raw_label"].isin(valid_labels)].reset_index(drop=True)

# Unmapped exact label list sorted deterministically
classes = sorted(df["raw_label"].unique().tolist())
label2id = {lbl: idx for idx, lbl in enumerate(classes)}
df["target"] = df["raw_label"].map(label2id).astype(np.int64)
num_classes = len(classes)
print(f"Loaded {len(df):,} rows across {num_classes} unmapped labels: {classes}")


# 3) Train-only vocabulary & encoding
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["target"])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED, stratify=temp_df["target"])

from collections import Counter
freq = Counter(tok for t in train_df["text"] for tok in t.split())
vocab = {"<PAD>": 0, "<UNK>": 1}
for word, _ in freq.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)


def encode(texts):
    arr = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, 1) for tok in t.split()[:MAX_LEN]]
        arr[i, :len(ids)] = ids
    return arr


class TextDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


train_loader = DataLoader(TextDataset(encode(train_df["text"]), train_df["target"].to_numpy()), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TextDataset(encode(val_df["text"]), val_df["target"].to_numpy()), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TextDataset(encode(test_df["text"]), test_df["target"].to_numpy()), batch_size=BATCH_SIZE, shuffle=False)


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, n_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop_emb = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_proj = nn.Linear(hidden_dim * 2, 1)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.drop_fc = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x):
        mask = x.ne(0)
        emb = self.drop_emb(self.embedding(x))
        seq, _ = self.lstm(emb)
        scores = self.attn_proj(seq).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        ctx = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        feat = self.drop_fc(self.norm(ctx))
        return self.fc(feat)


def load_dynamic_pt(model: nn.Module, search_dirs: list[str]) -> str | None:
    pt_files = []
    for d in search_dirs:
        p = Path(d)
        if p.exists():
            pt_files.extend(sorted(p.rglob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True))

    for pt_path in pt_files:
        try:
            payload = torch.load(pt_path, map_location=DEVICE, weights_only=False)
            state = payload.get("model_state_dict", payload.get("state_dict", payload)) if isinstance(payload, dict) else None
            if not isinstance(state, dict):
                continue
            model_state = model.state_dict()
            compatible = {k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape}
            if len(compatible) > 0:
                model_state.update(compatible)
                model.load_state_dict(model_state)
                print(f"[DYNAMIC .PT] Loaded {len(compatible)}/{len(model_state)} matching tensors from {pt_path}")
                return str(pt_path)
        except Exception as e:
            print(f"[DYNAMIC .PT] Skipped {pt_path}: {e}")
    print("[DYNAMIC .PT] No compatible .pt weights found; training from scratch.")
    return None


model = BiLSTMAttentionClassifier(len(vocab), n_classes=num_classes).to(DEVICE)
loaded_from = load_dynamic_pt(model, PT_SEARCH_DIRS)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

best_val_loss = float("inf")
best_ckpt_path = OUT_DIR / "disorder_unmapped_best.pt"

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        optimizer.zero_grad()
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr_loss += loss.item() * len(by)
    tr_loss /= max(len(train_df), 1)

    model.eval()
    val_loss = 0.0
    with torch.inference_mode():
        for bx, by in val_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            val_loss += criterion(model(bx), by).item() * len(by)
    val_loss /= max(len(val_df), 1)
    print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "classes": classes}, best_ckpt_path)

model.load_state_dict(torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)["model_state_dict"])

# Evaluate on test set
model.eval()
y_true_list, y_pred_list, y_prob_list = [], [], []
with torch.inference_mode():
    for bx, by in test_loader:
        bx = bx.to(DEVICE)
        logits = model(bx)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        y_prob_list.append(probs)
        y_pred_list.append(probs.argmax(axis=1))
        y_true_list.append(by.numpy())

y_true = np.concatenate(y_true_list)
y_pred = np.concatenate(y_pred_list)
y_prob = np.concatenate(y_prob_list)

print("\nTest Accuracy:", round(accuracy_score(y_true, y_pred), 4), "| Macro-F1:", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4))
print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))

# Export ONNX
dummy_x = torch.ones((1, MAX_LEN), dtype=torch.long, device=DEVICE)
onnx_file = OUT_DIR / "disorder_unmapped_best.onnx"
torch.onnx.export(
    model.eval(), dummy_x, str(onnx_file),
    opset_version=17, input_names=["token_ids"], output_names=["logits"],
    dynamic_axes={"token_ids": {0: "batch_size"}, "logits": {0: "batch_size"}},
    dynamo=False
)
print(f"Saved best checkpoint -> {best_ckpt_path} and ONNX -> {onnx_file}")