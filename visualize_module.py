import os
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Auto-discover saved text model inside ./models
# ---------------------------------------------------------------------------
MODELS_ROOT = Path("models")
OUT_DIR = Path("viva_visuals/text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def find_text_model(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root.resolve()}")
    candidates = []
    for p in root.rglob("*"):
        name_low = p.as_posix().lower()
        if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt", ".pth", ".h5", ".keras", ".joblib", ".pkl", ".onnx"}:
            score = 2 if any(k in name_low for k in ("text", "bert", "xlmr", "nlp", "sentiment", "emotion")) else 1
            candidates.append((score, p))
    if not candidates:
        raise FileNotFoundError("No saved model artifacts found under models/")
    candidates.sort(key=lambda x: (-x[0], len(str(x[1]))))
    return candidates[0][1]

artifact_path = find_text_model(MODELS_ROOT)
model_dir = artifact_path.parent
print(f"[INFO] Discovered text artifact: {artifact_path}")

# ---------------------------------------------------------------------------
# 2. Sample evaluation texts & labels (replace with your validation split CSV)
# ---------------------------------------------------------------------------
SAMPLES = [
    ("I feel completely hopeless and cannot stop crying tonight.", 2),
    ("I am anxious about my exams and my heart keeps racing.", 1),
    ("Today went well, I finished my project and feel calm.", 0),
    ("Nobody understands what I am going through anymore.", 2),
    ("I feel stressed and exhausted from lack of sleep.", 1),
    ("Had a peaceful walk and talked with a close friend.", 0),
]
TEXTS = [t for t, _ in SAMPLES]
Y_TRUE = np.array([y for _, y in SAMPLES])
CLASS_NAMES = ["neutral_positive", "distress_anxiety", "high_risk_sadness"]

# ---------------------------------------------------------------------------
# 3. Load Predictor (Hugging Face Transformer vs. Keras vs. Sklearn)
# ---------------------------------------------------------------------------
predict_proba = None
hf_model = None
hf_tokenizer = None
sklearn_est = None

if (model_dir / "config.json").exists():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    hf_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        output_attentions=True,
        output_hidden_states=True,
    )
    hf_model.eval()
    if getattr(hf_model.config, "id2label", None):
        CLASS_NAMES = [hf_model.config.id2label[i] for i in sorted(hf_model.config.id2label)]

    def predict_proba(text_list):
        enc = hf_tokenizer(list(text_list), padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = hf_model(**enc).logits
            return torch.softmax(logits, dim=-1).cpu().numpy()

elif artifact_path.suffix in {".h5", ".keras"}:
    import tensorflow as tf
    keras_model = tf.keras.models.load_model(artifact_path)
    print("[INFO] Loaded Keras model; summary saved to viva_visuals/text/keras_summary.txt")
    with open(OUT_DIR / "keras_summary.txt", "w", encoding="utf-8") as f:
        keras_model.summary(print_fn=lambda line: f.write(line + "\n"))

elif artifact_path.suffix in {".joblib", ".pkl"}:
    import joblib
    sklearn_est = joblib.load(artifact_path)
    if hasattr(sklearn_est, "classes_"):
        CLASS_NAMES = [str(c) for c in sklearn_est.classes_]
    predict_proba = sklearn_est.predict_proba

# ===========================================================================
# TOOL 1: NETRON (Architecture & Tensor Shapes)
# ===========================================================================
print("\n[1/5] Preparing Netron model graph...")
netron_target = artifact_path
if hf_model is not None:
    try:
        import torch
        onnx_path = OUT_DIR / "text_transformer.onnx"
        dummy = hf_tokenizer(TEXTS[0], return_tensors="pt")
        torch.onnx.export(
            hf_model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
            opset_version=14,
        )
        netron_target = onnx_path
        print(f"[OK] Exported ONNX graph for Netron: {onnx_path}")
    except Exception as e:
        print(f"[WARN] ONNX export skipped ({e}); Netron can still open {artifact_path} directly.")

print(f"      -> Launch Netron anytime with: python -c \"import netron; netron.start(r'{netron_target}')\"")

# ===========================================================================
# TOOL 2: TENSORBOARD (Layer Activations, Hidden-State Norms & Embeddings)
# ===========================================================================
print("\n[2/5] Logging layer statistics & embeddings to TensorBoard...")
try:
    from torch.utils.tensorboard import SummaryWriter
    tb_dir = OUT_DIR / "tensorboard_logs"
    writer = SummaryWriter(log_dir=str(tb_dir))

    if hf_model is not None:
        import torch
        enc = hf_tokenizer(TEXTS, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            out = hf_model(**enc)

        # Log layer-by-layer hidden state distributions (histograms + mean/std scalars)
        for layer_idx, h in enumerate(out.hidden_states):
            vals = h.detach().cpu().numpy()
            writer.add_histogram("hidden_states/distribution", vals, global_step=layer_idx)
            writer.add_scalar("hidden_states/l2_norm", float(np.linalg.norm(vals)), global_step=layer_idx)
            writer.add_scalar("hidden_states/std", float(vals.std()), global_step=layer_idx)

        # Log attention entropy per transformer layer
        for layer_idx, attn in enumerate(out.attentions):
            p = attn.clamp(min=1e-9)
            entropy = -(p * p.log()).sum(dim=-1).mean().item()
            writer.add_scalar("attention/mean_entropy", entropy, global_step=layer_idx)

        # Log [CLS] embeddings for TensorBoard Projector
        cls_emb = out.hidden_states[-1][:, 0, :].detach().cpu()
        writer.add_embedding(cls_emb, metadata=TEXTS, tag="text_cls_embeddings")

    writer.flush()
    writer.close()
    print(f"[OK] TensorBoard logs written to: {tb_dir}")
    print(f"      -> View with: tensorboard --logdir=\"{tb_dir}\"")
except Exception as e:
    print(f"[WARN] TensorBoard step skipped: {e}")

# ===========================================================================
# TOOL 3: YELLOWBRICK (Confusion Matrix & Classification Report)
# ===========================================================================
print("\n[3/5] Generating Yellowbrick diagnostic plots...")
if predict_proba is not None:
    try:
        from sklearn.base import BaseEstimator, ClassifierMixin
        from yellowbrick.classifier import ConfusionMatrix, ClassificationReport

        probs = predict_proba(TEXTS)
        # Align Y_TRUE indices if model has more/fewer classes
        y_eval = np.clip(Y_TRUE, 0, probs.shape[1] - 1)
        labels_eval = CLASS_NAMES[:probs.shape[1]]

        class PrecomputedWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, proba_fn, classes):
                self.proba_fn = proba_fn
                self.classes_ = np.arange(len(classes))
                self._estimator_type = "classifier"
            def fit(self, X, y=None):
                return self
            def predict_proba(self, X):
                return self.proba_fn(X)
            def predict(self, X):
                return np.argmax(self.predict_proba(X), axis=1)

        wrapper = PrecomputedWrapper(predict_proba, labels_eval)

        fig, ax = plt.subplots(figsize=(6, 5))
        cm = ConfusionMatrix(wrapper, classes=labels_eval, ax=ax)
        cm.score(TEXTS, y_eval)
        cm.finalize()
        fig.savefig(OUT_DIR / "yellowbrick_confusion_matrix.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        cr = ClassificationReport(wrapper, classes=labels_eval, support=True, ax=ax)
        cr.score(TEXTS, y_eval)
        cr.finalize()
        fig.savefig(OUT_DIR / "yellowbrick_classification_report.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved Yellowbrick PNGs to {OUT_DIR}")
    except Exception as e:
        print(f"[WARN] Yellowbrick step skipped: {e}")

# ===========================================================================
# TOOL 4: SHAP (Token-Level Shapley Attribution)
# ===========================================================================
print("\n[4/5] Computing SHAP token explanations...")
if predict_proba is not None:
    try:
        import shap
        masker = shap.maskers.Text(r"\W+")
        explainer = shap.Explainer(predict_proba, masker, output_names=CLASS_NAMES)
        shap_values = explainer(TEXTS[:2])

        # Save interactive HTML report + summary data
        html_str = shap.plots.text(shap_values, display=False)
        (OUT_DIR / "shap_text_explanations.html").write_text(html_str, encoding="utf-8")
        print(f"[OK] Saved SHAP interactive HTML: {OUT_DIR / 'shap_text_explanations.html'}")
    except Exception as e:
        print(f"[WARN] SHAP step skipped: {e}")

# ===========================================================================
# TOOL 5: LIME (Local Single-Prediction Surrogate Explanation)
# ===========================================================================
print("\n[5/5] Computing LIME local explanation...")
if predict_proba is not None:
    try:
        from lime.lime_text import LimeTextExplainer
        lime_explainer = LimeTextExplainer(class_names=CLASS_NAMES)
        exp = lime_explainer.explain_instance(
            TEXTS[0],
            predict_proba,
            num_features=8,
            num_samples=200,
        )
        exp.save_to_file(str(OUT_DIR / "lime_single_prediction.html"))
        fig = exp.as_pyplot_figure()
        fig.savefig(OUT_DIR / "lime_single_prediction.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved LIME HTML & PNG to {OUT_DIR}")
    except Exception as e:
        print(f"[WARN] LIME step skipped: {e}")

print("\n[DONE] All generated viva artifacts are in:", OUT_DIR.resolve())