"""
modules/image_emotion/model.py — Facial-expression classifier (v4: label-safe, train-matched preprocessing).

ROOT CAUSES FIXED HERE
----------------------
1. LABEL ORDER.  Old code trusted `model.config.id2label` blindly and keyed probabilities by those strings. If the
   checkpoint in ./models/face was trained/saved in a different order (e.g. FER2013-CSV order: angry, disgust, fear,
   happy, SAD, SURPRISE, NEUTRAL), "happy" faces came out as "sad". Now we build `remap` from the checkpoint's OWN
   id2label (config.build_label_remap) and ALWAYS return canonical keys/order (config.EMOTION_LABELS). Generic
   LABEL_0.. names raise LabelMismatchError (with the env-var escape hatch) instead of guessing.
2. WRONG CHECKPOINT PATH.  train_ensemble.py saves to ./models/face_ensemble, but the loader only looked at
   ./models/face -> the fine-tuned model was never used. Candidates are now checked in order (config).
3. PREPROCESSING.  Exactly what training did: BGR(OpenCV)->RGB -> PIL -> resize (S,S) BILINEAR -> HF processor
   (rescale 1/255, Normalize(image_mean, image_std) from preprocessor_config.json). No CLAHE/sharpen here.
4. CALIBRATION.  Temperature is applied BEFORE softmax; TTA averages PROBABILITIES of the original and mirrored
   crop. Use debug_classify() to see logits vs probabilities when confidences look "all 0.5" or "all 0.99".
"""
import logging
import math
import os
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import (
    EMOTION_LABELS,
    EMOTION_TEMPERATURE,
    FACE_LABEL_ORDER_OVERRIDE,
    FACE_MODEL_CANDIDATE_DIRS,
    HF_CACHE_DIR,
    IMAGE_EMOTION_MODEL_ID,      # re-exported: train_ensemble.py imports it from here
    MODEL_INPUT_SIZE,
    USE_TTA_FLIP,
    LabelMismatchError,
    build_label_remap,
)

logger = logging.getLogger("mindcare.image_emotion.model")

_lock = threading.Lock()
_model = None
_processor = None
_device = None
_remap: Optional[List[int]] = None
_model_source: Optional[str] = None
_load_error: Optional[str] = None


def _detect_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _has_weights(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "config.json")) and (
        os.path.isfile(os.path.join(path, "model.safetensors")) or os.path.isfile(os.path.join(path, "pytorch_model.bin")))


def _resolve_source() -> Tuple[str, bool]:
    for d in FACE_MODEL_CANDIDATE_DIRS:
        p = os.path.abspath(d)
        if _has_weights(p):
            return p, True
    return IMAGE_EMOTION_MODEL_ID, False


def get_model_and_processor():
    """Returns (model, processor, device). Also builds the checkpoint->canonical label remap."""
    global _model, _processor, _device, _remap, _model_source, _load_error
    if _model is not None:
        return _model, _processor, _device
    with _lock:
        if _model is not None:
            return _model, _processor, _device
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            _device = _detect_device()
            target, offline = _resolve_source()
            logger.info("Emotion model source: %s (%s)", target, "local" if offline else "hub/cache")
            proc = AutoImageProcessor.from_pretrained(target, cache_dir=HF_CACHE_DIR, local_files_only=offline)
            mdl = AutoModelForImageClassification.from_pretrained(
                target, cache_dir=HF_CACHE_DIR, local_files_only=offline).to(_device)
            mdl.eval()
            _remap = build_label_remap(mdl.config.id2label, FACE_LABEL_ORDER_OVERRIDE)   # raises if labels unusable
            _processor, _model, _model_source = proc, mdl, target
            logger.info("Emotion model loaded. checkpoint labels=%s -> canonical remap=%s",
                        dict(mdl.config.id2label), _remap)
        except LabelMismatchError as exc:
            _load_error = str(exc)
            logger.error("LABEL MISMATCH: %s", exc)
            raise
        except Exception as exc:
            _load_error = str(exc)
            logger.exception("Failed to load emotion model")
            raise RuntimeError(
                f"Emotion model failed to load ({exc}). Place model files under ./models/face_ensemble or "
                f"./models/face, or allow one online download of '{IMAGE_EMOTION_MODEL_ID}' into {HF_CACHE_DIR}.") from exc
    return _model, _processor, _device


def is_loaded() -> bool:
    return _model is not None


def model_status() -> dict:
    if _model is not None:
        return {"loaded": True, "source": _model_source, "device": str(_device),
                "checkpoint_labels": dict(_model.config.id2label), "canonical_labels": EMOTION_LABELS,
                "remap_model_to_canonical": _remap, "tta_enabled": USE_TTA_FLIP, "temperature": EMOTION_TEMPERATURE}
    return {"loaded": False, "error": _load_error, "candidates": FACE_MODEL_CANDIDATE_DIRS,
            "model_id": IMAGE_EMOTION_MODEL_ID}


def _input_size() -> int:
    size = getattr(_processor, "size", None)
    if isinstance(size, dict):
        return int(size.get("height") or size.get("shortest_edge") or MODEL_INPUT_SIZE)
    return MODEL_INPUT_SIZE


def preprocess_crop(crop_bgr: np.ndarray) -> Image.Image:
    """BGR crop -> RGB PIL image resized exactly like train_ensemble.py's eval path (BILINEAR, square)."""
    if crop_bgr.ndim == 2:                                      # grayscale safety
        crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)             # OpenCV=BGR, PIL/ViT=RGB  (the classic swap bug)
    s = _input_size()
    return Image.fromarray(rgb).resize((s, s), Image.BILINEAR)


def smooth_emotion_sequence(
    frame_probs: List[dict[str, float]],
    alpha: float = 0.65,
) -> dict[str, float]:
    """Return the final EMA-smoothed probabilities for an ordered frame sequence."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if not frame_probs:
        return {}

    labels = list(frame_probs[0])
    labels.extend(
        label
        for frame in frame_probs[1:]
        for label in frame
        if label not in labels
    )
    smoothed = {label: float(frame_probs[0].get(label, 0.0)) for label in labels}
    for frame in frame_probs[1:]:
        for label in labels:
            smoothed[label] = (
                alpha * float(frame.get(label, 0.0))
                + (1.0 - alpha) * smoothed[label]
            )
    return smoothed


def _attention_regions(
    attentions,
) -> Optional[List[Optional[dict[str, float]]]]:
    """Convert last-layer CLS attention into normalized anatomical-band energy."""
    if not attentions:
        return None
    last_layer = attentions[-1]
    if hasattr(last_layer, "detach"):
        last_layer = last_layer.detach().cpu().numpy()
    values = np.asarray(last_layer)
    if values.ndim != 4 or values.shape[-1] != values.shape[-2]:
        return None

    patch_count = values.shape[-1] - 1
    grid_size = math.isqrt(patch_count)
    if grid_size * grid_size != patch_count:
        return None

    patch_attention = values.mean(axis=1)[:, 0, 1:]
    patch_attention = patch_attention.reshape(-1, grid_size, grid_size)
    patch_centers_y = (np.arange(grid_size) + 0.5) / grid_size
    bands = (
        ("brows_forehead", patch_centers_y < 0.35),
        ("eyes", (patch_centers_y >= 0.35) & (patch_centers_y < 0.65)),
        ("mouth_jaw", patch_centers_y >= 0.65),
    )
    results = []
    for frame_map in patch_attention:
        total = float(np.sum(frame_map))
        if not math.isfinite(total) or total <= 0.0:
            results.append(None)
            continue
        regions = {
            name: round(float(np.sum(frame_map[mask, :])) / total, 4)
            for name, mask in bands
        }
        results.append(regions)
    return results


def _forward(
    pils: List[Image.Image],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Tuple]]:
    """-> (pixel_values, logits, probs, attentions) in checkpoint label order."""
    import torch
    model, processor, device = get_model_and_processor()
    inputs = processor(images=pils, return_tensors="pt")
    px = inputs["pixel_values"]
    with torch.no_grad():
        try:
            outputs = model(pixel_values=px.to(device), output_attentions=True)
        except (TypeError, ValueError, RuntimeError) as exc:
            message = str(exc).lower()
            if "attention" not in message:
                raise
            logger.debug("Model does not support output_attentions; using logits-only inference: %s", exc)
            outputs = model(pixel_values=px.to(device))
        logits = outputs.logits
        probs = torch.softmax(logits / EMOTION_TEMPERATURE, dim=-1)
    return (
        px.numpy(),
        logits.cpu().numpy(),
        probs.cpu().numpy(),
        getattr(outputs, "attentions", None),
    )


def _to_canonical(probs_model_order: np.ndarray) -> np.ndarray:
    """Reorder (N, n_model_outputs) -> (N, 7) in EMOTION_LABELS order; dropped classes are removed and renormalised."""
    out = np.zeros((probs_model_order.shape[0], len(EMOTION_LABELS)), dtype=np.float64)
    for m, c in enumerate(_remap):
        if c >= 0:
            out[:, c] += probs_model_order[:, m]
    s = out.sum(axis=1, keepdims=True)
    return out / np.where(s > 0, s, 1.0)


def _transfer_surprise_to_happy(row: np.ndarray, aus: dict) -> None:
    """Reallocate surprise probability for an open-mouth smile without shock widening."""
    try:
        surprise_idx = EMOTION_LABELS.index("surprise")
        happy_idx = EMOTION_LABELS.index("happy")
        au12 = float(aus.get("AU12", 0.0))
        au25 = float(aus.get("AU25", 0.0))
        brow_widening = (
            float(aus.get("AU01", 0.0)) + float(aus.get("AU02", 0.0))
        ) / 2.0
    except (TypeError, ValueError):
        return

    top_two = np.argsort(-row)[:2]
    if (
        surprise_idx in top_two
        and au12 >= 0.55
        and au25 >= 0.30
        and 0.20 <= brow_widening <= 0.65
    ):
        transferred = float(row[surprise_idx]) * 0.60
        row[surprise_idx] -= transferred
        row[happy_idx] += transferred


def classify_faces_batch(face_crops_bgr: List[np.ndarray]) -> List[dict]:
    """
    One result per crop (order preserved):
      {"emotion": str, "confidence": float, "probabilities": {canonical_label: p}, "top3": [[label, p], ...]}
    """
    if not face_crops_bgr:
        return []
    get_model_and_processor()
    pils = [preprocess_crop(c) for c in face_crops_bgr]
    _, _, p, attentions = _forward(pils)
    attention_regions = _attention_regions(attentions)
    if USE_TTA_FLIP:                                            # average PROBABILITIES of original + mirrored crop
        _, _, pf, _ = _forward([im.transpose(Image.FLIP_LEFT_RIGHT) for im in pils])
        p = (p + pf) / 2.0
    canon = _to_canonical(p)
    results = []
    for row in canon:
        if EMOTION_LABELS.index("surprise") in np.argsort(-row)[:2]:
            from .au_detector import get_geometric_au_proxies
            geometry = get_geometric_au_proxies(face_crops_bgr[len(results)], assume_face=True)
            _transfer_surprise_to_happy(row, (geometry.get("aus") or {}) if geometry else {})
        order = np.argsort(-row)
        probs = {EMOTION_LABELS[i]: round(float(row[i]), 4) for i in range(len(EMOTION_LABELS))}
        top = EMOTION_LABELS[int(order[0])]
        results.append({"emotion": top, "confidence": probs[top], "probabilities": probs,
                        "attention_regions": attention_regions[len(results)] if attention_regions else None,
                        "top3": [[EMOTION_LABELS[int(i)], round(float(row[i]), 4)] for i in order[:3]]})
    return results


def debug_classify(face_crop_bgr: np.ndarray, verbose: bool = True) -> dict:
    """Prints everything needed to diagnose wrong labels / odd confidences for ONE face crop."""
    model, processor, _ = get_model_and_processor()
    pil = preprocess_crop(face_crop_bgr)
    px, logits, probs, _ = _forward([pil])
    canon = _to_canonical(probs)[0]
    id2label = model.config.id2label
    info = {
        "input_crop_shape_hwc_bgr": tuple(face_crop_bgr.shape),
        "pil_size_after_resize": pil.size, "pil_mode": pil.mode,
        "tensor_shape": tuple(px.shape),
        "tensor_min": float(px.min()), "tensor_max": float(px.max()),
        "tensor_mean": float(px.mean()), "tensor_std": float(px.std()),
        "processor_image_mean": getattr(processor, "image_mean", None),
        "processor_image_std": getattr(processor, "image_std", None),
        "logits_checkpoint_order": {str(id2label[i]): round(float(v), 3) for i, v in enumerate(logits[0])},
        "softmax_checkpoint_order": {str(id2label[i]): round(float(v), 4) for i, v in enumerate(probs[0])},
        "softmax_canonical_order": {EMOTION_LABELS[i]: round(float(v), 4) for i, v in enumerate(canon)},
        "top3": [[EMOTION_LABELS[int(i)], round(float(canon[int(i)]), 4)] for i in np.argsort(-canon)[:3]],
        "remap_model_to_canonical": _remap, "temperature": EMOTION_TEMPERATURE,
    }
    if verbose:
        print("=" * 78)
        print("IMAGE-EMOTION DEBUG")
        print("=" * 78)
        for k, v in info.items():
            print(f"{k:28s}: {v}")
        # a healthy ViT input after Normalize(0.5,0.5) lies in [-1, 1] with |mean| well below 1
        if info["tensor_max"] > 3 or info["tensor_min"] < -3:
            print("WARNING: tensor range looks un-normalised (expected about [-1, 1] for mean=std=0.5).")
        if max(info["softmax_canonical_order"].values()) > 0.98:
            print("NOTE: >0.98 confidence -> over-confident head; consider MINDCARE_EMOTION_TEMP=1.5-2.5.")
        print("=" * 78)
    return info
