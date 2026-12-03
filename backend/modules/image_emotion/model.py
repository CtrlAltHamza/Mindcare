"""
modules/image_emotion/model.py — Facial-expression classifier (v4: label-safe, train-matched preprocessing).

ROOT CAUSES FIXED HERE
----------------------
1. LABEL ORDER.  Old code trusted `model.config.id2label` blindly and keyed probabilities by those strings. If the
   checkpoint in model_files/vision was trained/saved in a different order (e.g. FER2013-CSV order: angry, disgust, fear,
   happy, SAD, SURPRISE, NEUTRAL), "happy" faces came out as "sad". Now we build `remap` from the checkpoint's OWN
   id2label (config.build_label_remap) and ALWAYS return canonical keys/order (config.EMOTION_LABELS). Generic
   LABEL_0.. names raise LabelMismatchError (with the env-var escape hatch) instead of guessing.
2. WRONG CHECKPOINT PATH. Runtime checkpoints resolve from model_files/vision first; legacy checkpoints are fallback
   candidates and can be overridden through MINDCARE_FACE_MODEL_PATH.
3. PREPROCESSING.  Exactly what training did: BGR(OpenCV)->RGB -> PIL -> resize (S,S) BILINEAR -> HF processor
   (rescale 1/255, Normalize(image_mean, image_std) from preprocessor_config.json). No CLAHE/sharpen here.
4. CALIBRATION.  Temperature is applied BEFORE softmax; TTA averages PROBABILITIES of the original and mirrored
   crop. Use debug_classify() to see logits vs probabilities when confidences look "all 0.5" or "all 0.99".
"""
import json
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
    FACE_IMAGE_MEAN,
    FACE_IMAGE_STD,
    FACE_LABEL_ORDER_OVERRIDE,
    FACE_MODEL_CANDIDATE_DIRS,
    HF_CACHE_DIR,
    IMAGE_EMOTION_MODEL_ID,      # re-exported: train_ensemble.py imports it from here
    MODEL_INPUT_SIZE,
    ONNX_CONVNEXT_MODEL_PATH,
    ONNX_CONVNEXT_IMAGE_MEAN,
    ONNX_CONVNEXT_IMAGE_STD,
    ONNX_CONVNEXT_WEIGHT,
    ONNX_VIT_MODEL_PATH,
    ONNX_VIT_WEIGHT,
    USE_ONNX_ENSEMBLE,
    USE_TTA_FLIP,
    LabelMismatchError,
    build_label_remap,
    is_nonempty_file,
)

logger = logging.getLogger("mindcare.image_emotion.model")

_lock = threading.Lock()
_onnx_initialized = False
_ort_vit_sess = None
_ort_convnext_sess = None
_onnx_backend_info: Dict[str, object] = {}
_model = None
_processor = None
_device = None
_remap: Optional[List[int]] = None
_model_source: Optional[str] = None
_load_error: Optional[str] = None


def _effective_ensemble_weights() -> Dict[str, float]:
    weights = {
        "convnext_tiny": max(0.0, ONNX_CONVNEXT_WEIGHT),
        "vit_full_finetuned": max(0.0, ONNX_VIT_WEIGHT),
    }
    total = sum(weights.values())
    return (
        {name: weight / total for name, weight in weights.items()}
        if total > 0.0 else
        {"convnext_tiny": 0.5, "vit_full_finetuned": 0.5}
    )


def _init_onnx_sessions() -> Tuple[Optional[object], Optional[object]]:
    """Lazily initialize the available ONNX models on CPU."""
    global _onnx_initialized, _ort_vit_sess, _ort_convnext_sess, _onnx_backend_info
    if _onnx_initialized:
        return _ort_vit_sess, _ort_convnext_sess
    with _lock:
        if _onnx_initialized:
            return _ort_vit_sess, _ort_convnext_sess

        loaded_models = []
        errors = {}
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if ONNX_VIT_MODEL_PATH and is_nonempty_file(ONNX_VIT_MODEL_PATH):
                try:
                    _ort_vit_sess = ort.InferenceSession(
                        ONNX_VIT_MODEL_PATH,
                        sess_options=options,
                        providers=["CPUExecutionProvider"],
                    )
                    loaded_models.append("vit_full_finetuned")
                except Exception as exc:
                    errors["vit"] = str(exc)
                    logger.warning("Failed to load ViT ONNX at %s: %s", ONNX_VIT_MODEL_PATH, exc)
            else:
                errors["vit"] = f"Missing file: {ONNX_VIT_MODEL_PATH}"

            if USE_ONNX_ENSEMBLE:
                if ONNX_CONVNEXT_MODEL_PATH and is_nonempty_file(ONNX_CONVNEXT_MODEL_PATH):
                    try:
                        _ort_convnext_sess = ort.InferenceSession(
                            ONNX_CONVNEXT_MODEL_PATH,
                            sess_options=options,
                            providers=["CPUExecutionProvider"],
                        )
                        loaded_models.append("convnext_tiny")
                    except Exception as exc:
                        errors["convnext"] = str(exc)
                        logger.warning("Failed to load ConvNeXt ONNX at %s: %s", ONNX_CONVNEXT_MODEL_PATH, exc)
                else:
                    errors["convnext"] = f"Missing file: {ONNX_CONVNEXT_MODEL_PATH}"
        except Exception as exc:
            errors["onnxruntime"] = str(exc)
            logger.warning("onnxruntime unavailable or failed to initialize: %s", exc)

        effective_weights = _effective_ensemble_weights()
        _onnx_backend_info = {
            "mode": "onnx_ensemble" if len(loaded_models) == 2 else ("onnx_single" if loaded_models else "fallback"),
            "loaded_onnx_models": loaded_models,
            "vit_onnx_path": ONNX_VIT_MODEL_PATH,
            "convnext_onnx_path": ONNX_CONVNEXT_MODEL_PATH,
            "weights": effective_weights,
            "ensemble_formula": (
                f"{effective_weights['convnext_tiny']:.2f} * convnext_tiny + "
                f"{effective_weights['vit_full_finetuned']:.2f} * vit_full_finetuned"
                if len(loaded_models) == 2 else None
            ),
            "errors": errors,
        }
        _onnx_initialized = True
        logger.info("ONNX emotion backend status: %s", _onnx_backend_info)
        return _ort_vit_sess, _ort_convnext_sess


def _detect_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _has_weights(path: str) -> bool:
    return is_nonempty_file(os.path.join(path, "config.json")) and (
        is_nonempty_file(os.path.join(path, "model.safetensors"))
        or is_nonempty_file(os.path.join(path, "pytorch_model.bin"))
    )


def _resolve_source() -> Tuple[str, bool]:
    for d in FACE_MODEL_CANDIDATE_DIRS:
        paths = [d] if os.path.isabs(d) else [
            os.path.abspath(d),
            os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), d)),
        ]
        for p in dict.fromkeys(paths):
            if not _has_weights(p):
                continue
            try:
                with open(os.path.join(p, "config.json"), encoding="utf-8") as checkpoint_config:
                    id2label = json.load(checkpoint_config).get("id2label", {})
                build_label_remap(id2label, FACE_LABEL_ORDER_OVERRIDE)
            except LabelMismatchError as exc:
                logger.warning("Skipping incomplete face checkpoint at %s: %s", p, exc)
                continue
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Skipping unreadable face checkpoint at %s: %s", p, exc)
                continue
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
            proc.size = {"height": MODEL_INPUT_SIZE, "width": MODEL_INPUT_SIZE}
            proc.resample = Image.BILINEAR
            proc.do_resize = True
            proc.do_rescale = True
            proc.rescale_factor = 1.0 / 255.0
            proc.do_normalize = True
            proc.image_mean = list(FACE_IMAGE_MEAN)
            proc.image_std = list(FACE_IMAGE_STD)
            try:
                mdl = AutoModelForImageClassification.from_pretrained(
                    target,
                    cache_dir=HF_CACHE_DIR,
                    local_files_only=offline,
                    attn_implementation="eager",
                )
            except TypeError:
                logger.debug("Model loader does not accept attn_implementation; retrying with defaults.")
                mdl = AutoModelForImageClassification.from_pretrained(
                    target, cache_dir=HF_CACHE_DIR, local_files_only=offline)
            mdl = mdl.to(_device)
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
                f"Emotion model failed to load ({exc}). Place a complete 7-class checkpoint under "
                f"model_files/vision/huggingface, or allow one online download of '{IMAGE_EMOTION_MODEL_ID}' "
                f"into {HF_CACHE_DIR}.") from exc
    return _model, _processor, _device


def is_loaded() -> bool:
    vit_sess, convnext_sess = _init_onnx_sessions()
    return vit_sess is not None or convnext_sess is not None or _model is not None


def model_status() -> dict:
    vit_sess, convnext_sess = _init_onnx_sessions()
    loaded = vit_sess is not None or convnext_sess is not None or _model is not None
    return {
        "loaded": loaded,
        "source": _onnx_backend_info.get("mode") if vit_sess is not None or convnext_sess is not None else _model_source,
        "device": (
            str(_device) if _device is not None
            else "CPUExecutionProvider" if vit_sess is not None or convnext_sess is not None
            else None
        ),
        "checkpoint_labels": dict(_model.config.id2label) if _model is not None else None,
        "canonical_labels": EMOTION_LABELS,
        "remap_model_to_canonical": _remap,
        "input_size": MODEL_INPUT_SIZE,
        "preprocessing": {
            "size": [MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
            "dtype": "float32",
            "layout": "NCHW",
            "image_mean": FACE_IMAGE_MEAN,
            "image_std": FACE_IMAGE_STD,
            "models": {
                "vit_full_finetuned": {
                    "image_mean": FACE_IMAGE_MEAN,
                    "image_std": FACE_IMAGE_STD,
                },
                "convnext_tiny": {
                    "image_mean": ONNX_CONVNEXT_IMAGE_MEAN,
                    "image_std": ONNX_CONVNEXT_IMAGE_STD,
                },
            },
        },
        "tta_enabled": USE_TTA_FLIP,
        "temperature": EMOTION_TEMPERATURE,
        "onnx": _onnx_backend_info,
        "vit_onnx_loaded": vit_sess is not None,
        "convnext_onnx_loaded": convnext_sess is not None,
        "pytorch_fallback_loaded": _model is not None,
        "pytorch_fallback_source": _model_source,
        "pytorch_fallback_error": _load_error,
        "error": _load_error,
        "candidates": FACE_MODEL_CANDIDATE_DIRS,
        "model_id": IMAGE_EMOTION_MODEL_ID,
    }


def preprocess_crop(crop_bgr: np.ndarray) -> Image.Image:
    """Convert a BGR crop to RGB and bilinearly resize it to the shared model input size."""
    if crop_bgr.ndim == 2:                                      # grayscale safety
        crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)             # OpenCV=BGR, PIL/ViT=RGB  (the classic swap bug)
    return Image.fromarray(rgb).resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.BILINEAR)


def pils_to_tensor(
    pils: List[Image.Image],
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> np.ndarray:
    """Normalize resized RGB PIL images into a model-specific float32 NCHW tensor."""
    mean_values = np.asarray(FACE_IMAGE_MEAN if mean is None else mean, dtype=np.float32)
    std_values = np.asarray(FACE_IMAGE_STD if std is None else std, dtype=np.float32)
    if mean_values.shape != (3,) or std_values.shape != (3,) or np.any(std_values == 0):
        raise ValueError("Image normalization mean and std must each contain three valid channels.")
    mean_values = mean_values.reshape(1, 3, 1, 1)
    std_values = std_values.reshape(1, 3, 1, 1)
    pixels = np.stack(
        [
            np.asarray(im.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
            for im in pils
        ],
        axis=0,
    )
    return ((np.transpose(pixels, (0, 3, 1, 2)) - mean_values) / std_values).astype(np.float32)


def _run_onnx_session(sess, tensor_nchw: np.ndarray) -> np.ndarray:
    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: tensor_nchw})[0]
    return _softmax(np.asarray(logits), temp=EMOTION_TEMPERATURE)


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    totals = np.sum(exp_values, axis=-1, keepdims=True)
    return exp_values / np.where(totals > 0.0, totals, 1.0)


def _classify_with_onnx(
    face_crops_bgr: List[np.ndarray],
    vit_sess,
    convnext_sess,
) -> List[dict]:
    pils = [preprocess_crop(crop) for crop in face_crops_bgr]
    per_model_probs = {}
    for model_name, session in (
        ("convnext_tiny", convnext_sess),
        ("vit_full_finetuned", vit_sess),
    ):
        if session is None:
            continue
        mean, std = (
            (ONNX_CONVNEXT_IMAGE_MEAN, ONNX_CONVNEXT_IMAGE_STD)
            if model_name == "convnext_tiny"
            else (FACE_IMAGE_MEAN, FACE_IMAGE_STD)
        )
        pixels = pils_to_tensor(pils, mean, std)
        probabilities = _run_onnx_session(session, pixels)
        if USE_TTA_FLIP:
            flipped = pils_to_tensor(
                [image.transpose(Image.FLIP_LEFT_RIGHT) for image in pils],
                mean,
                std,
            )
            probabilities = 0.5 * (probabilities + _run_onnx_session(session, flipped))
        per_model_probs[model_name] = probabilities

    if "convnext_tiny" in per_model_probs and "vit_full_finetuned" in per_model_probs:
        weights = _effective_ensemble_weights()
        combined = sum(weights[name] * per_model_probs[name] for name in weights)
    else:
        combined = next(iter(per_model_probs.values()))

    totals = np.sum(combined, axis=-1, keepdims=True)
    combined = combined / np.where(totals > 0.0, totals, 1.0)
    results = []
    for index, row in enumerate(combined):
        order = np.argsort(-row)
        probs = {label: round(float(row[i]), 4) for i, label in enumerate(EMOTION_LABELS)}
        prob_sum = sum(probs.values())
        if prob_sum > 0:
            probs = {label: value / prob_sum for label, value in probs.items()}
        top = EMOTION_LABELS[int(order[0])]
        model_results = {}
        for model_name, model_probs in per_model_probs.items():
            model_row = model_probs[index]
            model_results[model_name] = {
                "top_emotion": EMOTION_LABELS[int(np.argmax(model_row))],
                "confidence": round(float(np.max(model_row)), 4),
            }
        agreement = None
        if len(model_results) == 2:
            agreement = (
                model_results["convnext_tiny"]["top_emotion"]
                == model_results["vit_full_finetuned"]["top_emotion"]
            )
        results.append({
            "emotion": top,
            "confidence": probs[top],
            "probabilities": probs,
            "attention_regions": None,
            "model_agreement": agreement,
            "ensemble_models": model_results,
            "top3": [[EMOTION_LABELS[int(i)], probs[EMOTION_LABELS[int(i)]]] for i in order[:3]],
        })
    return results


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
    vit_sess, convnext_sess = _init_onnx_sessions()
    if vit_sess is not None or convnext_sess is not None:
        return _classify_with_onnx(face_crops_bgr, vit_sess, convnext_sess)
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
        order = np.argsort(-row)
        raw_rounded = {EMOTION_LABELS[i]: round(float(row[i]), 4) for i in range(len(EMOTION_LABELS))}
        total_p = sum(raw_rounded.values())
        if total_p > 0:
            probs = {k: round(v / total_p, 4) for k, v in raw_rounded.items()}
        else:
            probs = raw_rounded
        top = EMOTION_LABELS[int(order[0])]
        results.append({
            "emotion": top,
            "confidence": probs[top],
            "probabilities": probs,
            "attention_regions": attention_regions[len(results)] if attention_regions else None,
            "top3": [[EMOTION_LABELS[int(i)], probs[EMOTION_LABELS[int(i)]]] for i in order[:3]],
        })
    return results


def debug_classify(face_crop_bgr: np.ndarray, verbose: bool = True) -> dict:
    """Prints everything needed to diagnose wrong labels / odd confidences for ONE face crop."""
    vit_sess, convnext_sess = _init_onnx_sessions()
    if vit_sess is not None or convnext_sess is not None:
        pil = preprocess_crop(face_crop_bgr)
        px = pils_to_tensor([pil])
        info = {
            "input_crop_shape_hwc_bgr": tuple(face_crop_bgr.shape),
            "pil_size_after_resize": pil.size,
            "pil_mode": pil.mode,
            "tensor_shape": tuple(px.shape),
            "tensor_min": float(px.min()),
            "tensor_max": float(px.max()),
            "tensor_mean": float(px.mean()),
            "tensor_std": float(px.std()),
            "status": model_status(),
            "prediction": classify_faces_batch([face_crop_bgr])[0],
        }
        if verbose:
            print("=" * 78)
            print("IMAGE-EMOTION DEBUG (ONNX DUAL ENSEMBLE)")
            print("=" * 78)
            for key, value in info.items():
                print(f"{key:28s}: {value}")
            print("=" * 78)
        return info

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
