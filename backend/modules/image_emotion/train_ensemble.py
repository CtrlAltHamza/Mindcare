"""
modules/image_emotion/train_ensemble.py — Cross-dataset FER training pipeline (v5).

P0/P1 FIXES AND ADDITIONS
-------------------------
P0 FIXES (bugs found in v4 review):
  * Domain loss no longer skipped on mixup batches — uses soft domain targets.
  * No global mutation of CANONICAL_CLASSES / CLASS_TO_IDX — derived table is
    passed to UnifiedFERDataset via self.class_to_idx.
  * mixup_batch() returns idx (needed by the domain-loss fix above).
  * Augmentation seed is now args.seed (was process-randomized hash(str(samples))).
  * FACE_CROP_PADDING imported from config (was hardcoded 0.15).
  * focal_loss() now supports label smoothing (docstring previously claimed it).
  * GRL lambda is scheduled (DANN sigmoid) instead of fixed 1.0.
  * Best-checkpoint selection uses macro-F1, not raw accuracy.
  * Defensive assert: no 'dropped' in head names (would break inference remap).

P1 ADDITIONS (generalization on ordinary photos):
  * Occlusion augmentation (random masks: hands/masks/hair).
  * Full-scene mix: 15% of training samples are the face pasted into a random
    background at random scale (5%–50% face area), so the model learns to find
    faces in cluttered scenes.
  * Multi-scale training: random 160/224/320 resize before the processor.
  * Feature-level Gaussian noise (DG_FEATURE_NOISE_STD) for domain generalization.

USAGE
-----
    python -m modules.image_emotion.train_ensemble ^
        --data-root ./uploads ^
        --output ./models/face_ensemble ^
        --epochs 20 --batch-size 64 --lr 3e-5
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import (
    AUG_FULLSCENE_PROB,
    AUG_MULTISCALE_PROB,
    AUG_OCCLUSION_PROB,
    DG_FEATURE_NOISE_STD,
    DG_GRL_MAX,
    DG_GRL_WARMUP_FRAC,
    FACE_CROP_PADDING,
    LABEL_SMOOTHING,
    build_class_to_idx,
    build_label_remap,
    EMOTION_LABELS,
)

logger = logging.getLogger("mindcare.image_emotion.train_ensemble")


# ── Canonical label space (NOT mutated after this point) ───────────────────
CANONICAL_CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASS_TO_IDX: Dict[str, int] = {
    "anger": 0, "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3, "happiness": 3,
    "neutral": 4,
    "sad": 5, "sadness": 5,
    "surprise": 6,
}

_AFFECTNET_MAP = {
    "anger": "anger", "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness", "happiness": "happiness",
    "sad": "sadness", "sadness": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}
_FER2013_MAP = {
    "angry": "anger", "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness", "happiness": "happiness",
    "sad": "sadness", "sadness": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}
_FER2013_CSV_IDX = {
    0: "anger", 1: "disgust", 2: "fear", 3: "happiness",
    4: "sadness", 5: "surprise", 6: "neutral",
}


# ── Sample container (unchanged) ───────────────────────────────────────────
@dataclass
class Sample:
    path: str
    label: str
    dataset: str
    subject: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None


# ── Dataset scanners (unchanged) ───────────────────────────────────────────
def _parse_data_yaml(yaml_path: Path) -> Dict[int, str]:
    if not yaml_path.exists():
        return {}
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml
        data = yaml.safe_load(text) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {i: str(v) for i, v in enumerate(names)}
    except ImportError:
        pass
    except Exception:
        pass
    import re
    m = re.search(r"names\s*:\s*\[([^\]]*)\]", text)
    if m:
        items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        return {i: v for i, v in enumerate(items)}
    m = re.search(r"names\s*:\s*\n((?:[ \t]+\d+\s*:\s*.+\n?)+)", text)
    if m:
        out = {}
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    out[int(k.strip())] = v.strip().strip("'\"")
                except ValueError:
                    continue
        return out
    return {}


def _read_yolo_label(txt_path: Path):
    out = []
    if not txt_path.exists():
        return out
    try:
        for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cid = int(float(parts[0]))
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except (ValueError, IndexError):
                continue
            x1 = max(0.0, cx - w / 2.0)
            y1 = max(0.0, cy - h / 2.0)
            x2 = min(1.0, cx + w / 2.0)
            y2 = min(1.0, cy + h / 2.0)
            if x2 > x1 and y2 > y1:
                out.append((cid, x1, y1, x2, y2))
    except Exception:
        pass
    return out


def _scan_affectnet(root: Path) -> List[Sample]:
    if root is None or not root.exists():
        return []
    IMG_EXTS = {".jpg", ".jpeg", ".png"}
    samples: List[Sample] = []
    yaml_candidates: List[Path] = []
    for depth in range(0, 4):
        pattern = "/".join(["*"] * depth) + ("/data.yaml" if depth else "data.yaml")
        yaml_candidates.extend(root.glob(pattern))
    yaml_path = next((p for p in yaml_candidates if p.is_file()), None)
    if yaml_path is not None:
        class_names = _parse_data_yaml(yaml_path)
        yolo_root = yaml_path.parent
        id_to_canonical = {cid: _AFFECTNET_MAP.get(raw.lower().strip()) for cid, raw in class_names.items()}

        def _walk(split_dir):
            for images_dir in split_dir.rglob("images"):
                if not images_dir.is_dir():
                    continue
                labels_dir = images_dir.parent / "labels"
                for img in images_dir.iterdir():
                    if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
                        continue
                    lbl = labels_dir / (img.stem + ".txt")
                    boxes = _read_yolo_label(lbl)
                    if not boxes:
                        continue
                    cid, x1, y1, x2, y2 = max(boxes, key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
                    canon = id_to_canonical.get(cid)
                    if canon is None:
                        continue
                    samples.append(Sample(str(img.resolve()), canon, "affectnet", None, (x1, y1, x2, y2)))

        found = False
        for name in ("train", "test", "valid", "val", "validation", "training"):
            sd = yolo_root / name
            if sd.exists() and sd.is_dir():
                _walk(sd)
                found = True
        if found and samples:
            return samples

    for split_name in ("Train", "Training", "train", "Val", "Validation", "val", "Test", "test"):
        sd = root / split_name
        if not sd.exists() or not sd.is_dir():
            continue
        for cls_dir in sorted(sd.iterdir()):
            if not cls_dir.is_dir():
                continue
            canon = _AFFECTNET_MAP.get(cls_dir.name.lower().strip())
            if canon is None:
                continue
            for img in cls_dir.iterdir():
                if img.is_file() and img.suffix.lower() in IMG_EXTS:
                    samples.append(Sample(str(img.resolve()), canon, "affectnet"))
    return samples


def _scan_fer2013(root: Path) -> List[Sample]:
    samples: List[Sample] = []
    if root is None or not root.exists():
        return []
    train_dir = root / "train"
    test_dir = root / "test"
    if train_dir.exists() and train_dir.is_dir():
        for split in [train_dir, test_dir]:
            if not split.exists():
                continue
            for cls_dir in sorted(split.iterdir()):
                if not cls_dir.is_dir():
                    continue
                canon = _FER2013_MAP.get(cls_dir.name.lower().strip())
                if canon is None:
                    continue
                for p in cls_dir.iterdir():
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        samples.append(Sample(str(p.resolve()), canon, "fer2013"))
        return samples
    csv_path = root / "fer2013.csv"
    if not csv_path.exists():
        for cand in root.glob("*.csv"):
            if "fer" in cand.name.lower():
                csv_path = cand
                break
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    idx = int(row["emotion"])
                    usage = row.get("Usage", "Training").strip().lower()
                except (KeyError, ValueError):
                    continue
                canon = _FER2013_CSV_IDX.get(idx)
                if canon is None:
                    continue
                samples.append(Sample(f"mem://{usage}/{len(samples)}", canon, "fer2013"))
        return samples
    return samples


class Fer2013CsvStore:
    def __init__(self, csv_path: str):
        self.rows: Dict[int, np.ndarray] = {}
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                try:
                    idx = int(row["emotion"])
                    pixels = row["pixels"]
                except (KeyError, ValueError):
                    continue
                if _FER2013_CSV_IDX.get(idx) is None:
                    continue
                self.rows[i] = np.array(pixels.split(), dtype=np.uint8).reshape(48, 48)
        logger.info("Fer2013CsvStore: cached %d rows.", len(self.rows))

    def get(self, idx):
        return self.rows[idx]

    def __len__(self):
        return len(self.rows)


# ── Augmentation (P1: occlusion, full-scene, multi-scale) ──────────────────
class DomainRandomizedAugment:
    """Heavy augmentation spanning AffectNet <-> FER2013 <-> ordinary photos."""

    def __init__(self, size: int = 224, seed: int = 0):
        self.size = size
        self.rng = random.Random(seed)

    def _u(self, lo, hi):
        return self.rng.uniform(lo, hi)

    def _occlude(self, img: np.ndarray) -> np.ndarray:
        """P1: paste 1–3 solid/patterned rectangles over the face (hands/masks/hair)."""
        h, w = img.shape[:2]
        n = self.rng.randint(1, 3)
        out = img.copy()
        for _ in range(n):
            bw = int(w * self._u(0.08, 0.30))
            bh = int(h * self._u(0.08, 0.30))
            x0 = self.rng.randint(0, max(0, w - bw))
            y0 = self.rng.randint(0, max(0, h - bh))
            color = self.rng.choice([(0, 0, 0), (128, 128, 128), (200, 200, 200), (255, 255, 255)])
            out[y0:y0 + bh, x0:x0 + bw] = color
        return out

    def __call__(self, pil: Image.Image) -> Image.Image:
        img = np.array(pil.convert("RGB"))
        h, w = img.shape[:2]

        # Standard augmentations (unchanged from v4)
        if self.rng.random() < 0.5:
            img = cv2.flip(img, 1)
        if self.rng.random() < 0.7:
            angle = self._u(-20.0, 20.0)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        if self.rng.random() < 0.4:
            shear = self._u(-0.18, 0.18)
            M = np.float32([[1, shear, 0], [0, 1, 0]])
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        if self.rng.random() < 0.8:
            img = np.clip(img.astype(np.float32) * self._u(0.7, 1.3) + self._u(-30, 30), 0, 255).astype(np.uint8)
        if self.rng.random() < 0.35:
            k = self.rng.choice([3, 5, 7])
            img = cv2.GaussianBlur(img, (k, k), sigmaX=self._u(0.4, 2.0))
        if self.rng.random() < 0.25:
            noise = np.random.normal(0, self._u(3.0, 12.0), img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.2:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

        # P1: occlusion
        if self.rng.random() < AUG_OCCLUSION_PROB:
            img = self._occlude(img)

        # Resized crop (unchanged)
        crop_scale = self._u(0.78, 1.0)
        cw, ch = int(w * crop_scale), int(h * crop_scale)
        x0 = self.rng.randint(0, max(0, w - cw))
        y0 = self.rng.randint(0, max(0, h - ch))
        img = img[y0:y0 + ch, x0:x0 + cw]

        # P1: multi-scale resize (random 160/224/320 before the processor)
        if self.rng.random() < AUG_MULTISCALE_PROB:
            target = self.rng.choice([160, 224, 320])
        else:
            target = self.size
        img = cv2.resize(img, (target, target), interpolation=cv2.INTER_AREA)

        # JPEG quality
        if self.rng.random() < 0.3:
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.rng.randint(35, 85)])
            if ok:
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        return Image.fromarray(img)


# ── Dataset (P1: full-scene mix, seed passthrough) ─────────────────────────
class UnifiedFERDataset:
    def __init__(self, samples, processor, augment, size, fer_csv_store=None,
                 class_to_idx=None, seed=0, backgrounds=None):
        self.samples = samples
        self.processor = processor
        self.augment = augment
        self.size = size
        self.class_to_idx = class_to_idx or CLASS_TO_IDX
        self.aug = DomainRandomizedAugment(size=size, seed=seed)   # P0: seed is now args.seed
        self.fer_csv = fer_csv_store
        self.backgrounds = backgrounds or []                       # P1: full-scene mix pool
        self._bg_rng = random.Random(seed + 7919)

    def __len__(self):
        return len(self.samples)

    def _load_image(self, s: Sample) -> Image.Image:
        if s.path.startswith("mem://"):
            row_idx = int(s.path.rsplit("/", 1)[-1])
            arr = self.fer_csv.get(row_idx)
            img = Image.fromarray(arr, mode="L").convert("RGB")
        else:
            img = Image.open(s.path).convert("RGB")
        if s.bbox is not None:
            w, h = img.size
            x1n, y1n, x2n, y2n = s.bbox
            bw, bh = (x2n - x1n), (y2n - y1n)
            pad = FACE_CROP_PADDING   # P0: no longer hardcoded 0.15
            x1n = max(0.0, x1n - pad * bw)
            y1n = max(0.0, y1n - pad * bh)
            x2n = min(1.0, x2n + pad * bw)
            y2n = min(1.0, y2n + pad * bh)
            box_px = (int(x1n * w), int(y1n * h), int(x2n * w), int(y2n * h))
            if box_px[2] > box_px[0] and box_px[3] > box_px[1]:
                img = img.crop(box_px)
        return img

    def _full_scene_mix(self, face_img: Image.Image) -> Image.Image:
        """P1: paste the face into a random background at random scale (5%–50% area)."""
        if not self.backgrounds:
            return face_img
        bg_path = self._bg_rng.choice(self.backgrounds)
        bg = Image.open(bg_path).convert("RGB")
        bw, bh = bg.size
        # Target face area = 5%–50% of image area.
        target_frac = self._bg_rng.uniform(0.05, 0.50)
        side = int((target_frac * bw * bh) ** 0.5)
        side = max(32, min(side, min(bw, bh) // 2))
        face = face_img.resize((side, side), Image.BILINEAR)
        x = self._bg_rng.randint(0, max(0, bw - side))
        y = self._bg_rng.randint(0, max(0, bh - side))
        bg.paste(face, (x, y))
        return bg

    def __getitem__(self, i):
        import torch
        s = self.samples[i]
        img = self._load_image(s)

        # P1: full-scene mix (do this BEFORE augmentation)
        if self.augment and self.backgrounds and self._bg_rng.random() < AUG_FULLSCENE_PROB:
            img = self._full_scene_mix(img)

        if self.augment:
            img = self.aug(img)
        else:
            size = self.processor.size.get("height", 224) if hasattr(self.processor, "size") else 224
            img = img.resize((size, size), Image.BILINEAR)

        # The HF processor always applies its own resize; feeding a square here is a no-op.
        px = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        y = torch.tensor(self.class_to_idx[s.label], dtype=torch.long)   # P0: local table, no global mutation
        d = torch.tensor({"affectnet": 0, "fer2013": 1}[s.dataset], dtype=torch.long)
        return px, y, d


# ── Domain-adversarial components (P0: lambda scheduling) ──────────────────
def _build_grad_reverse():
    import torch
    from torch.autograd import Function

    class _GradReverse(Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return -ctx.lambd * grad_output, None

    class GradReverse(torch.nn.Module):
        def __init__(self, lambd=1.0):
            super().__init__()
            self.lambd = lambd

        def forward(self, x):
            return _GradReverse.apply(x, self.lambd)

    return GradReverse


def _build_domain_classifier(hidden_size: int, n_domains=2, grl_lambda=1.0):
    import torch.nn as nn
    GRL = _build_grad_reverse()

    class DomainHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.grl = GRL(grl_lambda)
            self.net = nn.Sequential(
                nn.Linear(hidden_size, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, n_domains),
            )

        def set_lambda(self, lam: float):
            self.grl.lambd = lam

        def forward(self, features):
            return self.net(self.grl(features))

    return DomainHead()


# ── Losses (P0: label smoothing; P1: idx returned) ─────────────────────────
def focal_loss(logits, targets, gamma=2.0, smoothing=LABEL_SMOOTHING):
    import torch.nn.functional as F
    n = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    targets_oh = F.one_hot(targets, num_classes=n).float()
    if smoothing > 0:
        targets_oh = targets_oh * (1.0 - smoothing) + smoothing / n
    focal_weight = (1.0 - probs).pow(gamma)
    loss = -(targets_oh * focal_weight * log_probs).sum(dim=-1)
    return loss.mean()


def mixup_batch(px, y, alpha=0.2):
    """P0: returns idx so the domain-loss fix can use it."""
    import torch
    if alpha <= 0:
        return px, y, y, 1.0, torch.arange(px.size(0), device=px.device)
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(px.size(0), device=px.device)
    mixed = lam * px + (1 - lam) * px[idx]
    return mixed, y, y[idx], lam, idx


# ── Training routine ───────────────────────────────────────────────────────
def train(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import f1_score

    from .model import get_model_and_processor, IMAGE_EMOTION_MODEL_ID

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    def _split_other(samples, val_frac=0.10):
        local_rng = random.Random(args.seed)
        idx = list(range(len(samples)))
        local_rng.shuffle(idx)
        n_val = max(1, int(len(samples) * val_frac))
        val_idx = set(idx[:n_val])
        return ([s for i, s in enumerate(samples) if i not in val_idx],
                [s for i, s in enumerate(samples) if i in val_idx])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    data_root = Path(args.data_root).resolve()

    def _find_dir(root: Path, aliases, max_depth=5):
        alias_set = {a.lower() for a in aliases}
        if not root.exists():
            return None
        queue = [(root, 0)]
        seen = set()
        while queue:
            d, depth = queue.pop(0)
            try:
                d_resolved = d.resolve()
            except Exception:
                continue
            if d_resolved in seen or depth > max_depth:
                continue
            seen.add(d_resolved)
            try:
                entries = sorted(d.iterdir())
            except (PermissionError, OSError):
                continue
            for entry in entries:
                if not entry.is_dir():
                    continue
                if entry.name.lower() in alias_set:
                    return entry
                queue.append((entry, depth + 1))
        return None

    an_dir = _find_dir(data_root, ["affectnet", "affect_net"])
    fer_dir = _find_dir(data_root, ["fer2013", "fer-2013", "fer_2013", "fer2013_dataset"])
    an = _scan_affectnet(an_dir) if an_dir else []
    fer = _scan_fer2013(fer_dir) if fer_dir else []

    fer_csv_store = None
    if fer and fer[0].path.startswith("mem://"):
        csv_path = fer_dir / "fer2013.csv"
        if not csv_path.exists():
            for cand in fer_dir.glob("*.csv"):
                if "fer" in cand.name.lower():
                    csv_path = cand
                    break
        fer_csv_store = Fer2013CsvStore(str(csv_path))

    all_samples = an + fer
    if not all_samples:
        raise RuntimeError(f"No samples found under {data_root}.")
    logger.info("Total samples: %d  per-dataset: %s", len(all_samples), dict(Counter(s.dataset for s in all_samples)))

    an_train, an_val = _split_other(an) if an else ([], [])
    fer_train, fer_val = _split_other(fer) if fer else ([], [])
    train_samples = an_train + fer_train
    val_samples = an_val + fer_val
    logger.info("Train=%d  Val=%d", len(train_samples), len(val_samples))

    ds_counts = Counter(s.dataset for s in train_samples)
    cls_counts = Counter(s.label for s in train_samples)
    weights = [(1.0 / ds_counts[s.dataset]) * (1.0 / cls_counts[s.label]) for s in train_samples]
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=len(train_samples), replacement=True)

    model, processor, _ = get_model_and_processor()

    # ── LABEL SAFETY: derive from checkpoint id2label, do NOT mutate globals ──
    local_class_to_idx = build_class_to_idx(model.config.id2label, args.label_order_override)
    head_names = [(EMOTION_LABELS[c] if c >= 0 else "dropped")
                  for c in build_label_remap(model.config.id2label, args.label_order_override)]
    assert "dropped" not in head_names, (
        "Head contains a dropped class — inference's build_label_remap will fail. "
        "Re-save the base checkpoint without it, or set MINDCARE_FACE_LABEL_ORDER."
    )
    logger.info("Head order (index -> emotion): %s", dict(enumerate(head_names)))

    model = model.to(device)

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        with torch.no_grad():
            out = model(pixel_values=torch.zeros(1, 3, 224, 224, device=device), output_hidden_states=True)
        hidden_size = out.hidden_states[-1].shape[-1]

    domain_head = _build_domain_classifier(hidden_size, n_domains=2, grl_lambda=0.0).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": args.lr},
        {"params": domain_head.parameters(), "lr": args.lr * 5.0},
    ], weight_decay=0.02)

    total_steps = args.epochs * max(1, len(train_samples) // args.batch_size)
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    proc_size = processor.size.get("height", 224) if hasattr(processor, "size") else 224
    backgrounds = []
    if args.backgrounds_dir:
        bg_root = Path(args.backgrounds_dir)
        if bg_root.exists():
            backgrounds = [str(p) for p in bg_root.rglob("*.jpg") if p.is_file()]
            backgrounds += [str(p) for p in bg_root.rglob("*.jpeg") if p.is_file()]
            backgrounds += [str(p) for p in bg_root.rglob("*.png") if p.is_file()]
            logger.info("Full-scene mix pool: %d background images", len(backgrounds))

    train_ds = UnifiedFERDataset(train_samples, processor, augment=True, size=proc_size,
                                 fer_csv_store=fer_csv_store, class_to_idx=local_class_to_idx,
                                 seed=args.seed, backgrounds=backgrounds)
    val_ds = UnifiedFERDataset(val_samples, processor, augment=False, size=proc_size,
                               fer_csv_store=fer_csv_store, class_to_idx=local_class_to_idx,
                               seed=args.seed, backgrounds=[]) if val_samples else None

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True) if val_ds else None

    os.makedirs(args.output, exist_ok=True)
    best_val_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        domain_head.train()
        # P0: DANN-style lambda schedule.
        progress = epoch / max(1, args.epochs)
        lam = DG_GRL_MAX * min(1.0, progress / max(DG_GRL_WARMUP_FRAC, 1e-6))
        domain_head.set_lambda(lam)

        running_cls, running_dom, n_batches = 0.0, 0.0, 0
        for px, y, d in train_dl:
            px = px.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            d = d.to(device, non_blocking=True)

            use_mixup = args.mixup_alpha > 0 and random.random() < 0.5
            if use_mixup:
                px_m, y_a, y_b, mix_lam, mix_idx = mixup_batch(px, y, alpha=args.mixup_alpha)
            else:
                px_m, y_a, y_b, mix_lam = px, y, y, 1.0
                mix_idx = torch.arange(px.size(0), device=device)

            optimizer.zero_grad()
            out = model(pixel_values=px_m, output_hidden_states=True)
            logits = out.logits
            feats = out.hidden_states[-1].mean(dim=1)

            # P1: feature-level Gaussian noise for domain generalization.
            if DG_FEATURE_NOISE_STD > 0 and model.training:
                feats = feats + torch.randn_like(feats) * DG_FEATURE_NOISE_STD

            if use_mixup:
                loss_cls = (mix_lam * focal_loss(logits, y_a, gamma=args.focal_gamma)
                            + (1 - mix_lam) * focal_loss(logits, y_b, gamma=args.focal_gamma))
            else:
                loss_cls = focal_loss(logits, y, gamma=args.focal_gamma)

            # P0 FIX: domain loss is NEVER skipped on mixup batches.
            if args.lambda_domain > 0:
                dom_logits = domain_head(feats)
                if use_mixup:
                    d_soft = (mix_lam * F.one_hot(d, 2).float()
                              + (1 - mix_lam) * F.one_hot(d[mix_idx], 2).float())
                    loss_dom = -(d_soft * F.log_softmax(dom_logits, dim=-1)).sum(-1).mean()
                else:
                    loss_dom = F.cross_entropy(dom_logits, d)
            else:
                loss_dom = torch.tensor(0.0, device=device)

            loss = loss_cls + args.lambda_domain * loss_dom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_cls += float(loss_cls.item())
            running_dom += float(loss_dom.item())
            n_batches += 1

        train_cls = running_cls / max(1, n_batches)
        train_dom = running_dom / max(1, n_batches)

        # Validation (P0: macro-F1 for selection)
        val_acc, val_f1, val_per_class = None, None, None
        if val_dl is not None:
            model.eval()
            all_y, all_p = [], []
            per_cls_correct = defaultdict(int)
            per_cls_total = defaultdict(int)
            with torch.no_grad():
                for px, y, _ in val_dl:
                    px, y = px.to(device), y.to(device)
                    pred = model(pixel_values=px).logits.argmax(dim=-1)
                    all_y.extend(y.tolist())
                    all_p.extend(pred.tolist())
                    for t, p in zip(y.tolist(), pred.tolist()):
                        per_cls_total[t] += 1
                        if t == p:
                            per_cls_correct[t] += 1
            val_acc = sum(1 for a, b in zip(all_y, all_p) if a == b) / max(1, len(all_y))
            try:
                val_f1 = float(f1_score(all_y, all_p, average="macro", zero_division=0))
            except Exception:
                val_f1 = val_acc
            val_per_class = {head_names[i]: round(per_cls_correct[i] / max(1, per_cls_total[i]), 3)
                             for i in range(len(head_names)) if per_cls_total[i] > 0}
            logger.info("Epoch %d/%d | cls=%.4f dom=%.4f grl=%.2f | val_acc=%.4f val_f1=%.4f | %s",
                        epoch, args.epochs, train_cls, train_dom, lam, val_acc, val_f1, val_per_class)
        else:
            logger.info("Epoch %d/%d | cls=%.4f dom=%.4f grl=%.2f",
                        epoch, args.epochs, train_cls, train_dom, lam)

        ckpt = {"epoch": epoch, "model_state": model.state_dict(),
                "domain_head_state": domain_head.state_dict(),
                "head_names": head_names, "base_model_id": IMAGE_EMOTION_MODEL_ID}
        torch.save(ckpt, os.path.join(args.output, "checkpoint_last.pt"))
        if val_f1 is not None and val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(ckpt, os.path.join(args.output, "checkpoint_best.pt"))
            logger.info("  -> New best (val_f1=%.4f)", best_val_f1)

    logger.info("Saving HF-compatible model to %s", args.output)
    model.config.id2label = {i: n for i, n in enumerate(head_names)}
    model.config.label2id = {n: i for i, n in enumerate(head_names)}
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    import json
    with open(os.path.join(args.output, "canonical_classes.json"), "w") as f:
        json.dump({"head_order_classes": head_names,
                   "canonical_ekman_order": CANONICAL_CLASSES,
                   "class_to_idx": local_class_to_idx}, f, indent=2)
    logger.info("Done. Best val_f1=%.4f", best_val_f1)


def _cli():
    p = argparse.ArgumentParser(description="Train a cross-dataset FER model (AffectNet + FER2013).")
    p.add_argument("--data-root", default=os.environ.get("MINDCARE_UPLOAD_DIR", "./uploads"))
    p.add_argument("--output", default="./models/face_ensemble")
    p.add_argument("--backgrounds-dir", default=os.environ.get("MINDCARE_BACKGROUNDS_DIR", ""),
                   help="Optional folder of background images for full-scene mix augmentation.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--mixup-alpha", type=float, default=0.2)
    p.add_argument("--lambda-domain", type=float, default=0.3)
    p.add_argument("--label-order-override", default=os.environ.get("MINDCARE_FACE_LABEL_ORDER"),
                   help="Escape hatch for LABEL_0.. checkpoints.")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    train(args)


if __name__ == "__main__":
    _cli()