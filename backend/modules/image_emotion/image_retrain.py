# """
# MindCare Vision Benchmark:
#   1. Stratified dataset loading & shape/dimension ledger + visualization
#   2. Linear probing on frozen pretrained Vision Transformer (trpakov/vit-face-expression)
#   3. Escalation when accuracy is low: partial/full backbone fine-tuning OR alternative Vision Transformer
#   4. Full from-scratch CNN (ScratchResNetCNN) and from-scratch Vision Transformer (ScratchViT)
#   5. Side-by-side accuracy, Macro-F1, and ECE comparison + fine-tuning pass
#   6. ONNX export (opset 17), onnx.checker validation, and input/output/observation shape verification

# Designed for 6 GB VRAM GPUs (such as RTX 3060 6GB) with CPU fallback.
# """

# from __future__ import annotations

# import json
# import math
# import os
# from collections import Counter
# from pathlib import Path
# from typing import Dict, List, Tuple

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# from PIL import Image
# from sklearn.calibration import calibration_curve
# from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
# from sklearn.model_selection import train_test_split
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, Dataset
# from torchvision import transforms

# try:
#     from transformers import AutoImageProcessor, AutoModelForImageClassification
#     HAS_TRANSFORMERS = True
# except ImportError:
#     HAS_TRANSFORMERS = False

# try:
#     import onnx
#     import onnxruntime as ort
#     HAS_ONNX = True
# except ImportError:
#     HAS_ONNX = False


# # =============================================================================
# # STEP 1: CONFIGURATION & HYPERPARAMETERS
# # =============================================================================
# SEED = 42
# torch.manual_seed(SEED)
# np.random.seed(SEED)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed_all(SEED)

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Dataset & output paths
# DATA_ROOT = Path(os.getenv("MINDCARE_VISION_DATA", "E:/mindcare/uploads/fer2013/train"))
# OUT_DIR = Path(os.getenv("MINDCARE_VISION_OUT", "./mindcare_vision_benchmark_out"))
# ONNX_DIR = OUT_DIR / "onnx"
# OUT_DIR.mkdir(parents=True, exist_ok=True)
# ONNX_DIR.mkdir(parents=True, exist_ok=True)

# # Target accuracy gate: if frozen linear probing stays below this, escalate
# ACCURACY_THRESHOLD = float(os.getenv("MINDCARE_VISION_ACC_GATE", "0.75"))

# # Training & image dimensions
# IMG_SIZE = int(os.getenv("MINDCARE_IMG_SIZE", "224"))
# BATCH_SIZE = int(os.getenv("MINDCARE_VISION_BS", "16"))
# EPOCHS_PROBE = int(os.getenv("MINDCARE_EPOCHS_PROBE", "8"))
# EPOCHS_FINETUNE = int(os.getenv("MINDCARE_EPOCHS_FINETUNE", "8"))
# EPOCHS_SCRATCH = int(os.getenv("MINDCARE_EPOCHS_SCRATCH", "12"))

# PRIMARY_VIT_ID = os.getenv("MINDCARE_PRIMARY_VIT", "trpakov/vit-face-expression")
# ALT_VIT_ID = os.getenv("MINDCARE_ALT_VIT", "google/vit-base-patch16-224")

# IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# # Standard ImageNet mean/std for normalized visual observations [C, H, W]
# IMAGENET_MEAN = (0.485, 0.456, 0.406)
# IMAGENET_STD = (0.229, 0.224, 0.225)


# # =============================================================================
# # STEP 2: DATASET DISCOVERY & STRATIFIED SPLIT
# # =============================================================================
# def collect_image_samples(root: Path) -> Tuple[List[Tuple[Path, str]], List[str], Dict[str, int]]:
#     """
#     Scans class subdirectories under `root` (e.g., happy/, sad/, angry/, neutral/).
#     Deduplicates resolved paths so Windows case-insensitive globs never double-count.
#     """
#     if not root.exists():
#         raise FileNotFoundError(
#             f"Vision dataset directory not found: {root.resolve()}. "
#             "Place labeled class folders under DATA_ROOT or set MINDCARE_VISION_DATA."
#         )

#     seen_paths = set()
#     samples: List[Tuple[Path, str]] = []

#     for cls_dir in sorted(root.iterdir()):
#         if not cls_dir.is_dir():
#             continue
#         label_name = cls_dir.name.strip().lower()
#         for file_path in sorted(cls_dir.iterdir()):
#             if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTS:
#                 resolved = str(file_path.resolve())
#                 if resolved not in seen_paths:
#                     seen_paths.add(resolved)
#                     samples.append((file_path, label_name))

#     if len(samples) < 10:
#         raise ValueError(f"Too few valid images ({len(samples)}) found in {root}.")

#     labels = sorted({lbl for _, lbl in samples})
#     label2id = {lbl: idx for idx, lbl in enumerate(labels)}
#     return samples, labels, label2id


# class VisionTensorDataset(Dataset):
#     """
#     Loads RGB images and converts them into observation tensors of shape [3, H, W].
#     Applies data augmentation only when `is_train=True` to avoid data leakage.
#     """

#     def __init__(
#         self,
#         items: List[Tuple[Path, str]],
#         label2id: Dict[str, int],
#         img_size: int = IMG_SIZE,
#         is_train: bool = False,
#         mean: Tuple[float, float, float] = IMAGENET_MEAN,
#         std: Tuple[float, float, float] = IMAGENET_STD,
#     ):
#         self.items = items
#         self.label2id = label2id
#         self.img_size = img_size

#         if is_train:
#             # Augmentation improves generalization & reduces overfitting on small/medium splits
#             self.transform = transforms.Compose([
#                 transforms.Resize((img_size + 24, img_size + 24)),
#                 transforms.RandomCrop((img_size, img_size)),
#                 transforms.RandomHorizontalFlip(p=0.5),
#                 transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=mean, std=std),
#             ])
#         else:
#             # Deterministic observation tensor for validation, testing, and ONNX parity
#             self.transform = transforms.Compose([
#                 transforms.Resize((img_size, img_size)),
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=mean, std=std),
#             ])

#     def __len__(self) -> int:
#         return len(self.items)

#     def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
#         img_path, label_str = self.items[idx]
#         with Image.open(img_path) as img:
#             rgb_img = img.convert("RGB")
#         tensor_obs = self.transform(rgb_img)  # shape: [3, H, W]
#         return tensor_obs, self.label2id[label_str]


# # =============================================================================
# # STEP 3: CALIBRATION (ECE) & METRIC HELPERS
# # =============================================================================
# def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
#     """
#     Computes Expected Calibration Error (ECE) using binned confidence vs. accuracy.
#     Lower ECE means predicted probabilities better match empirical correctness.
#     """
#     confidences = probs.max(axis=1)
#     predictions = probs.argmax(axis=1)
#     accuracies = (predictions == y_true).astype(np.float64)

#     bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
#     ece = 0.0
#     n_total = len(y_true)
#     if n_total == 0:
#         return float("nan")

#     for i in range(n_bins):
#         lo, hi = bin_edges[i], bin_edges[i + 1]
#         if i == n_bins - 1:
#             mask = (confidences >= lo) & (confidences <= hi)
#         else:
#             mask = (confidences >= lo) & (confidences < hi)
#         if np.any(mask):
#             bin_acc = accuracies[mask].mean()
#             bin_conf = confidences[mask].mean()
#             ece += (np.sum(mask) / n_total) * abs(bin_acc - bin_conf)
#     return float(ece)


# def evaluate_model(
#     forward_logits_fn,
#     loader: DataLoader,
#     device: torch.device,
# ) -> Dict[str, object]:
#     """
#     Evaluates a model over `loader` and returns accuracy, Macro-F1, ECE,
#     Brier score (top-1 correctness), and raw probability/label arrays.
#     """
#     all_probs = []
#     all_targets = []

#     with torch.no_grad():
#         for batch_x, batch_y in loader:
#             batch_x = batch_x.to(device, non_blocking=True)
#             logits = forward_logits_fn(batch_x)
#             probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
#             all_probs.append(probs)
#             all_targets.append(batch_y.numpy())

#     probs_arr = np.concatenate(all_probs, axis=0)
#     y_true = np.concatenate(all_targets, axis=0)
#     y_pred = probs_arr.argmax(axis=1)

#     acc = float(accuracy_score(y_true, y_pred))
#     macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
#     ece = compute_ece(probs_arr, y_true, n_bins=10)
#     top1_correct = (y_pred == y_true).astype(np.float64)
#     brier = float(brier_score_loss(top1_correct, probs_arr.max(axis=1)))

#     return {
#         "accuracy": acc,
#         "macro_f1": macro_f1,
#         "ece": ece,
#         "brier_top1": brier,
#         "probs": probs_arr,
#         "y_true": y_true,
#     }


# # =============================================================================
# # STEP 4: FROM-SCRATCH CNN & FROM-SCRATCH VISION TRANSFORMER ARCHITECTURES
# # =============================================================================
# class ResidualBlock2D(nn.Module):
#     """
#     Basic 2D residual block with optional spatial downsampling (stride=2)
#     and channel projection so spatial/channel dimensions stay aligned.
#     """

#     def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(out_ch)
#         self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_ch)

#         if stride != 1 or in_ch != out_ch:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(out_ch),
#             )
#         else:
#             self.shortcut = nn.Identity()

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         out = F.gelu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out = F.gelu(out + self.shortcut(x))
#         return out


# class ScratchResNetCNN(nn.Module):
#     """
#     Complete CNN built from scratch (no pretrained weights).
#     Input observation shape: [B, 3, H, W] -> stages downsample H, W while expanding channels
#     -> Global Average Pool -> [B, C_final] -> Linear -> [B, num_classes].
#     """

#     def __init__(self, num_classes: int, base_ch: int = 32, dropout: float = 0.3):
#         super().__init__()
#         self.stem = nn.Sequential(
#             nn.Conv2d(3, base_ch, kernel_size=7, stride=2, padding=3, bias=False),
#             nn.BatchNorm2d(base_ch),
#             nn.GELU(),
#             nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # /4 spatial resolution
#         )
#         self.stage1 = ResidualBlock2D(base_ch, base_ch, stride=1)
#         self.stage2 = ResidualBlock2D(base_ch, base_ch * 2, stride=2)      # /8
#         self.stage3 = ResidualBlock2D(base_ch * 2, base_ch * 4, stride=2)  # /16
#         self.stage4 = ResidualBlock2D(base_ch * 4, base_ch * 4, stride=2)  # /32

#         feat_dim = base_ch * 4
#         self.pool = nn.AdaptiveAvgPool2d((1, 1))
#         self.dropout = nn.Dropout(dropout)
#         self.classifier = nn.Linear(feat_dim, num_classes)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         h = self.stem(x)
#         h = self.stage1(h)
#         h = self.stage2(h)
#         h = self.stage3(h)
#         h = self.stage4(h)
#         h = self.pool(h).flatten(1)  # [B, feat_dim]
#         h = self.dropout(h)
#         return self.classifier(h)


# class TransformerEncoderBlock(nn.Module):
#     """
#     Standard Pre-LN Vision Transformer encoder block:
#     LayerNorm -> Multi-Head Self-Attention -> Residual
#     LayerNorm -> 2-layer MLP (GELU) -> Residual
#     """

#     def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(d_model)
#         self.attn = nn.MultiheadAttention(
#             embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
#         )
#         self.norm2 = nn.LayerNorm(d_model)
#         hidden_dim = int(d_model * mlp_ratio)
#         self.mlp = nn.Sequential(
#             nn.Linear(d_model, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, d_model),
#             nn.Dropout(dropout),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # x shape: [B, N_tokens, d_model]
#         normed = self.norm1(x)
#         attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
#         x = x + attn_out
#         x = x + self.mlp(self.norm2(x))
#         return x


# class ScratchViT(nn.Module):
#     """
#     Complete Vision Transformer built from scratch (no pretrained weights).
#     Splits [B, 3, H, W] into non-overlapping patches of size P x P via Conv2d(stride=P),
#     prepends a learnable [CLS] token, adds learnable positional embeddings, runs N encoder
#     blocks, and classifies from the [CLS] token representation.
#     """

#     def __init__(
#         self,
#         img_size: int,
#         patch_size: int,
#         num_classes: int,
#         d_model: int = 192,
#         n_heads: int = 6,
#         depth: int = 4,
#         dropout: float = 0.15,
#     ):
#         super().__init__()
#         if img_size % patch_size != 0:
#             raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size}).")

#         num_patches = (img_size // patch_size) ** 2
#         self.patch_size = patch_size
#         self.num_patches = num_patches
#         self.d_model = d_model

#         # Patch embedding: [B, 3, H, W] -> [B, d_model, H/P, W/P] -> [B, num_patches, d_model]
#         self.patch_embed = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
#         self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))
#         self.pos_drop = nn.Dropout(dropout)

#         self.blocks = nn.ModuleList([
#             TransformerEncoderBlock(d_model=d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
#             for _ in range(depth)
#         ])
#         self.norm = nn.LayerNorm(d_model)
#         self.head = nn.Linear(d_model, num_classes)

#         nn.init.trunc_normal_(self.cls_token, std=0.02)
#         nn.init.trunc_normal_(self.pos_embed, std=0.02)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         bsz = x.size(0)
#         patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, N_patches, d_model]
#         cls_tokens = self.cls_token.expand(bsz, -1, -1)           # [B, 1, d_model]
#         tokens = torch.cat([cls_tokens, patches], dim=1)           # [B, N_patches + 1, d_model]
#         tokens = self.pos_drop(tokens + self.pos_embed)

#         for blk in self.blocks:
#             tokens = blk(tokens)

#         cls_final = self.norm(tokens[:, 0])
#         return self.head(cls_final)


# # =============================================================================
# # STEP 5: GENERIC TRAINING & FINE-TUNING LOOP
# # =============================================================================
# def train_classifier(
#     name: str,
#     forward_logits_fn,
#     params_groups: List[Dict],
#     train_loader: DataLoader,
#     val_loader: DataLoader,
#     epochs: int,
#     device: torch.device,
#     ckpt_path: Path,
# ) -> Dict[str, object]:
#     """
#     Trains model parameters using AdamW + cosine annealing and saves the best
#     checkpoint by validation Macro-F1 (breaking ties with higher validation accuracy).
#     """
#     optimizer = torch.optim.AdamW(params_groups)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
#     criterion = nn.CrossEntropyLoss()
#     use_amp = device.type == "cuda"

#     best_score = (-1.0, -1.0)
#     best_metrics: Dict[str, object] = {}

#     print(f"\n--- Training: {name} ({epochs} epochs on {device}) ---")
#     for epoch in range(1, epochs + 1):
#         running_loss = 0.0
#         n_seen = 0

#         for batch_x, batch_y in train_loader:
#             batch_x = batch_x.to(device, non_blocking=True)
#             batch_y = batch_y.to(device, non_blocking=True)

#             optimizer.zero_grad(set_to_none=True)
#             with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
#                 logits = forward_logits_fn(batch_x)
#                 loss = criterion(logits, batch_y)

#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(
#                 [p for grp in params_groups for p in grp["params"] if p.requires_grad],
#                 max_norm=1.0,
#             )
#             optimizer.step()

#             running_loss += loss.item() * batch_y.size(0)
#             n_seen += batch_y.size(0)

#         scheduler.step()
#         val_res = evaluate_model(forward_logits_fn, val_loader, device)
#         val_acc = float(val_res["accuracy"])
#         val_f1 = float(val_res["macro_f1"])
#         val_ece = float(val_res["ece"])
#         avg_loss = running_loss / max(n_seen, 1)

#         print(
#             f"[{name}] Epoch {epoch:02d}/{epochs:02d} | "
#             f"train_loss={avg_loss:.4f} | val_acc={val_acc:.4f} | "
#             f"val_f1={val_f1:.4f} | val_ece={val_ece:.4f}"
#         )

#         score = (val_f1, val_acc)
#         if score > best_score:
#             best_score = score
#             best_metrics = {
#                 "name": name,
#                 "best_epoch": epoch,
#                 "val_accuracy": val_acc,
#                 "val_macro_f1": val_f1,
#                 "val_ece": val_ece,
#                 "ckpt_path": str(ckpt_path),
#             }
#             # Save trainable weights cleanly
#             trainable_state = {
#                 k: v.cpu()
#                 for k, v in _collect_state_dict(params_groups).items()
#             }
#             torch.save(trainable_state, ckpt_path)

#     return best_metrics


# def _collect_state_dict(params_groups: List[Dict]) -> Dict[str, torch.Tensor]:
#     out = {}
#     for idx, grp in enumerate(params_groups):
#         for p_idx, param in enumerate(grp["params"]):
#             out[f"group_{idx}_param_{p_idx}"] = param.data
#     return out


# # =============================================================================
# # STEP 6: DIMENSION LEDGER & VISUALIZATION OF TENSOR SHAPES / OBSERVATIONS
# # =============================================================================
# def visualize_dimensions_and_shapes(
#     num_classes: int,
#     img_size: int,
#     batch_size: int,
#     patch_size: int,
#     out_path: Path,
# ) -> List[Dict[str, object]]:
#     """
#     Records tensor shapes and observation/feature dimensions across:
#       1) Raw RGB image -> Observation tensor [B, 3, H, W]
#       2) Scratch CNN stages & pooled vector
#       3) Scratch ViT patches ([B, N_patches, D]) & [CLS] token
#       4) Pretrained ViT sequence tokens ([B, 197, 768]) -> logits ([B, num_classes])
#       5) ONNX exported graph input/observation & output shapes
#     Saves a visual bar/dimension chart at `out_path` and prints the ledger.
#     """
#     num_patches = (img_size // patch_size) ** 2
#     vit_seq_len = num_patches + 1  # +1 for [CLS] token

#     shape_records: List[Dict[str, object]] = [
#         {
#             "stage": "1. Observation Input",
#             "shape": f"[{batch_size}, 3, {img_size}, {img_size}]",
#             "elements": batch_size * 3 * img_size * img_size,
#             "notes": "Normalized RGB frame observation (NCHW)",
#         },
#         {
#             "stage": "2. Scratch CNN Stem (/4)",
#             "shape": f"[{batch_size}, 32, {img_size // 4}, {img_size // 4}]",
#             "elements": batch_size * 32 * (img_size // 4) * (img_size // 4),
#             "notes": "Conv7x7 + BN + GELU + MaxPool",
#         },
#         {
#             "stage": "3. Scratch CNN Stage4 (/32)",
#             "shape": f"[{batch_size}, 128, {img_size // 32}, {img_size // 32}]",
#             "elements": batch_size * 128 * max(1, img_size // 32) * max(1, img_size // 32),
#             "notes": "Residual feature map before global pool",
#         },
#         {
#             "stage": "4. Scratch ViT Patch Tokens",
#             "shape": f"[{batch_size}, {vit_seq_len}, 192]",
#             "elements": batch_size * vit_seq_len * 192,
#             "notes": f"{num_patches} patches ({patch_size}x{patch_size}) + 1 CLS token, d=192",
#         },
#         {
#             "stage": "5. Pretrained ViT Tokens",
#             "shape": f"[{batch_size}, {vit_seq_len}, 768]",
#             "elements": batch_size * vit_seq_len * 768,
#             "notes": "Transformer hidden states (d=768)",
#         },
#         {
#             "stage": "6. Output Logits",
#             "shape": f"[{batch_size}, {num_classes}]",
#             "elements": batch_size * num_classes,
#             "notes": "Class logits prior to softmax/ECE",
#         },
#     ]

#     print("\n[TENSOR & OBSERVATION DIMENSION LEDGER]")
#     for rec in shape_records:
#         print(f"  {rec['stage']:<28} | shape={rec['shape']:<22} | elems={rec['elements']:>10,} | {rec['notes']}")

#     fig, ax = plt.subplots(figsize=(11, 5))
#     stages = [str(r["stage"]) for r in shape_records]
#     elems_k = [int(r["elements"]) / 1e3 for r in shape_records]
#     shapes_txt = [str(r["shape"]) for r in shape_records]

#     bars = ax.barh(stages, elems_k, color="#2b6cb0")
#     ax.invert_yaxis()
#     ax.set_xlabel("Tensor Elements per Batch (Thousands, K)")
#     ax.set_title(f"Vision Pipeline Tensor & Observation Dimensions (Batch={batch_size}, {img_size}x{img_size})")
#     ax.grid(axis="x", linestyle="--", alpha=0.4)

#     for bar, s_txt in zip(bars, shapes_txt):
#         w = bar.get_width()
#         ax.text(w + max(elems_k) * 0.01, bar.get_y() + bar.get_height() / 2, s_txt, va="center", fontsize=9)

#     plt.tight_layout()
#     plt.savefig(out_path, dpi=180)
#     plt.close(fig)
#     print(f"[VIS] Saved dimension chart -> {out_path}")
#     return shape_records


# # =============================================================================
# # STEP 7: ONNX EXPORT + SHAPE & OBSERVATION GRAPH VERIFICATION
# # =============================================================================
# def export_and_verify_onnx(
#     model_nn: nn.Module,
#     onnx_path: Path,
#     img_size: int,
#     num_classes: int,
#     device: torch.device,
# ) -> Dict[str, object]:
#     """
#     Exports a PyTorch vision model to ONNX (opset 17), runs `onnx.checker.check_model`,
#     and verifies runtime input/observation and output shapes on ONNXRuntime.
#     """
#     result: Dict[str, object] = {"onnx_path": str(onnx_path), "exported": False}
#     if not HAS_ONNX:
#         result["reason"] = "onnx or onnxruntime not installed"
#         print(f"[ONNX] Skipped ({result['reason']})")
#         return result

#     model_cpu = copy.deepcopy(model_nn).to("cpu").eval()
#     dummy_obs = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

#     torch.onnx.export(
#         model_cpu,
#         dummy_obs,
#         str(onnx_path),
#         opset_version=17,
#         input_names=["observation_chw"],
#         output_names=["logits"],
#         dynamic_axes={"observation_chw": {0: "batch_size"}, "logits": {0: "batch_size"}},
#         dynamo=False,
#     )

#     onnx_model = onnx.load(str(onnx_path))
#     onnx.checker.check_model(onnx_model)

#     sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
#     input_meta = sess.get_inputs()[0]
#     output_meta = sess.get_outputs()[0]

#     # Verify batch=1 and batch=2 observation tensor shapes
#     obs_b1 = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
#     obs_b2 = np.random.randn(2, 3, img_size, img_size).astype(np.float32)
#     out_b1 = sess.run([output_meta.name], {input_meta.name: obs_b1})[0]
#     out_b2 = sess.run([output_meta.name], {input_meta.name: obs_b2})[0]

#     assert out_b1.shape == (1, num_classes), f"Expected (1, {num_classes}), got {out_b1.shape}"
#     assert out_b2.shape == (2, num_classes), f"Expected (2, {num_classes}), got {out_b2.shape}"

#     result.update({
#         "exported": True,
#         "input_name": input_meta.name,
#         "input_graph_shape": [str(d) for d in input_meta.shape],
#         "output_name": output_meta.name,
#         "output_graph_shape": [str(d) for d in output_meta.shape],
#         "verified_b1_shape": list(out_b1.shape),
#         "verified_b2_shape": list(out_b2.shape),
#     })
#     print(
#         f"[ONNX VERIFIED] {onnx_path.name} | "
#         f"in={input_meta.name}{result['input_graph_shape']} -> "
#         f"out={output_meta.name}{result['output_graph_shape']}"
#     )
#     return result


# # =============================================================================
# # STEP 8: MAIN ORCHESTRATION (PROBE -> ESCALATE -> SCRATCH -> COMPARE -> FINE-TUNE)
# # =============================================================================
# def main() -> None:
#     print(f"Device: {DEVICE} | Accuracy Gate: {ACCURACY_THRESHOLD:.2%}")
#     if DEVICE.type == "cuda":
#         vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
#         print(f"GPU VRAM: {vram_gb:.2f} GB")

#     # 8.1 Load data & stratified train / val / test split (80 / 10 / 10)
#     samples, labels, label2id = collect_image_samples(DATA_ROOT)
#     num_classes = len(labels)
#     targets = [label2id[lbl] for _, lbl in samples]

#     print(f"Classes ({num_classes}): {label2id}")
#     print(f"Class counts: {dict(Counter(lbl for _, lbl in samples))}")

#     train_items, temp_items, train_y, temp_y = train_test_split(
#         samples, targets, test_size=0.20, random_state=SEED, stratify=targets
#     )
#     val_items, test_items, _, _ = train_test_split(
#         temp_items, temp_y, test_size=0.50, random_state=SEED, stratify=temp_y
#     )

#     train_loader = DataLoader(
#         VisionTensorDataset(train_items, label2id, IMG_SIZE, is_train=True),
#         batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
#     )
#     val_loader = DataLoader(
#         VisionTensorDataset(val_items, label2id, IMG_SIZE, is_train=False),
#         batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
#     )
#     test_loader = DataLoader(
#         VisionTensorDataset(test_items, label2id, IMG_SIZE, is_train=False),
#         batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
#     )

#     # 8.2 Visualize tensor & observation shapes
#     shape_ledger = visualize_dimensions_and_shapes(
#         num_classes=num_classes,
#         img_size=IMG_SIZE,
#         batch_size=BATCH_SIZE,
#         patch_size=16,
#         out_path=OUT_DIR / "tensor_dimensions_and_shapes.png",
#     )

#     comparison_rows: List[Dict[str, object]] = []
#     onnx_reports: List[Dict[str, object]] = []

#     # 8.3 Pretrained Vision Transformer: Linear Probing (frozen backbone)
#     pretrained_model = None
#     probe_test_acc = 0.0
#     if HAS_TRANSFORMERS:
#         try:
#             _ = AutoImageProcessor.from_pretrained(PRIMARY_VIT_ID)
#             pretrained_model = AutoModelForImageClassification.from_pretrained(
#                 PRIMARY_VIT_ID, ignore_mismatched_sizes=True
#             )
#             # Freeze backbone parameters for linear probing
#             backbone = getattr(pretrained_model, "vit", None) or getattr(pretrained_model, "swin", None)
#             if backbone is not None:
#                 for p in backbone.parameters():
#                     p.requires_grad = False
#                 backbone.eval()

#             hidden_size = getattr(pretrained_model.config, "hidden_size", None)
#             if hidden_size is None and hasattr(pretrained_model.config, "hidden_sizes"):
#                 hidden_size = pretrained_model.config.hidden_sizes[-1]
#             pretrained_model.classifier = nn.Linear(hidden_size, num_classes)
#             pretrained_model.to(DEVICE)

#             def probe_forward(x: torch.Tensor) -> torch.Tensor:
#                 if backbone is not None:
#                     backbone.eval()
#                 return pretrained_model(pixel_values=x).logits

#             train_classifier(
#                 name="Pretrained_ViT_LinearProbe",
#                 forward_logits_fn=probe_forward,
#                 params_groups=[{"params": pretrained_model.classifier.parameters(), "lr": 1e-3, "weight_decay": 1e-4}],
#                 train_loader=train_loader,
#                 val_loader=val_loader,
#                 epochs=EPOCHS_PROBE,
#                 device=DEVICE,
#                 ckpt_path=OUT_DIR / "vit_linear_probe_best.pt",
#             )
#             probe_test = evaluate_model(probe_forward, test_loader, DEVICE)
#             probe_test_acc = float(probe_test["accuracy"])
#             comparison_rows.append({
#                 "model": "Pretrained_ViT_LinearProbe",
#                 "regime": "frozen_backbone",
#                 "test_accuracy": probe_test_acc,
#                 "test_macro_f1": probe_test["macro_f1"],
#                 "test_ece": probe_test["ece"],
#             })
#         except Exception as exc:
#             print(f"[WARN] Could not load primary ViT '{PRIMARY_VIT_ID}': {exc}")
#             pretrained_model = None

#     # 8.4 Escalation if accuracy is limited by frozen backbone:
#     #     Unfreeze upper layers of primary ViT, and if still below gate, try ALT_VIT_ID
#     active_vit_for_ft = pretrained_model
#     if pretrained_model is not None and probe_test_acc < ACCURACY_THRESHOLD:
#         print(
#             f"\n[ESCALATION] Frozen backbone test accuracy ({probe_test_acc:.2%}) is below "
#             f"target ({ACCURACY_THRESHOLD:.2%}). Unfreezing upper transformer layers..."
#         )
#         for p in pretrained_model.parameters():
#             p.requires_grad = False
#         pretrained_model.classifier.weight.requires_grad = True
#         pretrained_model.classifier.bias.requires_grad = True

#         # Unfreeze last 2 transformer blocks if present
#         encoder = getattr(getattr(pretrained_model, "vit", None), "encoder", None)
#         if encoder is not None and hasattr(encoder, "layer"):
#             for layer_blk in encoder.layer[-2:]:
#                 for p in layer_blk.parameters():
#                     p.requires_grad = True

#         unfrozen_params = [p for p in pretrained_model.parameters() if p.requires_grad]
#         train_classifier(
#             name="Pretrained_ViT_Unfrozen_Top2",
#             forward_logits_fn=lambda x: pretrained_model(pixel_values=x).logits,
#             params_groups=[{"params": unfrozen_params, "lr": 1e-4, "weight_decay": 1e-4}],
#             train_loader=train_loader,
#             val_loader=val_loader,
#             epochs=EPOCHS_FINETUNE,
#             device=DEVICE,
#             ckpt_path=OUT_DIR / "vit_unfrozen_best.pt",
#         )
#         unfrozen_test = evaluate_model(lambda x: pretrained_model(pixel_values=x).logits, test_loader, DEVICE)
#         comparison_rows.append({
#             "model": "Pretrained_ViT_Unfrozen_Top2",
#             "regime": "partial_unfreeze",
#             "test_accuracy": unfrozen_test["accuracy"],
#             "test_macro_f1": unfrozen_test["macro_f1"],
#             "test_ece": unfrozen_test["ece"],
#         })

#         # Try an alternative Vision Transformer if accuracy is still under target
#         if float(unfrozen_test["accuracy"]) < ACCURACY_THRESHOLD and ALT_VIT_ID != PRIMARY_VIT_ID:
#             print(f"[ESCALATION] Trying alternative Vision Transformer: {ALT_VIT_ID}")
#             try:
#                 alt_vit = AutoModelForImageClassification.from_pretrained(
#                     ALT_VIT_ID, ignore_mismatched_sizes=True
#                 )
#                 alt_hidden = getattr(alt_vit.config, "hidden_size", 768)
#                 alt_vit.classifier = nn.Linear(alt_hidden, num_classes)
#                 alt_vit.to(DEVICE)

#                 train_classifier(
#                     name=f"Alt_ViT_{ALT_VIT_ID.split('/')[-1]}",
#                     forward_logits_fn=lambda x: alt_vit(pixel_values=x).logits,
#                     params_groups=[{"params": alt_vit.parameters(), "lr": 5e-5, "weight_decay": 1e-4}],
#                     train_loader=train_loader,
#                     val_loader=val_loader,
#                     epochs=EPOCHS_FINETUNE,
#                     device=DEVICE,
#                     ckpt_path=OUT_DIR / "alt_vit_best.pt",
#                 )
#                 alt_test = evaluate_model(lambda x: alt_vit(pixel_values=x).logits, test_loader, DEVICE)
#                 comparison_rows.append({
#                     "model": f"Alt_ViT_{ALT_VIT_ID.split('/')[-1]}",
#                     "regime": "alt_transformer_finetuned",
#                     "test_accuracy": alt_test["accuracy"],
#                     "test_macro_f1": alt_test["macro_f1"],
#                     "test_ece": alt_test["ece"],
#                 })
#                 if float(alt_test["accuracy"]) > float(unfrozen_test["accuracy"]):
#                     active_vit_for_ft = alt_vit
#             except Exception as exc:
#                 print(f"[WARN] Alternative ViT '{ALT_VIT_ID}' skipped: {exc}")

#     # 8.5 From-Scratch CNN (ScratchResNetCNN)
#     scratch_cnn = ScratchResNetCNN(num_classes=num_classes, base_ch=32, dropout=0.3).to(DEVICE)
#     train_classifier(
#         name="Scratch_ResNet_CNN",
#         forward_logits_fn=scratch_cnn,
#         params_groups=[{"params": scratch_cnn.parameters(), "lr": 1e-3, "weight_decay": 1e-4}],
#         train_loader=train_loader,
#         val_loader=val_loader,
#         epochs=EPOCHS_SCRATCH,
#         device=DEVICE,
#         ckpt_path=OUT_DIR / "scratch_cnn_best.pt",
#     )
#     cnn_test = evaluate_model(scratch_cnn, test_loader, DEVICE)
#     comparison_rows.append({
#         "model": "Scratch_ResNet_CNN",
#         "regime": "from_scratch_cnn",
#         "test_accuracy": cnn_test["accuracy"],
#         "test_macro_f1": cnn_test["macro_f1"],
#         "test_ece": cnn_test["ece"],
#     })

#     # 8.6 From-Scratch Vision Transformer (ScratchViT)
#     scratch_vit = ScratchViT(
#         img_size=IMG_SIZE, patch_size=16, num_classes=num_classes,
#         d_model=192, n_heads=6, depth=4, dropout=0.15
#     ).to(DEVICE)
#     train_classifier(
#         name="Scratch_Vision_Transformer",
#         forward_logits_fn=scratch_vit,
#         params_groups=[{"params": scratch_vit.parameters(), "lr": 5e-4, "weight_decay": 1e-4}],
#         train_loader=train_loader,
#         val_loader=val_loader,
#         epochs=EPOCHS_SCRATCH,
#         device=DEVICE,
#         ckpt_path=OUT_DIR / "scratch_vit_best.pt",
#     )
#     svit_test = evaluate_model(scratch_vit, test_loader, DEVICE)
#     comparison_rows.append({
#         "model": "Scratch_Vision_Transformer",
#         "regime": "from_scratch_vit",
#         "test_accuracy": svit_test["accuracy"],
#         "test_macro_f1": svit_test["macro_f1"],
#         "test_ece": svit_test["ece"],
#     })

#     # 8.7 Fine-tuning pass on best from-scratch model & active pretrained ViT
#     best_scratch = scratch_cnn if float(cnn_test["macro_f1"]) >= float(svit_test["macro_f1"]) else scratch_vit
#     best_scratch_name = "Scratch_ResNet_CNN" if best_scratch is scratch_cnn else "Scratch_Vision_Transformer"

#     train_classifier(
#         name=f"{best_scratch_name}_FineTuned",
#         forward_logits_fn=best_scratch,
#         params_groups=[{"params": best_scratch.parameters(), "lr": 2e-4, "weight_decay": 1e-4}],
#         train_loader=train_loader,
#         val_loader=val_loader,
#         epochs=max(4, EPOCHS_FINETUNE // 2),
#         device=DEVICE,
#         ckpt_path=OUT_DIR / "best_scratch_finetuned.pt",
#     )
#     ft_scratch_test = evaluate_model(best_scratch, test_loader, DEVICE)
#     comparison_rows.append({
#         "model": f"{best_scratch_name}_FineTuned",
#         "regime": "scratch_finetuned",
#         "test_accuracy": ft_scratch_test["accuracy"],
#         "test_macro_f1": ft_scratch_test["macro_f1"],
#         "test_ece": ft_scratch_test["ece"],
#     })

#     if active_vit_for_ft is not None:
#         for p in active_vit_for_ft.parameters():
#             p.requires_grad = True
#         train_classifier(
#             name="Pretrained_ViT_Full_FineTuned",
#             forward_logits_fn=lambda x: active_vit_for_ft(pixel_values=x).logits,
#             params_groups=[{"params": active_vit_for_ft.parameters(), "lr": 3e-5, "weight_decay": 1e-4}],
#             train_loader=train_loader,
#             val_loader=val_loader,
#             epochs=max(4, EPOCHS_FINETUNE // 2),
#             device=DEVICE,
#             ckpt_path=OUT_DIR / "vit_full_finetuned.pt",
#         )
#         ft_vit_test = evaluate_model(lambda x: active_vit_for_ft(pixel_values=x).logits, test_loader, DEVICE)
#         comparison_rows.append({
#             "model": "Pretrained_ViT_Full_FineTuned",
#             "regime": "full_finetuned_vit",
#             "test_accuracy": ft_vit_test["accuracy"],
#             "test_macro_f1": ft_vit_test["macro_f1"],
#             "test_ece": ft_vit_test["ece"],
#         })

#     # 8.8 Export & verify ONNX graphs for scratch CNN, scratch ViT, and fine-tuned ViT
#     onnx_reports.append(
#         export_and_verify_onnx(scratch_cnn, ONNX_DIR / "scratch_resnet_cnn.onnx", IMG_SIZE, num_classes, DEVICE)
#     )
#     onnx_reports.append(
#         export_and_verify_onnx(scratch_vit, ONNX_DIR / "scratch_vit.onnx", IMG_SIZE, num_classes, DEVICE)
#     )
#     if active_vit_for_ft is not None:
#         class _VitWrapper(nn.Module):
#             def __init__(self, m):
#                 super().__init__()
#                 self.m = m
#             def forward(self, x):
#                 return self.m(pixel_values=x).logits

#         onnx_reports.append(
#             export_and_verify_onnx(_VitWrapper(active_vit_for_ft), ONNX_DIR / "vision_transformer_ft.onnx", IMG_SIZE, num_classes, DEVICE)
#         )

#     # 8.9 Print & save side-by-side comparison summary
#     print("\n" + "=" * 86)
#     print("MODEL COMPARISON SUMMARY (TEST SPLIT)")
#     print("=" * 86)
#     print(f"{'Model':<32} | {'Regime':<24} | {'Acc':>7} | {'Macro-F1':>8} | {'ECE':>7}")
#     print("-" * 86)
#     for row in comparison_rows:
#         print(
#             f"{str(row['model']):<32} | {str(row['regime']):<24} | "
#             f"{float(row['test_accuracy']):>7.4f} | {float(row['test_macro_f1']):>8.4f} | {float(row['test_ece']):>7.4f}"
#         )

#     report_payload = {
#         "device": str(DEVICE),
#         "img_size": IMG_SIZE,
#         "batch_size": BATCH_SIZE,
#         "accuracy_threshold": ACCURACY_THRESHOLD,
#         "labels": label2id,
#         "shape_ledger": shape_ledger,
#         "model_comparison": comparison_rows,
#         "onnx_verification": onnx_reports,
#     }
#     report_file = OUT_DIR / "vision_benchmark_report.json"
#     report_file.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
#     print(f"\nSaved full benchmark & ONNX verification report -> {report_file}")


# if __name__ == "__main__":
#     main()



"""
MindCare Full Fine-Tuned Vision Transformer Pipeline:
  - Combines local datasets (`my_face_data`, `ckplus_disbaled`, `affectnet`),
    Kaggle (`sanidhyak/human-face-emotions`), and Hugging Face datasets
    (`chitradrishti/Emotic`, `tukey/human_face_emotions_roboflow`, `pt-sk/Face-Emotion-Detection`).
  - Parses YOLO AffectNet labels and CSV-mapped CK+ folders; reserves `dataset_rai`
    as a deduplicated real-world holdout that is excluded from all training splits.
  - Normalizes labels to canonical 7 emotions:
    ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'].
  - Deduplicates via SHA-256 before stratified 80/10/10 splitting.
  - Supports checkpoint loading & epoch continuation (`MINDCARE_AUTO_RESUME=1` or `MINDCARE_RESUME_CKPT`).
  - Maximizes safe 6 GB GPU utilization via dynamic VRAM batch sizing, automatic OOM backoff,
    AMP (`fp16`), `GradScaler`, `pin_memory=True`, and cuDNN/TF32 acceleration.
  - Always writes:
      1) Tensor & observation shape ledger + chart (`shapes_and_observations.png`)
      2) Training & calibration graph plot (`training_curves.png`)
      3) Side-by-side ViT and ConvNeXt XAI attribution plot (`xai_attributions.png`)
      4) Verified ONNX opset-17 graphs for both fine-tuned architectures
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import itertools
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

try:
    import kagglehub

    HAS_KAGGLEHUB = True
except ImportError:
    HAS_KAGGLEHUB = False

try:
    from datasets import ClassLabel, load_dataset

    HAS_HF_DATASETS = True
except ImportError:
    HAS_HF_DATASETS = False

try:
    import onnx
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# =============================================================================
# 1. CONFIGURATION & MAX GPU SETUP
# =============================================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOCAL_DIRS = [
    ("fer2013_local", Path(r"E:\mindcare\uploads\my_face_data")),
    ("dataset_raw_local", Path(os.getenv("MINDCARE_DATASET_RAW_DIR", r"E:\mindcare\uploads\dataset_raw"))),
    ("ckplus_local", Path(r"E:\mindcare\uploads\ckplus_disbaled")),
    ("affectnet_local", Path(r"E:\mindcare\uploads\affectnet")),
]
RAI_HOLDOUT_DIR = Path(r"E:\mindcare\uploads\dataset_rai")
REMOTE_DATASETS_ENABLED = os.getenv("MINDCARE_RETRAIN_REMOTE_DATASETS", "1") == "1"

KAGGLE_SLUG = "sanidhyak/human-face-emotions"
HF_DATASETS = [
    "chitradrishti/Emotic",
    "tukey/human_face_emotions_roboflow",
    "pt-sk/Face-Emotion-Detection",
]

OUT_DIR = Path(os.getenv("MINDCARE_VIT_FULL_OUT", r"E:\mindcare\mindcare_vit_full_out"))
ONNX_DIR = OUT_DIR / "onnx"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.getenv("MINDCARE_PRIMARY_VIT", "trpakov/vit-face-expression")
IMG_SIZE = int(os.getenv("MINDCARE_IMG_SIZE", "224"))
TARGET_TOTAL_EPOCHS = int(os.getenv("MINDCARE_VIT_EPOCHS", "12"))
EXTRA_EPOCHS_ENV = os.getenv("MINDCARE_EXTRA_EPOCHS", "").strip()
AUTO_RESUME = os.getenv("MINDCARE_AUTO_RESUME", "1") == "1"
RESUME_CKPT_ENV = os.getenv("MINDCARE_RESUME_CKPT", "").strip()

LR_BACKBONE = float(os.getenv("MINDCARE_LR_BACKBONE", "3e-5"))
LR_HEAD = float(os.getenv("MINDCARE_LR_HEAD", "3e-4"))
ACCURACY_GATE = float(os.getenv("MINDCARE_VISION_ACC_GATE", "0.75"))
MAX_GPU_ALLOC_GB = 3.7

CANONICAL_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LABEL2ID = {lbl: idx for idx, lbl in enumerate(CANONICAL_LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(CANONICAL_LABELS)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LABEL_ALIASES: Dict[str, Optional[str]] = {
    "angry": "angry",
    "anger": "angry",
    "mad": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "scared": "fear",
    "afraid": "fear",
    "happy": "happy",
    "happiness": "happy",
    "joy": "happy",
    "smile": "happy",
    "neutral": "neutral",
    "calm": "neutral",
    "none": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "sorrow": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
    "shock": "surprise",
    "contempt": None,
    "unknown": None,
}


def normalize_label(raw_label: object) -> Optional[str]:
    if raw_label is None:
        return None
    if isinstance(raw_label, (list, tuple)):
        mapped = [normalize_label(x) for x in raw_label]
        valid = [m for m in mapped if m is not None]
        return valid[0] if len(valid) == 1 else None
    s = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    for key, canonical in LABEL_ALIASES.items():
        if key in s and canonical is not None:
            return canonical
    return None


@dataclass
class UnifiedSample:
    source: str
    label: str
    image_path: Optional[Path] = None
    image_bytes: Optional[bytes] = None


# =============================================================================
# 2. MULTI-SOURCE DATASET INGESTION & DEDUPLICATION
# =============================================================================
def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_from_directory(source_name: str, root: Path, seen_hashes: set) -> List[UnifiedSample]:
    if not root.exists():
        print(f"[SKIP] Directory not found: {root}")
        return []

    samples: List[UnifiedSample] = []
    dups = 0
    unmapped = 0

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTS:
            continue
        canonical = normalize_label(file_path.parent.name)
        if canonical is None and file_path.parent.parent != root:
            canonical = normalize_label(file_path.parent.parent.name)
        if canonical is None:
            unmapped += 1
            continue

        digest = _hash_file(file_path)
        if digest in seen_hashes:
            dups += 1
            continue
        seen_hashes.add(digest)
        samples.append(UnifiedSample(source=source_name, label=canonical, image_path=file_path))

    print(
        f"[INGEST] {source_name:<22} -> kept={len(samples):>6,} | "
        f"dups={dups:>5,} | unmapped={unmapped:>4,}"
    )
    return samples


def _strip_yaml_scalar(value: str) -> str:
    value = value.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_yolo_names_file(path: Path) -> Dict[int, str]:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()

    def parse_flow_value(value: str) -> Dict[int, str]:
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            parsed = next(csv.reader([value[1:-1]], skipinitialspace=True), [])
            return {
                idx: _strip_yaml_scalar(label)
                for idx, label in enumerate(parsed)
                if label.strip()
            }
        if value.startswith("{") and value.endswith("}"):
            mapping: Dict[int, str] = {}
            for entry in value[1:-1].split(","):
                key, separator, label = entry.partition(":")
                if separator:
                    try:
                        mapping[int(_strip_yaml_scalar(key))] = _strip_yaml_scalar(label)
                    except ValueError:
                        continue
            return mapping
        return {}

    for line_index, line in enumerate(lines):
        match = re.match(r"^[ \t]*names[ \t]*:[ \t]*(.*)$", line)
        if match is None:
            continue

        raw_names = match.group(1).strip()
        if raw_names.startswith("[") or raw_names.startswith("{"):
            flow_lines = [raw_names]
            closing = "]" if raw_names.startswith("[") else "}"
            while not flow_lines[-1].rstrip().endswith(closing):
                if line_index + len(flow_lines) >= len(lines):
                    break
                flow_lines.append(lines[line_index + len(flow_lines)].strip())
            flow_mapping = parse_flow_value(" ".join(flow_lines))
            if flow_mapping:
                return flow_mapping
        if raw_names:
            return {0: _strip_yaml_scalar(raw_names)}

        names: Dict[int, str] = {}
        list_index = 0
        parent_indent = len(line) - len(line.lstrip(" \t"))
        for nested_line in lines[line_index + 1:]:
            if not nested_line.strip() or nested_line.lstrip().startswith("#"):
                continue
            indent = len(nested_line) - len(nested_line.lstrip(" \t"))
            if indent <= parent_indent:
                break
            entry = nested_line.strip()
            if entry.startswith("[") or entry.startswith("{"):
                flow_lines = [entry]
                closing = "]" if entry.startswith("[") else "}"
                for remainder in lines[line_index + len(flow_lines) + 1:]:
                    flow_lines.append(remainder.strip())
                    if flow_lines[-1].rstrip().endswith(closing):
                        break
                flow_mapping = parse_flow_value(" ".join(flow_lines))
                if flow_mapping:
                    return flow_mapping
                continue
            if entry.startswith("-"):
                names[list_index] = _strip_yaml_scalar(entry[1:])
                list_index += 1
                continue
            key, separator, value = entry.partition(":")
            if separator:
                try:
                    names[int(_strip_yaml_scalar(key))] = _strip_yaml_scalar(value)
                except ValueError:
                    continue
        return names
    return {}


def collect_from_yolo_directory(source_name: str, root: Path, seen_hashes: set) -> List[UnifiedSample]:
    if not root.exists():
        print(f"[SKIP] Directory not found: {root}")
        return []

    yolo_root = root / "YOLO_format"
    class_names: Dict[int, str] = {}
    for yaml_path in sorted(yolo_root.rglob("*.yaml")):
        names = _parse_yolo_names_file(yaml_path)
        for class_id, class_name in names.items():
            if class_id not in class_names:
                class_names[class_id] = class_name
            elif class_names[class_id] != class_name:
                raise ValueError(
                    f"Conflicting YOLO class names for id {class_id}: "
                    f"{class_names[class_id]!r} and {class_name!r}."
                )
    if not class_names:
        raise ValueError(f"No YOLO `names` list or mapping found below {yolo_root}.")

    samples: List[UnifiedSample] = []
    dups = 0
    unmapped = 0
    image_dirs = sorted(path for path in yolo_root.glob("*/images") if path.is_dir())
    for image_dir in image_dirs:
        labels_dir = image_dir.parent / "labels"
        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                unmapped += 1
                continue
            label_tokens = label_path.read_text(encoding="utf-8", errors="replace").split()
            if not label_tokens:
                unmapped += 1
                continue
            try:
                class_id = int(label_tokens[0])
            except ValueError:
                unmapped += 1
                continue
            canonical = normalize_label(class_names.get(class_id))
            if canonical is None:
                unmapped += 1
                continue
            digest = _hash_file(image_path)
            if digest in seen_hashes:
                dups += 1
                continue
            seen_hashes.add(digest)
            samples.append(UnifiedSample(source=source_name, label=canonical, image_path=image_path))

    print(
        f"[INGEST] {source_name:<22} -> kept={len(samples):>6,} | "
        f"dups={dups:>5,} | unmapped={unmapped:>4,}"
    )
    return samples


CKPLUS_FALLBACK_LABELS = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "angry",
    7: "neutral",
}


def _detect_ckplus_label_mapping(root: Path) -> Dict[int, str]:
    candidates: Dict[int, Counter] = {}
    label_headers = ("emotion", "expression", "label", "class", "category", "target", "name")
    id_headers = ("id", "emotion", "expression", "label", "class", "category", "target", "code", "index")
    ignored_headers = ("image", "file", "pixel", "usage", "split", "source", "person", "subject")

    for csv_path in sorted(root.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.reader(csv_file)
            header = next(reader, [])
            header_lower = [cell.strip().lower() for cell in header]
            if any("pixel" in cell for cell in header_lower):
                continue
            has_header = any(
                any(token in cell for token in ("emotion", "expression", "label", "class", "category", "target", "image", "id"))
                for cell in header_lower
            )
            if not has_header:
                for row in itertools.chain([header], reader):
                    for id_index, id_value in enumerate(row):
                        try:
                            numeric_id = int(id_value.strip())
                        except (AttributeError, ValueError):
                            continue
                        if not 1 <= numeric_id <= 7:
                            continue
                        for label_index, label_value in enumerate(row):
                            if label_index == id_index:
                                continue
                            canonical = normalize_label(label_value)
                            if canonical is not None:
                                candidates.setdefault(numeric_id, Counter())[canonical] += 1
                continue

            rows = (dict(zip(header_lower, row)) for row in reader)

            for row in rows:
                valid_names = []
                numeric_ids = []
                for column, raw_value in row.items():
                    column_name = str(column).lower()
                    value = str(raw_value).strip()
                    if not value or any(token in column_name for token in ignored_headers):
                        continue
                    canonical = normalize_label(value)
                    if canonical is not None and any(token in column_name for token in label_headers):
                        valid_names.append((column_name, canonical))
                    if any(token in column_name for token in id_headers):
                        try:
                            numeric_id = int(value)
                        except ValueError:
                            continue
                        if 1 <= numeric_id <= 7:
                            numeric_ids.append((column_name, numeric_id))
                for id_column, numeric_id in numeric_ids:
                    for label_column, canonical in valid_names:
                        if id_column != label_column:
                            candidates.setdefault(numeric_id, Counter())[canonical] += 1

    detected: Dict[int, str] = {}
    for class_id, label_counts in candidates.items():
        if label_counts:
            detected[class_id] = label_counts.most_common(1)[0][0]
    return detected


def collect_from_ckplus_directory(source_name: str, root: Path, seen_hashes: set) -> List[UnifiedSample]:
    if not root.exists():
        print(f"[SKIP] Directory not found: {root}")
        return []

    label_mapping = dict(CKPLUS_FALLBACK_LABELS)
    csv_mapping = _detect_ckplus_label_mapping(root)
    label_mapping.update(csv_mapping)
    print(f"[INGEST] CK+ class mapping from CSV/fallback: {label_mapping}")

    samples: List[UnifiedSample] = []
    dups = 0
    unmapped = 0
    dataset_root = root / "DATASET"
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"CK+ DATASET directory not found: {dataset_root}")

    for split_dir in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            try:
                class_id = int(class_dir.name)
            except ValueError:
                continue
            canonical = normalize_label(label_mapping.get(class_id))
            for image_path in sorted(class_dir.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                if canonical is None:
                    unmapped += 1
                    continue
                digest = _hash_file(image_path)
                if digest in seen_hashes:
                    dups += 1
                    continue
                seen_hashes.add(digest)
                samples.append(UnifiedSample(source=source_name, label=canonical, image_path=image_path))

    print(
        f"[INGEST] {source_name:<22} -> kept={len(samples):>6,} | "
        f"dups={dups:>5,} | unmapped={unmapped:>4,}"
    )
    return samples


def collect_from_hf(dataset_id: str, seen_hashes: set) -> List[UnifiedSample]:
    if not HAS_HF_DATASETS:
        print(f"[SKIP] `datasets` not installed; skipping {dataset_id}")
        return []

    try:
        ds_dict = load_dataset(dataset_id)
    except Exception as exc:
        print(f"[WARN] Could not load HF dataset '{dataset_id}': {exc}")
        return []

    samples: List[UnifiedSample] = []
    dups = 0
    unmapped = 0

    for _, split_ds in ds_dict.items():
        cols = split_ds.column_names
        img_col = next((c for c in ["image", "img", "pixel_values", "jpg", "png"] if c in cols), None)
        lbl_col = next(
            (c for c in ["label", "labels", "emotion", "emotions", "expression", "class", "category"] if c in cols),
            None,
        )
        if img_col is None or lbl_col is None:
            continue

        feat = split_ds.features.get(lbl_col)
        id_names = feat.names if isinstance(feat, ClassLabel) else None

        for row in split_ds:
            raw_lbl = row[lbl_col]
            if id_names is not None and isinstance(raw_lbl, int) and 0 <= raw_lbl < len(id_names):
                raw_lbl = id_names[raw_lbl]
            elif id_names is not None and isinstance(raw_lbl, list):
                raw_lbl = [id_names[i] for i in raw_lbl if isinstance(i, int) and 0 <= i < len(id_names)]

            canonical = normalize_label(raw_lbl)
            if canonical is None:
                unmapped += 1
                continue

            img_obj = row[img_col]
            if not isinstance(img_obj, Image.Image):
                continue

            buf = io.BytesIO()
            img_obj.convert("RGB").save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                dups += 1
                continue
            seen_hashes.add(digest)
            samples.append(UnifiedSample(source=dataset_id, label=canonical, image_bytes=raw_bytes))

    print(
        f"[INGEST] {dataset_id:<34} -> kept={len(samples):>6,} | "
        f"dups={dups:>5,} | unmapped={unmapped:>4,}"
    )
    return samples


def collect_all_datasets() -> Tuple[List[UnifiedSample], List[UnifiedSample]]:
    seen_hashes = set()
    all_samples: List[UnifiedSample] = []
    holdout_samples = collect_from_directory("dataset_rai", RAI_HOLDOUT_DIR, seen_hashes)

    for name, folder in LOCAL_DIRS:
        if name == "ckplus_local":
            collected = collect_from_ckplus_directory(name, folder, seen_hashes)
        elif name == "affectnet_local":
            collected = collect_from_yolo_directory(name, folder, seen_hashes)
        else:
            collected = collect_from_directory(name, folder, seen_hashes)
        all_samples.extend(collected)

    if REMOTE_DATASETS_ENABLED:
        if HAS_KAGGLEHUB:
            try:
                k_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
                print(f"[KAGGLE] Downloaded {KAGGLE_SLUG} -> {k_path}")
                all_samples.extend(collect_from_directory("kaggle_human_face", k_path, seen_hashes))
            except Exception as exc:
                print(f"[WARN] Kaggle download failed for '{KAGGLE_SLUG}': {exc}")
        else:
            print("[SKIP] `kagglehub` not installed; skipping Kaggle dataset.")

        for hf_id in HF_DATASETS:
            all_samples.extend(collect_from_hf(hf_id, seen_hashes))
    else:
        print("[SKIP] Remote Kaggle/Hugging Face datasets disabled by MINDCARE_RETRAIN_REMOTE_DATASETS.")

    return all_samples, holdout_samples


def collect_all_sources() -> List[UnifiedSample]:
    samples, _ = collect_all_datasets()
    return samples


# =============================================================================
# 3. DATASET & CLASS-BALANCED AUGMENTATION
# =============================================================================
class UnifiedFaceDataset(Dataset):
    def __init__(
        self,
        samples: List[UnifiedSample],
        mean: Tuple[float, float, float],
        std: Tuple[float, float, float],
        is_train: bool = False,
        minority_labels: Optional[set] = None,
    ):
        self.samples = samples
        self.is_train = is_train
        self.minority_labels = minority_labels or set()

        self.eval_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        self.standard_train_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE + 24, IMG_SIZE + 24)),
            transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        self.minority_train_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def _open_rgb(self, sample: UnifiedSample) -> Image.Image:
        if sample.image_path is not None:
            with Image.open(sample.image_path) as im:
                return im.convert("RGB")
        assert sample.image_bytes is not None
        with Image.open(io.BytesIO(sample.image_bytes)) as im:
            return im.convert("RGB")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        rgb = self._open_rgb(s)
        if not self.is_train:
            x = self.eval_tf(rgb)
        elif s.label in self.minority_labels:
            x = self.minority_train_tf(rgb)
        else:
            x = self.standard_train_tf(rgb)
        return x, LABEL2ID[s.label]


# =============================================================================
# 4. VRAM SIZING, SHAPE LEDGER, PLOTS, XAI & ONNX EXPORT
# =============================================================================
def choose_max_safe_batch_size(img_size: int = 224) -> int:
    if not torch.cuda.is_available():
        return 8
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gb = free_bytes / (1024 ** 3)
    total_gb = total_bytes / (1024 ** 3)
    scale = (224.0 / max(img_size, 64)) ** 2
    if free_gb >= 5.0:
        bs = 64
    elif free_gb >= 3.5:
        bs = 32
    elif free_gb >= 2.2:
        bs = 16
    else:
        bs = 8
    bs = max(1, int(round(bs * scale)))
    print(f"[GPU] Total={total_gb:.2f} GB | Free={free_gb:.2f} GB -> Batch Size={bs}")
    return bs


def limit_gpu_memory(max_gb: float = MAX_GPU_ALLOC_GB) -> None:
    if not torch.cuda.is_available():
        return
    _, total_bytes = torch.cuda.mem_get_info()
    fraction = min(0.95, max_gb * (1024 ** 3) / total_bytes)
    device_index = DEVICE.index if DEVICE.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
    print(f"[GPU] Limiting PyTorch allocator to {fraction * 100:.1f}% of device memory (max {max_gb:.1f} GB).")


def save_shapes_ledger_and_plot(batch_size: int, img_size: int, num_classes: int, out_png: Path) -> List[Dict]:
    patches_per_side = img_size // 16
    seq_len = (patches_per_side ** 2) + 1
    convnext_side = (img_size + 31) // 32
    records = [
        {"stage": "1. Observation Tensor", "shape": f"[{batch_size}, 3, {img_size}, {img_size}]", "elems": batch_size * 3 * img_size * img_size},
        {"stage": "2. Patch Conv2d Out", "shape": f"[{batch_size}, 768, {patches_per_side}, {patches_per_side}]", "elems": batch_size * 768 * patches_per_side * patches_per_side},
        {"stage": "3. ViT Token Seq + CLS", "shape": f"[{batch_size}, {seq_len}, 768]", "elems": batch_size * seq_len * 768},
        {"stage": "4. Encoder Final Hidden", "shape": f"[{batch_size}, {seq_len}, 768]", "elems": batch_size * seq_len * 768},
        {"stage": "5. ConvNeXt Feature Map", "shape": f"[{batch_size}, 768, {convnext_side}, {convnext_side}]", "elems": batch_size * 768 * convnext_side ** 2},
        {"stage": "6. Output Logits", "shape": f"[{batch_size}, {num_classes}]", "elems": batch_size * num_classes},
    ]

    print("\n[TENSOR & OBSERVATION SHAPES]")
    for r in records:
        print(f"  {r['stage']:<25} | {r['shape']:<22} | elems={r['elems']:>10,}")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    stages = [str(x["stage"]) for x in records]
    elems_k = [int(x["elems"]) / 1e3 for x in records]
    shapes_lbl = [str(x["shape"]) for x in records]
    bars = ax.barh(stages, elems_k, color="#1f6feb")
    ax.invert_yaxis()
    ax.set_xlabel("Elements per Batch (Thousands, K)")
    ax.set_title(f"ViT and ConvNeXt Shapes (Batch={batch_size}, {img_size}x{img_size})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, txt in zip(bars, shapes_lbl):
        w = bar.get_width()
        ax.text(w + max(elems_k) * 0.01, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    return records


def save_training_graphs(
    histories: Dict[str, List[Dict[str, float]]],
    out_png: Path,
    calibration: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    colors = {"Full Fine-Tuned ViT": "#2563eb", "ConvNeXt-Tiny": "#16a34a"}

    for name, history in histories.items():
        if not history:
            continue
        epochs = [int(h["epoch"]) for h in history]
        color = colors.get(name)
        axes[0].plot(epochs, [float(h["train_loss"]) for h in history], marker="o", label=name, color=color)
        axes[1].plot(epochs, [float(h["val_acc"]) for h in history], marker="o", label=f"{name} Acc", color=color)
        axes[1].plot(epochs, [float(h["val_f1"]) for h in history], marker="s", linestyle="--", label=f"{name} F1", color=color, alpha=0.8)
        axes[2].plot(epochs, [float(h["val_ece"]) for h in history], marker="^", label=name, color=color)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    if any(histories.values()):
        axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Validation Accuracy & Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    if any(histories.values()):
        axes[1].legend(fontsize=7)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].set_title("Validation ECE (Lower = Better)")
    axes[2].set_xlabel("Epoch")
    if any(histories.values()):
        axes[2].legend(fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    for name, (probs, y_true) in calibration.items():
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        bin_edges = np.linspace(0.0, 1.0, 11)
        bin_acc, bin_conf = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = ((confidences >= lo) & (confidences <= hi)) if hi == 1.0 else ((confidences >= lo) & (confidences < hi))
            if np.any(mask):
                bin_acc.append(float((predictions[mask] == y_true[mask]).mean()))
                bin_conf.append(float(confidences[mask].mean()))
        axes[3].plot(bin_conf, bin_acc, marker="o", label=name, color=colors.get(name))
    axes[3].plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Ideal")
    axes[3].set_title("Validation Calibration")
    axes[3].set_xlabel("Mean confidence")
    axes[3].set_ylabel("Accuracy")
    axes[3].set_xlim(0.0, 1.0)
    axes[3].set_ylim(0.0, 1.0)
    axes[3].legend(fontsize=8)
    axes[3].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def generate_xai_attribution_plot(
    model: nn.Module,
    val_samples: List[UnifiedSample],
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    out_png: Path,
    n_samples: int = 6,
    second_model: Optional[nn.Module] = None,
    second_forward_logits_fn: Optional[Callable[[nn.Module, torch.Tensor], torch.Tensor]] = None,
    second_mean: Optional[Tuple[float, float, float]] = None,
    second_std: Optional[Tuple[float, float, float]] = None,
) -> None:
    """
    Generates gradient-based input saliency maps (`|d(logit_pred)/d(pixel_values)|`)
    overlaid on denormalized face observations to inspect facial regions driving predictions.
    """
    ds = UnifiedFaceDataset(val_samples[:n_samples], mean, std, is_train=False)
    mean_arr = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(std, dtype=np.float32).reshape(3, 1, 1)

    cols = min(n_samples, len(ds))
    if cols == 0:
        return
    model_rows = [("Full Fine-Tuned ViT", model, lambda m, x: m(pixel_values=x).logits, ds)]
    if second_model is not None:
        if second_forward_logits_fn is None:
            raise ValueError("A forward function is required for the second XAI model.")
        second_ds = UnifiedFaceDataset(
            val_samples[:n_samples],
            second_mean or mean,
            second_std or std,
            is_train=False,
        )
        model_rows.append(("ConvNeXt-Tiny", second_model, second_forward_logits_fn, second_ds))
    fig, axes = plt.subplots(len(model_rows) + 1, cols, figsize=(3.2 * cols, 3.0 * (len(model_rows) + 1)))
    if cols == 1:
        axes = np.asarray(axes).reshape(len(model_rows) + 1, 1)

    for idx in range(cols):
        x_t, y_true = ds[idx]
        img_rgb = np.clip(x_t.numpy() * std_arr + mean_arr, 0.0, 1.0).transpose(1, 2, 0)
        axes[0, idx].imshow(img_rgb)
        axes[0, idx].set_title(f"True: {ID2LABEL[y_true]}", fontsize=9)
        axes[0, idx].axis("off")

        for row_idx, (model_name, current_model, forward_logits, model_ds) in enumerate(model_rows, start=1):
            current_model.to(DEVICE).eval()
            model_x, _ = model_ds[idx]
            x_in = model_x.unsqueeze(0).to(DEVICE).requires_grad_(True)
            current_model.zero_grad(set_to_none=True)
            logits = forward_logits(current_model, x_in)
            pred_id = int(logits.argmax(dim=-1).item())
            logits[0, pred_id].backward()

            grad_map = x_in.grad.detach().abs().squeeze(0).cpu().numpy()
            saliency = grad_map.max(axis=0)
            saliency = (saliency - saliency.min()) / max(float(saliency.max() - saliency.min()), 1e-8)
            axes[row_idx, idx].imshow(img_rgb)
            axes[row_idx, idx].imshow(saliency, cmap="jet", alpha=0.45)
            axes[row_idx, idx].set_title(f"{model_name}: {ID2LABEL[pred_id]}", fontsize=9)
            axes[row_idx, idx].axis("off")
            current_model.zero_grad(set_to_none=True)
            del x_in, logits
            current_model.to("cpu")
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    model_type: str = "full_vit",
) -> Dict[str, object]:
    if not HAS_ONNX:
        raise RuntimeError("ONNX export requires both onnx and onnxruntime; install them before retraining.")

    class _LogitsWrapper(nn.Module):
        def __init__(self, m: nn.Module):
            super().__init__()
            self.m = m

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            if model_type == "convnext_tiny":
                return self.m(pixel_values)
            return self.m(pixel_values=pixel_values).logits

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_wrapped = _LogitsWrapper(copy.deepcopy(model).to("cpu").eval())
    dummy_b1 = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    dummy_b2 = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    with torch.no_grad():
        torch_out_b1 = cpu_wrapped(dummy_b1).numpy()
        torch_out_b2 = cpu_wrapped(dummy_b2).numpy()

    torch.onnx.export(
        cpu_wrapped,
        dummy_b1,
        str(onnx_path),
        opset_version=17,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out_b1 = sess.run(["logits"], {"pixel_values": dummy_b1.numpy()})[0]
    ort_out_b2 = sess.run(["logits"], {"pixel_values": dummy_b2.numpy()})[0]

    assert ort_out_b1.shape == (1, len(CANONICAL_LABELS))
    assert ort_out_b2.shape == (2, len(CANONICAL_LABELS))
    max_diff = max(
        float(np.max(np.abs(torch_out_b1 - ort_out_b1))),
        float(np.max(np.abs(torch_out_b2 - ort_out_b2))),
    )
    if not np.allclose(torch_out_b1, ort_out_b1, rtol=1e-3, atol=1e-4):
        raise RuntimeError(f"ONNX parity check failed for batch=1: max_abs_diff={max_diff:.6g}")
    if not np.allclose(torch_out_b2, ort_out_b2, rtol=1e-3, atol=1e-4):
        raise RuntimeError(f"ONNX parity check failed for batch=2: max_abs_diff={max_diff:.6g}")

    return {
        "exported": True,
        "opset": 17,
        "onnx_path": str(onnx_path),
        "verified_b1_shape": list(ort_out_b1.shape),
        "verified_b2_shape": list(ort_out_b2.shape),
        "max_abs_diff": max_diff,
    }


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = ((conf >= lo) & (conf <= hi)) if i == n_bins - 1 else ((conf >= lo) & (conf < hi))
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate_split(model: nn.Module, loader: DataLoader) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    probs_arr, y_true = collect_probabilities(model, loader, lambda m, x: m(pixel_values=x).logits)
    y_pred = probs_arr.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = compute_ece(probs_arr, y_true)
    return acc, f1, ece, y_true, y_pred


def _is_cuda_oom(exc: RuntimeError) -> bool:
    return DEVICE.type == "cuda" and "out of memory" in str(exc).lower()


def collect_probabilities(
    model: nn.Module,
    loader: DataLoader,
    forward_logits_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    with torch.no_grad():
        for bx, by in loader:
            pending = [(bx, by)]
            while pending:
                cpu_x, cpu_y = pending.pop(0)
                try:
                    batch_x = cpu_x.to(DEVICE, non_blocking=True)
                    logits = forward_logits_fn(model, batch_x)
                    probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
                    y_list.append(cpu_y.numpy())
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc) or len(cpu_y) <= 1:
                        raise
                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()
                    midpoint = max(1, len(cpu_y) // 2)
                    pending.insert(0, (cpu_x[midpoint:], cpu_y[midpoint:]))
                    pending.insert(0, (cpu_x[:midpoint], cpu_y[:midpoint]))
                    print(f"[GPU] Validation OOM; retrying with batch size {midpoint}.")
    probs_arr = np.concatenate(probs_list, axis=0)
    y_true = np.concatenate(y_list, axis=0)
    return probs_arr, y_true


def resolve_resume_checkpoint() -> Optional[Path]:
    if RESUME_CKPT_ENV:
        p = Path(RESUME_CKPT_ENV)
        return p if p.exists() else None
    if not AUTO_RESUME:
        return None
    for candidate in [OUT_DIR / "full_vit_latest.pt", OUT_DIR / "full_vit_best.pt"]:
        if candidate.exists():
            return candidate
    return None


def compute_dataset_fingerprint(samples: List[UnifiedSample]) -> str:
    fingerprint = hashlib.sha256()
    ordered_samples = sorted(
        samples,
        key=lambda sample: (
            sample.source,
            sample.label,
            str(sample.image_path) if sample.image_path is not None else "",
        ),
    )
    for sample in ordered_samples:
        if sample.image_path is not None:
            stat = sample.image_path.stat()
            image_identity = f"{sample.image_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        elif sample.image_bytes is not None:
            image_identity = hashlib.sha256(sample.image_bytes).hexdigest()
        else:
            raise ValueError(f"Dataset sample has no image content: {sample.source}/{sample.label}")
        fingerprint.update(f"{sample.source}\0{sample.label}\0{image_identity}\n".encode("utf-8"))
    return fingerprint.hexdigest()


def _resolve_model_resume_checkpoint(
    model_key: str,
    latest_ckpt: Path,
    best_ckpt: Path,
    dataset_fingerprint: Optional[str] = None,
    sample_count: Optional[int] = None,
) -> Optional[Path]:
    def is_compatible(candidate: Path) -> bool:
        if not candidate.exists():
            return False
        metadata = torch.load(candidate, map_location="cpu")
        checkpoint_type = metadata.get("model_type", "full_vit")
        if checkpoint_type != model_key:
            print(f"[CHECKPOINT] Skipping {candidate}; it is for {checkpoint_type}, not {model_key}.")
            return False
        if dataset_fingerprint is not None:
            saved_count = metadata.get("sample_count")
            saved_fingerprint = metadata.get("dataset_fingerprint")
            if saved_count != sample_count or saved_fingerprint != dataset_fingerprint:
                print(
                    f"[CHECKPOINT] Ignoring {candidate}: dataset changed "
                    f"(checkpoint samples={saved_count}, current samples={sample_count})."
                )
                return False
        return True

    if RESUME_CKPT_ENV:
        requested = Path(RESUME_CKPT_ENV)
        if requested.is_dir():
            candidate_paths = [requested / model_key / "latest.pt", requested / model_key / "best.pt"]
        else:
            candidate_paths = [requested]
        for candidate in candidate_paths:
            if is_compatible(candidate):
                return candidate

    if not AUTO_RESUME:
        return None
    candidates = [latest_ckpt, best_ckpt]
    if model_key == "full_vit":
        candidates.extend([OUT_DIR / "full_vit_latest.pt", OUT_DIR / "full_vit_best.pt"])
    return next((candidate for candidate in candidates if is_compatible(candidate)), None)


def train_model(
    model_key: str,
    display_name: str,
    model: nn.Module,
    forward_logits_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    dataset_fingerprint: Optional[str] = None,
    sample_count: Optional[int] = None,
) -> Tuple[List[Dict[str, float]], int, Path, Path]:
    model_dir = OUT_DIR / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt, best_ckpt = model_dir / "latest.pt", model_dir / "best.pt"
    resume_path = _resolve_model_resume_checkpoint(
        model_key, latest_ckpt, best_ckpt, dataset_fingerprint, sample_count
    )
    start_epoch, best_val_f1 = 0, -1.0
    history: List[Dict[str, float]] = []
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    if resume_path is not None:
        print(f"[CHECKPOINT] Loading {display_name} state from: {resume_path}")
        ckpt_obj = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt_obj["model_state_dict"])
        if "optimizer_state_dict" in ckpt_obj:
            try:
                optimizer.load_state_dict(ckpt_obj["optimizer_state_dict"])
            except (ValueError, KeyError, RuntimeError) as exc:
                print(f"[WARN] Could not restore {display_name} optimizer state ({exc}); using fresh AdamW state.")
        start_epoch = int(ckpt_obj.get("completed_epochs", 0))
        best_val_f1 = float(ckpt_obj.get("best_val_f1", -1.0))
        history = list(ckpt_obj.get("history", []))
        if "scaler_state_dict" in ckpt_obj:
            scaler.load_state_dict(ckpt_obj["scaler_state_dict"])
        print(f"[CHECKPOINT] {display_name} resumed at epoch {start_epoch}, best_val_f1={best_val_f1:.4f}")

    best_checkpoint_valid = best_ckpt.exists()
    if best_checkpoint_valid:
        best_metadata = torch.load(best_ckpt, map_location="cpu")
        best_checkpoint_valid = (
            best_metadata.get("model_type", "full_vit") == model_key
            and (
                dataset_fingerprint is None
                or (
                    best_metadata.get("dataset_fingerprint") == dataset_fingerprint
                    and best_metadata.get("sample_count") == sample_count
                )
            )
        )
        if not best_checkpoint_valid:
            print(f"[CHECKPOINT] Ignoring incompatible best checkpoint: {best_ckpt}")
            best_val_f1 = -1.0

    if EXTRA_EPOCHS_ENV:
        total_epochs = start_epoch + max(1, int(EXTRA_EPOCHS_ENV))
    else:
        total_epochs = max(TARGET_TOTAL_EPOCHS, start_epoch)
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_epochs, 1),
        last_epoch=start_epoch - 1,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    effective_batch_size = int(train_loader.batch_size or 1)

    print(
        f"\n=== {display_name}: epochs {start_epoch + 1} -> {total_epochs} "
        f"(initial batch_size={effective_batch_size}) ==="
    )
    for epoch in range(start_epoch + 1, total_epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for batch_x, batch_y in train_loader:
            pending = [(batch_x, batch_y)]
            while pending:
                cpu_x, cpu_y = pending.pop(0)
                if len(cpu_y) > effective_batch_size:
                    for offset in range(len(cpu_y), 0, -effective_batch_size):
                        end = offset
                        begin = max(0, end - effective_batch_size)
                        pending.insert(0, (cpu_x[begin:end], cpu_y[begin:end]))
                    continue
                bx, by = None, None
                optimizer.zero_grad(set_to_none=True)
                try:
                    bx = cpu_x.to(DEVICE, non_blocking=True)
                    by = cpu_y.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda"), dtype=torch.float16):
                        logits = forward_logits_fn(model, bx)
                        loss = criterion(logits, by)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                except RuntimeError as exc:
                    optimizer.zero_grad(set_to_none=True)
                    if not _is_cuda_oom(exc) or len(cpu_y) <= 1:
                        raise
                    effective_batch_size = max(1, min(effective_batch_size, len(cpu_y) // 2))
                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()
                    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
                    midpoint = len(cpu_y) // 2
                    pending.insert(0, (cpu_x[midpoint:], cpu_y[midpoint:]))
                    pending.insert(0, (cpu_x[:midpoint], cpu_y[:midpoint]))
                    print(f"[GPU] {display_name} OOM; reducing effective batch size to {effective_batch_size}.")
                    continue
                loss_sum += float(loss.item()) * by.size(0)
                seen += by.size(0)

        scheduler.step()
        val_probs, val_targets = collect_probabilities(model, val_loader, forward_logits_fn)
        val_preds = val_probs.argmax(axis=1)
        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(
            val_targets, val_preds, labels=list(range(len(CANONICAL_LABELS))),
            average="macro", zero_division=0,
        ))
        val_ece = compute_ece(val_probs, val_targets)
        avg_loss = loss_sum / max(seen, 1)
        epoch_record = {
            "epoch": float(epoch),
            "effective_batch_size": float(effective_batch_size),
            "train_loss": round(avg_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "val_ece": round(val_ece, 4),
        }
        history.append(epoch_record)
        print(
            f"[{display_name}] Epoch {epoch:02d}/{total_epochs:02d} | loss={avg_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | val_ece={val_ece:.4f}"
        )

        payload = {
            "model_type": model_key,
            "model_id": MODEL_ID if model_key == "full_vit" else "torchvision/convnext_tiny",
            "dataset_fingerprint": dataset_fingerprint,
            "sample_count": sample_count,
            "completed_epochs": epoch,
            "best_val_f1": max(best_val_f1, val_f1),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "history": history,
            "label2id": LABEL2ID,
        }
        torch.save(payload, latest_ckpt)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            payload["best_val_f1"] = best_val_f1
            torch.save(payload, best_ckpt)
            best_checkpoint_valid = True

    if best_checkpoint_valid:
        best_obj = torch.load(best_ckpt, map_location=DEVICE)
        model.load_state_dict(best_obj["model_state_dict"])
    else:
        fallback_payload = {
            "model_type": model_key,
            "model_id": MODEL_ID if model_key == "full_vit" else "torchvision/convnext_tiny",
            "dataset_fingerprint": dataset_fingerprint,
            "sample_count": sample_count,
            "completed_epochs": start_epoch,
            "best_val_f1": best_val_f1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "history": history,
            "label2id": LABEL2ID,
        }
        torch.save(fallback_payload, latest_ckpt)
        torch.save(fallback_payload, best_ckpt)
    print(f"[GPU] {display_name} effective training batch size: {effective_batch_size}")
    return history, total_epochs, latest_ckpt, best_ckpt


def collect_features(
    model: nn.Module,
    loader: DataLoader,
    model_key: str,
) -> np.ndarray:
    model.eval()
    feature_rows: List[np.ndarray] = []
    with torch.no_grad():
        for bx, _ in loader:
            pending = [bx]
            while pending:
                cpu_x = pending.pop(0)
                try:
                    batch_x = cpu_x.to(DEVICE, non_blocking=True)
                    if model_key == "full_vit":
                        features = model.vit(pixel_values=batch_x).last_hidden_state[:, 0]
                    else:
                        features = F.adaptive_avg_pool2d(model.features(batch_x), output_size=1).flatten(1)
                    feature_rows.append(F.normalize(features.float(), dim=1).cpu().numpy())
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc) or len(cpu_x) <= 1:
                        raise
                    if DEVICE.type == "cuda":
                        torch.cuda.empty_cache()
                    midpoint = max(1, len(cpu_x) // 2)
                    pending.insert(0, cpu_x[midpoint:])
                    pending.insert(0, cpu_x[:midpoint])
                    print(f"[GPU] Feature extraction OOM; retrying with batch size {midpoint}.")
    return np.concatenate(feature_rows, axis=0)


# =============================================================================
# 5. MAIN EXECUTION WITH CHECKPOINT RESUME & EPOCH EXTENSION
# =============================================================================
def main() -> None:
    t0 = time.time()
    limit_gpu_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    samples, rai_holdout_samples = collect_all_datasets()
    if len(samples) < 50:
        raise RuntimeError(f"Insufficient samples ({len(samples)}). Verify dataset paths or credentials.")

    counts = Counter(s.label for s in samples)
    source_counts = Counter(s.source for s in [*samples, *rai_holdout_samples])
    dataset_fingerprint = compute_dataset_fingerprint(samples)
    print(
        f"[DATASET] Trainable samples={len(samples):,} | "
        f"RAI holdout samples={len(rai_holdout_samples):,} | fingerprint={dataset_fingerprint[:16]}"
    )
    median_cnt = float(np.median([counts[lbl] for lbl in CANONICAL_LABELS]))
    minority_labels = {lbl for lbl in CANONICAL_LABELS if counts[lbl] < 0.6 * median_cnt}

    targets = [LABEL2ID[s.label] for s in samples]
    train_samples, temp_samples, _, temp_y = train_test_split(
        samples, targets, test_size=0.20, random_state=SEED, stratify=targets
    )
    val_samples, test_samples, _, _ = train_test_split(
        temp_samples, temp_y, test_size=0.50, random_state=SEED, stratify=temp_y
    )

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    mean = tuple(getattr(processor, "image_mean", (0.5, 0.5, 0.5)))
    std = tuple(getattr(processor, "image_std", (0.5, 0.5, 0.5)))
    convnext_weights = models.ConvNeXt_Tiny_Weights.DEFAULT

    batch_size = choose_max_safe_batch_size(IMG_SIZE)
    shape_records = save_shapes_ledger_and_plot(
        batch_size=batch_size,
        img_size=IMG_SIZE,
        num_classes=len(CANONICAL_LABELS),
        out_png=OUT_DIR / "shapes_and_observations.png",
    )

    # Class-balanced sampling & weights for minority emotions
    train_counts = Counter(s.label for s in train_samples)
    total_train = len(train_samples)
    class_weights = torch.tensor(
        [(total_train / (len(CANONICAL_LABELS) * max(train_counts[lbl], 1))) ** 0.5 for lbl in CANONICAL_LABELS],
        dtype=torch.float32,
        device=DEVICE,
    )
    sample_weights = [1.0 / (max(train_counts[s.label], 1) ** 0.5) for s in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    pin_mem = True
    train_dl = DataLoader(
        UnifiedFaceDataset(train_samples, mean, std, is_train=True, minority_labels=minority_labels),
        batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=pin_mem,
    )
    val_dl = DataLoader(
        UnifiedFaceDataset(val_samples, mean, std, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    test_dl = DataLoader(
        UnifiedFaceDataset(test_samples, mean, std, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    train_eval_dl = DataLoader(
        UnifiedFaceDataset(train_samples, mean, std, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    convnext_train_dl = DataLoader(
        UnifiedFaceDataset(train_samples, IMAGENET_MEAN, IMAGENET_STD, is_train=True, minority_labels=minority_labels),
        batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=pin_mem,
    )
    convnext_val_dl = DataLoader(
        UnifiedFaceDataset(val_samples, IMAGENET_MEAN, IMAGENET_STD, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    convnext_test_dl = DataLoader(
        UnifiedFaceDataset(test_samples, IMAGENET_MEAN, IMAGENET_STD, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    convnext_train_eval_dl = DataLoader(
        UnifiedFaceDataset(train_samples, IMAGENET_MEAN, IMAGENET_STD, is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    rai_dl = None
    convnext_rai_dl = None
    if rai_holdout_samples:
        rai_dl = DataLoader(
            UnifiedFaceDataset(rai_holdout_samples, mean, std, is_train=False),
            batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
        )
        convnext_rai_dl = DataLoader(
            UnifiedFaceDataset(rai_holdout_samples, IMAGENET_MEAN, IMAGENET_STD, is_train=False),
            batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
        )

    vit_model = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(CANONICAL_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    for p in vit_model.parameters():
        p.requires_grad = True
    vit_model.to(DEVICE)

    vit_optimizer = torch.optim.AdamW([
        {"params": vit_model.vit.parameters(), "lr": LR_BACKBONE, "weight_decay": 1e-4},
        {"params": vit_model.classifier.parameters(), "lr": LR_HEAD, "weight_decay": 1e-4},
    ])
    vit_history, vit_epochs, vit_latest, vit_best = train_model(
        "full_vit",
        "Full Fine-Tuned ViT",
        vit_model,
        lambda m, x: m(pixel_values=x).logits,
        vit_optimizer,
        train_dl,
        val_dl,
        class_weights,
        dataset_fingerprint,
        len(samples),
    )
    vit_model.to(DEVICE).eval()
    vit_train_probs, train_targets = collect_probabilities(
        vit_model, train_eval_dl, lambda m, x: m(pixel_values=x).logits
    )
    vit_val_probs, val_targets = collect_probabilities(
        vit_model, val_dl, lambda m, x: m(pixel_values=x).logits
    )
    vit_test_probs, test_targets = collect_probabilities(
        vit_model, test_dl, lambda m, x: m(pixel_values=x).logits
    )
    vit_val_features = collect_features(vit_model, val_dl, "full_vit")
    vit_test_features = collect_features(vit_model, test_dl, "full_vit")
    vit_rai_probs = None
    rai_targets = None
    if rai_dl is not None:
        vit_rai_probs, rai_targets = collect_probabilities(
            vit_model, rai_dl, lambda m, x: m(pixel_values=x).logits
        )
    vit_model.to("cpu")
    del vit_optimizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    convnext_model = models.convnext_tiny(weights=convnext_weights)
    convnext_model.classifier[2] = nn.Linear(
        convnext_model.classifier[2].in_features, len(CANONICAL_LABELS)
    )
    convnext_model.to(DEVICE)
    convnext_optimizer = torch.optim.AdamW([
        {"params": convnext_model.features.parameters(), "lr": LR_BACKBONE, "weight_decay": 1e-4},
        {"params": convnext_model.classifier.parameters(), "lr": LR_HEAD, "weight_decay": 1e-4},
    ])
    convnext_history, convnext_epochs, convnext_latest, convnext_best = train_model(
        "convnext_tiny",
        "ConvNeXt-Tiny",
        convnext_model,
        lambda m, x: m(x),
        convnext_optimizer,
        convnext_train_dl,
        convnext_val_dl,
        class_weights,
        dataset_fingerprint,
        len(samples),
    )
    convnext_model.to(DEVICE).eval()
    convnext_train_probs, convnext_train_targets = collect_probabilities(
        convnext_model, convnext_train_eval_dl, lambda m, x: m(x)
    )
    convnext_val_probs, convnext_val_targets = collect_probabilities(
        convnext_model, convnext_val_dl, lambda m, x: m(x)
    )
    convnext_test_probs, convnext_test_targets = collect_probabilities(
        convnext_model, convnext_test_dl, lambda m, x: m(x)
    )
    convnext_val_features = collect_features(convnext_model, convnext_val_dl, "convnext_tiny")
    convnext_test_features = collect_features(convnext_model, convnext_test_dl, "convnext_tiny")
    convnext_rai_probs = None
    convnext_rai_targets = None
    if convnext_rai_dl is not None:
        convnext_rai_probs, convnext_rai_targets = collect_probabilities(
            convnext_model, convnext_rai_dl, lambda m, x: m(x)
        )
    convnext_model.to("cpu")
    del convnext_optimizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    def metrics(probs: np.ndarray, targets_arr: np.ndarray) -> Dict[str, float]:
        predictions = probs.argmax(axis=1)
        return {
            "accuracy": float(accuracy_score(targets_arr, predictions)),
            "macro_f1": float(f1_score(
                targets_arr, predictions, labels=list(range(len(CANONICAL_LABELS))),
                average="macro", zero_division=0,
            )),
            "ece": compute_ece(probs, targets_arr),
        }

    if not np.array_equal(val_targets, convnext_val_targets):
        raise RuntimeError("The ViT teacher and ConvNeXt validation samples are misaligned.")
    if not np.array_equal(test_targets, convnext_test_targets):
        raise RuntimeError("The ViT and ConvNeXt test samples are misaligned.")
    if not np.array_equal(train_targets, convnext_train_targets):
        raise RuntimeError("The ViT and ConvNeXt training evaluation samples are misaligned.")
    if vit_val_features.shape[1] != convnext_val_features.shape[1]:
        raise RuntimeError(
            "Cannot compare feature agreement: model feature widths differ "
            f"({vit_val_features.shape[1]} vs {convnext_val_features.shape[1]})."
        )
    if rai_targets is not None and not np.array_equal(rai_targets, convnext_rai_targets):
        raise RuntimeError("The ViT and ConvNeXt RAI holdout samples are misaligned.")

    split_metrics = {
        "full_vit": {
            "train": metrics(vit_train_probs, train_targets),
            "val": metrics(vit_val_probs, val_targets),
            "test": metrics(vit_test_probs, test_targets),
        },
        "convnext_tiny": {
            "train": metrics(convnext_train_probs, convnext_train_targets),
            "val": metrics(convnext_val_probs, convnext_val_targets),
            "test": metrics(convnext_test_probs, convnext_test_targets),
        },
    }
    vit_validation = {
        "val_acc": split_metrics["full_vit"]["val"]["accuracy"],
        "val_f1": split_metrics["full_vit"]["val"]["macro_f1"],
        "val_ece": split_metrics["full_vit"]["val"]["ece"],
    }
    convnext_validation = {
        "val_acc": split_metrics["convnext_tiny"]["val"]["accuracy"],
        "val_f1": split_metrics["convnext_tiny"]["val"]["macro_f1"],
        "val_ece": split_metrics["convnext_tiny"]["val"]["ece"],
    }
    vit_test_metrics = split_metrics["full_vit"]["test"]
    convnext_test_metrics = split_metrics["convnext_tiny"]["test"]
    rai_metrics = None
    if vit_rai_probs is not None and rai_targets is not None and convnext_rai_probs is not None:
        rai_metrics = {
            "full_vit": metrics(vit_rai_probs, rai_targets),
            "convnext_tiny": metrics(convnext_rai_probs, rai_targets),
        }
    vit_test_pred = vit_test_probs.argmax(axis=1)
    convnext_test_pred = convnext_test_probs.argmax(axis=1)
    vit_report = classification_report(
        test_targets, vit_test_pred, labels=list(range(len(CANONICAL_LABELS))),
        target_names=CANONICAL_LABELS, output_dict=True, zero_division=0,
    )
    convnext_report = classification_report(
        convnext_test_targets, convnext_test_pred, labels=list(range(len(CANONICAL_LABELS))),
        target_names=CANONICAL_LABELS, output_dict=True, zero_division=0,
    )

    val_agreement = {
        "prediction_agreement": float(np.mean(vit_val_probs.argmax(axis=1) == convnext_val_probs.argmax(axis=1))),
        "mean_probability_cosine": float(np.mean(
            np.sum(vit_val_probs * convnext_val_probs, axis=1)
            / np.maximum(
                np.linalg.norm(vit_val_probs, axis=1) * np.linalg.norm(convnext_val_probs, axis=1),
                1e-12,
            )
        )),
        "mean_feature_cosine": float(np.mean(np.sum(vit_val_features * convnext_val_features, axis=1))),
        "teacher": "Full Fine-Tuned ViT",
        "student": "ConvNeXt-Tiny",
        "teacher_val_metrics": vit_validation,
        "student_val_metrics": convnext_validation,
    }
    test_feature_agreement = float(np.mean(np.sum(vit_test_features * convnext_test_features, axis=1)))

    save_training_graphs(
        {"Full Fine-Tuned ViT": vit_history, "ConvNeXt-Tiny": convnext_history},
        OUT_DIR / "training_curves.png",
        {
            "Full Fine-Tuned ViT": (vit_val_probs, val_targets),
            "ConvNeXt-Tiny": (convnext_val_probs, convnext_val_targets),
        },
    )
    xai_path = OUT_DIR / "xai_attributions.png"
    generate_xai_attribution_plot(
        vit_model,
        val_samples,
        mean,
        std,
        xai_path,
        second_model=convnext_model,
        second_forward_logits_fn=lambda m, x: m(x),
        second_mean=IMAGENET_MEAN,
        second_std=IMAGENET_STD,
    )
    vit_onnx_info = export_and_verify_onnx(
        vit_model, ONNX_DIR / "vit_full_finetuned_opset17.onnx", "full_vit"
    )
    convnext_onnx_info = export_and_verify_onnx(
        convnext_model, ONNX_DIR / "convnext_tiny_finetuned_opset17.onnx", "convnext_tiny"
    )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1e9), 3) if torch.cuda.is_available() else 0.0
    effective_batch_sizes = {
        "full_vit": int(vit_history[-1]["effective_batch_size"]) if vit_history else batch_size,
        "convnext_tiny": int(convnext_history[-1]["effective_batch_size"]) if convnext_history else batch_size,
    }
    rai_class_counts = Counter(sample.label for sample in rai_holdout_samples)
    summary = {
        "model_id": MODEL_ID,
        "preprocessing": {
            "input_size": IMG_SIZE,
            "dtype": "float32",
            "layout": "NCHW",
            "full_vit": {"image_mean": list(mean), "image_std": list(std)},
            "convnext_tiny": {
                "image_mean": list(IMAGENET_MEAN),
                "image_std": list(IMAGENET_STD),
            },
        },
        "total_samples": len(samples),
        "dataset_fingerprint": dataset_fingerprint,
        "split_counts": {"train": len(train_samples), "val": len(val_samples), "test": len(test_samples)},
        "source_counts": dict(source_counts),
        "class_counts": {lbl: counts[lbl] for lbl in CANONICAL_LABELS},
        "dataset_rai_holdout": {
            "available": bool(rai_holdout_samples),
            "sample_count": len(rai_holdout_samples),
            "class_counts": {lbl: rai_class_counts[lbl] for lbl in CANONICAL_LABELS},
            "metrics": rai_metrics,
        },
        "minority_classes": sorted(minority_labels),
        "completed_epochs": vit_epochs,
        "batch_size": batch_size,
        "effective_batch_sizes": effective_batch_sizes,
        "peak_vram_allocated_gb": peak_vram_gb,
        "elapsed_sec": round(time.time() - t0, 2),
        "test_accuracy": vit_test_metrics["accuracy"],
        "test_macro_f1": vit_test_metrics["macro_f1"],
        "test_ece": vit_test_metrics["ece"],
        "per_class_f1": {lbl: round(float(vit_report[lbl]["f1-score"]), 4) for lbl in CANONICAL_LABELS},
        "validation_metrics": {
            "full_vit": vit_validation,
            "convnext_tiny": convnext_validation,
        },
        "split_metrics": split_metrics,
        "teacher_validation_agreement": val_agreement,
        "test_feature_agreement": test_feature_agreement,
        "models": {
            "full_vit": {
                "test_metrics": vit_test_metrics,
                "classification_report": vit_report,
                "completed_epochs": vit_epochs,
                "history": vit_history,
            },
            "convnext_tiny": {
                "test_metrics": convnext_test_metrics,
                "classification_report": convnext_report,
                "completed_epochs": convnext_epochs,
                "history": convnext_history,
            },
        },
        "artifacts": {
            "latest_ckpt": str(vit_latest),
            "best_ckpt": str(vit_best),
            "convnext_latest_ckpt": str(convnext_latest),
            "convnext_best_ckpt": str(convnext_best),
            "shapes_plot": str(OUT_DIR / "shapes_and_observations.png"),
            "training_graphs_plot": str(OUT_DIR / "training_curves.png"),
            "xai_plot": str(xai_path),
            "onnx_models": {
                "full_vit": vit_onnx_info,
                "convnext_tiny": convnext_onnx_info,
            },
        },
        "shape_ledger": shape_records,
        "history": vit_history,
    }

    report_path = OUT_DIR / "full_vit_pipeline_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Post-run verification ===")
    print("Per-source kept: " + ", ".join(
        f"{source}={count:,}" for source, count in sorted(source_counts.items())
    ))
    print("Per-class counts: " + ", ".join(
        f"{label}={counts[label]:,}" for label in CANONICAL_LABELS
    ))
    print(
        f"Batch size: requested={batch_size} | effective ViT={effective_batch_sizes['full_vit']} "
        f"| effective ConvNeXt={effective_batch_sizes['convnext_tiny']} "
        f"| peak VRAM={peak_vram_gb:.3f} GB"
    )
    for model_key, display_name in (
        ("full_vit", "Full Fine-Tuned ViT"),
        ("convnext_tiny", "ConvNeXt-Tiny"),
    ):
        split_values = split_metrics[model_key]
        split_text = " | ".join(
            f"{split}: acc={values['accuracy']:.4f}, F1={values['macro_f1']:.4f}, ECE={values['ece']:.4f}"
            for split, values in split_values.items()
        )
        print(f"{display_name}: {split_text}")
    if rai_metrics is None:
        print(f"dataset_rai holdout: unavailable (no labeled samples at {RAI_HOLDOUT_DIR})")
    else:
        print(
            f"dataset_rai holdout accuracy: ViT={rai_metrics['full_vit']['accuracy']:.4f} "
            f"| ConvNeXt={rai_metrics['convnext_tiny']['accuracy']:.4f} "
            f"| samples={len(rai_holdout_samples):,}"
        )
    print(
        "ONNX opset-17 parity: "
        f"ViT max_abs_diff={vit_onnx_info['max_abs_diff']:.3g} "
        f"| ConvNeXt max_abs_diff={convnext_onnx_info['max_abs_diff']:.3g}"
    )
    print(f"Saved pipeline report -> {report_path}")


if __name__ == "__main__":
    main()