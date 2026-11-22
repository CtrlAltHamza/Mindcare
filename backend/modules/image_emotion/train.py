"""
Linear probing for trpakov/vit-face-expression on RTX 3060 6GB.
Freeze the ViT backbone, train only the classification head.
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# ── 1. Config ──────────────────────────────────────────────────────────
MODEL_ID = "trpakov/vit-face-expression"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16          # 6GB VRAM is plenty for linear probing
EPOCHS = 10
LR = 1e-3                # head only, so lr can be larger
DATA_ROOT = Path("./uploads/my_face_data")  # your labeled data, organized by emotion folders

# Expected layout:
# DATA_ROOT/
#   happy/*.jpg
#   sad/*.jpg
#   neutral/*.jpg
#   anger/*.jpg
#   ...

print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── 2. Load pretrained model + processor ───────────────────────────────
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(DEVICE)

# Freeze the backbone
for param in model.vit.parameters():
    param.requires_grad = False

# The classifier head is model.classifier; it stays trainable
print(f"Head: {model.classifier}")

# ── 3. Build dataset from folder structure ─────────────────────────────
class FolderDataset(Dataset):
    def __init__(self, root, processor):
        self.samples = []
        self.processor = processor
        for cls_dir in sorted(Path(root).iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name.lower()
            for img_path in cls_dir.glob("*.jpg"):
                self.samples.append((img_path, label))
            for img_path in cls_dir.glob("*.png"):
                self.samples.append((img_path, label))

        self.labels = sorted(set(l for _, l in self.samples))
        self.label2id = {l: i for i, l in enumerate(self.labels)}
        print(f"Classes: {self.label2id}")
        print(f"Samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        px = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return px, self.label2id[label]

# Simple train/val split (80/20)
full_ds = FolderDataset(DATA_ROOT, processor)
n_val = max(1, int(len(full_ds) * 0.2))
n_train = len(full_ds) - n_val
train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val])

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ── 4. Replace classification head to match your label count ────────────
num_classes = len(full_ds.labels)
model.classifier = nn.Linear(model.config.hidden_size, num_classes).to(DEVICE)

# ── 5. Train only the head ─────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

best_f1 = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    model.vit.eval()  # keep backbone frozen even in train mode

    total_loss = 0.0
    for px, y in train_dl:
        px, y = px.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(pixel_values=px)
        loss = criterion(outputs.logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for px, y in val_dl:
            px = px.to(DEVICE)
            preds = model(pixel_values=px).logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    print(f"Epoch {epoch:2d} | loss={total_loss/len(train_dl):.4f} | val_acc={acc:.4f} | val_f1={f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.classifier.state_dict(), "./best_head.pt")
        print(f"  -> New best (f1={best_f1:.4f})")

print(f"\nDone. Best val_f1={best_f1:.4f}")
print("Head saved to ./best_head.pt")