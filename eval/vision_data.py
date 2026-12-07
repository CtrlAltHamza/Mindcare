"""Reproducible, non-destructive preparation of the local FER-2013 image splits."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from PIL import Image, UnidentifiedImageError


LABEL_MAP = {
    "angry": "anger",
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprise": "surprise",
}
LABELS = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")
SPLIT_PREFIXES = {
    "Training_": "train",
    "PublicTest_": "validation",
    "PrivateTest_": "test",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MANIFEST_FIELDS = (
    "id",
    "input",
    "label",
    "split",
    "source",
    "source_sha256",
    "input_is_face_crop",
    "width",
    "height",
    "size_bytes",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_images(root: Path) -> Tuple[List[Dict], Dict]:
    records: List[Dict] = []
    raw_counts = Counter()
    dimensions = Counter()
    corrupt_files = []
    roots = {
        "train": root / "train",
        "test": root / "test",
    }
    for folder in roots.values():
        if not folder.is_dir():
            raise FileNotFoundError(f"Required FER-2013 directory is missing: {folder}")

    for folder in roots.values():
        for class_dir in sorted(folder.iterdir()):
            if not class_dir.is_dir():
                continue
            label = LABEL_MAP.get(class_dir.name.strip().lower())
            image_paths = sorted(
                path for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if image_paths and label is None:
                raise ValueError(f"Unrecognized FER-2013 class directory: {class_dir}")
            for path in image_paths:
                prefix = next((name for name in SPLIT_PREFIXES if path.name.startswith(name)), None)
                if prefix is None:
                    raise ValueError(f"Cannot determine official split from filename: {path}")
                split = SPLIT_PREFIXES[prefix]
                if folder.name == "train" and split != "train":
                    raise ValueError(f"Non-training filename found under {folder}: {path.name}")
                if folder.name == "test" and split == "train":
                    raise ValueError(f"Training filename found under {folder}: {path.name}")
                raw_counts[(split, label)] += 1
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                        image.verify()
                except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as exc:
                    corrupt_files.append(
                        {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "reason": str(exc)}
                    )
                    continue
                dimensions[f"{width}x{height}"] += 1
                records.append({
                    "input": str(path.resolve()),
                    "label": label,
                    "split": split,
                    "source_sha256": _sha256(path),
                    "width": width,
                    "height": height,
                    "size_bytes": path.stat().st_size,
                })
    return records, {
        "raw_counts": raw_counts,
        "dimensions": dimensions,
        "corrupt_files": corrupt_files,
    }


def _remove_leakage_and_duplicates(records: Iterable[Dict]) -> Tuple[List[Dict], Dict]:
    by_digest = defaultdict(list)
    for record in records:
        by_digest[record["source_sha256"]].append(record)

    kept = []
    excluded = Counter()
    removed_duplicates = 0
    excluded_groups = []
    reason_counts = Counter()
    for digest, group in sorted(by_digest.items()):
        partitions = {record["split"] for record in group}
        labels = {record["label"] for record in group}
        reasons = []
        if len(labels) > 1:
            reasons.append("conflicting_labels")
        if len(partitions) > 1:
            reasons.append("cross_split_duplicate")
        if reasons:
            excluded["hash_groups"] += 1
            excluded["files"] += len(group)
            reason_counts.update(reasons)
            for record in group:
                excluded[f"{record['split']}:{record['label']}"] += 1
            excluded_groups.append({
                "sha256": digest,
                "reasons": reasons,
                "paths": [record["input"] for record in sorted(group, key=lambda item: item["input"])],
            })
            continue

        group.sort(key=lambda item: item["input"])
        kept.append(group[0])
        removed_duplicates += len(group) - 1

    kept.sort(key=lambda item: (item["split"], item["label"], item["input"]))
    if excluded["hash_groups"]:
        duplicate_details = {
            "excluded_hash_groups": excluded["hash_groups"],
            "excluded_files": excluded["files"],
            "excluded_by_split_and_label": {
                key: value for key, value in sorted(excluded.items())
                if key not in {"hash_groups", "files"}
            },
            "excluded_groups_by_reason": dict(sorted(reason_counts.items())),
            "excluded_groups": excluded_groups,
            "same_split_same_label_duplicate_files_removed": removed_duplicates,
        }
    else:
        duplicate_details = {
            "excluded_hash_groups": 0,
            "excluded_files": 0,
            "excluded_by_split_and_label": {},
            "excluded_groups_by_reason": {},
            "excluded_groups": [],
            "same_split_same_label_duplicate_files_removed": removed_duplicates,
        }
    return kept, duplicate_details


def _count_by_split(records: Iterable[Dict]) -> Dict[str, Dict[str, int]]:
    counts = Counter((record["split"], record["label"]) for record in records)
    return {
        split: {label: counts[(split, label)] for label in LABELS}
        for split in ("train", "validation", "test")
    }


def prepare_fer2013_manifest(dataset_root: Path, manifest_path: Path) -> Dict:
    """Verify local image files, remove split leakage, and write a canonical CSV manifest."""
    dataset_root = dataset_root.resolve()
    records, scan = _scan_images(dataset_root)
    cleaned, duplicate_report = _remove_leakage_and_duplicates(records)
    class_counts = _count_by_split(cleaned)
    missing_support = {
        split: [label for label, count in counts.items() if count == 0]
        for split, counts in class_counts.items()
        if any(count == 0 for count in counts.values())
    }
    if missing_support:
        raise ValueError(f"Clean FER-2013 splits must support every class: {missing_support}")
    if not cleaned:
        raise ValueError("No readable FER-2013 images remain after integrity and leakage checks.")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for index, record in enumerate(cleaned):
            writer.writerow({
                "id": f"{record['split']}_{record['label']}_{index:05d}",
                "input": record["input"],
                "label": record["label"],
                "split": record["split"],
                "source": "FER-2013-local",
                "source_sha256": record["source_sha256"],
                "input_is_face_crop": "true",
                "width": record["width"],
                "height": record["height"],
                "size_bytes": record["size_bytes"],
            })

    manifest_digest = _sha256(manifest_path)
    raw_counts = {
        split: {label: scan["raw_counts"][(split, label)] for label in LABELS}
        for split in ("train", "validation", "test")
    }
    return {
        "dataset_name": "FER-2013 local directory",
        "dataset_root": str(dataset_root),
        "provenance_note": (
            "The local folder name and Training_/PublicTest_/PrivateTest_ filename prefixes were used to "
            "identify source splits. External dataset provenance was not independently authenticated."
        ),
        "split_mapping": {
            "uploads/fer2013/train/*/Training_*.jpg": "train",
            "uploads/fer2013/test/*/PublicTest_*.jpg": "validation",
            "uploads/fer2013/test/*/PrivateTest_*.jpg": "test",
        },
        "raw_class_counts": raw_counts,
        "verified_class_counts": class_counts,
        "image_dimensions": dict(sorted(scan["dimensions"].items())),
        "corrupt_files": scan["corrupt_files"],
        "duplicate_and_leakage_audit": duplicate_report,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_digest,
        "manifest_rows": len(cleaned),
        "input_preprocessing": {
            "already_aligned_face_crops": True,
            "inference_size": [224, 224],
            "color_order": "RGB",
            "resize": "bilinear",
            "rescale": "1/255",
            "normalization_mean": [0.5, 0.5, 0.5],
            "normalization_std": [0.5, 0.5, 0.5],
        },
        "excluded_data": {
            "uploads/dataset_raw": (
                "Not mixed into FER-2013 splits: only four local labels are present and split/identity "
                "provenance is not established."
            ),
        },
    }


def write_json_report(path: Path, report: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
