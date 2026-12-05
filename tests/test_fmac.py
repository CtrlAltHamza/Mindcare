import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(r"E:\mindcare")
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MINDCARE_FACE_MODEL_PATH", str(REPO_ROOT / "models" / "face"))

from backend.modules.image_emotion import predictor  # noqa: E402
from backend.modules.image_emotion.model import model_status  # noqa: E402

FAMFAC_DIR = Path(
    r"E:\mindcare\uploads\OSF\FAMFAC - Database of Famous Faces\Stimuli - FAMFAC"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

FIELDNAMES = [
    "file",
    "path",
    "width",
    "height",
    "min_side",
    "emotion",
    "confidence",
    "confidence_margin",
    "ambiguous",
    "occluded_regions",
    "top_region",
    "top_region_score",
    "conflicting_count",
    "summary",
    "reliability_notes",
    "error",
]


def imread_unicode(img_path: Path):
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def run_single_image(img_path: Path) -> dict:
    bgr = imread_unicode(img_path)
    if bgr is None:
        return {
            "file": img_path.name,
            "path": str(img_path),
            "width": None,
            "height": None,
            "min_side": None,
            "emotion": None,
            "confidence": None,
            "confidence_margin": None,
            "ambiguous": None,
            "occluded_regions": "[]",
            "top_region": None,
            "top_region_score": None,
            "conflicting_count": 0,
            "summary": "",
            "reliability_notes": "[]",
            "error": "imread_unicode returned None (check file integrity/path)",
        }

    h, w = bgr.shape[:2]

    if hasattr(predictor, "predict_frame"):
        res = predictor.predict_frame(bgr)
    elif hasattr(predictor, "_predict_from_bgr"):
        res = predictor._predict_from_bgr(bgr)
    elif hasattr(predictor, "predict_image"):
        res = predictor.predict_image(str(img_path))
    else:
        raise RuntimeError("No supported prediction entry point found in predictor.py")

    explanation = res.get("explanation") or {}
    au_data = res.get("au") or {}
    regions = explanation.get("primary_regions") or []
    top_region = regions[0] if regions else {}
    conflicting = explanation.get("conflicting_features") or []

    return {
        "file": img_path.name,
        "path": str(img_path),
        "width": w,
        "height": h,
        "min_side": min(w, h),
        "emotion": res.get("emotion") or res.get("dominant_emotion"),
        "confidence": round(float(res.get("confidence") or 0.0), 4) if res.get("confidence") is not None else None,
        "confidence_margin": explanation.get("confidence_margin"),
        "ambiguous": bool(explanation.get("ambiguous", False)),
        "occluded_regions": json.dumps(au_data.get("occluded_regions", [])),
        "top_region": top_region.get("region"),
        "top_region_score": top_region.get("score"),
        "conflicting_count": len(conflicting),
        "summary": explanation.get("summary", ""),
        "reliability_notes": json.dumps(explanation.get("reliability_notes", [])),
        "error": res.get("reason") or res.get("error") or "",
    }


def main(limit: int | None = None, out_dir: Path = REPO_ROOT / "test_outputs" / "famfac") -> None:
    if not FAMFAC_DIR.exists():
        raise FileNotFoundError(f"FAMFAC directory not found: {FAMFAC_DIR}")

    image_files = sorted(
        p for p in FAMFAC_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if limit is not None:
        image_files = image_files[:limit]

    print(f"Found {len(image_files)} images in: {FAMFAC_DIR}")
    print("Model status:", model_status())

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    emotion_counts: Counter[str] = Counter()
    ambiguous_count = 0
    occluded_count = 0
    conflict_flagged_count = 0
    error_count = 0

    for idx, img_path in enumerate(image_files, start=1):
        row = run_single_image(img_path)
        rows.append(row)

        if row.get("error") and not row.get("emotion"):
            error_count += 1
        emo = row.get("emotion") or "None/Floor"
        emotion_counts[emo] += 1
        if row.get("ambiguous"):
            ambiguous_count += 1
        if row.get("occluded_regions") not in ("", "[]", "null"):
            occluded_count += 1
        if (row.get("conflicting_count") or 0) > 0:
            conflict_flagged_count += 1

        print(
            f"[{idx}/{len(image_files)}] {row['file']} ({row.get('width')}x{row.get('height')}) "
            f"-> {emo} (conf={row.get('confidence')}, margin={row.get('confidence_margin')}, "
            f"amb={row.get('ambiguous')}, conflicts={row.get('conflicting_count')})"
        )

    csv_path = out_dir / "famfac_results.csv"
    jsonl_path = out_dir / "famfac_results.jsonl"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== FAMFAC SUMMARY ===")
    print(f"Total processed      : {len(rows)}")
    print(f"Errors               : {error_count}")
    print(f"Ambiguous count      : {ambiguous_count}")
    print(f"With AU conflicts    : {conflict_flagged_count}")
    print(f"Occlusion flags      : {occluded_count}")
    print("Emotion counts       :", dict(emotion_counts))
    print(f"Saved CSV            : {csv_path}")
    print(f"Saved JSONL          : {jsonl_path}")


if __name__ == "__main__":
    max_items = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit=max_items)