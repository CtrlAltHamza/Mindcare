"""Build a conservative, non-destructive registry of verified unused artifacts."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts"


def candidate_files():
    candidates = []

    def add(path, category, reason):
        if path.is_file():
            candidates.append((path, category, reason))

    archived = ROOT / "_archive"
    if archived.exists():
        for path in archived.rglob("*"):
            add(path, "legacy_duplicate", "Located under the repository's explicitly archived tree; retained for historical reference.")

    old_models = ROOT / "models" / "old_model_output"
    if old_models.exists():
        for path in old_models.rglob("*"):
            add(path, "legacy_duplicate", "Superseded output snapshot; the active model artifacts and reports are retained in the current model/evaluation folders.")

    blocked_face_model = ROOT / "models" / "face_finetuned"
    if blocked_face_model.exists():
        for path in blocked_face_model.rglob("*"):
            add(
                path,
                "blocked_modality",
                "Retained four-class face checkpoint/training artifact; its output contract omits disgust, fear, and sad and the seven-class runtime resolver rejects it.",
            )

    vision_candidates = ROOT / "artifacts" / "candidates"
    if vision_candidates.exists():
        for run_dir in sorted(vision_candidates.glob("vision_fer2013_*")):
            if not run_dir.is_dir():
                continue
            training_report_path = run_dir / "training_report.json"
            if training_report_path.is_file():
                training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
                checks = training_report.get("promotion_checks", {})
                if checks.get("promoted"):
                    continue
                test_metrics = training_report.get("test_calibrated", {})
                failures = []
                accuracy = test_metrics.get("accuracy_strict", 0.0)
                macro_f1 = test_metrics.get("macro_f1_strict", 0.0)
                target_accuracy = checks.get("target_accuracy", 0.75)
                target_macro_f1 = checks.get("target_macro_f1", 0.65)
                if accuracy < target_accuracy:
                    failures.append(f"accuracy {accuracy:.4f} < {target_accuracy:.2f}")
                if macro_f1 < target_macro_f1:
                    failures.append(f"Macro-F1 {macro_f1:.4f} < {target_macro_f1:.2f}")
                if not checks.get("calibration_ece_improved", False):
                    failures.append("calibration did not improve held-out ECE")
                if not failures:
                    failures.append("the full validation/promotion gate did not pass")
                reason = (
                    "Retained vision candidate not loaded by production inference: "
                    + "; ".join(failures)
                    + "."
                )
            else:
                reason = (
                    "Retained incomplete or aborted vision candidate; no validated "
                    "training report or production promotion is present."
                )
            for path in run_dir.rglob("*"):
                add(path, "blocked_modality", reason)

    add(
        ROOT / "models" / "audio" / "urdu_ser" / "checkpoint_last.pt",
        "blocked_modality",
        "Unvalidated last-epoch checkpoint. It is not the selected checkpoint and has no verified runtime/evaluation contract.",
    )
    add(
        ROOT / "mindcare_unmapped_pt_outputs" / "disorder_unmapped_best.pt",
        "blocked_modality",
        "Class-ID/label mapping is explicitly marked unmapped; unsafe to treat as a validated inference checkpoint.",
    )
    add(
        ROOT / "mindcare_unmapped_pt_outputs" / "disorder_unmapped_best.onnx",
        "blocked_modality",
        "ONNX export inherits an explicitly unmapped class-ID contract; excluded from unified runtime models.",
    )
    add(
        ROOT / "_tmp_fixb.py",
        "unused_script",
        "Scratch repair helper with no production import or invocation references.",
    )
    add(
        ROOT / "audio_lanzhou_2015.zip",
        "blocked_modality",
        "Large audio archive lacks a verified dataset manifest/split and is not used by current evaluation runs.",
    )
    add(
        ROOT / "audio_lanzhou_2015.zip.aria2",
        "blocked_modality",
        "Download-resume sidecar indicates an incomplete or unverified archive; no training/evaluation use is established.",
    )

    unique = {}
    for path, category, reason in candidates:
        relative = path.relative_to(ROOT).as_posix()
        unique[relative] = {
            "path": relative,
            "size_bytes": path.stat().st_size,
            "category": category,
            "reason": reason,
        }
    return sorted(unique.values(), key=lambda item: item["path"].casefold())


def main():
    items = candidate_files()
    OUTPUT.mkdir(exist_ok=True)
    data = {
        "generated_by": "scripts/build_unused_manifest.py",
        "policy": "Conservative inventory; files are recorded, never deleted or moved.",
        "scope_note": (
            "Includes repository-archived trees, clearly superseded model snapshots, "
            "unmapped, incomplete-label, or unvalidated model artifacts, and the identified "
            "incomplete audio download. Other exploratory files are not called unused without evidence."
        ),
        "files": items,
    }
    (OUTPUT / "unused_manifest.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Unused, archived, and blocked file registry",
        "",
        "Generated by `scripts/build_unused_manifest.py`. This is a conservative,",
        "non-destructive inventory: no registered file was deleted or moved.",
        "Only archived trees, superseded snapshots, clearly blocked model files,",
        "and the unverified audio download are marked; uncertain repository files",
        "are intentionally not asserted to be unused.",
        "",
        "| Path | Size (bytes) | Category | Reason |",
        "| --- | ---: | --- | --- |",
    ]
    for item in items:
        reason = item["reason"].replace("|", "\\|")
        lines.append(
            f"| `{item['path']}` | {item['size_bytes']} | "
            f"`{item['category']}` | {reason} |"
        )
    (OUTPUT / "UNUSED_FILES_MANIFEST.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Registered {len(items)} files.")


if __name__ == "__main__":
    main()
