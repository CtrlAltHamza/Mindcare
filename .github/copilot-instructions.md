# MindCare Strict Implementation Guardrails
- Target hardware is an NVIDIA RTX 6GB GPU. Keep peak VRAM under 4GB and run lightweight feature extractors on CPU.
- Do not install new pip packages or change versions in requirements.txt.
- Preserve all existing function signatures, CLI arguments, and JSON response keys for backward compatibility.
- Frame all outputs as descriptive clinical behavioral indicators, never as medical diagnoses.
- Write clean, minimal diffs without refactoring unrelated functions.
