"""
scripts/apply_web_patches.py — one-shot, idempotent patches for the React pages (N1, G6).

  python scripts/apply_web_patches.py --src web/src       (copy your pages into web/src/pages first)
1. Replace hard-coded http://127.0.0.1:5000/api with API_BASE from src/config.js (required for the Android app).
2. Replace privacy / model claims that are NOT true of this system with accurate wording (the panel will test them):
   "100% private / nothing stored or sent to external servers", "never stored", "SBERT + BiLSTM", "clinical intervention".
Writes <file>.bak once before changing a file.
"""
import argparse
import os
import re

COPY = {
    "100% Private": "Your privacy",
    "All analysis runs locally on your device. Nothing is stored or sent to external servers.":
        "Your messages are sent to the MindCare server for analysis, and chat replies may be written by an external AI service. "
        "Depending on how the server is configured, uploaded files may be kept for system evaluation only with your consent; "
        "you can ask for deletion at any time. MindCare supports screening and is not a medical diagnosis.",
    "Your data is fully encrypted and never stored, keeping your personal mental health journey private and secure.":
        "Your check-ins are processed on the MindCare server you connect to. You choose whether files may be kept for evaluation, "
        "and you can request deletion at any time.",
    "title: 'Total Privacy'": "title: 'Privacy & Consent'",
    "LIVE ANALYSIS · SBERT + BiLSTM Ensemble": "LIVE ANALYSIS · MindCare models",
    "The SBERT encoder generates sentence embeddings fed into the BiLSTM + Attention classifier.":
        "The text is cleaned, tokenised and scored by the MindCare language model (Urdu words are handled safely).",
    "Each level maps to a specific clinical intervention, from self-help resources to immediate crisis support.":
        "Each level suggests a screening-support next step, from self-help resources to crisis support. It is not a diagnosis.",
    "From raw text to clinical recommendation in under two seconds.": "From raw text to supportive guidance in seconds.",
}
_LAST_IMPORT = re.compile(r"^(import\b.*|\}\s*from\s*['\"][^'\"]+['\"]);?\s*$", re.M)


def rel_import(file_path: str, src_root: str) -> str:
    rel = os.path.relpath(os.path.join(src_root, "config"), os.path.dirname(file_path)).replace(os.sep, "/")
    return f"import {{ API_BASE }} from '{rel if rel.startswith('.') else './' + rel}';"


def patch_text(text: str, imp: str) -> str:
    for old, new in COPY.items():
        text = text.replace(old, new)
    if imp in text:
        return text
    text, n1 = re.subn(r"^const API_BASE\s*=\s*['\"]http://127\.0\.0\.1:5000/api['\"];?[ \t]*$", imp, text, flags=re.M)
    text, n2 = re.subn(r"(['\"])http://127\.0\.0\.1:5000/api(/[^'\"]*)\1", lambda m: "`${API_BASE}" + m.group(2) + "`", text)
    if n2 and not n1:
        last = None
        for last in _LAST_IMPORT.finditer(text):
            pass
        pos = last.end() if last else 0
        text = text[:pos] + ("\n" if last else "") + imp + text[pos:]
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="web/src")
    a = ap.parse_args(argv)
    changed = 0
    for dp, _d, files in os.walk(a.src):
        for fn in files:
            if not fn.endswith((".js", ".jsx")) or fn == "config.js":
                continue
            p = os.path.join(dp, fn)
            old = open(p, encoding="utf-8").read()
            new = patch_text(old, rel_import(p, a.src))
            if new != old:
                if not os.path.exists(p + ".bak"):
                    open(p + ".bak", "w", encoding="utf-8").write(old)
                open(p, "w", encoding="utf-8").write(new)
                changed += 1
                print("patched", p)
    print(f"{changed} file(s) patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
