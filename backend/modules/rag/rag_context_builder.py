"""Deduplicated, token-budgeted context formatting with explicit citations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

_TOKEN_RE = re.compile(r"\S+")
_WORD_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text or "")


def _similarity(left: str, right: str) -> float:
    a = set(_WORD_RE.findall(left.lower()))
    b = set(_WORD_RE.findall(right.lower()))
    return len(a & b) / max(len(a | b), 1)


def _citation(chunk: Dict, source_number: int) -> str:
    fields = [str(chunk.get("source") or chunk.get("document_name") or "unknown source")]
    if chunk.get("section"):
        fields.append(f"Section: {chunk['section']}")
    if chunk.get("page") is not None:
        fields.append(f"Page: {chunk['page']}")
    return f"[Source {source_number}: {'; '.join(fields)}]"


def build_context(
    chunks: Iterable[Dict],
    token_budget: int,
    near_duplicate_threshold: float = 0.9,
    tokenizer: Optional[Callable[[str], List[str]]] = None,
) -> Dict:
    if token_budget < 1:
        raise ValueError("token_budget must be at least 1.")
    if not 0 <= near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be between 0 and 1.")
    count_tokens = tokenizer or _tokens
    selected = []
    seen_text = []
    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        if not text or any(_similarity(text, prior) >= near_duplicate_threshold for prior in seen_text):
            continue
        seen_text.append(text)
        selected.append(dict(chunk, text=text))

    rendered = []
    sources = []
    used = 0
    for chunk in selected:
        citation = _citation(chunk, len(sources) + 1)
        prefix = citation + "\n"
        body = chunk["text"]
        if chunk.get("chunk_type", "").startswith("table"):
            body = "Table facts:\n" + body
        remaining = token_budget - used
        prefix_tokens = len(count_tokens(prefix))
        if remaining <= prefix_tokens:
            break
        body_tokens = count_tokens(body)
        available = remaining - prefix_tokens
        if len(body_tokens) > available:
            body_tokens = body_tokens[:available]
            body = " ".join(body_tokens)
        block = prefix + body
        rendered.append(block)
        source = {
            "source": chunk.get("source") or chunk.get("document_name") or "unknown source",
            "section": chunk.get("section"),
            "page": chunk.get("page"),
            "chunk_id": chunk.get("chunk_id"),
            "citation": citation,
        }
        sources.append(source)
        used += prefix_tokens + len(body_tokens)
        if used >= token_budget:
            break

    return {
        "context": "\n\n".join(rendered),
        "sources": sources,
        "token_count": used,
        "token_budget": token_budget,
        "included_chunks": len(rendered),
    }


def write_context(payload: Dict, output_path: str | Path) -> None:
    Path(output_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Chunk JSONL file")
    parser.add_argument("--output", required=True, help="Context JSON output")
    parser.add_argument("--token-budget", type=int, required=True)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.9)
    args = parser.parse_args(argv)
    chunks = []
    with open(args.input, "r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                chunks.append(json.loads(line))
    payload = build_context(chunks, args.token_budget, args.near_duplicate_threshold)
    write_context(payload, args.output)
    print(json.dumps({key: value for key, value in payload.items() if key != "context"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
