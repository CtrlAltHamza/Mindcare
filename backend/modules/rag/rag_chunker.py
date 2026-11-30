"""Structure-aware chunking for ingestion JSONL records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

_TOKEN_RE = re.compile(r"\S+")


def _token_pieces(text: str) -> List[str]:
    return _TOKEN_RE.findall(text or "")


def chunk_records(
    records: Iterable[Dict],
    min_tokens: int = 80,
    max_tokens: int = 400,
    overlap_tokens: int = 40,
) -> Iterator[Dict]:
    """Pack paragraphs within the requested token range where document length permits."""
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("Require 1 <= min_tokens <= max_tokens.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be non-negative and smaller than max_tokens.")

    serial = 0
    for record in records:
        text = str(record.get("text", "")).strip()
        if not text:
            continue
        source = str(record.get("source", ""))
        section = record.get("section")
        page = record.get("page")
        chunk_type = record.get("chunk_type", "prose")
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        all_tokens = []
        paragraph_ends = []
        for paragraph in paragraphs:
            all_tokens.extend(_token_pieces(paragraph))
            paragraph_ends.append(len(all_tokens))
        if not all_tokens:
            continue

        ranges = []
        start = 0
        while start < len(all_tokens):
            limit = min(start + max_tokens, len(all_tokens))
            choices = [
                boundary for boundary in paragraph_ends
                if start + min_tokens <= boundary <= limit
            ]
            end = max(choices) if choices and limit < len(all_tokens) else limit
            ranges.append((start, end))
            if end == len(all_tokens):
                break
            start = end - overlap_tokens

        if len(ranges) > 1:
            last_start, last_end = ranges[-1]
            deficit = min_tokens - (last_end - last_start)
            previous_start, previous_end = ranges[-2]
            if deficit > 0 and previous_end - deficit - previous_start >= min_tokens:
                previous_end -= deficit
                ranges[-2] = (previous_start, previous_end)
                ranges[-1] = (previous_end - overlap_tokens, last_end)

        chunks = []
        for start, end in ranges:
            body = " ".join(all_tokens[start:end]).strip()
            identity = "\0".join((source, str(section or ""), str(page or ""), str(serial), body))
            chunk = {
                **{k: v for k, v in record.items() if k not in {"text", "record_type"}},
                "source": source,
                "section": section,
                "page": page,
                "chunk_type": chunk_type,
                "chunk_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                "text": body,
                "token_count": end - start,
            }
            serial += 1
            chunks.append(chunk)
        yield from chunks


def read_jsonl(path: str | Path) -> Iterator[Dict]:
    with open(path, "r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"JSONL record {line_number} is not an object.")
                yield record


def write_jsonl(records: Iterable[Dict], path: str | Path) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Ingestion JSONL file")
    parser.add_argument("--output", required=True, help="Chunk JSONL destination")
    parser.add_argument("--min-tokens", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--overlap-tokens", type=int, default=40)
    args = parser.parse_args(argv)
    count = write_jsonl(
        chunk_records(read_jsonl(args.input), args.min_tokens, args.max_tokens, args.overlap_tokens),
        args.output,
    )
    print(json.dumps({"status": "chunked", "chunks": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
