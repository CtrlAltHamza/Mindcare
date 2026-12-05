"""Streaming document ingestion to structured JSONL records."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import html.parser
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional


SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def sha256_file(path: os.PathLike | str, block_size: int = 1024 * 1024) -> str:
    """Hash a file in bounded memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain_text_records(path: Path, batch_size: int) -> Iterator[Dict]:
    try:
        stream = path.open("r", encoding="utf-8-sig", errors="replace")
    except OSError:
        raise
    with stream:
        section = None
        paragraphs = []

        def emit():
            if paragraphs:
                text = "\n\n".join(paragraphs).strip()
                paragraphs.clear()
                if text:
                    return {"text": text, "section": section, "page": None}
            return None

        for line in stream:
            heading = _HEADING_RE.match(line) if path.suffix.lower() == ".md" else None
            if heading:
                record = emit()
                if record:
                    yield record
                section = heading.group(1).strip()
                continue
            if line.strip():
                paragraphs.append(line.strip())
                if len(paragraphs) >= batch_size:
                    record = emit()
                    if record:
                        yield record
            else:
                record = emit()
                if record:
                    yield record
        record = emit()
        if record:
            yield record


class _HTMLTextParser(html.parser.HTMLParser):
    _BLOCK_TAGS = {"p", "li", "tr", "div"}
    _HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.section = None
        self._tag = None
        self._parts = []
        self.ready = deque()

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self._BLOCK_TAGS | self._HEADING_TAGS:
            self._tag = tag
            self._parts = []

    def handle_data(self, data):
        if self._tag and data.strip():
            self._parts.append(data.strip())

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag != self._tag:
            return
        text = " ".join(self._parts).strip()
        if tag in self._HEADING_TAGS:
            self.section = text or self.section
        elif text:
            self.ready.append({"text": text, "section": self.section, "page": None})
        self._tag = None
        self._parts = []


def _html_records(path: Path) -> Iterator[Dict]:
    parser = _HTMLTextParser()
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        while True:
            block = stream.read(64 * 1024)
            if not block:
                break
            parser.feed(block)
            while parser.ready:
                yield parser.ready.popleft()
    parser.close()
    while parser.ready:
        yield parser.ready.popleft()


def _pdf_records(path: Path) -> Iterator[Dict]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF ingestion requires the optional 'pypdf' package.") from exc
    reader = PdfReader(str(path), strict=False)
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            yield {"text": text, "section": None, "page": page_number}


def _docx_records(path: Path, batch_size: int) -> Iterator[Dict]:
    word_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    section = None
    paragraphs = []
    stack = []
    with zipfile.ZipFile(path) as package, package.open("word/document.xml") as document_xml:
        for event, element in ET.iterparse(document_xml, events=("start", "end")):
            if event == "start":
                stack.append(element)
                continue
            if element.tag == word_ns + "p":
                text = "".join(node.text or "" for node in element.iter(word_ns + "t")).strip()
                style = next(
                    (node.get(word_ns + "val", "") for node in element.iter(word_ns + "pStyle")),
                    "",
                )
                if text and style.lower().startswith("heading"):
                    if paragraphs:
                        yield {"text": "\n\n".join(paragraphs), "section": section, "page": None}
                        paragraphs.clear()
                    section = text
                elif text:
                    paragraphs.append(text)
                    if len(paragraphs) >= batch_size:
                        yield {"text": "\n\n".join(paragraphs), "section": section, "page": None}
                        paragraphs.clear()
            if element.tag in {
                word_ns + "p", word_ns + "tc", word_ns + "tr", word_ns + "tbl"
            }:
                if len(stack) > 1:
                    stack[-2].remove(element)
                element.clear()
            stack.pop()
    if paragraphs:
        yield {"text": "\n\n".join(paragraphs), "section": section, "page": None}


def iter_document_records(path: os.PathLike | str, batch_size: int = 64) -> Iterator[Dict]:
    """Yield section/page records without loading ordinary text documents at once."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    source = Path(path)
    extension = source.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document format: {extension or '(no extension)'}")
    if extension in {".txt", ".md"}:
        yield from _plain_text_records(source, batch_size)
    elif extension in {".html", ".htm"}:
        yield from _html_records(source)
    elif extension == ".pdf":
        yield from _pdf_records(source)
    else:
        yield from _docx_records(source, batch_size)


def _load_manifest(path: Path) -> Dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid ingestion manifest: {path}")
    return value


def _write_jsonl(stream, record: Dict):
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def ingest_file(
    path: os.PathLike | str,
    output_path: os.PathLike | str,
    manifest_path: Optional[os.PathLike | str] = None,
    batch_size: int = 64,
    reindex: bool = False,
) -> Dict:
    """Index or skip a source file by content hash, replacing its prior JSONL rows."""
    source = Path(path).resolve()
    output = Path(output_path).resolve()
    manifest = Path(manifest_path).resolve() if manifest_path else Path(str(output) + ".manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(source)
    entries = _load_manifest(manifest)
    key = str(source)
    if not reindex and entries.get(key, {}).get("sha256") == digest and output.exists():
        return {"status": "skipped", "source": key, "sha256": digest, "records": 0}

    fd, temp_name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=str(output.parent))
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as staged:
            if output.exists():
                with output.open("r", encoding="utf-8") as existing:
                    for line in existing:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if record.get("source") != key:
                            staged.write(line if line.endswith("\n") else line + "\n")
            for record in iter_document_records(source, batch_size=batch_size):
                _write_jsonl(staged, {
                    "record_type": "section",
                    "source": key,
                    "sha256": digest,
                    **record,
                })
                count += 1
        os.replace(temp_name, output)
    except Exception:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise

    entries[key] = {"sha256": digest, "records": count, "size_bytes": source.stat().st_size}
    fd, manifest_temp = tempfile.mkstemp(prefix=manifest.name + ".", suffix=".tmp", dir=str(manifest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(entries, stream, ensure_ascii=False, indent=2)
        os.replace(manifest_temp, manifest)
    except Exception:
        if os.path.exists(manifest_temp):
            os.unlink(manifest_temp)
        raise
    return {"status": "indexed", "source": key, "sha256": digest, "records": count}


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Source document(s)")
    parser.add_argument("--output", required=True, help="Structured JSONL destination")
    parser.add_argument("--manifest", help="Incremental hash manifest path")
    parser.add_argument("--batch-size", type=int, default=64, help="Paragraphs per emitted record")
    parser.add_argument("--reindex", action="store_true", help="Re-extract even when the hash is unchanged")
    args = parser.parse_args(argv)
    for path in args.paths:
        result = ingest_file(path, args.output, args.manifest, args.batch_size, args.reindex)
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
