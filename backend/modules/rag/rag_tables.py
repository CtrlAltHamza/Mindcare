"""Table extraction and serialization helpers for CSV, HTML, Markdown, and DOCX."""

from __future__ import annotations

import argparse
import csv
import html.parser
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def table_from_rows(rows: Iterable[Iterable[object]]) -> Dict:
    values = [[str(value).strip() for value in row] for row in rows]
    values = [row for row in values if any(cell for cell in row)]
    if not values:
        return {"headers": [], "rows": []}
    width = max(map(len, values))
    normalized = [row + [""] * (width - len(row)) for row in values]
    headers = normalized[0]
    return {"headers": headers, "rows": normalized[1:]}


class _HTMLTableParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.current = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table":
            self.current = []
        elif self.current is not None and tag == "tr":
            self.row = []
        elif self.current is not None and tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data.strip())

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append(" ".join(part for part in self.cell if part))
            self.cell = None
        elif tag == "tr" and self.current is not None and self.row is not None:
            self.current.append(self.row)
            self.row = None
        elif tag == "table" and self.current is not None:
            if self.current:
                self.tables.append(table_from_rows(self.current))
            self.current = None


def extract_tables_from_html(text: str) -> List[Dict]:
    parser = _HTMLTableParser()
    parser.feed(text)
    parser.close()
    return parser.tables


def extract_tables_from_markdown(text: str) -> List[Dict]:
    lines = text.splitlines()
    tables = []
    index = 0
    while index + 1 < len(lines):
        if "|" not in lines[index] or not re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[index + 1]):
            index += 1
            continue
        rows = [[cell.strip() for cell in lines[index].strip().strip("|").split("|")]]
        index += 2
        while index < len(lines) and "|" in lines[index]:
            rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
            index += 1
        table = table_from_rows(rows)
        if table["headers"]:
            tables.append(table)
    return tables


def extract_tables(path: str | Path) -> List[Dict]:
    source = Path(path)
    ext = source.suffix.lower()
    if ext == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            return [table_from_rows(csv.reader(stream))]
    if ext in {".html", ".htm"}:
        return extract_tables_from_html(source.read_text(encoding="utf-8", errors="replace"))
    if ext in {".md", ".markdown"}:
        return extract_tables_from_markdown(source.read_text(encoding="utf-8", errors="replace"))
    if ext == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX table extraction requires the optional 'python-docx' package.") from exc
        document = Document(str(source))
        return [table_from_rows([[cell.text for cell in row.cells] for row in table.rows])
                for table in document.tables]
    raise ValueError(f"Unsupported table format: {ext or '(no extension)'}")


def serialize_table(table: Dict, include_row_prose: bool = False) -> str:
    headers = list(table.get("headers") or [])
    rows = list(table.get("rows") or [])
    if not headers:
        return ""
    lines = [" | ".join(headers)]
    lines.append(" | ".join("---" for _ in headers))
    for row in rows:
        normalized = list(row) + [""] * max(0, len(headers) - len(row))
        lines.append(" | ".join(normalized[:len(headers)]))
    if include_row_prose:
        for row in rows:
            pairs = [f"{header}: {value}" for header, value in zip(headers, row) if value]
            if pairs:
                lines.append("Row: " + "; ".join(pairs) + ".")
    return "\n".join(lines)


def table_records(table: Dict, source: str, include_row_prose: bool = False) -> List[Dict]:
    records = [{
        "source": source,
        "section": table.get("section"),
        "page": table.get("page"),
        "chunk_type": "table",
        "text": serialize_table(table),
    }]
    if include_row_prose:
        headers = table.get("headers") or []
        for row in table.get("rows") or []:
            pairs = [f"{header}: {value}" for header, value in zip(headers, row) if value]
            if pairs:
                records.append({
                    "source": source,
                    "section": table.get("section"),
                    "page": table.get("page"),
                    "chunk_type": "table_row",
                    "text": "Table row — " + "; ".join(pairs) + ".",
                })
    return records


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV, HTML, Markdown, or DOCX file")
    parser.add_argument("--output", help="Optional JSON output path")
    parser.add_argument("--row-prose", action="store_true", help="Emit self-contained row descriptions")
    args = parser.parse_args(argv)
    output = []
    for table in extract_tables(args.input):
        output.extend(table_records(table, str(Path(args.input).resolve()), args.row_prose))
    payload = {"tables": output}
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
