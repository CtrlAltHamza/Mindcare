"""Fetch and prepare open-access biomedical studies for the MindCare RAG corpus."""

from __future__ import annotations

import argparse
import hashlib
import html
from html.parser import HTMLParser
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import zlib
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import urllib.robotparser
import xml.etree.ElementTree as ET


EUROPE_PMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_EUTILS_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_KEYWORDS = (
    "mental health screening",
    "major depressive disorder",
    "generalized anxiety disorder",
    "psychological distress assessment",
    "multimodal emotion recognition mental health",
)
DEFAULT_USER_AGENT = "MindCareBiomedicalRAG/1.0 (open-access research corpus; contact: maintainer)"
_LOGGER = logging.getLogger(__name__)
_MOJIBAKE_RE = re.compile(r"[ÂÃâðï][\u0080-\u00ff\u20ac\u2122\u0152\u0153\u201a-\u203a]+")
_ZERO_WIDTH = {"\ufeff", "\u200b", "\u200c", "\u200d", "\u00ad"}
_ALLOWED_EXACT_DOMAINS = {
    "ebi.ac.uk",
    "europepmc.org",
    "nih.gov",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "who.int",
    "apa.org",
}


def clean_text(text: object) -> str:
    """Normalize biomedical text while retaining meaningful punctuation and statistics."""
    value = html.unescape(unicodedata.normalize("NFKC", str(text or "")))
    value = unicodedata.normalize("NFKC", value)

    def repair(match: re.Match[str]) -> str:
        try:
            return match.group(0).encode("cp1252").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return match.group(0)

    value = _MOJIBAKE_RE.sub(repair, value)
    value = value.replace("\ufffd", "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(
        char
        for char in value
        if char not in _ZERO_WIDTH
        and (char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"})
    )
    value = re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[^\W\d_])", "", value, flags=re.UNICODE)
    value = re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=\d)", "-", value, flags=re.UNICODE)
    value = re.sub(r"[^\S\n]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def decode_utf8(data: bytes, charset: str | None = None) -> str:
    """Decode response bytes explicitly, then expose normalized Unicode text."""
    detected = charset
    if not detected:
        for marker, name in (
            (b"\x00\x00\xfe\xff", "utf-32"),
            (b"\xff\xfe\x00\x00", "utf-32"),
            (b"\xfe\xff", "utf-16"),
            (b"\xff\xfe", "utf-16"),
            (b"\xef\xbb\xbf", "utf-8-sig"),
        ):
            if data.startswith(marker):
                detected = name
                break
    if not detected:
        declaration = re.match(
            rb"\s*<\?xml[^>]*encoding=['\"]([A-Za-z0-9._-]+)['\"]",
            data[:256],
            flags=re.IGNORECASE,
        )
        if declaration:
            detected = declaration.group(1).decode("ascii", errors="strict")
    encoding = (detected or "utf-8").strip().lower()
    if encoding in {"utf8", "utf-8-sig"}:
        encoding = "utf-8-sig"
    try:
        return data.decode(encoding, errors="strict")
    except LookupError as exc:
        raise ValueError(f"Unsupported response character encoding: {encoding}") from exc


def is_credible_url(url: str) -> bool:
    """Return whether a URL belongs to an approved research or institutional domain."""
    try:
        parts = urlsplit(url)
        hostname = (parts.hostname or "").rstrip(".").lower()
        port = parts.port
    except ValueError:
        return False
    if (
        parts.scheme.lower() != "https"
        or port not in {None, 443}
        or not hostname
        or parts.username
        or parts.password
    ):
        return False
    if hostname in _ALLOWED_EXACT_DOMAINS:
        return True
    if hostname.endswith((".gov", ".edu", ".ac.uk")):
        return True
    return any(hostname.endswith("." + domain) for domain in _ALLOWED_EXACT_DOMAINS)


def _require_credible_url(url: str) -> None:
    if not is_credible_url(url):
        raise ValueError(f"Refusing to fetch a non-credible or insecure URL: {url}")


class _CredibleRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        _require_credible_url(new_url)
        return super().redirect_request(request, response, code, message, headers, new_url)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _text(node: ET.Element | None) -> str:
    return clean_text(" ".join(node.itertext())) if node is not None else ""


def _first_descendant(node: ET.Element, name: str) -> ET.Element | None:
    return next((item for item in node.iter() if _local_name(item.tag) == name), None)


def _direct_child(node: ET.Element, name: str) -> ET.Element | None:
    return next((child for child in list(node) if _local_name(child.tag) == name), None)


def _direct_text(node: ET.Element, excluded: set[str] | None = None) -> str:
    excluded = excluded or set()
    parts: list[str] = []

    def walk(element: ET.Element) -> None:
        if _local_name(element.tag) in excluded:
            return
        if element.text:
            parts.append(element.text)
        for child in list(element):
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(node)
    return clean_text(" ".join(parts))


def _cell_rows(table: ET.Element) -> tuple[list[list[str]], list[bool]]:
    rows = []
    header_flags = []
    thead = _direct_child(table, "thead")
    header_elements = set(thead.iter()) if thead is not None else set()
    for row in (item for item in table.iter() if _local_name(item.tag) == "tr"):
        cells = [item for item in list(row) if _local_name(item.tag) in {"td", "th"}]
        if not cells:
            continue
        rows.append([
            {
                "text": _text(cell),
                "colspan": max(1, _safe_int(cell.get("colspan"), 1)),
                "rowspan": max(1, _safe_int(cell.get("rowspan"), 1)),
            }
            for cell in cells
        ])
        header_flags.append(
            row in header_elements or all(_local_name(cell.tag) == "th" for cell in cells)
        )
    return _expand_spans(rows), header_flags


def _safe_int(value: str | None, default: int) -> int:
    try:
        return int(value or default)
    except ValueError:
        return default


def _expand_spans(rows: list[list[dict]]) -> list[list[str]]:
    expanded: list[list[str]] = []
    carried: dict[int, tuple[str, int]] = {}
    for row in rows:
        current: dict[int, str] = {}
        next_carried: dict[int, tuple[str, int]] = {}
        for column, (value, remaining) in carried.items():
            current[column] = value
            if remaining > 1:
                next_carried[column] = (value, remaining - 1)
        cursor = 0
        for cell in row:
            while cursor in current:
                cursor += 1
            text = clean_text(cell["text"])
            colspan = cell["colspan"]
            rowspan = cell["rowspan"]
            for column in range(cursor, cursor + colspan):
                current[column] = text
                if rowspan > 1:
                    next_carried[column] = (text, rowspan - 1)
            cursor += colspan
        width = max(current, default=-1) + 1
        expanded.append([current.get(column, "") for column in range(width)])
        carried = next_carried
    return expanded


def _markdown_cell(value: str) -> str:
    return clean_text(value).replace("|", r"\|").replace("\n", " ")


def _table_result(
    rows: list[list[str]],
    header_flags: list[bool],
    label: str = "",
    title: str = "",
    caption: str = "",
    footnotes: list[str] | None = None,
) -> dict:
    if not rows:
        return {
            "label": clean_text(label),
            "title": clean_text(title),
            "caption": clean_text(caption),
            "headers": [],
            "rows": [],
            "row_summaries": [],
            "footnotes": footnotes or [],
            "markdown": "",
        }
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    head_indexes = [i for i, flag in enumerate(header_flags) if flag]
    if head_indexes:
        header_rows = [padded[i] for i in head_indexes]
        headers = []
        for column in range(width):
            pieces = []
            for row in header_rows:
                value = row[column]
                if value and (not pieces or value != pieces[-1]):
                    pieces.append(value)
            headers.append(" / ".join(pieces) or f"Column {column + 1}")
        data_rows = [row for i, row in enumerate(padded) if i not in set(head_indexes)]
    else:
        headers = [value or f"Column {i + 1}" for i, value in enumerate(padded[0])]
        data_rows = padded[1:]
    summaries = [
        " | ".join(f"{headers[index]}: {value}" for index, value in enumerate(row) if value)
        for row in data_rows
    ]
    lines = []
    if label:
        lines.append(f"**{_markdown_cell(label)}**")
    if title:
        lines.append(f"**{_markdown_cell(title)}**")
    if caption:
        lines.append(_markdown_cell(caption))
    lines.extend([
        "| " + " | ".join(_markdown_cell(cell) for cell in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ])
    lines.extend(
        "| " + " | ".join(_markdown_cell(cell) for cell in row) + " |"
        for row in data_rows
    )
    for note in footnotes or []:
        lines.append(f"- {_markdown_cell(note)}")
    lines.extend(f"- {summary}" for summary in summaries)
    return {
        "label": clean_text(label),
        "title": clean_text(title),
        "caption": clean_text(caption),
        "headers": headers,
        "rows": data_rows,
        "row_summaries": summaries,
        "footnotes": footnotes or [],
        "markdown": "\n".join(lines),
    }


def _extract_xml_tables(root: ET.Element) -> list[dict]:
    tables = []
    wrappers = [node for node in root.iter() if _local_name(node.tag) == "table-wrap"]
    table_nodes = wrappers or [node for node in root.iter() if _local_name(node.tag) == "table"]
    for wrapper in table_nodes:
        table_node = (
            wrapper if _local_name(wrapper.tag) == "table"
            else _first_descendant(wrapper, "table")
        )
        if table_node is None:
            continue
        caption_node = _direct_child(wrapper, "caption")
        title_node = _first_descendant(caption_node, "title") if caption_node is not None else None
        caption = _direct_text(caption_node, {"title"}) if caption_node is not None else ""
        label_node = _direct_child(wrapper, "label")
        foot_node = _direct_child(wrapper, "table-wrap-foot")
        footnote_nodes = [
            node for node in foot_node.iter() if _local_name(node.tag) == "fn"
        ] if foot_node is not None else []
        if foot_node is not None and not footnote_nodes:
            footnote_nodes = [
                node for node in list(foot_node) if _local_name(node.tag) == "p"
            ]
        footnotes = [_text(node) for node in footnote_nodes if _text(node)]
        rows, flags = _cell_rows(table_node)
        tables.append(_table_result(
            rows, flags,
            label=_text(label_node),
            title=_text(title_node),
            caption=caption,
            footnotes=list(dict.fromkeys(footnotes)),
        ))
    return tables


class _HTMLTableExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict] = []
        self._table: dict | None = None
        self._row: list[dict] | None = None
        self._cell: dict | None = None
        self._capture: str | None = None
        self._capture_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = dict(attrs)
        if tag == "table":
            self._table = {"rows": [], "caption": "", "label": "", "footnotes": []}
        elif self._table is not None and tag == "tr":
            self._row = []
        elif self._table is not None and tag in {"td", "th"} and self._row is not None:
            self._cell = {
                "text": "",
                "colspan": max(1, _safe_int(attributes.get("colspan"), 1)),
                "rowspan": max(1, _safe_int(attributes.get("rowspan"), 1)),
                "header": tag == "th",
            }
        elif self._table is not None and tag == "caption":
            self._capture, self._capture_parts = "caption", []
        elif self._table is not None and tag in {"tfoot", "small"}:
            self._capture, self._capture_parts = "footnote", []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell["text"] += data
        elif self._capture:
            self._capture_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            self._table["rows"].append(self._row)
            self._row = None
        elif tag in {"caption", "tfoot", "small"} and self._capture:
            text = clean_text(" ".join(self._capture_parts))
            if self._capture == "caption":
                self._table["caption"] = text
            elif text:
                self._table["footnotes"].append(text)
            self._capture, self._capture_parts = None, []
        elif tag == "table" and self._table is not None:
            rows = self._table["rows"]
            header_flags = [bool(row) and all(cell["header"] for cell in row) for row in rows]
            grid = _expand_spans(rows)
            self.tables.append(_table_result(
                grid, header_flags,
                caption=self._table["caption"],
                footnotes=self._table["footnotes"],
            ))
            self._table = None


def extract_tables(document: str | bytes, source_format: str | None = None) -> list[dict]:
    """Extract JATS/HTML tables as Markdown, structured cells, and row summaries."""
    text = decode_utf8(document) if isinstance(document, bytes) else document
    if source_format and source_format.lower() in {"html", "htm"}:
        parser = _HTMLTableExtractor()
        parser.feed(text)
        parser.close()
        return parser.tables
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        if source_format and source_format.lower() in {"xml", "jats"}:
            raise
        parser = _HTMLTableExtractor()
        parser.feed(text)
        parser.close()
        return parser.tables
    return _extract_xml_tables(root)


def _figure_record(
    figure_id: str,
    title: str,
    caption: str,
    alt_text: str,
    image_url: str | None,
) -> dict:
    label = clean_text(figure_id) or "?"
    title = clean_text(title)
    caption = clean_text(caption)
    alt_text = clean_text(alt_text)
    description = caption or alt_text
    title_part = f": {title}" if title else ""
    caption_part = f" — {description}" if description else ""
    return {
        "figure_id": label,
        "title": title,
        "caption": caption,
        "alt_text": alt_text,
        "image_url": image_url,
        "local_path": None,
        "description": f"[Figure {label}{title_part}{caption_part}]",
    }


class _HTMLFigureExtractor(HTMLParser):
    def __init__(self, base_url: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.figures: list[dict] = []
        self.current: dict | None = None
        self.capture: str | None = None
        self.capture_parts: list[str] = []
        self.loose_image = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = dict(attrs)
        if tag == "figure":
            self.current = {
                "figure_id": attributes.get("id") or "",
                "title": "",
                "caption": "",
                "alt_text": "",
                "image_url": None,
            }
        elif tag == "img":
            if self.current is None:
                self.loose_image += 1
                self.current = {
                    "figure_id": str(self.loose_image),
                    "title": "",
                    "caption": "",
                    "alt_text": "",
                    "image_url": None,
                    "_loose": True,
                }
            self.current["alt_text"] = clean_text(attributes.get("alt") or "")
            src = attributes.get("src")
            self.current["image_url"] = urljoin(self.base_url or "", src) if src else None
        elif self.current is not None and tag in {"figcaption", "caption"}:
            self.capture, self.capture_parts = "caption", []
        elif self.current is not None and tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.capture, self.capture_parts = "title", []

    def handle_data(self, data: str) -> None:
        if self.capture:
            self.capture_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.capture and (
            (self.capture == "caption" and tag in {"figcaption", "caption"})
            or (self.capture == "title" and tag in {"h1", "h2", "h3", "h4", "h5", "h6"})
        ):
            self.current[self.capture] = clean_text(" ".join(self.capture_parts))
            self.capture, self.capture_parts = None, []
        if tag == "figure" and self.current is not None:
            self.figures.append(_figure_record(**self.current))
            self.current = None
        elif tag == "img" and self.current is not None and self.current.get("_loose"):
            record = {key: value for key, value in self.current.items() if not key.startswith("_")}
            self.figures.append(_figure_record(**record))
            self.current = None


def extract_figures(document: str | bytes, base_url: str | None = None) -> list[dict]:
    """Extract figure identifiers, titles, captions, alt text, and image links."""
    text = decode_utf8(document) if isinstance(document, bytes) else document
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        parser = _HTMLFigureExtractor(base_url)
        parser.feed(text)
        parser.close()
        return parser.figures
    figures = []
    for node in (item for item in root.iter() if _local_name(item.tag) == "fig"):
        label_node = _direct_child(node, "label")
        title_node = _first_descendant(node, "title")
        caption_node = _direct_child(node, "caption")
        caption = _direct_text(caption_node, {"title"}) if caption_node is not None else ""
        alt_node = _first_descendant(node, "alt-text")
        image_node = next(
            (item for item in node.iter() if _local_name(item.tag) in {"graphic", "inline-graphic", "img"}),
            None,
        )
        image_href = None
        if image_node is not None:
            image_href = next(
                (value for key, value in image_node.attrib.items()
                 if _local_name(key) in {"href", "src"} and value),
                None,
            )
        image_url = urljoin(base_url or "", image_href) if image_href else None
        figure_id = _text(label_node) or node.get("id") or ""
        figures.append(_figure_record(
            figure_id=figure_id,
            title=_text(title_node),
            caption=caption,
            alt_text=_text(alt_node),
            image_url=image_url,
        ))
    return figures


class _Response:
    def __init__(self, body: bytes, headers: object, status: int = 200) -> None:
        self.body = body
        self.headers = headers
        self.status = status

    def text(self) -> str:
        charset = None
        get_charset = getattr(self.headers, "get_content_charset", None)
        if callable(get_charset):
            charset = get_charset()
        elif hasattr(self.headers, "get"):
            content_type = self.headers.get("Content-Type", "")
            match = re.search(r"charset\s*=\s*['\"]?([^;'\"\s]+)", content_type, re.I)
            charset = match.group(1) if match else None
        return decode_utf8(self.body, charset)


class _HTTPClient:
    def __init__(
        self,
        timeout: float = 20,
        retries: int = 2,
        user_agent: str = DEFAULT_USER_AGENT,
        opener=None,
        minimum_interval: float = 0,
        sleep=time.sleep,
    ) -> None:
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent
        self.opener = opener
        self.minimum_interval = minimum_interval
        self.sleep = sleep
        self._last_request = 0.0

    def request(self, url: str, params: dict | None = None) -> _Response:
        _require_credible_url(url)
        if params:
            separator = "&" if "?" in url else "?"
            url = url + separator + urlencode(params, doseq=True)
        request = Request(url, headers={
            "User-Agent": self.user_agent,
            "Accept": "application/xml, application/json;q=0.9, image/png, image/jpeg, */*;q=0.5",
        })
        for attempt in range(self.retries + 1):
            wait = self.minimum_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self.sleep(wait)
            self._last_request = time.monotonic()
            try:
                response = (
                    self.opener(request, timeout=self.timeout)
                    if self.opener
                    else build_opener(_CredibleRedirectHandler()).open(request, timeout=self.timeout)
                )
                try:
                    return _Response(response.read(), response.headers, getattr(response, "status", 200))
                finally:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt >= self.retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.5 * (2 ** attempt)
                self.sleep(delay)
            except (URLError, TimeoutError, ConnectionError):
                if attempt >= self.retries:
                    raise
                self.sleep(0.5 * (2 ** attempt))
        raise RuntimeError("HTTP request retry loop exited unexpectedly.")

    def get_text(self, url: str, params: dict | None = None) -> str:
        return self.request(url, params).text()


class EuropePMCClient:
    """Small API client for Europe PMC search and open-access full text."""

    def __init__(self, **client_options) -> None:
        self.http = _HTTPClient(**client_options)

    def search(self, keyword: str, max_results: int = 25) -> list[dict]:
        escaped = keyword.replace('"', r'\"')
        response = self.http.get_text(
            EUROPE_PMC_API + "/search",
            {
                "query": f'OPEN_ACCESS:y AND TITLE_ABS:"{escaped}"',
                "format": "json",
                "pageSize": max_results,
                "resultType": "core",
            },
        )
        payload = json.loads(response)
        return payload.get("resultList", {}).get("result", [])

    def fetch_full_text(self, record: dict) -> str:
        source = record.get("source") or "PMC"
        article_id = record.get("id") or record.get("pmcid", "").removeprefix("PMC")
        if not article_id:
            raise ValueError("Europe PMC record has no full-text article identifier.")
        return self.http.get_text(
            f"{EUROPE_PMC_API}/{quote(str(source), safe='')}/{quote(str(article_id), safe='')}/fullTextXML"
        )


class EUtilsClient:
    """NCBI E-Utilities fallback with a conservative three-request/second limit."""

    def __init__(self, **client_options) -> None:
        client_options.setdefault("minimum_interval", 1 / 3)
        self.http = _HTTPClient(**client_options)

    def search(self, keyword: str, max_results: int = 25) -> list[dict]:
        response = self.http.get_text(
            NCBI_EUTILS_API + "/esearch.fcgi",
            {
                "db": "pmc",
                "term": f'({keyword}) AND open access[filter]',
                "retmode": "json",
                "retmax": max_results,
            },
        )
        ids = json.loads(response).get("esearchresult", {}).get("idlist", [])
        return [{"id": item, "source": "PMC"} for item in ids]

    def fetch_full_text(self, record: dict) -> str:
        return self.http.get_text(
            NCBI_EUTILS_API + "/efetch.fcgi",
            {"db": "pmc", "id": record["id"], "retmode": "xml"},
        )


def _find_article_id(root: ET.Element, id_type: str) -> str:
    for node in root.iter():
        if _local_name(node.tag) == "article-id" and node.get("pub-id-type", "").lower() == id_type:
            return _text(node)
    return ""


def _metadata_from_article(record: dict, root: ET.Element, source_name: str, source_url: str) -> dict:
    article_meta = _first_descendant(root, "article-meta")
    title_node = _first_descendant(article_meta, "article-title") if article_meta is not None else None
    abstract_nodes = [node for node in root.iter() if _local_name(node.tag) == "abstract"]
    abstract = "\n\n".join(filter(None, (_text(node) for node in abstract_nodes)))
    authors = []
    if article_meta is not None:
        for contrib in article_meta.iter():
            if _local_name(contrib.tag) != "contrib" or contrib.get("contrib-type", "author").lower() != "author":
                continue
            name = _first_descendant(contrib, "name")
            if name is not None:
                given = _text(_first_descendant(name, "given-names"))
                surname = _text(_first_descendant(name, "surname"))
                author = clean_text(" ".join(part for part in (given, surname) if part))
                if author:
                    authors.append(author)
            else:
                collab = _text(_first_descendant(contrib, "collab"))
                if collab:
                    authors.append(collab)
    pmcid = record.get("pmcid") or _find_article_id(root, "pmcid")
    pmid = record.get("pmid") or _find_article_id(root, "pmid")
    doi = record.get("doi") or _find_article_id(root, "doi")
    if pmcid and not str(pmcid).upper().startswith("PMC"):
        pmcid = "PMC" + str(pmcid)
    journal = clean_text(record.get("journalTitle") or "")
    journal_node = _first_descendant(root, "journal-title")
    if not journal and journal_node is not None:
        journal = _text(journal_node)
    pub_year = record.get("pubYear") or record.get("firstPublicationDate", "")[:4]
    if article_meta is not None and not pub_year:
        year_node = _first_descendant(article_meta, "year")
        pub_year = _text(year_node) if year_node is not None else ""
    license_value = clean_text(record.get("license") or "")
    license_node = _first_descendant(root, "license")
    if not license_value and license_node is not None:
        license_value = clean_text(
            license_node.get("{http://www.w3.org/1999/xlink}href") or _text(license_node)
        )
    title = clean_text(_text(title_node) or record.get("title") or "")
    return {
        "doc_id": "",
        "pmid": str(pmid or ""),
        "pmcid": str(pmcid or ""),
        "doi": clean_text(doi or ""),
        "title": title,
        "authors": authors or ([clean_text(record.get("authorString", ""))] if record.get("authorString") else []),
        "journal": journal,
        "pub_year": str(pub_year or ""),
        "license": license_value,
        "source_name": source_name,
        "source_url": source_url,
        "credibility_tier": "peer_reviewed_open_access",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, abstract


def _article_sections(root: ET.Element) -> list[dict]:
    body = _first_descendant(root, "body")
    if body is None:
        return []
    sections = []
    top_level = [node for node in list(body) if _local_name(node.tag) == "sec"]
    paragraphs = [_text(node) for node in list(body) if _local_name(node.tag) == "p"]
    if paragraphs:
        sections.append({"section": "Body", "text": "\n\n".join(filter(None, paragraphs))})

    def add_section(node: ET.Element, parent_heading: str = "") -> None:
        title = _text(_direct_child(node, "title"))
        heading = " — ".join(part for part in (parent_heading, title) if part) or "Study section"
        own_paragraphs = [
            _text(item) for item in list(node) if _local_name(item.tag) == "p"
        ]
        if own_paragraphs:
            sections.append({"section": heading, "text": "\n\n".join(filter(None, own_paragraphs))})
        for child in list(node):
            if _local_name(child.tag) == "sec":
                add_section(child, heading)

    for node in top_level:
        add_section(node)
    return sections


def _make_document(record: dict, xml_text: str, source_name: str) -> dict:
    root = ET.fromstring(xml_text)
    pmcid = record.get("pmcid") or _find_article_id(root, "pmcid")
    if pmcid and not str(pmcid).upper().startswith("PMC"):
        pmcid = "PMC" + str(pmcid)
    if source_name == "Europe PMC":
        source_url = f"https://europepmc.org/article/{record.get('source') or 'PMC'}/{record.get('id') or str(pmcid).removeprefix('PMC')}"
    else:
        source_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid or record.get('id', '')}/"
    metadata, abstract = _metadata_from_article(record, root, source_name, source_url)
    metadata["pmcid"] = str(pmcid or metadata["pmcid"])
    if not metadata["title"]:
        metadata["title"] = clean_text(record.get("title") or "")
    if not metadata["doc_id"]:
        metadata["doc_id"] = (
            metadata["pmcid"] or metadata["doi"] or metadata["pmid"]
            or hashlib.sha256((metadata["title"] + abstract).encode("utf-8")).hexdigest()[:16]
        )
    doc_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(metadata["doc_id"])).strip("._-")
    metadata["doc_id"] = doc_id or hashlib.sha256(metadata["title"].encode("utf-8")).hexdigest()[:16]
    figure_base = (
        f"https://europepmc.org/articles/{metadata['pmcid']}/bin/"
        if metadata["pmcid"] else source_url
    )
    tables = extract_tables(xml_text, source_format="xml")
    figures = extract_figures(xml_text, base_url=figure_base)
    sections = _article_sections(root)
    content = "\n".join([
        metadata["title"], abstract,
        *(section["text"] for section in sections),
        *(table["markdown"] for table in tables),
        *(figure["description"] for figure in figures),
    ])
    return {
        "metadata": metadata,
        "abstract": clean_text(abstract),
        "sections": sections,
        "tables": tables,
        "figures": figures,
        "content_sha256": hashlib.sha256(content.encode("utf-8", errors="strict")).hexdigest(),
    }


def _deduplicate_documents(documents: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for document in documents:
        metadata = document["metadata"]
        keys = [
            ("doi", clean_text(metadata.get("doi", "")).lower().removeprefix("https://doi.org/")),
            ("pmcid", clean_text(metadata.get("pmcid", "")).upper()),
            ("pmid", clean_text(metadata.get("pmid", ""))),
            ("sha256", document.get("content_sha256", "")),
        ]
        keys = [key for key in keys if key[1]]
        if any(key in seen for key in keys):
            continue
        seen.update(keys)
        unique.append(document)
    return unique


def _robots_allows(url: str, client: _HTTPClient) -> bool:
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = client.request(robots_url)
    except HTTPError as exc:
        if exc.code == 404:
            return True
        _LOGGER.warning("Unable to check robots.txt for figure host %s: %s", parts.netloc, exc)
        return False
    except (URLError, TimeoutError, ConnectionError, ValueError):
        _LOGGER.warning("Unable to check robots.txt for figure host %s", parts.netloc, exc_info=True)
        return False
    parser.parse(response.text().splitlines())
    return parser.can_fetch(client.user_agent, url)


def download_figure_image(
    url: str,
    destination: os.PathLike | str,
    client: _HTTPClient | None = None,
    check_robots: bool = True,
) -> dict | None:
    """Download a credible-host PNG/JPEG after robots and image-signature checks."""
    _require_credible_url(url)
    http = client or _HTTPClient()
    if check_robots and not _robots_allows(url, http):
        _LOGGER.warning("Skipping figure image disallowed by robots.txt: %s", url)
        return None
    try:
        response = http.request(url)
    except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError):
        _LOGGER.warning("Unable to download optional figure image: %s", url, exc_info=True)
        return None
    content_type = ""
    if hasattr(response.headers, "get"):
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    signatures = {
        "image/png": b"\x89PNG\r\n\x1a\n",
        "image/jpeg": b"\xff\xd8\xff",
    }
    valid_image = response.body.startswith(signatures.get(content_type, b"\0"))
    if content_type == "image/png":
        position = 8
        saw_header = False
        saw_end = False
        while valid_image and position + 12 <= len(response.body):
            length = int.from_bytes(response.body[position:position + 4], "big")
            chunk_type = response.body[position + 4:position + 8]
            chunk_end = position + 12 + length
            if chunk_end > len(response.body):
                valid_image = False
                break
            chunk_data = response.body[position + 8:position + 8 + length]
            expected_crc = int.from_bytes(response.body[position + 8 + length:chunk_end], "big")
            if zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF != expected_crc:
                valid_image = False
                break
            if not saw_header:
                saw_header = chunk_type == b"IHDR" and length == 13
            if chunk_type == b"IEND":
                saw_end = length == 0 and chunk_end == len(response.body)
                position = chunk_end
                break
            position = chunk_end
        valid_image = valid_image and saw_header and saw_end
    elif content_type == "image/jpeg":
        valid_image = valid_image and response.body.endswith(b"\xff\xd9") and len(response.body) >= 4
    else:
        valid_image = False
    if not valid_image:
        _LOGGER.warning("Skipping figure image with invalid MIME type or signature: %s", url)
        return None
    content_length = response.headers.get("Content-Length") if hasattr(response.headers, "get") else None
    if content_length and content_length.isdigit() and int(content_length) != len(response.body):
        _LOGGER.warning("Skipping incomplete figure image download: %s", url)
        return None
    target = Path(destination)
    target = target.with_suffix(".png" if content_type == "image/png" else ".jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(response.body)
        os.replace(temporary, target)
    except OSError:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {
        "path": str(target),
        "sha256": hashlib.sha256(response.body).hexdigest(),
        "content_type": content_type,
    }


def _download_document_figures(
    document: dict,
    out_dir: Path,
    client: _HTTPClient | None = None,
    check_robots: bool = True,
) -> None:
    doc_id = document["metadata"]["doc_id"]
    figure_dir = out_dir / "figures" / doc_id
    for index, figure in enumerate(document["figures"], start=1):
        url = figure.get("image_url")
        if not url:
            continue
        if not is_credible_url(url):
            _LOGGER.warning("Skipping figure image from a non-credible host: %s", url)
            continue
        suffix = Path(urlsplit(url).path).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg"}:
            suffix = ".png"
        target = figure_dir / f"figure-{index}{suffix}"
        result = download_figure_image(url, target, client=client, check_robots=check_robots)
        if result:
            figure["local_path"] = Path(result["path"]).relative_to(out_dir).as_posix()
            figure["image_sha256"] = result["sha256"]
            figure["content_type"] = result["content_type"]
    document["metadata"]["figure_paths"] = [
        figure["local_path"] for figure in document["figures"] if figure.get("local_path")
    ]


def fetch_studies(
    keywords: list[str] | tuple[str, ...] | None = None,
    max_results: int = 25,
    download_figures: bool = False,
    out_dir: os.PathLike | str | None = None,
    europe_pmc_client: EuropePMCClient | None = None,
    eutils_client: EUtilsClient | None = None,
    check_robots: bool = True,
) -> list[dict]:
    """Fetch unique open-access studies from Europe PMC, falling back to NCBI PMC."""
    if max_results < 1:
        raise ValueError("max_results must be at least 1.")
    terms = [clean_text(keyword) for keyword in (keywords or DEFAULT_KEYWORDS) if clean_text(keyword)]
    if not terms:
        raise ValueError("Provide at least one non-empty search keyword.")
    primary = europe_pmc_client or EuropePMCClient()
    fallback = eutils_client or EUtilsClient()
    documents = []

    def fetch_from(client, source_name: str) -> None:
        collected = set()
        for keyword in terms:
            if len(documents) >= max_results:
                break
            records = client.search(keyword, max_results=max_results - len(documents))
            for record in records:
                if len(documents) >= max_results:
                    break
                identity = str(
                    record.get("pmcid") or record.get("doi") or record.get("pmid")
                    or record.get("id") or ""
                ).lower()
                if identity and identity in collected:
                    continue
                if identity:
                    collected.add(identity)
                if source_name == "Europe PMC" and (
                    str(record.get("isOpenAccess", "Y") or "").upper() != "Y"
                    or str(record.get("isPreprint", "N") or "").upper() == "Y"
                    or str(record.get("source", "")).upper() == "PPR"
                ):
                    continue
                if source_name == "NCBI PMC" and not record.get("id"):
                    continue
                try:
                    xml_text = client.fetch_full_text(record)
                    document = _make_document(record, xml_text, source_name)
                except (HTTPError, URLError, TimeoutError, ConnectionError, ET.ParseError, UnicodeDecodeError) as exc:
                    _LOGGER.warning("Skipping unavailable study %s from %s: %s", identity, source_name, exc)
                    continue
                documents.append(document)

    primary_error = None
    try:
        fetch_from(primary, "Europe PMC")
    except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError) as exc:
        primary_error = exc
        _LOGGER.warning("Europe PMC unavailable; trying NCBI PMC fallback: %s", exc)
    if not documents:
        try:
            fetch_from(fallback, "NCBI PMC")
        except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError) as exc:
            if primary_error is not None:
                raise RuntimeError(
                    f"Europe PMC and NCBI PMC requests both failed; Europe PMC: {primary_error}; NCBI PMC: {exc}"
                ) from exc
            raise
    documents = _deduplicate_documents(documents)
    if download_figures:
        if out_dir is None:
            raise ValueError("out_dir is required when download_figures is enabled.")
        for document in documents:
            _download_document_figures(document, Path(out_dir), check_robots=check_robots)
    return documents


def render_document_markdown(document: dict, figure_path_prefix: str = "") -> str:
    """Render a study and its structured metadata as UTF-8-ready Markdown."""
    metadata = document["metadata"]
    lines = [
        "---",
        json.dumps(metadata, ensure_ascii=False, indent=2),
        "---",
        "",
        f"# {clean_text(metadata.get('title') or 'Untitled study')}",
        "",
        "## Abstract",
        "",
        clean_text(document.get("abstract") or "No abstract available."),
    ]
    for section in document.get("sections", []):
        lines.extend(["", f"## {clean_text(section.get('section') or 'Study section')}", "", section.get("text", "")])
    if document.get("tables"):
        lines.extend(["", "## Extracted Tables"])
        for table in document["tables"]:
            lines.extend(["", table.get("markdown", "")])
    if document.get("figures"):
        lines.extend(["", "## Figure Descriptions"])
        for figure in document["figures"]:
            lines.append("")
            if figure.get("local_path"):
                lines.append(
                    f"![{clean_text(figure.get('alt_text') or figure.get('title') or 'Study figure')}]"
                    f"({figure_path_prefix}{figure['local_path']})"
                )
            lines.append(figure["description"])
    return "\n".join(lines).rstrip() + "\n"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", errors="strict")


def save_studies(
    documents: list[dict],
    out_dir: os.PathLike | str,
    output_mode: str = "split",
) -> dict:
    """Write split Markdown/JSON files, combined JSONL/Markdown, or both."""
    if output_mode not in {"split", "combined", "both"}:
        raise ValueError("output_mode must be split, combined, or both.")
    unique = _deduplicate_documents(documents)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    created = []
    if output_mode in {"split", "both"}:
        studies_dir = root / "studies"
        studies_dir.mkdir(parents=True, exist_ok=True)
        for document in unique:
            doc_id = document["metadata"]["doc_id"]
            markdown_path = studies_dir / f"{doc_id}.md"
            json_path = studies_dir / f"{doc_id}.json"
            markdown_path.write_text(
                render_document_markdown(document, figure_path_prefix="../"),
                encoding="utf-8",
                errors="strict",
            )
            _write_json(json_path, document)
            created.extend([str(markdown_path), str(json_path)])
    if output_mode in {"combined", "both"}:
        jsonl_path = root / "combined_mental_health_studies.jsonl"
        markdown_path = root / "combined_mental_health_studies.md"
        with jsonl_path.open("w", encoding="utf-8", errors="strict", newline="\n") as stream:
            for document in unique:
                stream.write(json.dumps(document, ensure_ascii=False) + "\n")
        with markdown_path.open("w", encoding="utf-8", errors="strict", newline="\n") as stream:
            for index, document in enumerate(unique):
                if index:
                    stream.write("\n---\n\n")
                stream.write(render_document_markdown(document))
        created.extend([str(jsonl_path), str(markdown_path)])
    return {"documents": len(unique), "files": created, "out_dir": str(root)}


def fetch_and_save(
    keywords: list[str] | tuple[str, ...] | None = None,
    max_results: int = 25,
    output_mode: str = "split",
    out_dir: os.PathLike | str = "docs_corpus/mental_health_studies",
    download_figures: bool = False,
) -> dict:
    documents = fetch_studies(
        keywords=keywords,
        max_results=max_results,
        download_figures=download_figures,
        out_dir=out_dir,
    )
    return save_studies(documents, out_dir, output_mode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keywords", nargs="+", help="Quoted search terms (defaults to curated clinical queries)")
    parser.add_argument("--max-results", type=int, default=25)
    parser.add_argument("--output-mode", choices=("split", "combined", "both"), default="split")
    parser.add_argument("--out-dir", default="./docs_corpus/mental_health_studies")
    parser.add_argument("--download-figures", action="store_true", help="Download credible-host PNG/JPEG figures")
    args = parser.parse_args(argv)
    result = fetch_and_save(
        keywords=args.keywords,
        max_results=args.max_results,
        output_mode=args.output_mode,
        out_dir=args.out_dir,
        download_figures=args.download_figures,
    )
    print(json.dumps({"status": "fetched", **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
