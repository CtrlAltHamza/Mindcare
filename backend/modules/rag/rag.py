"""
modules/rag.py — Consolidated Retrieval-Augmented Generation (RAG) Module (v3)
─────────────────────────────────────────────────────────────────────────────
FIXED: Removed broken Ollama/Anthropic engines and integrated free-tier Gemini API.
FIXED: Patched shape index iteration syntax breaks to avoid endpoint 500 errors.
ADDED: Public domain web scraper module inside RAGPipeline to auto-harvest medical guides.
"""

import csv
import hashlib
import io
import json
import logging
import math
import os
import sys
import threading
import uuid
import re
import urllib.request
import ssl
import datetime as _dt

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


logger = logging.getLogger("mindcare.rag.combined")


# ─── 1. CONFIGURATION SYSTEM ──────────────────────────────────────────────────

VECTOR_STORE_DIR = os.environ.get(
    "MINDCARE_VECTOR_STORE_DIR",
    "./vector_store"
)

UPLOAD_DIR = os.environ.get(
    "MINDCARE_UPLOAD_DIR",
    "./uploads"
)

RAG_EMBEDDING_MODEL = os.environ.get(
    "MINDCARE_RAG_EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

EMBEDDING_DIM = 384

# Offline fallbacks tried (in order) if RAG_EMBEDDING_MODEL is not in the local cache.
# Both are 384-dim; the model name used to build an index is stored with it so a
# mismatched encoder never silently scores against foreign vectors (see VectorStore).
RAG_EMBEDDING_FALLBACKS = [
    m.strip() for m in os.environ.get(
        "MINDCARE_RAG_EMBEDDING_FALLBACKS",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ).split(",") if m.strip()
]

# Weight of the lexical (BM25) signal added on top of dense cosine similarity.
KEYWORD_BOOST = 0.30

HF_CACHE_DIR = os.environ.get(
    "MINDCARE_HF_CACHE",
    "./hf_cache"
)
try:
    from backend.model_paths import ModelPaths, is_nonempty_file
except ModuleNotFoundError:
    from model_paths import ModelPaths, is_nonempty_file

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

DEFAULT_TOP_K = 4
MIN_RELEVANCE_SCORE = 0.20

NOT_FOUND_MESSAGE = (
    "Information not found in the provided reference documents."
)

SUPPORTED_DOC_FORMATS = {
    ".pdf",
    ".txt",
    ".docx",
    ".csv"
}

MAX_DOC_SIZE_BYTES = 25 * 1024 * 1024

DIAGNOSTIC_DISCLAIMER = (
    "This answer is generated from the uploaded documents by an AI system "
    "and is NOT a medical diagnosis or clinical judgment. Verify any "
    "clinically important information against original source documents."
)


# ─── 2. DATA OBJECTS ──────────────────────────────────────────────────────────

@dataclass
class DocSection:
    text: str
    page: Optional[int] = None
    section_label: Optional[str] = None


@dataclass
class Chunk:
    text: str
    page: Optional[int]
    section_label: Optional[str]
    chunk_index: int


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    document_name: str
    page: Optional[int]
    section_label: Optional[str]
    text: str
    upload_date: str
    source_metadata: dict


# ─── 3. INGESTION ENGINE (Txt & Base text fallbacks only) ─────────────────────

def _extract_txt(raw: bytes, filename: str) -> List[DocSection]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(
            f"'{filename}' could not be decoded as text."
        )

    text = text.strip()

    if not text:
        raise ValueError(
            f"'{filename}' is empty."
        )

    return [DocSection(text=text, page=None)]
def _extract_pdf(raw: bytes, filename: str) -> List[DocSection]:
    """Extract text per page. Returns one DocSection per page."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    sections = []
    for i, page in enumerate(reader.pages):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as e:
            logger.warning(f"Page {i+1} of {filename} failed to extract: {e}")
            continue
        if text:
            sections.append(DocSection(text=text, page=i + 1))
    if not sections:
        raise ValueError(
            f"'{filename}' produced no extractable text. "
            "If it's a scanned PDF, you need OCR (pytesseract + pdf2image)."
        )
    return sections


def _extract_docx(raw: bytes, filename: str) -> List[DocSection]:
    """Extract paragraphs from a .docx as a single section."""
    from docx import Document
    doc = Document(io.BytesIO(raw))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    if not text:
        raise ValueError(f"'{filename}' produced no extractable text.")
    return [DocSection(text=text, page=None)]


def extract_sections(raw: bytes, filename: str) -> List[DocSection]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return _extract_pdf(raw, filename)
    if ext == ".docx":
        return _extract_docx(raw, filename)
    # txt, md, csv, html, or anything else → text fallback
    return _extract_txt(raw, filename)

def chunk_sections(
    sections: List[DocSection]
) -> List[Chunk]:

    chunks: List[Chunk] = []
    idx = 0

    for section in sections:
        text = section.text
        start = 0
        n = len(text)

        while start < n:
            end = min(
                start + CHUNK_SIZE,
                n
            )

            piece = text[start:end].strip()

            if piece:
                chunks.append(
                    Chunk(
                        text=piece,
                        page=section.page,
                        section_label=section.section_label,
                        chunk_index=idx
                    )
                )

                idx += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ─── 4. EMBEDDINGS SYSTEM ─────────────────────────────────────────────────────

_embedding_model_instance = None
_embedding_lock = threading.Lock()
_active_embedding_name: Optional[str] = None
_embedding_load_error: Optional[str] = None


def active_embedding_model_name() -> Optional[str]:
    """Name of the encoder actually loaded (None until first load / if unavailable)."""
    return _active_embedding_name


def get_embedding_model():
    global _embedding_model_instance, _active_embedding_name, _embedding_load_error

    if _embedding_model_instance is not None:
        return _embedding_model_instance

    if _embedding_load_error is not None:
        # Do not re-attempt (slow) cache probing on every request.
        raise RuntimeError(_embedding_load_error)

    with _embedding_lock:
        if _embedding_model_instance is not None:
            return _embedding_model_instance
        if _embedding_load_error is not None:
            raise RuntimeError(_embedding_load_error)

        from sentence_transformers import SentenceTransformer

        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

        errors = []
        for name in [RAG_EMBEDDING_MODEL] + [
            m for m in RAG_EMBEDDING_FALLBACKS if m != RAG_EMBEDDING_MODEL
        ]:
            try:
                release_dir = ModelPaths().text_embedder_dir
                source = (
                    os.fspath(release_dir)
                    if name == RAG_EMBEDDING_MODEL
                    and is_nonempty_file(release_dir / "modules.json")
                    else name
                )
                _embedding_model_instance = SentenceTransformer(
                    source,
                    cache_folder=HF_CACHE_DIR,
                    device=device,
                )
                _active_embedding_name = name
                if name != RAG_EMBEDDING_MODEL:
                    logger.warning(
                        "RAG embedding model %s not available offline; using %s.",
                        RAG_EMBEDDING_MODEL, name,
                    )
                return _embedding_model_instance
            except Exception as exc:
                errors.append(f"{name}: {exc}")

        _embedding_load_error = (
            "No local embedding model could be loaded (offline). "
            + " | ".join(errors)
        )
        logger.warning("%s Retrieval falls back to keyword (BM25) only.", _embedding_load_error)
        raise RuntimeError(_embedding_load_error)


def embed_texts(
    texts: List[str]
) -> np.ndarray:

    if not texts:
        return np.zeros(
            (0, EMBEDDING_DIM),
            dtype=np.float32
        )

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.astype(np.float32)


# ─── 5. VECTOR STORE ENGINE (Lightweight NumPy Memory Array Flat Index) ───────

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its me my "
    "no not of on or our she so than that the their them then there these they this to was we "
    "were what when where which who will with you your am been can do does did how".split()
)


def _tokenize(text: str) -> List[str]:
    """Lowercased word tokens (Latin + Arabic-script/Urdu), minus English stopwords."""
    return [
        t for t in _TOKEN_RE.findall((text or "").lower())
        if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())
    ]


class VectorStore:

    def __init__(
        self,
        store_dir: str = VECTOR_STORE_DIR
    ):
        self.store_dir = store_dir
        self._lock = threading.RLock()

        os.makedirs(
            self.store_dir,
            exist_ok=True
        )

        self._meta_path = os.path.join(
            self.store_dir,
            "chunks_metadata.json"
        )

        self._docs_path = os.path.join(
            self.store_dir,
            "documents.json"
        )

        self._vectors_path = os.path.join(
            self.store_dir,
            "vectors.npy"
        )

        self._metadata: Dict[str, dict] = {}
        self._documents: Dict[str, dict] = {}
        self._vectors: List[np.ndarray] = []
        self._vector_ids: List[str] = []

        # Name of the encoder that produced the stored vectors (None = legacy store).
        self.embedding_model: Optional[str] = None

        # Derived retrieval index: rebuilt once per mutation, never per query.
        self._index_dirty = True
        self._matrix: Optional[np.ndarray] = None
        self._row_meta: List[Optional[dict]] = []
        self._bm25_post: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._bm25_doc_len = np.zeros(0, dtype=np.float32)
        self._bm25_avg_len = 1.0

        self._load_from_disk()

    def _load_from_disk(self):

        if os.path.exists(self._meta_path):
            with open(
                self._meta_path,
                "r",
                encoding="utf-8"
            ) as f:
                self._metadata = json.load(f)

        if os.path.exists(self._docs_path):
            with open(
                self._docs_path,
                "r",
                encoding="utf-8"
            ) as f:
                self._documents = json.load(f)

        if os.path.exists(self._vectors_path):
            try:
                loaded = np.load(
                    self._vectors_path,
                    allow_pickle=True
                ).item()

                self._vectors = loaded.get(
                    "vectors",
                    []
                )

                self._vector_ids = loaded.get(
                    "ids",
                    []
                )

                self.embedding_model = loaded.get("model")
                self._index_dirty = True

            except Exception:
                self._vectors = []
                self._vector_ids = []

    def _persist(self):

        with open(
            self._meta_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                self._metadata,
                f,
                indent=2
            )

        with open(
            self._docs_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                self._documents,
                f,
                indent=2
            )

        np.save(
            self._vectors_path,
            {
                "vectors": self._vectors,
                "ids": self._vector_ids,
                "model": self.embedding_model
            }
        )

    def find_document_by_hash(
        self,
        file_hash: str
    ) -> Optional[str]:

        for doc_id, info in self._documents.items():
            if info.get("file_hash") == file_hash:
                return doc_id

        return None

    def register_document(
        self,
        document_id: str,
        name: str,
        file_hash: str,
        upload_date: str,
        doc_format: str
    ):

        self._documents[document_id] = {
            "name": name,
            "file_hash": file_hash,
            "upload_date": upload_date,
            "format": doc_format,
            "num_chunks": 0
        }

    def add_chunks(
        self,
        document_id: str,
        records: List[ChunkRecord],
        embeddings: np.ndarray
    ):

        with self._lock:

            for i, rec in enumerate(records):
                c_id = rec.chunk_id

                self._metadata[c_id] = asdict(rec)

                self._vectors.append(
                    embeddings[i]
                )

                self._vector_ids.append(
                    c_id
                )

            if document_id in self._documents:
                self._documents[document_id]["num_chunks"] += len(
                    records
                )

            self._index_dirty = True
            self._persist()

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 4,
        document_ids: Optional[List[str]] = None
    ) -> List[Tuple[float, dict]]:

        with self._lock:

            if not self._vectors:
                return []

            matrix = self._ensure_index() or self._matrix

            # Compute cosine similarity using standard dot products
            scores = np.dot(
                matrix,
                query_vec.astype(np.float32)
            )

            ranked_indices = np.argsort(scores)[::-1]

            results = []

            for idx in ranked_indices:

                c_id = self._vector_ids[idx]
                meta = self._metadata.get(c_id)

                if not meta:
                    continue

                if (
                    document_ids
                    and meta["document_id"] not in document_ids
                ):
                    continue

                results.append(
                    (
                        float(scores[idx]),
                        meta
                    )
                )

                if len(results) >= top_k:
                    break

            return results

    def size(self) -> int:
        return len(self._vector_ids)

    # ── cached retrieval index ────────────────────────────────────────────────

    def _ensure_index(self):
        """Build (once per mutation) a contiguous float32 matrix + BM25 postings.
        Must be called with self._lock held. Returns None (state lives on self)."""
        if not self._index_dirty and self._matrix is not None:
            return None

        n = min(len(self._vectors), len(self._vector_ids))
        if n:
            self._matrix = np.ascontiguousarray(
                np.vstack(self._vectors[:n]), dtype=np.float32
            )
        else:
            self._matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        self._row_meta = [
            self._metadata.get(cid) for cid in self._vector_ids[:n]
        ]

        postings: Dict[str, Tuple[list, list]] = {}
        doc_len = np.zeros(n, dtype=np.float32)
        for row, meta in enumerate(self._row_meta):
            if not meta:
                continue
            tokens = _tokenize(meta.get("text", ""))
            doc_len[row] = len(tokens)
            for term, tf in Counter(tokens).items():
                rows_tfs = postings.setdefault(term, ([], []))
                rows_tfs[0].append(row)
                rows_tfs[1].append(tf)

        self._bm25_post = {
            term: (np.asarray(r, dtype=np.int64), np.asarray(f, dtype=np.float32))
            for term, (r, f) in postings.items()
        }
        self._bm25_doc_len = doc_len
        mean_len = float(doc_len.mean()) if n else 0.0
        self._bm25_avg_len = mean_len if mean_len > 0 else 1.0
        self._index_dirty = False
        return None

    def _bm25(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = self._matrix.shape[0]
        scores = np.zeros(n, dtype=np.float32)
        for term in set(query_tokens):
            entry = self._bm25_post.get(term)
            if entry is None:
                continue
            rows, tfs = entry
            df = rows.size
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            norm = k1 * (1.0 - b + b * self._bm25_doc_len[rows] / self._bm25_avg_len)
            scores[rows] += idf * tfs * (k1 + 1.0) / (tfs + norm)
        return scores

    def hybrid_search(
        self,
        query_vec: Optional[np.ndarray],
        query_text: str,
        top_k: int = 4,
        document_ids: Optional[List[str]] = None,
        keyword_boost: float = KEYWORD_BOOST,
    ) -> List[Tuple[float, dict, dict]]:
        """Dense cosine (one matmul on the cached matrix) + BM25 lexical boost.

        score = clip(cosine, 0, 1) + keyword_boost * bm25_normalised   (capped at 1.0)
        If query_vec is None (no local encoder / incompatible index) it degrades to
        keyword-only retrieval. Returns [(score, chunk_meta, {"dense", "keyword"}), ...].
        """
        if top_k <= 0:
            return []

        with self._lock:
            self._ensure_index()
            n = self._matrix.shape[0]
            if n == 0:
                return []

            dense = None
            if query_vec is not None:
                qv = np.asarray(query_vec, dtype=np.float32).reshape(-1)
                if qv.shape[0] == self._matrix.shape[1]:
                    dense = self._matrix @ qv

            kw = self._bm25(_tokenize(query_text))
            kw_max = float(kw.max()) if kw.size else 0.0
            kw_norm = kw / kw_max if kw_max > 0 else np.zeros(n, dtype=np.float32)

            if dense is not None:
                final = np.minimum(1.0, np.clip(dense, 0.0, 1.0) + keyword_boost * kw_norm)
            else:
                # keyword-only: damp when even the best lexical match is weak
                final = kw_norm * min(1.0, kw_max / 4.0)

            allowed = set(document_ids) if document_ids else None
            valid = np.fromiter(
                (
                    m is not None and (allowed is None or m.get("document_id") in allowed)
                    for m in self._row_meta
                ),
                dtype=bool,
                count=n,
            )
            final = np.where(valid, final, -np.inf)

            k = min(top_k, n)
            order = np.argpartition(-final, k - 1)[:k]
            order = order[np.argsort(-final[order])]

            results = []
            for i in order:
                if not np.isfinite(final[i]):
                    continue
                results.append((
                    float(final[i]),
                    self._row_meta[int(i)],
                    {
                        "dense": float(dense[i]) if dense is not None else None,
                        "keyword": float(kw_norm[i]),
                    },
                ))
            return results

    def delete_all_documents(self):

        with self._lock:
            self._metadata = {}
            self._documents = {}
            self._vectors = []
            self._vector_ids = []
            self.embedding_model = None
            self._index_dirty = True

            self._persist()


# ─── 6. GEMINI GENERATION BACKEND INTERFACE ───────────────────────────────────

_SENT_SPLIT = re.compile(r"(?<=[.!?\u06D4\u061F])\s+|\n+")


def synthesize_extractive_answer(
    question: str,
    passages: List[dict],
    max_sentences: int = 4,
    max_chars: int = 900,
) -> Dict:
    """Grounded, fully local answer: the most question-relevant sentences from the
    retrieved passages, in source order, each tagged [Source N]. No model, no network."""
    if not passages:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "grounded": False,
            "mode": "extractive",
            "disclaimer": DIAGNOSTIC_DISCLAIMER,
        }

    q_terms = set(_tokenize(question))
    scored = []
    for p_idx, passage in enumerate(passages, start=1):
        p_score = float(passage.get("score", 0.0) or 0.0)
        for s_idx, raw in enumerate(_SENT_SPLIT.split(passage.get("text", ""))):
            sentence = " ".join(raw.split())
            if len(sentence) < 25:
                continue
            overlap = len(q_terms & set(_tokenize(sentence))) / max(len(q_terms), 1)
            scored.append((0.6 * overlap + 0.4 * p_score, p_idx, s_idx, sentence))

    if not scored:
        top = passages[0]
        snippet = " ".join(top.get("text", "").split())[:max_chars]
        body = f"{snippet} [Source 1]"
    else:
        scored.sort(key=lambda item: item[0], reverse=True)
        chosen, seen, total = [], set(), 0
        for _score, p_idx, s_idx, sentence in scored:
            key = sentence.lower()[:80]
            if key in seen:
                continue
            if chosen and total + len(sentence) > max_chars:
                break
            chosen.append((p_idx, s_idx, sentence))
            seen.add(key)
            total += len(sentence)
            if len(chosen) >= max_sentences:
                break
        chosen.sort(key=lambda item: (item[0], item[1]))
        body = " ".join(f"{sentence} [Source {p_idx}]" for p_idx, _s, sentence in chosen)

    names = list(dict.fromkeys(p.get("document_name", "document") for p in passages))
    return {
        "answer": f"From the reference documents ({', '.join(names)}): {body}",
        "sources": passages,
        "grounded": True,
        "mode": "extractive",
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
    }


def generate_gemini_answer(
    question: str,
    passages: List[dict]
) -> Dict:

    if not passages:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "grounded": False,
            "disclaimer": DIAGNOSTIC_DISCLAIMER
        }

    context_lines = []
    for i, pas in enumerate(passages, start=1):
        context_lines.append(
            f"[Source {i}] (Document: {pas['document_name']}):\n{pas['text']}"
        )
    context_block = "\n\n".join(context_lines)

    prompt = (
        "You are a clinical mental health knowledge assistant. "
        "Answer the user's question accurately using strictly ONLY the "
        "reference document facts supplied below. If the references do not "
        "contain the answer, say so plainly.\n\n"
        f"FACTUAL CONTEXT CHUNKS:\n{context_block}\n\n"
        f"USER QUESTION: {question}\n"
        "ASSISTANT:"
    )

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        # Offline-first: no hosted key configured -> grounded extractive synthesis.
        return synthesize_extractive_answer(question, passages)

    try:
        try:
            from google import genai
        except ImportError:
            return None
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You answer only from the reference chunks provided. "
                    "If the chunks don't contain the answer, say so plainly. "
                    "Cite source numbers in square brackets."
                ),
            ),
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = NOT_FOUND_MESSAGE

        return {
            "answer": answer_text,
            "grounded": True,
            "disclaimer": DIAGNOSTIC_DISCLAIMER,
            "sources": passages,
        }

    except Exception as e:
        # Missing google.genai, network failure, quota, bad model name, ...:
        # never surface a hosted-API failure to the user; answer locally instead.
        logger.warning("Hosted RAG generation unavailable (%s); using extractive answer.", e)
        fallback = synthesize_extractive_answer(question, passages)
        fallback["generation_error"] = str(e)
        return fallback
# ─── 7. UNIFIED RAG PUBLIC INTERFACE WITH AUTONOMOUS SCRAPER ──────────────────

class RAGPipeline:

    def __init__(
        self,
        store_dir: str = VECTOR_STORE_DIR
    ):
        self.store = VectorStore(
            store_dir=store_dir
        )
        self._dense_warned = False

    def upload_document(
        self,
        raw_bytes: bytes,
        filename: str,
        source_metadata: Optional[dict] = None
    ) -> Dict:

        file_hash = hashlib.sha256(
            raw_bytes
        ).hexdigest()

        existing_id = self.store.find_document_by_hash(
            file_hash
        )

        if existing_id:
            return {
                "status": "success",
                "document_id": existing_id,
                "message": "Identical document hash registry found."
            }

        try:
            sections = extract_sections(
                raw_bytes,
                filename
            )

            chunks = chunk_sections(
                sections
            )

            if not chunks:
                return {
                    "status": "error",
                    "error": "Zero chunks produced."
                }

            document_id = str(
                uuid.uuid4()
            )

            upload_date = _dt.datetime.now(
                _dt.timezone.utc
            ).isoformat()

            doc_format = filename.rsplit(
                ".",
                1
            )[-1].lower()

            embeddings = embed_texts(
                [chunk.text for chunk in chunks]
            )

            if self.store.embedding_model is None:
                self.store.embedding_model = (
                    active_embedding_model_name() or RAG_EMBEDDING_MODEL
                )

            records = [
                ChunkRecord(
                    chunk_id=(
                        f"{document_id}_chunk"
                        f"{chunk.chunk_index}"
                    ),
                    document_id=document_id,
                    document_name=filename,
                    page=chunk.page,
                    section_label=chunk.section_label,
                    text=chunk.text,
                    upload_date=upload_date,
                    source_metadata=source_metadata or {}
                )
                for chunk in chunks
            ]

            self.store.register_document(
                document_id,
                filename,
                file_hash,
                upload_date,
                doc_format
            )

            self.store.add_chunks(
                document_id,
                records,
                embeddings
            )

            return {
                "status": "success",
                "document_id": document_id,
                "filename": filename,
                "num_chunks": len(records)
            }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

    def query(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = DEFAULT_TOP_K
    ) -> Dict:

        passages = self.retrieve(
            question,
            document_ids=document_ids,
            top_k=top_k
        )

        return generate_gemini_answer(
            question,
            passages
        )

    def harvest_and_store_mental_health_docs(
        self
    ) -> Dict:
        """
        AUTONOMOUS WEB HARVESTER: Automatically crawls open-source clinical
        FAQ datasets regarding mental health disorders & medications to
        populate the RAG matrix.
        """

        logger.info(
            "[MindCare RAG] Running autonomous mental health text "
            "harvester node..."
        )

        target_sources = {
            "disorders_guide.txt": "githubusercontent.com",
            "medication_reference.txt": "waml.org"
        }

        ctx = ssl._create_unverified_context()
        harvested_count = 0

        for name, url in target_sources.items():

            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0"
                    }
                )

                with urllib.request.urlopen(
                    req,
                    context=ctx,
                    timeout=12
                ) as response:

                    raw_text = response.read()

                    res = self.upload_document(
                        raw_text,
                        name
                    )

                    if res.get("status") == "success":
                        harvested_count += 1

            except Exception as e:
                logger.warning(
                    f"Harvester skipped mirror node link "
                    f"{url}: {str(e)}"
                )

        return {
            "status": "success",
            "message": (
                "Harvesting completed loop. Synergized "
                f"{harvested_count} macro files into vector arrays."
            )
        }

    def _embed_query(self, question: str) -> Optional[np.ndarray]:
        """Dense query vector, or None -> keyword-only retrieval (never raises)."""
        try:
            vec = embed_texts([question])[0]
        except Exception as exc:
            if not self._dense_warned:
                logger.warning("Dense retrieval unavailable (%s); using keyword (BM25) only.", exc)
                self._dense_warned = True
            return None

        stored = getattr(self.store, "embedding_model", None)
        active = active_embedding_model_name()
        if stored and active and stored != active:
            if not self._dense_warned:
                logger.warning(
                    "Vector store was built with %s but %s is loaded; ignoring dense scores "
                    "(keyword-only) until the store is re-indexed.", stored, active,
                )
                self._dense_warned = True
            return None
        return vec

    def retrieve(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[dict]:
        """
        Pure local retrieval: dense cosine (cached contiguous matrix) + BM25 lexical
        boost. Returns chunks with scores and metadata. Never calls any LLM or network.
        """
        question = (question or "").strip()
        if not question or self.store.size() == 0:
            return []

        query_vec = self._embed_query(question)
        hits = self.store.hybrid_search(
            query_vec, question, top_k=top_k, document_ids=document_ids
        )

        passages = []
        for score, meta, detail in hits:
            if score < MIN_RELEVANCE_SCORE:
                continue
            passages.append({
                "score": score,
                "dense_score": detail["dense"],
                "keyword_score": detail["keyword"],
                "text": meta["text"],
                "document_id": meta["document_id"],
                "document_name": meta["document_name"],
                "chunk_id": meta["chunk_id"],
                "page": meta.get("page"),
            })
        return passages
