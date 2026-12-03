"""Hybrid dense + BM25 retrieval using Reciprocal Rank Fusion and reranking."""

from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Dict]],
    rrf_k: int = 60,
    id_key: str = "chunk_id",
) -> List[Dict]:
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")
    scores = {}
    objects = {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            identifier = item.get(id_key)
            if identifier is None or identifier in seen:
                continue
            seen.add(identifier)
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (rrf_k + rank)
            objects[identifier] = dict(item)
    return [
        {**objects[identifier], "rrf_score": score}
        for identifier, score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    ]


class LocalCrossEncoder:
    """Lazy local-only HF sequence-classification reranker, always evaluated on CPU."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Cross-encoder reranking requires the optional 'transformers' package.") from exc
        try:
            from backend.model_paths import ModelPaths, is_nonempty_file
        except ModuleNotFoundError:
            from model_paths import ModelPaths, is_nonempty_file

        release_dir = ModelPaths().text_reranker_dir
        release_available = (
            "MINDCARE_RERANKER_MODEL" not in os.environ
            and self.model_name == "BAAI/bge-reranker-base"
            and is_nonempty_file(release_dir / "config.json")
            and any(
                is_nonempty_file(release_dir / name)
                for name in ("model.safetensors", "pytorch_model.bin")
            )
            and any(
                is_nonempty_file(release_dir / name)
                for name in ("tokenizer.json", "vocab.txt", "spiece.model")
            )
        )
        source = os.fspath(release_dir) if release_available else self.model_name
        self._tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=True
        ).to("cpu")
        self._model.eval()

    def __call__(self, query: str, candidates: List[Dict]) -> List[Dict]:
        if not candidates:
            return []
        try:
            self._load()
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Optional local cross-encoder unavailable; preserving retrieval order: %s", exc)
            return candidates
        import torch

        encoded = self._tokenizer(
            [query] * len(candidates),
            [item.get("text", "") for item in candidates],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self._model(**encoded).logits
            scores = logits.squeeze(-1) if logits.shape[-1] == 1 else logits.softmax(dim=-1)[:, -1]
        ranked = [dict(item, rerank_score=float(score)) for item, score in zip(candidates, scores)]
        return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Optional[Callable[[str], np.ndarray]] = None,
        reranker: Optional[Callable[[str, List[Dict]], List[Dict]]] = None,
        rrf_k: int = 60,
    ):
        self.store = store
        self.embedder = embedder or self._embed_query
        self.reranker = reranker or LocalCrossEncoder(
            os.environ.get("MINDCARE_RERANKER_MODEL", "BAAI/bge-reranker-base")
        )
        self.rrf_k = rrf_k

    @staticmethod
    def _embed_query(query: str) -> np.ndarray:
        import numpy as np
        from .rag import get_embedding_model

        model = get_embedding_model()
        # Reuse the repository's cached model while keeping this CLI's vector work off GPU.
        return np.asarray(model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        )[0], dtype=np.float32)

    def _dense_ranking(self, query: str, top_k: int, document_ids=None) -> List[Dict]:
        from .rag import active_embedding_model_name

        try:
            vector = self.embedder(query)
        except (RuntimeError, OSError) as exc:
            logger.warning("Dense RAG retrieval unavailable; using BM25 only: %s", exc)
            return []
        stored = getattr(self.store, "embedding_model", None)
        active = active_embedding_model_name()
        if stored and active and stored != active:
            logger.warning("Embedding model mismatch; dense results are excluded.")
            return []
        return [
            dict(meta, dense_score=float(score))
            for score, meta in self.store.search(vector, top_k=top_k, document_ids=document_ids)
        ]

    def _lexical_ranking(self, query: str, top_k: int, document_ids=None) -> List[Dict]:
        from .rag import _tokenize

        # Use the VectorStore's cached BM25 index so lexical ranking matches existing tokenization.
        lock = getattr(self.store, "_lock", None)
        if lock is None or not all(hasattr(self.store, attr) for attr in ("_ensure_index", "_bm25", "_row_meta")):
            tokens = set(_tokenize(query))
            candidates = []
            for meta in getattr(self.store, "_metadata", {}).values():
                if document_ids and meta.get("document_id") not in document_ids:
                    continue
                score = sum(1 for token in tokens if token in set(_tokenize(meta.get("text", ""))))
                if score:
                    candidates.append(dict(meta, lexical_score=float(score)))
            return sorted(candidates, key=lambda item: item["lexical_score"], reverse=True)[:top_k]
        with lock:
            self.store._ensure_index()
            scores = self.store._bm25(_tokenize(query))
            allowed = set(document_ids) if document_ids else None
            ranked = [
                (float(scores[index]), meta)
                for index, meta in enumerate(self.store._row_meta)
                if meta and scores[index] > 0 and
                (allowed is None or meta.get("document_id") in allowed)
            ]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [dict(meta, lexical_score=score) for score, meta in ranked[:top_k]]

    def query(
        self,
        query: str,
        top_k_retrieve: int = 20,
        top_k_rerank: int = 5,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict]:
        if top_k_retrieve < 1 or top_k_rerank < 1:
            raise ValueError("Retrieval and rerank top-k values must be positive.")
        if not query.strip():
            return []
        dense = self._dense_ranking(query, top_k_retrieve, document_ids)
        lexical = self._lexical_ranking(query, top_k_retrieve, document_ids)
        fused = reciprocal_rank_fusion([dense, lexical], self.rrf_k)
        candidates = fused[:top_k_retrieve]
        if self.reranker is not None:
            candidates = self.reranker(query, candidates)
        return candidates[:top_k_rerank]


def _index_jsonl(path: str, store_dir: str, batch_size: int) -> Dict:
    import numpy as np
    from .rag import ChunkRecord, VectorStore, active_embedding_model_name, get_embedding_model
    from .rag_chunker import read_jsonl

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    store = VectorStore(store_dir=store_dir)
    records = read_jsonl(path)
    current_source = None
    current_hash = None
    document_id = None
    upload_date = datetime.now(timezone.utc).isoformat()
    batch = []
    indexed = 0
    skipped = 0

    def flush():
        nonlocal batch, indexed
        if not batch:
            return
        model = get_embedding_model()
        active = active_embedding_model_name()
        if store.embedding_model and active and store.embedding_model != active:
            raise RuntimeError(
                "The vector store uses a different embedding model; re-index it before adding chunks."
            )
        if active:
            store.embedding_model = active
        vectors = np.asarray(model.encode(
            [record["text"] for record in batch],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        ), dtype=np.float32)
        if document_id not in store._documents:
            with store._lock:
                old_ids = [
                    cid for cid, meta in store._metadata.items()
                    if meta.get("source_metadata", {}).get("source_path") == current_source
                ]
                if old_ids:
                    remove = set(old_ids)
                    keep = [i for i, cid in enumerate(store._vector_ids) if cid not in remove]
                    store._vector_ids = [store._vector_ids[i] for i in keep]
                    store._vectors = [store._vectors[i] for i in keep]
                    for cid in old_ids:
                        store._metadata.pop(cid, None)
                    for old_doc_id, details in list(store._documents.items()):
                        if details.get("source_path") == current_source:
                            store._documents.pop(old_doc_id, None)
                    store._index_dirty = True
                    store._persist()
            store.register_document(
                document_id, Path(current_source).name or current_source,
                current_hash, upload_date, "jsonl"
            )
            store._documents[document_id]["source_path"] = current_source
        store.add_chunks(document_id, batch, vectors)
        indexed += len(batch)
        batch = []

    for record in records:
        source = record.get("source", "")
        digest = record.get("sha256", "")
        if not source or not digest:
            raise ValueError("Each chunk JSONL record must include source and sha256 metadata.")
        if source != current_source:
            flush()
            current_source, current_hash = source, digest
            document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, source + ":" + digest))
            existing = store.find_document_by_hash(digest)
            if existing:
                document_id = None
                skipped += 1
        if document_id is None:
            continue
        chunk_id = record.get("chunk_id") or str(uuid.uuid4())
        batch.append(ChunkRecord(
            chunk_id=chunk_id,
            document_id=document_id,
            document_name=Path(source).name or source,
            page=record.get("page"),
            section_label=record.get("section"),
            text=record.get("text", ""),
            upload_date=upload_date,
            source_metadata={
                "source_path": source,
                "sha256": current_hash,
                "chunk_type": record.get("chunk_type", "prose"),
            },
        ))
        if len(batch) >= batch_size:
            flush()
    flush()
    return {"status": "indexed", "chunks": indexed, "documents_skipped": skipped}


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    index_parser = subparsers.add_parser("index", help="Index chunk JSONL into the existing VectorStore")
    index_parser.add_argument("input")
    index_parser.add_argument("--store-dir", default=os.environ.get("MINDCARE_VECTOR_STORE_DIR", "./vector_store"))
    index_parser.add_argument("--batch-size", type=int, default=32)
    query_parser = subparsers.add_parser("query", help="Run hybrid retrieval against the existing VectorStore")
    query_parser.add_argument("query")
    query_parser.add_argument("--store-dir", default=os.environ.get("MINDCARE_VECTOR_STORE_DIR", "./vector_store"))
    query_parser.add_argument("--top-k-retrieve", type=int, default=20)
    query_parser.add_argument("--top-k-rerank", type=int, default=5)
    query_parser.add_argument(
        "--reranker-model",
        default=os.environ.get("MINDCARE_RERANKER_MODEL", "BAAI/bge-reranker-base"),
    )
    args = parser.parse_args(argv)
    if args.command == "index":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        result = _index_jsonl(args.input, args.store_dir, args.batch_size)
    else:
        store = VectorStore(store_dir=args.store_dir)
        reranker = LocalCrossEncoder(args.reranker_model)
        result = {"results": HybridRetriever(store, reranker=reranker).query(
            args.query, args.top_k_retrieve, args.top_k_rerank
        )}
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
