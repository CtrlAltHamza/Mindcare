"""Small deterministic RAG retriever returning cited educational passages."""

import json
import re
from pathlib import Path


NON_DIAGNOSTIC_DISCLAIMER = (
    "Educational screening support only; this information and any scores or "
    "model signals are not a medical diagnosis or a substitute for a qualified professional."
)


def load_corpus(path=None) -> list:
    corpus_path = Path(path) if path else (
        Path(__file__).resolve().parents[2] / "knowledge_base" / "corpus.json"
    )
    with corpus_path.open(encoding="utf-8") as source:
        documents = json.load(source)
    required = {"id", "title", "source", "url", "text"}
    for document in documents:
        missing = required.difference(document)
        if missing:
            raise ValueError(f"knowledge document missing fields: {sorted(missing)}")
    return documents


class RAGEngine:
    def __init__(self, documents=None):
        self.documents = load_corpus() if documents is None else list(documents)

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"[a-z0-9]+", text.casefold()))

    def retrieve(self, query: str, top_k: int = 3) -> list:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        terms = self._tokens(query)
        ranked = []
        for document in self.documents:
            overlap = terms.intersection(
                self._tokens(document["title"] + " " + document["text"])
            )
            if overlap:
                ranked.append((len(overlap) / max(len(terms), 1), document))
        ranked.sort(key=lambda result: (-result[0], result[1]["id"]))
        return [
            {
                "id": document["id"],
                "title": document["title"],
                "text": document["text"],
                "citation": {
                    "source": document["source"],
                    "url": document["url"],
                },
                "relevance": round(score, 4),
            }
            for score, document in ranked[:top_k]
        ]

    @staticmethod
    def format_citations(passages: list) -> list:
        return [
            f"[{index}] {item['title']} — {item['citation']['source']} "
            f"({item['citation']['url']})"
            for index, item in enumerate(passages, 1)
        ]
