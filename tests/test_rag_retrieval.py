import json

import numpy as np

from modules.rag.rag_chunker import chunk_records
from modules.rag.rag_context_builder import build_context
from modules.rag.rag_ingest import ingest_file
from modules.rag.rag_retriever import HybridRetriever, reciprocal_rank_fusion
from modules.rag.rag_tables import extract_tables_from_html, serialize_table, table_records


def test_ingestion_hash_skips_unchanged_input_and_replaces_changed_content(tmp_path):
    source = tmp_path / "large.md"
    output = tmp_path / "ingest.jsonl"
    source.write_text(
        "# First\n\n" + ("one two three four five.\n\n" * 2500) + "# Second\n\nlast paragraph",
        encoding="utf-8",
    )

    first = ingest_file(source, output, batch_size=25)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert first["status"] == "indexed"
    assert len(rows) > 100
    assert rows[0]["section"] == "First"
    assert rows[-1]["section"] == "Second"
    assert all(len(row["sha256"]) == 64 for row in rows)

    skipped = ingest_file(source, output, batch_size=25)
    assert skipped["status"] == "skipped"
    assert skipped["sha256"] == first["sha256"]

    source.write_text("# Updated\n\nnew text only", encoding="utf-8")
    updated = ingest_file(source, output, batch_size=25)
    replaced_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert updated["status"] == "indexed"
    assert updated["sha256"] != first["sha256"]
    assert len(replaced_rows) == 1
    assert replaced_rows[0]["section"] == "Updated"


def test_chunking_preserves_section_metadata_token_limits_and_overlap():
    source = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa\n\n"
        "lambda mu nu xi omicron pi rho sigma tau"
    )
    chunks = list(chunk_records([
        {"source": "guide.md", "section": "One", "page": 2, "text": source},
        {"source": "guide.md", "section": "Two", "page": 3, "text": "separate section text"},
    ], min_tokens=4, max_tokens=8, overlap_tokens=2))

    assert len(chunks) >= 4
    assert all(4 <= chunk["token_count"] <= 8 for chunk in chunks if chunk["section"] == "One")
    assert all(chunk["token_count"] == 3 for chunk in chunks if chunk["section"] == "Two")
    assert all({"source", "section", "page", "chunk_type", "chunk_id"} <= chunk.keys() for chunk in chunks)
    assert {chunk["section"] for chunk in chunks} == {"One", "Two"}
    first_section = [chunk["text"].split() for chunk in chunks if chunk["section"] == "One"]
    assert first_section[0][-2:] == first_section[1][:2]


def test_table_chunking_preserves_headers_rows_and_descriptive_row_text():
    tables = extract_tables_from_html(
        "<table><tr><th>Measure</th><th>Value</th></tr>"
        "<tr><td>Sleep</td><td>6 hours</td></tr></table>"
    )
    assert tables[0]["headers"] == ["Measure", "Value"]
    assert tables[0]["rows"] == [["Sleep", "6 hours"]]
    serialized = serialize_table(tables[0], include_row_prose=True)
    assert "Measure | Value" in serialized
    assert "Sleep | 6 hours" in serialized
    row_record = table_records(tables[0], "report.html", include_row_prose=True)[1]
    assert row_record["chunk_type"] == "table_row"
    assert "Measure: Sleep" in row_record["text"]
    assert "Value: 6 hours" in row_record["text"]


def test_hybrid_retrieval_fuses_dense_and_lexical_rankings_before_reranking():
    items = {
        "dense-best": {"chunk_id": "dense-best", "text": "dense result"},
        "lexical-best": {"chunk_id": "lexical-best", "text": "exact terms"},
    }

    class Store:
        embedding_model = None
        _metadata = items

        def search(self, vector, top_k, document_ids=None):
            return [(0.9, items["dense-best"]), (0.8, items["lexical-best"])][:top_k]

    def reranker(_query, candidates):
        return sorted(candidates, key=lambda item: item["chunk_id"] == "lexical-best", reverse=True)

    fused = reciprocal_rank_fusion([
        [items["dense-best"], items["lexical-best"]],
        [items["lexical-best"], items["dense-best"]],
        [items["lexical-best"], items["dense-best"]],
    ])
    assert fused[0]["chunk_id"] == "lexical-best"
    results = HybridRetriever(
        Store(),
        embedder=lambda _query: np.asarray([1.0], dtype=np.float32),
        reranker=reranker,
    ).query("exact terms", top_k_retrieve=2, top_k_rerank=1)
    assert [item["chunk_id"] for item in results] == ["lexical-best"]
    assert results[0]["rrf_score"] > 0


def test_context_formatting_deduplicates_chunks_cites_sources_and_enforces_budget():
    payload = build_context([
        {"text": "A calm routine can support steady sleep habits.", "source": "guide.md", "section": "Sleep", "page": 4},
        {"text": "A calm routine can support steady sleep habits.", "source": "duplicate.md"},
        {"text": "Table: activity | minutes\nWalk | 20", "source": "plan.csv", "chunk_type": "table"},
        {"text": "Additional notes exceed the available token budget.", "source": "notes.txt"},
    ], token_budget=23)

    assert payload["token_count"] <= 23
    assert payload["included_chunks"] < 4
    assert "[Source 1: guide.md; Section: Sleep; Page: 4]" in payload["context"]
    assert "Table facts:" in payload["context"]
    assert len(payload["sources"]) == payload["included_chunks"]


def test_empty_and_unmatched_retrieval_queries_return_no_chunks():
    class EmptyStore:
        embedding_model = None
        _metadata = {}

        def search(self, _vector, top_k, document_ids=None):
            return []

    retriever = HybridRetriever(
        EmptyStore(),
        embedder=lambda _query: np.asarray([1.0], dtype=np.float32),
        reranker=lambda _query, candidates: candidates,
    )

    assert retriever.query("   ") == []
    assert retriever.query("unmatched offline query") == []
