# Modular RAG utilities

These modules are additive. The existing `modules.rag.RAGPipeline` used by the
API is unchanged. Run commands from the repository root with
`python -m backend.modules.rag.<module>`; ingestion, chunking, and table
extraction use the standard library, except PDF parsing which uses optional
`pypdf`. DOCX table extraction uses optional `python-docx`.

```powershell
python -m backend.modules.rag.rag_ingest .\docs\guide.md --output .\work\sections.jsonl
python -m backend.modules.rag.rag_chunker .\work\sections.jsonl --output .\work\chunks.jsonl --min-tokens 80 --max-tokens 400
python -m backend.modules.rag.rag_tables .\docs\reference.html --row-prose --output .\work\tables.json
python -m backend.modules.rag.rag_retriever index .\work\chunks.jsonl --store-dir .\vector_store
python -m backend.modules.rag.rag_retriever query "What does the reference describe?" --top-k-retrieve 20 --top-k-rerank 5
python -m backend.modules.rag.rag_context_builder .\work\chunks.jsonl --output .\work\llm_context.json --token-budget 3000
```

Ingestion writes section/page-aware JSONL and a neighboring hash manifest;
unchanged inputs are skipped, while changed inputs replace their prior rows.
Retriever indexing reuses the existing vector store and cached embedding model.
Vector encoding and the optional local-only cross-encoder run on CPU. Set
`MINDCARE_RERANKER_MODEL` or pass `--reranker-model` to use a locally available
sequence-classification reranker; the default is `BAAI/bge-reranker-base`.

## Fetching open-access biomedical studies

The standalone fetcher uses the Europe PMC REST API first and falls back to
NCBI PMC E-Utilities when the primary search has no usable full-text results.
It only ingests open-access articles from those APIs; arbitrary web-page
ingestion is not supported. Optional figure downloads are restricted to
credible HTTPS research/institutional domains and honor `robots.txt`.

From the repository root:

```powershell
python -m backend.modules.rag.rag_fetch --keywords "mental health screening" "major depressive disorder" --max-results 25 --output-mode both --out-dir .\docs_corpus\mental_health_studies
```

To use the requested short module form, run from this directory:

```powershell
python -m rag_fetch --max-results 25 --output-mode both --out-dir .\docs_corpus\mental_health_studies
```

Omitting `--keywords` selects the curated screening, depression, anxiety,
distress-assessment, and multimodal emotion-recognition search terms. `split`
creates one UTF-8 Markdown/JSON pair per study under `studies/`; `combined`
creates a deduplicated JSONL dataset and Markdown corpus; `both` writes both
forms. `--download-figures` is opt-in and does not prevent captions from being
retained when an image is unavailable.

The clean Python API is available from
`backend.modules.rag.rag_fetch`: `clean_text`, `extract_tables`,
`extract_figures`, `fetch_studies`, and `save_studies`.
