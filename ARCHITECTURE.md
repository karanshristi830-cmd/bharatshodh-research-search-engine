# System Architecture — National Research Paper Search Engine

## 1. High-Level Pipeline

```text
Public Indian Repositories
 (Shodhganga OAI-PMH, CSIR-NIScPR NOPR, OpenAlex India, IISc ePrints, ISRO, DRDO, ICMR)
        │
        ▼
[1] Multi-Repository Ingestion (`ingestion/sources.py`, `ingestion/ingest.py`)
    ├── Normalize metadata & subject categories (`ingestion/schema.py`)
    ├── Deduplicate by DOI / normalized title
    └── Persist unified corpus (`data/indian_research_corpus.json` — 96 documents)
        │
        ▼
[2] NLP Semantic Embedding Pipeline (`backend/embeddings.py`)
    ├── Primary: HuggingFace Transformer (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim)
    ├── Disk cache (`data/embeddings_cache.npz`)
    └── Offline fallback: TF-IDF + TruncatedSVD (LSA) + domain concept expansion
        │
        ▼
[3] Hybrid Retrieval & Elasticsearch Layer (`backend/search_engine.py`, `elasticsearch/`)
    ├── Dense Cosine Similarity (semantic meaning)
    ├── Field-Weighted Okapi BM25 (`BM25Index`: title 3.0x, keywords 2.2x, abstract 1.0x)
    ├── Reciprocal Rank Fusion (RRF) + faceted filtering (`SearchFilters`)
    └── Optional Elasticsearch 8 REST integration (`elasticsearch/mappings.json`, `docker-compose.yml`)
        │
        ▼
[4] Python Flask REST API & React 18 UI (`backend/app.py`, `backend/static/`, `frontend/`)
    ├── `/api/search`, `/api/compare`, `/api/papers/<id>`, `/api/evaluate`, `/api/ingest`
    └── Browser UI at http://127.0.0.1:8000
```

## 2. Synopsis Requirements Mapping (R1–R6)
- **R1 (Natural-language queries):** Free-text search box + query embedding via `SemanticEmbedder.encode_query`.
- **R2 (Semantic ranking):** Hybrid blend (`0.65 * semantic + 0.20 * lexical_sat + 0.15 * rrf`).
- **R3 (Faceted filters):** Filter by `repository`, `subject`, `doc_type`, `institution`, and `year_from`/`year_to`.
- **R4 (Multi-repository index):** Aggregates 8 Indian repository buckets in `data/indian_research_corpus.json`.
- **R5 (Sub-2s latency):** Measured query latency ~15.7 ms on the 96-document prototype index.
- **R6 (Public metadata compliance):** Indexes only public abstracts, titles, authors, DOIs, and source URLs.
