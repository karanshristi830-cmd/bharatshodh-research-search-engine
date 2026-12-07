# Development Progress — CAP205 Prototype

- [x] **Multi-Repository Ingestion (`ingestion/`):** OAI-PMH Dublin Core parser + OpenAlex India REST harvester + deduplicated 96-document corpus.
- [x] **NLP Semantic Embeddings (`backend/embeddings.py`):** 384-dim `sentence-transformers/all-MiniLM-L6-v2` embeddings cached in `data/embeddings_cache.npz` + offline LSA fallback.
- [x] **Hybrid Search & Elasticsearch (`backend/search_engine.py`, `elasticsearch/`):** Okapi BM25 + dense cosine + RRF fusion, faceted filters, Elasticsearch 8 mapping & Docker Compose config.
- [x] **Flask API & React 18 UI (`backend/app.py`, `backend/static/`, `frontend/`):** Unified search, Semantic vs. Keyword Lab, Paper Detail + Related Research modal, and Benchmark/Ingestion dashboard.
- [x] **Verification (`tests/test_search_engine.py`):** All 4 unit and API tests passing (`4 passed in 14.08s`).
