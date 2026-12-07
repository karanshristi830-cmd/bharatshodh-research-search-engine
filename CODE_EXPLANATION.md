# Code Explanation — National Research Paper Search Engine

## 1. Ingestion Layer (`ingestion/`)
- **`ingestion/schema.py`**: Defines the `ResearchDocument` dataclass, deterministic SHA-1 ID generator (`compute_doc_id`), subject classifier (`normalize_subject`), and record quality validator (`validate_document`).
- **`ingestion/sources.py`**:
  - `OpenAlexIndiaHarvester`: Queries `api.openalex.org/works` filtered to `authorships.institutions.country_code:IN`, reconstructs plain-text abstracts from OpenAlex's inverted index, and classifies Indian repository buckets.
  - `OAIPMHHarvester`: Parses OAI-PMH `oai_dc` Dublin Core XML payloads (compatible with Shodhganga, CSIR-NIScPR NOPR, and IISc ePrints).
  - `deduplicate_documents`: Removes duplicates by DOI or normalized title while retaining the richer abstract.
- **`ingestion/ingest.py`**: `IngestionPipeline` loads, merges, deduplicates, sorts, and saves records to `data/indian_research_corpus.json`.

## 2. NLP & Search Engine (`backend/`)
- **`backend/embeddings.py`**: `SemanticEmbedder` loads `sentence-transformers/all-MiniLM-L6-v2` via `transformers` + `torch`, computes attention-masked mean-pooled 384-dim L2-normalized vectors, and caches them to `data/embeddings_cache.npz`. If no local transformer is present, it falls back to `TfidfVectorizer` + `TruncatedSVD`.
- **`backend/search_engine.py`**:
  - `BM25Index`: Field-weighted Okapi BM25 scorer over `title`, `keywords`, `authors`, `institution`, and `abstract`.
  - `HybridSearchEngine`: Supports `hybrid`, `semantic`, and `lexical` search modes, side-by-side `compare_modes`, `"More Like This"` `get_paper`, and `evaluate_benchmark`.
  - `ElasticsearchClient`: Optional REST connector using `elasticsearch/mappings.json`.
- **`backend/app.py`**: Flask application factory (`create_app`) serving API endpoints and the static React 18 UI.

## 3. User Interface (`backend/static/` & `frontend/`)
- **`backend/static/app.js`**: Zero-build React 18 + `htm` application served directly by Flask with three tabs:
  1. **Unified Semantic Search** (faceted filters, latency badge, score breakdown, paper detail modal)
  2. **Semantic vs. Keyword Lab** (side-by-side comparison)
  3. **Benchmark & Repository Ingestion** (Precision@5 / MRR table + OpenAlex live ingestion form)
- **`frontend/`**: Matching Vite + React JSX project source (`src/App.jsx`, `src/main.jsx`).
